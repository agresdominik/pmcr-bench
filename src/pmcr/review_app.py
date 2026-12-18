"""Gradio spot-check UI. Shows a stratified random sample of items; each decision is
appended to work/reviews.jsonl (last decision per item wins) and used by `pmcr export`."""

from __future__ import annotations

import datetime as dt
import json
import random
from collections import defaultdict
from pathlib import Path


def stratified_sample(items: list[dict], n: int, seed: int) -> list[dict]:
    """Round-robin over modality strata in a seeded order."""
    rng = random.Random(seed)
    strata: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        strata[it["labels"].get("modality") or "mixed"].append(it)
    for lst in strata.values():
        rng.shuffle(lst)
    keys = sorted(strata)
    out: list[dict] = []
    while len(out) < n and any(strata.values()):
        for k in keys:
            if strata[k] and len(out) < n:
                out.append(strata[k].pop())
    return out


def render(it: dict) -> str:
    t, tasks = it["text"], it["tasks"]
    lines = [
        f"### {it['id']}",
        f"[{it['source']['title']}]({it['source']['url']}) · {it['source']['journal']} · "
        f"first public {it['dates']['first_public']} · {it['source']['license']}",
        "",
        f"**Caption ({it['figure']['label']}):** {t['caption']}",
        "",
        "**Labels (rules):** " + ", ".join(f"{k}={v}" for k, v in it["labels"].items() if k in
                                            ("modality", "region", "plane", "sequence")),
        f"**Annotations in image:** {it['filter_meta']['has_annotations']} · "
        f"vision: {it['filter_meta']['vision'].get('image_types')}",
    ]
    if t["diagnosis"]:
        lines += ["", f"**Diagnosis:** {t['diagnosis']['phrase']}  ", f"> {t['diagnosis']['evidence']}"]
    if t["history"]:
        lines += ["", "**History (vignette):** " + " ".join(h["text"] for h in t["history"])]
    if t["key_findings"]:
        lines += ["", "**Key findings:**"] + [f"- {k['text']}" for k in t["key_findings"]]
    if t["describing"]:
        lines += ["", "**Describing sentences:**"] + [f"- ({d['source']}) {d['text']}" for d in t["describing"]]
    if "mcq_diagnosis" in tasks:
        m = tasks["mcq_diagnosis"]
        lines += ["", f"**MCQ:** {m['question']}"]
        lines += [f"- {'**' if k == m['answer_idx'] else ''}{k}. {v}{'**' if k == m['answer_idx'] else ''}"
                  f" _({m['option_sources'][k]})_" for k, v in m["options"].items()]
    for q in tasks.get("modality_region", []):
        lines.append(f"- {q['q']}: **{q['answer']}**")
    return "\n".join(lines)


def launch(dataset: Path, reviews_path: Path, sample: int, seed: int, port: int) -> None:
    import gradio as gr

    items = [json.loads(x) for x in (dataset / "items.jsonl").read_text().splitlines() if x.strip()]
    queue = stratified_sample(items, sample, seed)
    done: dict[str, str] = {}
    if reviews_path.exists():
        for line in reviews_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["id"]] = rec["decision"]

    def first_open(start: int) -> int:
        i = start
        while i < len(queue) and queue[i]["id"] in done:
            i += 1
        return i

    def show(i: int):
        if i >= len(queue):
            acc = sum(done.get(it["id"]) == "accepted" for it in queue)
            rev = sum(it["id"] in done for it in queue)
            return i, None, f"## Done\nReviewed {rev}/{len(queue)} of the sample, accepted {acc}.", ""
        it = queue[i]
        return i, str(dataset / it["figure"]["image"]), render(it), f"{i + 1} / {len(queue)}"

    def decide(i: int, decision: str, note: str):
        if i < len(queue):
            rec = {"id": queue[i]["id"], "decision": decision, "note": note or None,
                   "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            reviews_path.parent.mkdir(parents=True, exist_ok=True)
            with reviews_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            done[rec["id"]] = decision
        return (*show(first_open(i + 1)), "")

    with gr.Blocks(title="pmcr review") as demo:
        idx = gr.State(first_open(0))
        with gr.Row():
            with gr.Column(scale=1):
                img = gr.Image(type="filepath", label="figure", height=600)
                pos = gr.Markdown()
            with gr.Column(scale=1):
                info = gr.Markdown()
                note = gr.Textbox(label="note (optional)", lines=2)
                with gr.Row():
                    ok = gr.Button("Accept", variant="primary")
                    no = gr.Button("Reject", variant="stop")
                    skip = gr.Button("Skip")
        outputs = [idx, img, info, pos]
        demo.load(show, inputs=idx, outputs=outputs)
        ok.click(lambda i, n: decide(i, "accepted", n), inputs=[idx, note], outputs=outputs + [note])
        no.click(lambda i, n: decide(i, "rejected", n), inputs=[idx, note], outputs=outputs + [note])
        skip.click(lambda i: show(first_open(i + 1)), inputs=idx, outputs=outputs)
    demo.launch(server_name="127.0.0.1", server_port=port)
