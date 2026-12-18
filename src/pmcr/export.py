"""Assemble items from the state DB and write a self-contained dataset folder."""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import random
import shutil
from collections import Counter
from pathlib import Path

from . import __version__, prompts
from .config import ALL_TASKS, Config
from .db import DB
from .pipeline import load_parsed
from .sources.europepmc import mesh_major
from .tasks import (
    Q_DIAGNOSIS, Q_FINDINGS, Q_VIGNETTE, PositionBalancer, diagnosis_options, modality_region_questions,
    paper_distractors,
)


def load_reviews(work_dir: Path) -> dict[str, dict]:
    path = work_dir / "reviews.jsonl"
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["id"]] = rec  # last decision wins
    return out


def base_items(cfg: Config, db: DB, cutoff: dt.date) -> list[dict]:
    """One record per usable figure, with everything taken verbatim from the article."""
    articles = {r["pmcid"]: r for r in db.articles()}
    items = []
    for fig in db.figures("vision_ok"):
        art = articles[fig["pmcid"]]
        if not art.get("first_public") or dt.date.fromisoformat(art["first_public"]) < cutoff:
            continue
        pa = load_parsed(art["xml_path"])
        smap = pa.sentence_map()
        pfig = next(f for f in pa.figures if f.fig_id == fig["fig_id"])
        link = art.get("link") or {}
        flink = (link.get("figures") or {}).get(fig["fig_id"], {"describing": [], "key_findings": []})
        dx = link.get("diagnosis")
        rules = fig.get("rules") or {}
        vision = fig.get("vision") or {}
        s3 = art.get("s3") or {}
        item_id = f"pmcr-{fig['pmcid']}-{fig['fig_id']}"
        items.append({
            "id": item_id,
            "source": {
                "pmcid": fig["pmcid"], "version": art["version"], "pmid": art.get("pmid") or s3.get("pmid"),
                "doi": art.get("doi") or s3.get("doi"), "journal": art.get("journal"), "title": pa.title,
                "license": s3.get("license_code"), "citation": s3.get("citation"),
                "url": f"https://pmc.ncbi.nlm.nih.gov/articles/{fig['pmcid']}/",
            },
            "dates": {"first_public": art["first_public"], "all": art.get("dates") or {},
                      "preprints": art.get("preprint") or []},
            "figure": {
                "fig_id": fig["fig_id"], "label": fig["label"], "caption": pfig.caption,
                "panel_letters": pfig.panel_letters, "image": f"images/{Path(fig['image']['path']).name}",
                "sha256": fig["image"]["sha256"], "phash": fig["image"]["phash"],
                "width": fig["image"]["w"], "height": fig["image"]["h"],
            },
            "text": {
                "caption": pfig.caption,
                "describing": [{"id": d["id"], "text": smap[d["id"]].text, "source": d["source"]}
                               for d in flink["describing"]],
                "key_findings": [{"id": k, "text": smap[k].text} for k in flink["key_findings"]],
                "diagnosis": ({"phrase": dx["phrase"], "phrase_full": dx.get("phrase_full", dx["phrase"]),
                               "trim": dx.get("trim", []), "uncertain": dx.get("uncertain", False),
                               "evidence_id": dx["sentence_id"], "evidence": smap[dx["sentence_id"]].text}
                              if dx else None),
                "history": [{"id": h, "text": smap[h].text} for h in link.get("history") or []],
            },
            "labels": {**(rules.get("labels") or {}), "modalities": rules.get("modalities") or [],
                       "regions": rules.get("regions") or []},
            "filter_meta": {
                "caption_annotations": rules.get("annotations") or [],
                "has_annotations": bool(rules.get("annotations")) or bool(vision.get("has_arrows_or_markers")),
                "vision": {k: v for k, v in vision.items()},
                "linked": art["status"] == "linked",
            },
            "_mesh": mesh_major(art.get("epmc") or {}),
            "_llm_distractors": fig.get("distractors"),
            "_src": str(fig["image"]["path"]),
        })
    items.sort(key=lambda x: x["id"])
    return items


def build_tasks(items: list[dict], tasks: list[str], mode: str, seed: int) -> None:
    bal = PositionBalancer(seed)
    # the diagnosis belongs to the article, so match distractors on the article's main region
    regions: dict[str, Counter] = {}
    for it in items:
        if it["labels"].get("region"):
            regions.setdefault(it["source"]["pmcid"], Counter())[it["labels"]["region"]] += 1
    art_region = {p: c.most_common(1)[0][0] for p, c in regions.items()}
    pool = [{"id": it["id"], "pmcid": it["source"]["pmcid"], "dx": it["text"]["diagnosis"]["phrase"],
             "modality": it["labels"].get("modality"), "region": art_region.get(it["source"]["pmcid"]),
             "mesh": it["_mesh"]}
            for it in items if it["text"]["diagnosis"] and not it["text"]["diagnosis"]["uncertain"]]
    by_id = {p["id"]: p for p in pool}
    for it in items:
        t: dict = {}
        if "modality_region" in tasks:
            qs = modality_region_questions(it["labels"], it["id"], seed, bal)
            if qs:
                t["modality_region"] = qs
        dx = it["text"]["diagnosis"]
        opts = None
        if dx and not dx["uncertain"] and ({"mcq_diagnosis", "vignette"} & set(tasks)):
            llm_d = it["_llm_distractors"] or {}
            llm_pool = llm_d.get("pool", []) if llm_d.get("for_diagnosis") == dx["phrase"] else []
            paper_pool = paper_distractors(by_id[it["id"]], pool, seed) if mode in ("papers", "mixed") else []
            it["_distractor_pools"] = {"llm": llm_pool, "papers": paper_pool}
            if "mcq_diagnosis" in tasks:
                opts = diagnosis_options(dx["phrase"], llm_pool, paper_pool, mode, it["id"], seed, bal, "dx")
                if opts:
                    t["mcq_diagnosis"] = {"question": Q_DIAGNOSIS, **opts, "distractor_mode": mode}
            if "vignette" in tasks and it["text"]["history"]:
                context = " ".join(h["text"] for h in it["text"]["history"])
                vopts = diagnosis_options(dx["phrase"], llm_pool, paper_pool, mode, it["id"], seed, bal, "vig")
                t["vignette"] = {
                    "context": context,
                    "open": {"question": Q_VIGNETTE, "reference": dx["phrase"]},
                    **({"mcq": {"question": Q_VIGNETTE, **vopts, "distractor_mode": mode}} if vopts else {}),
                }
        if "open_findings" in tasks and it["filter_meta"]["linked"]:
            t["open_findings"] = {
                "question": Q_FINDINGS,
                "reference": {
                    "caption": it["text"]["caption"],
                    "key_findings": [k["text"] for k in it["text"]["key_findings"]],
                    "describing": [d["text"] for d in it["text"]["describing"]],
                },
            }
        it["tasks"] = t


def task_rows(it: dict) -> dict[str, list[dict]]:
    meta = {
        "item": it["id"], "pmcid": it["source"]["pmcid"], "doi": it["source"]["doi"],
        "license": it["source"]["license"], "first_public": it["dates"]["first_public"],
        "modality": it["labels"].get("modality"), "region": it["labels"].get("region"),
        "has_annotations": it["filter_meta"]["has_annotations"], "review": it["review"]["status"],
    }
    img = it["figure"]["image"]
    rows: dict[str, list[dict]] = {}
    t = it["tasks"]
    for q in t.get("modality_region", []):
        rows.setdefault("modality_region", []).append({
            "id": f"{it['id']}#{q['q']}", "task": "modality_region", "subtask": q["q"], "image": img,
            "question": q["question"], "options": q["options"], "answer": q["answer"],
            "answer_idx": q["answer_idx"], "meta": meta})
    if "mcq_diagnosis" in t:
        m = t["mcq_diagnosis"]
        rows.setdefault("mcq_diagnosis", []).append({
            "id": f"{it['id']}#dx", "task": "mcq_diagnosis", "image": img, "question": m["question"],
            "options": m["options"], "answer": m["answer"], "answer_idx": m["answer_idx"],
            "option_sources": m["option_sources"], "meta": meta})
    if "vignette" in t:
        v = t["vignette"]
        if "mcq" in v:
            rows.setdefault("vignette", []).append({
                "id": f"{it['id']}#vignette-mcq", "task": "vignette", "subtask": "mcq", "image": img,
                "context": v["context"], "question": v["mcq"]["question"], "options": v["mcq"]["options"],
                "answer": v["mcq"]["answer"], "answer_idx": v["mcq"]["answer_idx"],
                "option_sources": v["mcq"]["option_sources"], "meta": meta})
        rows.setdefault("vignette", []).append({
            "id": f"{it['id']}#vignette-open", "task": "vignette", "subtask": "open", "image": img,
            "context": v["context"], "question": v["open"]["question"], "reference": v["open"]["reference"],
            "meta": meta})
    if "open_findings" in t:
        o = t["open_findings"]
        rows.setdefault("open_findings", []).append({
            "id": f"{it['id']}#findings", "task": "open_findings", "image": img, "question": o["question"],
            "reference": o["reference"], "meta": meta})
    return rows


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def export(cfg: Config, db: DB, out: Path, tasks: list[str] | None = None, limit: int | None = None,
           seed: int | None = None, mode: str | None = None, statuses: list[str] | None = None,
           cutoff: dt.date | None = None, provenance: dict | None = None) -> dict:
    tasks = tasks or list(cfg.tasks)
    seed = cfg.seed if seed is None else seed
    mode = mode or cfg.distractors
    cutoff = cutoff or cfg.cutoff
    statuses = statuses or ["auto", "accepted"]
    reviews = load_reviews(cfg.work_dir)

    items = base_items(cfg, db, cutoff)
    for it in items:
        rv = reviews.get(it["id"])
        it["review"] = {"status": rv["decision"] if rv else "auto", "note": rv.get("note") if rv else None}
    items = [it for it in items if it["review"]["status"] in statuses]

    def settle(items: list[dict]) -> list[dict]:
        # 'papers' distractors come from the exported items, so rebuild until no item drops out
        for _ in range(5):
            build_tasks(items, tasks, mode, seed)
            kept = [it for it in items if it["tasks"]]
            if len(kept) == len(items):
                break
            items = kept
        return items

    items = settle(items)
    if limit:
        rng = random.Random(seed)
        rng.shuffle(items)
        items = settle(sorted(items[:limit], key=lambda x: x["id"]))  # also re-balances answer letters

    prov = {
        "pipeline_version": __version__, "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "cutoff": cutoff.isoformat(), "seed": seed, "distractor_mode": mode, "tasks": tasks,
        "prompts": prompts.fingerprint(), "llm_provider": cfg.llm.provider, "llm_model": cfg.llm.model,
        **(provenance or {}),
    }

    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    (out / "tasks").mkdir(exist_ok=True)
    for old in (out / "tasks").glob("*.jsonl"):
        old.unlink()
    task_out: dict[str, list[dict]] = {}
    with (out / "items.jsonl").open("w") as fh:
        for it in items:
            shutil.copy2(it["_src"], out / it["figure"]["image"])
            it["provenance"] = {k: prov[k] for k in ("pipeline_version", "llm_provider", "llm_model", "prompts", "seed")}
            it["distractor_pools"] = it.pop("_distractor_pools", None)
            clean = {k: v for k, v in it.items() if not k.startswith("_")}
            fh.write(json.dumps(clean, ensure_ascii=False) + "\n")
            for name, rows in task_rows(it).items():
                task_out.setdefault(name, []).extend(rows)
    for name, rows in task_out.items():
        with (out / "tasks" / f"{name}.jsonl").open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out / "manifest.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item_id", "pmcid", "version", "fig_id", "license", "first_public", "doi", "image_sha256"])
        for it in items:
            s = it["source"]
            w.writerow([it["id"], s["pmcid"], s["version"], it["figure"]["fig_id"], s["license"],
                        it["dates"]["first_public"], s["doi"], it["figure"]["sha256"]])
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))
    stats = datacard(cfg, db, out, items, task_out, prov, reviews)
    return stats


def funnel(db: DB) -> dict:
    art = Counter((r["status"], (r["reason"] or "").split(" (")[0][:70]) for r in db.iter_rows(
        "SELECT status, reason FROM articles"))
    fig = Counter((r["status"], (r["reason"] or "").split(" (")[0][:70]) for r in db.iter_rows(
        "SELECT status, reason FROM figures"))
    return {"articles": art, "figures": fig}


def datacard(cfg: Config, db: DB, out: Path, items: list[dict], task_out: dict, prov: dict, reviews: dict) -> dict:
    mods = Counter(it["labels"].get("modality") or "mixed/unclear" for it in items)
    regs = Counter(it["labels"].get("region") or "unclear" for it in items)
    lics = Counter(it["source"]["license"] for it in items)
    months = Counter(it["dates"]["first_public"][:7] for it in items)
    ann = sum(it["filter_meta"]["has_annotations"] for it in items)
    vision_skipped = sum(bool(it["filter_meta"]["vision"].get("skipped")) for it in items)
    vision_note = (f" The LLM image check was skipped for {vision_skipped} of {len(items)} items (caption rules only)."
                   if vision_skipped else "")
    n_art = len({it["source"]["pmcid"] for it in items})
    reviewed = [r for r in reviews.values() if r["decision"] in ("accepted", "rejected")]
    acc = sum(r["decision"] == "accepted" for r in reviewed)
    lo, hi = wilson(acc, len(reviewed))
    f = funnel(db)

    def table(counter: Counter, head: str) -> str:
        rows = "\n".join(f"| {k} | {v} |" for k, v in sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0]))))
        return f"| {head} | n |\n|---|---|\n{rows}\n"

    def funnel_table(counter: Counter) -> str:
        rows = "\n".join(f"| {s} | {r or '-'} | {n} |" for (s, r), n in sorted(counter.items(), key=lambda kv: -kv[1]))
        return f"| status | reason | n |\n|---|---|---|\n{rows}\n"

    text = f"""# pmcr dataset card

Built {prov['built_at']} with pmcr {prov['pipeline_version']}.

Radiology figures (CT / MRI / X-ray) from PubMed Central open-access case reports **first published on or after
{prov['cutoff']}**, paired with the authors' own text. All references, answers, histories and diagnoses are
verbatim from the article; labels (modality, region, plane, sequence) are rule-derived from the caption.
The local LLM ({prov['llm_model']}) only filtered images, linked figures to sentences and selected verbatim
spans; MCQ distractors with `source: llm` are the only LLM-written values (distractor mode: `{prov['distractor_mode']}`).{vision_note}

This is a temporal hold-out of public data, not a closed dataset. Images keep their original CC licenses;
see `manifest.csv` for each item's license and DOI. Do not redistribute NC-licensed images commercially.

## Size
- Items (figures): **{len(items)}** from **{n_art}** articles
- Items with arrows/markers in the image: {ann}
- Task rows: {", ".join(f"{k}: {len(v)}" for k, v in sorted(task_out.items())) or "none"}

## Modality
{table(mods, "modality")}
## Region
{table(regs, "region")}
## License
{table(lics, "license")}
## First public month
{table(months, "month")}
## Spot-check review
Reviewed: {len(reviewed)}, accepted: {acc}{f" ({acc / len(reviewed):.1%}, 95% Wilson CI {lo:.1%}–{hi:.1%})" if reviewed else ""}.

## Pipeline funnel (whole state DB, not just this export)
### Articles
{funnel_table(f['articles'])}
### Figures
{funnel_table(f['figures'])}
## Provenance
```json
{json.dumps(prov, indent=2)}
```
"""
    (out / "datacard.md").write_text(text)
    return {"items": len(items), "articles": n_art, "tasks": {k: len(v) for k, v in task_out.items()},
            "out": str(out)}


__all__ = ["export", "ALL_TASKS"]
