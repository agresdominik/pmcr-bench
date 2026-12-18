"""Independent check of an exported dataset folder.

Re-downloads (or reads cached) article XML and confirms that every reference, answer,
history and diagnosis string is verbatim article text, that LLM output appears only in
filter metadata and in options tagged source=llm, and that dates respect the cutoff.
"""

from __future__ import annotations

import datetime as dt
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from .filters import PLANES, REGIONS, SEQUENCES
from .http import make_client
from .jats import norm_ws, parse_jats
from .sources import pmc_s3
from .tasks import MODALITY_OPTIONS, display


def _xml(pmcid: str, version: int, work_dir: Path | None, client) -> bytes:
    if work_dir:
        p = work_dir / "xml" / f"{pmcid}.{version}.xml"
        if p.exists():
            return p.read_bytes()
    vid = f"{pmcid}.{version}"
    resp = client.get(f"{pmc_s3.BASE}/{vid}/{vid}.xml")
    resp.raise_for_status()
    return resp.content


def verify(dataset: Path, work_dir: Path | None = None) -> tuple[Counter, list[str]]:
    prov = json.loads((dataset / "provenance.json").read_text())
    cutoff = dt.date.fromisoformat(prov["cutoff"])
    items = [json.loads(line) for line in (dataset / "items.jsonl").read_text().splitlines() if line.strip()]
    all_dx = {it["text"]["diagnosis"]["phrase"] for it in items if it["text"]["diagnosis"]}
    taxonomy = set(MODALITY_OPTIONS) | set(REGIONS) | set(PLANES) | set(SEQUENCES)
    stats: Counter = Counter()
    problems: list[str] = []
    client = make_client()

    def bad(item_id: str, msg: str) -> None:
        problems.append(f"{item_id}: {msg}")

    cache: dict[str, str] = {}
    for it in items:
        iid, src = it["id"], it["source"]
        stats["items"] += 1
        key = f"{src['pmcid']}.{src['version']}"
        if key not in cache:
            cache[key] = parse_jats(_xml(src["pmcid"], src["version"], work_dir, client)).source_text()
        source = cache[key]

        def verbatim(text: str, what: str) -> None:
            stats["verbatim_checks"] += 1
            if norm_ws(text) not in source:
                bad(iid, f"{what} is not verbatim article text: {text[:80]!r}")

        if dt.date.fromisoformat(it["dates"]["first_public"]) < cutoff:
            bad(iid, f"first_public {it['dates']['first_public']} before cutoff {cutoff}")
        try:
            with Image.open(dataset / it["figure"]["image"]) as im:
                im.verify()
        except Exception as e:  # noqa: BLE001
            bad(iid, f"image unreadable: {e}")

        t = it["text"]
        verbatim(t["caption"], "caption")
        for d in t["describing"]:
            verbatim(d["text"], "describing sentence")
        for k in t["key_findings"]:
            verbatim(k["text"], "key finding")
        for h in t["history"]:
            verbatim(h["text"], "history sentence")
        if t["diagnosis"]:
            verbatim(t["diagnosis"]["phrase"], "diagnosis")
            verbatim(t["diagnosis"]["phrase_full"], "diagnosis (full pick)")
            if t["diagnosis"]["phrase"] not in t["diagnosis"]["phrase_full"]:
                bad(iid, "trimmed diagnosis is not part of the full pick")
            verbatim(t["diagnosis"]["evidence"], "diagnosis evidence")

        tasks = it["tasks"]
        for q in tasks.get("modality_region", []):
            stats["modality_region"] += 1
            if q["options"][q["answer_idx"]] != q["answer"] or any(o not in taxonomy for o in q["options"].values()):
                bad(iid, f"modality_region/{q['q']}: answer or options outside the fixed taxonomy")

        def check_mcq(m: dict, name: str) -> None:
            stats[name] += 1
            if not t["diagnosis"] or m["answer"] != display(t["diagnosis"]["phrase"]):
                bad(iid, f"{name}: answer is not the verbatim diagnosis (display-cased)")
            if m["options"][m["answer_idx"]] != m["answer"] or m["option_sources"][m["answer_idx"]] != "answer":
                bad(iid, f"{name}: answer_idx does not point at the answer")
            for letter, srcname in m["option_sources"].items():
                stats[f"option_source:{srcname}"] += 1
                if srcname == "papers" and m["options"][letter] not in {display(d) for d in all_dx}:
                    bad(iid, f"{name}: 'papers' distractor is not another item's diagnosis")
                if srcname not in ("answer", "llm", "papers"):
                    bad(iid, f"{name}: unknown option source {srcname}")

        if "mcq_diagnosis" in tasks:
            check_mcq(tasks["mcq_diagnosis"], "mcq_diagnosis")
        if "vignette" in tasks:
            v = tasks["vignette"]
            stats["vignette"] += 1
            if v["context"] != " ".join(h["text"] for h in t["history"]):
                bad(iid, "vignette context is not the verbatim history sentences")
            if v["open"]["reference"] != (t["diagnosis"] or {}).get("phrase"):
                bad(iid, "vignette open reference is not the verbatim diagnosis")
            if t["diagnosis"] and t["diagnosis"]["phrase"].lower() in v["context"].lower():
                bad(iid, "vignette context contains the diagnosis")
            if "mcq" in v:
                check_mcq(v["mcq"], "vignette_mcq")
        if "open_findings" in tasks:
            stats["open_findings"] += 1
            ref = tasks["open_findings"]["reference"]
            verbatim(ref["caption"], "open_findings caption")
            for s in ref["key_findings"] + ref["describing"]:
                verbatim(s, "open_findings reference sentence")

    letters = Counter()
    for it in items:
        for name in ("mcq_diagnosis",):
            if name in it["tasks"]:
                letters[it["tasks"][name]["answer_idx"]] += 1
    stats.update({f"answer_letter:{k}": v for k, v in letters.items()})
    return stats, problems
