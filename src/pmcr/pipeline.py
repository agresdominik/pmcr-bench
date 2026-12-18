"""Pipeline stages. Each stage reads rows in one status, does its work, and writes the
next status (or `rejected`/`skipped` with a reason), so every stage is resumable."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import httpx
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from . import prompts
from .config import Config
from .db import DB
from .filters import (
    MODALITIES, content_tokens, is_uncertain_diagnosis, leaks_diagnosis, mentions_imaging, norm_phrase,
    prefilter_caption, token_jaccard, trim_diagnosis,
)
from .images import llm_data_url, phash_distance, to_png
from .jats import ParsedArticle, first_public, norm_ws, parse_jats
from .llm import LLM, LLMError, image_message
from .sources import europepmc, pmc_s3

console = Console()


def progress() -> Progress:
    return Progress(
        TextColumn("[bold]{task.description}"), BarColumn(), MofNCompleteColumn(),
        TimeElapsedColumn(), TimeRemainingColumn(), console=console, transient=False,
    )


@lru_cache(maxsize=64)
def load_parsed(xml_path: str) -> ParsedArticle:
    return parse_jats(Path(xml_path))


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


# ---------------------------------------------------------------------------
# 1. search

def stage_search(cfg: Config, db: DB, client: httpx.Client, limit: int | None = None) -> dict:
    query = europepmc.build_query(cfg)
    total = europepmc.hit_count(client, query)
    console.print(f"Europe PMC query ({total} hits):\n  [dim]{query}[/dim]")
    new = seen = 0
    with progress() as prog:
        task = prog.add_task("search", total=min(total, limit) if limit else total)
        for rec in europepmc.search(client, query, page_size=cfg.search.page_size):
            seen += 1
            summary = europepmc.summarize(rec)
            if summary["pmcid"] and db.insert_found_article({**summary, "epmc": rec}):
                new += 1
                prog.advance(task)
                if new % 200 == 0:
                    db.commit()
            if limit and new >= limit:
                break
    db.set_meta("last_search", {"query": query, "hits": total, "seen": seen, "new": new})
    db.commit()
    return {"hits": total, "new": new}


# ---------------------------------------------------------------------------
# 2. fetch

def _fetch_one(cfg: Config, client: httpx.Client, row: dict) -> dict:
    pmcid = row["pmcid"]
    versions = pmc_s3.list_versions(client, pmcid)
    if not versions:
        return {"status": "skipped", "reason": "not in PMC Cloud bucket"}
    version = versions[-1]
    meta = pmc_s3.metadata(client, pmcid, version)
    if meta.get("is_retracted"):
        return {"status": "skipped", "reason": "retracted", "version": version, "s3": meta}
    if not cfg.license_ok(meta.get("license_code")):
        return {"status": "skipped", "reason": f"license {meta.get('license_code')!r} not allowed",
                "version": version, "s3": meta}
    if not meta.get("xml_url"):
        return {"status": "skipped", "reason": "no XML", "version": version, "s3": meta}
    xml_path = cfg.work_dir / "xml" / f"{pmcid}.{version}.xml"
    pmc_s3.download(client, meta["xml_url"], xml_path)
    preprints = europepmc.find_preprints(client, row.get("title") or "") if cfg.search.preprint_check else []
    return {"status": "fetched", "reason": None, "version": version, "s3": meta,
            "xml_path": str(xml_path), "preprint": preprints}


def stage_fetch(cfg: Config, db: DB, client: httpx.Client, limit: int | None = None) -> dict:
    rows = db.articles("found", limit)
    counts: dict[str, int] = {}
    with progress() as prog, ThreadPoolExecutor(cfg.http_concurrency) as pool:
        task = prog.add_task("fetch", total=len(rows))
        futs = {pool.submit(_fetch_one, cfg, client, r): r for r in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            row = futs[fut]
            try:
                res = fut.result()
            except Exception as e:  # noqa: BLE001 - record and continue
                res = {"status": "error", "reason": f"fetch: {type(e).__name__}: {e}"[:500]}
            db.update_article(row["pmcid"], **res)
            counts[res["status"]] = counts.get(res["status"], 0) + 1
            prog.advance(task)
            if i % 50 == 0:
                db.commit()
    db.commit()
    return counts


# ---------------------------------------------------------------------------
# 3. parse (dates + figures)

def article_dates(row: dict, pa: ParsedArticle) -> dict[str, str]:
    dates = {f"jats:{k}": v for k, v in pa.pub_dates.items()}
    dates.update(europepmc.epmc_dates(row.get("epmc") or {}))
    for pp in row.get("preprint") or []:
        d = pp.get("firstPublicationDate")
        if d and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
            dates[f"preprint:{pp.get('id')}"] = d
    return dates


def _excluded(cfg: Config, journal: str, title: str, mesh: list[str] | None = None) -> str | None:
    if mesh and "Animals" in mesh and "Humans" not in mesh:
        return "MeSH 'Animals' without 'Humans' (veterinary/animal)"
    for pat in cfg.exclude.journal_patterns:
        if re.search(pat, journal, re.I):
            return f"journal matches {pat!r} (veterinary/animal)"
    for pat in cfg.exclude.title_patterns:
        m = re.search(pat, title, re.I)
        if m:
            return f"title mentions {m.group(0)!r} (veterinary/animal)"
    return None


def stage_parse(cfg: Config, db: DB, limit: int | None = None) -> dict:
    rows = db.articles("fetched", limit)
    counts = {"parsed": 0, "skipped": 0, "error": 0, "figures": 0}
    with progress() as prog:
        task = prog.add_task("parse", total=len(rows))
        for row in rows:
            prog.advance(task)
            try:
                pa = load_parsed(row["xml_path"])
            except Exception as e:  # noqa: BLE001
                db.update_article(row["pmcid"], status="error", reason=f"parse: {e}"[:500])
                counts["error"] += 1
                continue
            mesh = [h.get("descriptorName") for h in ((row.get("epmc") or {}).get("meshHeadingList") or {})
                    .get("meshHeading") or []]
            animal = _excluded(cfg, row.get("journal") or pa.journal or "", pa.title, mesh)
            if animal:
                db.update_article(row["pmcid"], status="skipped", reason=f"excluded: {animal}")
                counts["skipped"] += 1
                continue
            dates = article_dates(row, pa)
            fp, _ = first_public(dates)
            if fp is None:
                db.update_article(row["pmcid"], status="skipped", reason="no publication date", dates=dates)
                counts["skipped"] += 1
                continue
            if fp < cfg.cutoff:
                db.update_article(row["pmcid"], status="skipped", reason=f"first public {fp} before cutoff",
                                  dates=dates, first_public=fp.isoformat())
                counts["skipped"] += 1
                continue
            media = (row.get("s3") or {}).get("media_urls") or []
            for fig in pa.figures:
                media_url = pmc_s3.match_media(fig.graphics[0], media) if fig.graphics else None
                db.upsert_figure({
                    "key": f"{row['pmcid']}/{fig.fig_id}", "pmcid": row["pmcid"], "fig_id": fig.fig_id,
                    "ord": fig.ord, "label": fig.label, "caption": fig.caption,
                    "graphic": fig.graphics[0] if fig.graphics else None, "media_url": media_url,
                    "rules": {"parse": {"has_bibr_xref": fig.has_bibr_xref, "n_graphics": len(fig.graphics),
                                        "panel_letters": fig.panel_letters}},
                    "status": "parsed", "reason": None,
                })
                counts["figures"] += 1
            db.update_article(row["pmcid"], status="parsed", reason=None, dates=dates,
                              first_public=fp.isoformat())
            counts["parsed"] += 1
    db.commit()
    return counts


# ---------------------------------------------------------------------------
# 4. prefilter (rules only)

def stage_prefilter(cfg: Config, db: DB, recheck: bool = False) -> dict:
    """Caption rules. With recheck=True the current rules are re-applied to figures that were already
    prefiltered (rejected by prefilter, candidate or downloaded): newly failing figures are rejected,
    passing ones keep their status (no re-download) with updated labels."""
    counts = {"candidate": 0, "rejected": 0, "kept": 0}
    if recheck:
        for fig in db.figures():
            if fig["status"] in ("candidate", "downloaded") or (
                    fig["status"] == "rejected" and (fig["reason"] or "").startswith("prefilter:")):
                parse_info = (fig.get("rules") or {}).get("parse", {})
                res = prefilter_caption(fig["caption"] or "", fig["label"], parse_info.get("has_bibr_xref", False))
                rules = {"parse": parse_info, **res.rules.as_dict()}
                if res.keep and fig["status"] in ("candidate", "downloaded"):
                    db.update_figure(fig["key"], rules=rules)
                    counts["kept"] += 1
                elif res.keep:
                    db.update_figure(fig["key"], status="parsed", reason=None, rules=rules)
                else:
                    db.update_figure(fig["key"], status="rejected", reason=f"prefilter: {res.reason}", rules=rules)
                    counts["rejected"] += fig["status"] != "rejected"
    for fig in db.figures("parsed"):
        parse_info = (fig.get("rules") or {}).get("parse", {})
        res = prefilter_caption(fig["caption"] or "", fig["label"], parse_info.get("has_bibr_xref", False))
        rules = {"parse": parse_info, **res.rules.as_dict()}
        if res.keep and not fig["media_url"]:
            res.keep, res.reason = False, "no image file in PMC Cloud"
        status = "candidate" if res.keep else "rejected"
        db.update_figure(fig["key"], status=status, reason=None if res.keep else f"prefilter: {res.reason}",
                         rules=rules)
        counts[status] += 1
    db.commit()
    return counts


# ---------------------------------------------------------------------------
# 5. download + convert + dedupe

def _download_one(cfg: Config, client: httpx.Client, fig: dict, version: int) -> dict:
    name = pmc_s3.media_basename(fig["media_url"])
    raw = cfg.work_dir / "media" / f"{fig['pmcid']}.{version}" / name
    pmc_s3.download(client, fig["media_url"], raw)
    png = cfg.work_dir / "images" / f"{_safe(fig['pmcid'])}_{_safe(fig['fig_id'])}.png"
    return to_png(raw, png)


def stage_download(cfg: Config, db: DB, client: httpx.Client) -> dict:
    figs = db.figures("candidate")
    versions = {r["pmcid"]: r["version"] for r in db.articles()}
    known = [f["image"] for f in db.figures() if f["status"] in ("downloaded", "vision_ok") and f["image"]]
    sha_seen = {i["sha256"] for i in known}
    phashes = [i["phash"] for i in known]
    counts = {"downloaded": 0, "rejected": 0, "error": 0}
    results: dict[str, dict | Exception] = {}
    with progress() as prog, ThreadPoolExecutor(cfg.http_concurrency) as pool:
        task = prog.add_task("download", total=len(figs))
        futs = {pool.submit(_download_one, cfg, client, f, versions[f["pmcid"]]): f for f in figs}
        for fut in as_completed(futs):
            try:
                results[futs[fut]["key"]] = fut.result()
            except Exception as e:  # noqa: BLE001
                results[futs[fut]["key"]] = e
            prog.advance(task)
    for fig in figs:  # sequential, in stable order, so dedupe is deterministic
        info = results[fig["key"]]
        if isinstance(info, Exception):
            db.update_figure(fig["key"], status="error", reason=f"download: {type(info).__name__}: {info}"[:500])
            counts["error"] += 1
            continue
        reason = None
        if min(info["w"], info["h"]) < cfg.min_image_side:
            reason = f"download: image too small ({info['w']}x{info['h']})"
        elif info["sha256"] in sha_seen:
            reason = "download: duplicate image"
        elif any(phash_distance(info["phash"], p) <= cfg.phash_max_distance for p in phashes):
            reason = "download: near-duplicate image"
        if reason:
            db.update_figure(fig["key"], status="rejected", reason=reason, image=info)
            counts["rejected"] += 1
            continue
        sha_seen.add(info["sha256"])
        phashes.append(info["phash"])
        db.update_figure(fig["key"], status="downloaded", reason=None, image=info)
        counts["downloaded"] += 1
    db.commit()
    return counts


# ---------------------------------------------------------------------------
# 6. vision filter (LLM sees only the image; output is metadata, never an answer)

RADIOLOGY_TYPES = set(MODALITIES)


def stage_vision(cfg: Config, db: DB, llm: LLM | None, limit: int | None = None) -> dict:
    figs = db.figures("downloaded")
    if limit and len(figs) > limit:  # finish the last article instead of cutting it in half
        last = figs[limit - 1]["pmcid"]
        figs = figs[:limit] + [f for f in figs[limit:] if f["pmcid"] == last]
    counts = {"vision_ok": 0, "rejected": 0, "error": 0}
    if not cfg.llm.vision.enabled or llm is None:
        for fig in figs:  # no image check: caption rules alone decide
            db.update_figure(fig["key"], status="vision_ok", reason=None, vision={"skipped": True})
        db.commit()
        return {"vision_ok (skipped)": len(figs)}
    with progress() as prog:
        task = prog.add_task("vision", total=len(figs))
        for fig in figs:
            prog.advance(task)
            try:
                url = llm_data_url(Path(fig["image"]["path"]), cfg.llm.image_max_side)
                out = llm.chat_json(
                    [{"role": "system", "content": prompts.VISION_SYSTEM},
                     image_message(prompts.VISION_PROMPT, url, cfg.llm.provider)],
                    prompts.VISION_SCHEMA, "vision_filter", cfg.llm.vision,
                )
            except (LLMError, OSError) as e:
                db.update_figure(fig["key"], status="error", reason=f"vision: {e}"[:500])
                counts["error"] += 1
                db.commit()
                continue
            types = set(out.get("image_types") or [])
            caption_mods = set((fig.get("rules") or {}).get("modalities") or [])
            out["version"] = prompts.VISION_VERSION
            out["modality_agrees_with_caption"] = bool(types) and types <= caption_mods
            non_rad = types - RADIOLOGY_TYPES
            if non_rad:
                status, reason = "rejected", f"vision: not only CT/MRI/X-ray ({', '.join(sorted(non_rad))})"
            elif out.get("quality") == "poor":
                status, reason = "rejected", "vision: poor image quality"
            else:
                status, reason = "vision_ok", None
            db.update_figure(fig["key"], status=status, reason=reason, vision=out)
            counts[status] += 1
            db.commit()
    return counts


# ---------------------------------------------------------------------------
# 7. link + pick (LLM returns IDs and verbatim phrases; verified here)

def link_prompt(pa: ParsedArticle, figs: list) -> str:
    lines = ["TITLE", f"[t0] {pa.title}", "", "ABSTRACT"]
    lines += [f"[{s.id}] {s.text}" for s in pa.abstract]
    lines += ["", "BODY"]
    last = None
    for s in pa.body:
        if s.section != last:
            lines.append(f"## {s.section or '(no section)'}")
            last = s.section
        lines.append(f"[{s.id}] {s.text}")
    lines += ["", "FIGURES"]
    for f in figs:
        lines.append(f"<{f.fig_id}> {f.label or ''}")
        lines += [f"  [{s.id}] {s.text}" for s in f.caption_sentences]
    return "\n".join(lines) + "\n\n" + prompts.LINK_INSTRUCTIONS


def find_verbatim(phrase: str, preferred: str | None, pa: ParsedArticle) -> tuple[str, str, str] | None:
    """Locate `phrase` in the document. Returns (exact source substring, sentence id, match kind)."""
    phrase = norm_ws(phrase).strip(" .,;:")
    if not phrase:
        return None
    smap = pa.sentence_map()
    others = [k for k in smap if k != preferred]
    # the sentence the LLM named first (exact, then ignoring case), then the rest of the document
    passes = ([([preferred], False), ([preferred], True)] if preferred in smap else []) + [(others, False), (others, True)]
    for sids, ci in passes:
        for sid in sids:
            text = smap[sid].text
            idx = text.lower().find(phrase.lower()) if ci else text.find(phrase)
            if idx >= 0:
                kind = ("case-insensitive" if ci else "exact") + ("" if sid == preferred else ", other sentence")
                return text[idx: idx + len(phrase)], sid, kind
    return None


def verify_link(out: dict, pa: ParsedArticle, fig_ids: list[str]) -> dict:
    smap = pa.sentence_map()
    text_ids = [s.id for s in pa.abstract + pa.body]
    figures: dict[str, dict] = {}
    by_fig = {f["fig"]: f for f in out.get("figures") or [] if f.get("fig") in fig_ids}
    for fid in fig_ids:
        fig = next(f for f in pa.figures if f.fig_id == fid)
        f_out = by_fig.get(fid, {"describing": [], "key_findings": []})
        describing: list[dict] = []
        for sid in text_ids:
            if fid in smap[sid].fig_refs:
                describing.append({"id": sid, "source": "xref"})
        have = {d["id"] for d in describing}
        for sid in f_out.get("describing") or []:
            if sid in smap and sid in text_ids and sid not in have:
                describing.append({"id": sid, "source": "llm_link"})
                have.add(sid)
        describing.sort(key=lambda d: text_ids.index(d["id"]))
        cap_ids = [s.id for s in fig.caption_sentences]
        key = [sid for sid in dict.fromkeys(f_out.get("key_findings") or []) if sid in cap_ids or sid in have]
        figures[fid] = {"describing": describing, "key_findings": key}

    diagnosis, dropped = None, {}
    dx = out.get("diagnosis")
    if dx and dx.get("phrase"):
        found = find_verbatim(dx["phrase"], dx.get("sentence"), pa)
        words = len(found[0].split()) if found else 0
        if found and 1 <= words <= 20:
            trimmed, rules = trim_diagnosis(found[0])
            sent = smap[found[1]].text
            before = sent[max(0, sent.find(found[0]) - 50): sent.find(found[0])]  # "clinically suspected <dx>"
            diagnosis = {"phrase": trimmed, "phrase_full": found[0], "trim": rules, "sentence_id": found[1],
                         "match": found[2],
                         "uncertain": is_uncertain_diagnosis(found[0]) or is_uncertain_diagnosis(before)}
        else:
            dropped["diagnosis"] = {"llm_phrase": dx["phrase"], "why": "not verbatim" if not found else "length"}

    history_ids = [sid for sid in dict.fromkeys(out.get("history") or []) if sid in smap and sid in text_ids]
    kept, removed = [], []
    for sid in history_ids:
        text = smap[sid].text
        if mentions_imaging(text) or (diagnosis and (leaks_diagnosis(text, diagnosis["phrase"])
                                                     or leaks_diagnosis(text, diagnosis["phrase_full"]))):
            removed.append(sid)
        else:
            kept.append(sid)
    body_ids = [sid for sid in kept if sid.startswith("s")]
    kept = sorted(body_ids or kept, key=text_ids.index)
    if removed:
        dropped["history_leak_or_imaging"] = removed
    return {"figures": figures, "diagnosis": diagnosis, "history": kept, "dropped": dropped,
            "version": prompts.LINK_VERSION}


def stage_link(cfg: Config, db: DB, llm: LLM, limit: int | None = None) -> dict:
    ok_by_article: dict[str, list[str]] = {}
    for f in db.figures("vision_ok"):
        ok_by_article.setdefault(f["pmcid"], []).append(f["fig_id"])
    rows = [r for r in db.articles("parsed") if r["pmcid"] in ok_by_article]
    # already linked articles whose newer vision_ok figures are not linked yet are linked again
    rows += [r for r in db.articles("linked") if r["pmcid"] in ok_by_article and (
        set(ok_by_article[r["pmcid"]]) - set(((r.get("link") or {}).get("figures") or {}))
        or (r.get("link") or {}).get("version") != prompts.LINK_VERSION)]
    rows = rows[: limit or None]
    counts = {"linked": 0, "error": 0, "with_diagnosis": 0, "with_history": 0}
    with progress() as prog:
        task = prog.add_task("link", total=len(rows))
        for row in rows:
            prog.advance(task)
            pa = load_parsed(row["xml_path"])
            fig_ids = ok_by_article[row["pmcid"]]
            figs = [f for f in pa.figures if f.fig_id in fig_ids]
            sentence_ids = [s.id for s in pa.abstract + pa.body]
            caption_ids = [s.id for f in figs for s in f.caption_sentences]
            try:
                out = llm.chat_json(
                    [{"role": "system", "content": prompts.LINK_SYSTEM},
                     {"role": "user", "content": link_prompt(pa, figs)}],
                    prompts.link_schema(sentence_ids or ["s0"], fig_ids, caption_ids or ["f0c0"]),
                    "link_and_pick", cfg.llm.link,
                )
            except LLMError as e:
                db.update_article(row["pmcid"], status="error", reason=f"link: {e}"[:500])
                counts["error"] += 1
                db.commit()
                continue
            link = verify_link(out, pa, fig_ids)
            db.update_article(row["pmcid"], status="linked", reason=None, link={**link, "raw": out})
            counts["linked"] += 1
            counts["with_diagnosis"] += bool(link["diagnosis"])
            counts["with_history"] += bool(link["history"])
            db.commit()
    return counts


# ---------------------------------------------------------------------------
# 8. LLM distractors (the only LLM-written text, validated and tagged)

def validate_distractors(answer: str, candidates: list[str]) -> tuple[list[str], list[str]]:
    keep, drop = [], []
    seen = {norm_phrase(answer)}
    a_norm = norm_phrase(answer)
    for cand in candidates:
        c = norm_ws(cand).strip(" .;,")
        n = norm_phrase(c)
        bad = (not n or n in seen or len(c.split()) > 10 or n in a_norm or a_norm in n
               or token_jaccard(c, answer) >= 0.5)
        (drop if bad else keep).append(c)
        if not bad:
            seen.add(n)
    return keep, drop


def stage_distractors(cfg: Config, db: DB, llm: LLM, limit: int | None = None) -> dict:
    articles = {r["pmcid"]: r for r in db.articles("linked") if (r.get("link") or {}).get("diagnosis")}
    figs = [f for f in db.figures("vision_ok") if f["pmcid"] in articles and (
        not f.get("distractors") or f["distractors"].get("for_diagnosis") != articles[f["pmcid"]]["link"]["diagnosis"]["phrase"]
        or f["distractors"].get("version") != prompts.DISTRACTOR_VERSION)]
    figs = figs[: limit or None]
    cache: dict[tuple, dict] = {}
    counts = {"done": 0, "error": 0}
    with progress() as prog:
        task = prog.add_task("distractors", total=len(figs))
        for fig in figs:
            prog.advance(task)
            dx = articles[fig["pmcid"]]["link"]["diagnosis"]["phrase"]
            labels = (fig.get("rules") or {}).get("labels") or {}
            modality = labels.get("modality") or " / ".join((fig.get("rules") or {}).get("modalities") or []) or "Radiology"
            region = (labels.get("region") or "body").lower()
            key = (dx, modality, region)
            if key not in cache:
                try:
                    out = llm.chat_json(
                        [{"role": "system", "content": prompts.DISTRACTOR_SYSTEM},
                         {"role": "user", "content": prompts.DISTRACTOR_PROMPT.format(
                             modality=modality, region=region, diagnosis=dx, n=prompts.DISTRACTOR_N)}],
                        prompts.DISTRACTOR_SCHEMA, "distractors", cfg.llm.distractors,
                    )
                except LLMError as e:
                    counts["error"] += 1
                    console.print(f"[red]distractors {fig['key']}: {e}")
                    continue
                keep, drop = validate_distractors(dx, out.get("distractors") or [])
                cache[key] = {"pool": keep, "dropped": drop, "for_diagnosis": dx, "modality": modality,
                              "region": region, "version": prompts.DISTRACTOR_VERSION}
            db.update_figure(fig["key"], distractors=cache[key])
            counts["done"] += 1
            db.commit()
    return counts


__all__ = [
    "stage_search", "stage_fetch", "stage_parse", "stage_prefilter", "stage_download", "stage_vision",
    "stage_link", "stage_distractors", "load_parsed", "verify_link", "validate_distractors", "content_tokens",
]
