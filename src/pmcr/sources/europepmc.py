"""Europe PMC REST search: discovery plus first-publication dates (no key needed)."""

from __future__ import annotations

import re
from collections.abc import Iterator

import httpx

from ..config import Config
from ..http import get

SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


def _or(clauses: list[str]) -> str:
    return "(" + " OR ".join(clauses) + ")"


def build_query(cfg: Config) -> str:
    s = cfg.search
    parts = ["OPEN_ACCESS:y", "IN_PMC:y"]
    if s.pub_types:
        parts.append(_or([f'PUB_TYPE:"{p}"' for p in s.pub_types]))
    parts.append(f"FIRST_PDATE:[{cfg.start.isoformat()} TO {cfg.end.isoformat()}]")
    # Text and MeSH clauses must be separate OR groups: mixing them in one group makes
    # Europe PMC return far fewer hits (checked 2026-11: 2,046 mixed vs 7,340 grouped).
    groups = []
    if s.text_terms:
        groups.append(_or([f"TITLE_ABS:{t}" for t in s.text_terms]))
    if s.mesh_terms:
        groups.append(_or([f'MESH:"{m}"' for m in s.mesh_terms]))
    if groups:
        parts.append(_or(groups))
    if s.journals:
        parts.append(_or([f'JOURNAL:"{j}"' for j in s.journals]))
    if s.extra_query:
        parts.append(f"({s.extra_query})")
    return " AND ".join(parts)


def search(client: httpx.Client, query: str, page_size: int = 1000, limit: int | None = None) -> Iterator[dict]:
    """Yield core result records, paging with cursorMark (no 10k cap)."""
    cursor, seen = "*", 0
    while True:
        resp = get(
            client,
            SEARCH_URL,
            params={
                "query": query,
                "format": "json",
                "resultType": "core",
                "pageSize": min(page_size, 1000),
                "cursorMark": cursor,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("resultList", {}).get("result", [])
        for rec in results:
            yield rec
            seen += 1
            if limit and seen >= limit:
                return
        nxt = data.get("nextCursorMark")
        if not results or not nxt or nxt == cursor:
            return
        cursor = nxt


def hit_count(client: httpx.Client, query: str) -> int:
    resp = get(client, SEARCH_URL, params={"query": query, "format": "json", "pageSize": 1, "resultType": "lite"})
    resp.raise_for_status()
    return int(resp.json().get("hitCount", 0))


def summarize(rec: dict) -> dict:
    """The fields we keep in the articles table (the raw record is stored too)."""
    journal = (rec.get("journalInfo") or {}).get("journal") or {}
    return {
        "pmcid": rec.get("pmcid"),
        "pmid": rec.get("pmid"),
        "doi": rec.get("doi"),
        "title": rec.get("title"),
        "journal": journal.get("title") or journal.get("medlineAbbreviation"),
        "license": rec.get("license"),
    }


def epmc_dates(rec: dict) -> dict[str, str]:
    """Full-precision public dates from a Europe PMC record."""
    out = {}
    for key in ("firstPublicationDate", "electronicPublicationDate", "firstIndexDate"):
        val = rec.get(key)
        if val and re.fullmatch(r"\d{4}-\d{2}-\d{2}", val):
            out[f"epmc:{key}"] = val
    return out


def mesh_major(rec: dict) -> list[str]:
    heads = ((rec.get("meshHeadingList") or {}).get("meshHeading")) or []
    return [h["descriptorName"] for h in heads if h.get("majorTopic_YN") == "Y" and h.get("descriptorName")]


_LUCENE_SPECIAL = re.compile(r'[+\-!(){}\[\]^"~*?:\\/&|]')


def find_preprints(client: httpx.Client, title: str) -> list[dict]:
    """Preprints (SRC:PPR) with the same title. Best effort: titles can change between versions."""
    clean = re.sub(r"\s+", " ", _LUCENE_SPECIAL.sub(" ", title or "")).strip()
    if len(clean) < 20:
        return []
    resp = get(
        client,
        SEARCH_URL,
        params={"query": f'SRC:PPR AND TITLE:"{clean}"', "format": "json", "pageSize": 10, "resultType": "lite"},
    )
    if resp.status_code != 200:
        return []
    hits = resp.json().get("resultList", {}).get("result", [])
    return [
        {"id": h.get("id"), "source": h.get("source"), "firstPublicationDate": h.get("firstPublicationDate")}
        for h in hits
    ]
