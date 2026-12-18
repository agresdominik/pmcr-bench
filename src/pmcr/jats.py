"""JATS XML parsing: figures, captions, numbered sentences, figure references, dates.

All text is taken verbatim from the XML; the only change is whitespace normalisation
(runs of whitespace -> one space). `ParsedArticle.source_text()` is the reference text
that every verbatim check in the pipeline compares against.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

from lxml import etree
from pydantic import BaseModel

XLINK = "{http://www.w3.org/1999/xlink}href"

# Elements whose content is not part of the running text (their tail text is kept).
SKIP_TAGS = {
    "fig", "fig-group", "table-wrap", "table-wrap-group", "disp-formula", "inline-formula",
    "supplementary-material", "graphic", "inline-graphic", "media", "alternatives", "object-id",
    "label", "fn", "boxed-text",
}


class Sentence(BaseModel):
    id: str
    text: str
    section: str | None = None
    fig_refs: list[str] = []          # fig ids referenced by an <xref ref-type="fig"> in this sentence
    panel_refs: dict[str, list[str]] = {}  # fig id -> panel letters named next to the reference


class Figure(BaseModel):
    fig_id: str
    ord: int
    label: str | None = None
    caption: str = ""
    caption_sentences: list[Sentence] = []
    panel_letters: list[str] = []
    graphics: list[str] = []
    has_bibr_xref: bool = False       # caption cites a reference -> likely reused figure


class ParsedArticle(BaseModel):
    pmcid: str | None = None
    pmid: str | None = None
    doi: str | None = None
    title: str = ""
    journal: str | None = None
    article_type: str | None = None
    abstract: list[Sentence] = []
    body: list[Sentence] = []
    figures: list[Figure] = []
    pub_dates: dict[str, str] = {}    # type -> "YYYY", "YYYY-MM" or "YYYY-MM-DD"
    history_dates: dict[str, str] = {}

    def sentence_map(self) -> dict[str, Sentence]:
        out = {"t0": Sentence(id="t0", text=self.title, section="Title")}
        for s in self.abstract + self.body:
            out[s.id] = s
        for f in self.figures:
            for s in f.caption_sentences:
                out[s.id] = s
        return out

    def source_text(self) -> str:
        parts = [self.title] + [s.text for s in self.abstract] + [s.text for s in self.body]
        for f in self.figures:
            parts.append(f.caption)
        return " ".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# text helpers

_WS = re.compile(r"\s+")


def norm_ws(text: str) -> str:
    return _WS.sub(" ", text or "").strip()


def _local(tag) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def flatten(el) -> tuple[str, list[tuple[int, int, str, str]]]:
    """Text of `el` without skipped sub-elements, plus fig xrefs as (start, end, rid, text)."""
    buf: list[str] = []
    refs: list[tuple[int, int, str, str]] = []
    pos = 0

    def add(s: str | None) -> None:
        nonlocal pos
        if s:
            buf.append(s)
            pos += len(s)

    def walk(node) -> None:
        add(node.text)
        for child in node:
            tag = _local(child.tag)
            if tag and tag not in SKIP_TAGS:
                start = pos
                walk(child)
                if tag == "xref" and child.get("ref-type") == "fig":
                    refs.append((start, pos, child.get("rid", ""), "".join(buf)[start:pos]))
            add(child.tail)

    walk(el)
    return "".join(buf), refs


ABBREVIATIONS = {
    "fig", "figs", "e.g", "i.e", "al", "vs", "dr", "mr", "mrs", "ms", "no", "nos", "approx", "ca", "cf",
    "resp", "st", "inc", "ltd", "jr", "sr", "prof", "dept", "vol", "pp", "ref", "refs", "eq", "ext",
    "min", "max", "sec", "yr", "yrs", "mo", "wk", "wks", "u.s", "viz", "ap", "lat", "approx",
}
_BOUNDARY = re.compile(r"[.!?][\"'”’)\]]*\s+")


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Split raw text into sentence spans (start, end). Conservative: avoids abbreviations,
    initials and panel labels."""
    spans, start = [], 0
    for m in _BOUNDARY.finditer(text):
        end = m.end()
        nxt = text[end:end + 1]
        if not nxt or not (nxt.isupper() or nxt.isdigit() or nxt in "([“\"'"):
            continue
        before = text[start:m.start() + 1]
        word = re.search(r"([A-Za-z][A-Za-z.]*)\.?$", before.rstrip(".!?\"'”’)]") + ".")
        token = (word.group(1) if word else "").lower().rstrip(".")
        if token in ABBREVIATIONS:
            continue
        if re.search(r"(?:^|[\s(])[A-Z]\.$", before.rstrip()):  # initial / single-letter label "A."
            continue
        spans.append((start, m.start() + len(m.group(0).rstrip())))
        start = end
    if start < len(text) and text[start:].strip():
        spans.append((start, len(text)))
    return spans


_LETTERS = r"[A-Za-z](?:\s*(?:[-–,]|and|&)\s*[A-Za-z])*"
_PANEL_AFTER_REF = re.compile(
    rf"^\s*(?:\(\s*({_LETTERS})\s*\)|([A-H](?:\s*(?:[-–,]|and|&)\s*[A-H])*)(?![A-Za-z]))")
_PANEL_IN_REF = re.compile(rf"\d+\s*\(?\s*({_LETTERS})\s*\)?\s*$")


def _expand_letters(spec: str) -> list[str]:
    letters: list[str] = []
    for part in re.split(r"\s*(?:,|and|&)\s*", spec):
        rng = re.fullmatch(r"([A-Za-z])\s*[-–]\s*([A-Za-z])", part)
        if rng:
            a, b = rng.group(1).upper(), rng.group(2).upper()
            if a <= b:
                letters += [chr(c) for c in range(ord(a), ord(b) + 1)]
        elif re.fullmatch(r"[A-Za-z]", part):
            letters.append(part.upper())
    return [x for x in letters if x <= "P"]


def make_sentences(raw: str, refs: list[tuple[int, int, str, str]], prefix: str, counter: list[int],
                   section: str | None) -> list[Sentence]:
    out = []
    for s, e in split_sentences(raw):
        text = norm_ws(raw[s:e])
        if not text:
            continue
        counter[0] += 1
        fig_refs: list[str] = []
        panels: dict[str, list[str]] = {}
        for rs, re_, rid, rtext in refs:
            if s <= rs < e:
                for fid in rid.split():
                    if fid not in fig_refs:
                        fig_refs.append(fid)
                    m = _PANEL_IN_REF.search(rtext) or _PANEL_AFTER_REF.match(raw[re_:re_ + 15])
                    spec = (m.group(1) or (m.group(2) if m.re.groups > 1 else None)) if m else None
                    if spec:
                        letters = _expand_letters(spec)
                        if letters:
                            panels.setdefault(fid, [])
                            panels[fid] += [x for x in letters if x not in panels[fid]]
        out.append(Sentence(id=f"{prefix}{counter[0]}", text=text, section=section,
                            fig_refs=fig_refs, panel_refs=panels))
    return out


# ---------------------------------------------------------------------------
# dates

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


def _date_text(el) -> str | None:
    iso = el.get("iso-8601-date")
    if iso and re.fullmatch(r"\d{4}(-\d{2}(-\d{2})?)?", iso):
        return iso
    y = el.findtext("year")
    if not y or not y.strip().isdigit():
        return None
    out = y.strip()
    m = (el.findtext("month") or "").strip()
    if m:
        mi = int(m) if m.isdigit() else _MONTHS.get(m[:3].lower())
        if mi:
            out += f"-{mi:02d}"
            d = (el.findtext("day") or "").strip()
            if d.isdigit():
                out += f"-{int(d):02d}"
    return out


def date_range(text: str) -> tuple[dt.date, dt.date]:
    """Earliest and latest possible day of a possibly partial date."""
    parts = [int(p) for p in text.split("-")]
    if len(parts) == 3:
        d = dt.date(*parts)
        return d, d
    if len(parts) == 2:
        y, m = parts
        first = dt.date(y, m, 1)
        last = (dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(days=1))
        return first, last
    return dt.date(parts[0], 1, 1), dt.date(parts[0], 12, 31)


def first_public(dates: dict[str, str]) -> tuple[dt.date | None, bool]:
    """(first public date, certainly_before) from {source: date}.

    Full dates give the first public day directly. Partial dates (month/year only) count
    only through their latest possible day: if even that is earlier than a full date,
    it wins. Collection (issue) dates are ignored unless nothing else exists.
    """
    usable = {k: v for k, v in dates.items() if "collection" not in k}
    if not usable:
        usable = dates
    full = [date_range(v)[0] for v in usable.values() if v.count("-") == 2]
    latest_partial = [date_range(v)[1] for v in usable.values() if v.count("-") < 2]
    candidates = full + latest_partial
    if not candidates:
        return None, False
    return min(candidates), bool(full)


# ---------------------------------------------------------------------------
# main parser

CASE_SECTION = re.compile(
    r"case\s*(presentation|report|description|history|summary|details|\d+)?|clinical\s+(presentation|history|"
    r"case|findings)|patient\s+(information|presentation|history|description)|history|presentation",
    re.I,
)


BACKMATTER_SECTION = re.compile(
    r"author|contribution|availability|funding|conflict|competing|ethic|consent|acknowledg|declaration|"
    r"abbreviation|supplementary|data\s+sharing|disclosure|financial|generative\s+ai|use\s+of\s+ai",
    re.I,
)


def _sec_title(p) -> str | None:
    titles = []
    for anc in p.iterancestors():
        if _local(anc.tag) in ("sec", "abstract"):
            t = anc.find("title")
            if t is not None:
                txt = norm_ws("".join(t.itertext()))
                if txt:
                    titles.append(txt)
    return " > ".join(reversed(titles)) or None


def _paragraphs(scope):
    for p in scope.iter("p"):
        if any(_local(a.tag) in SKIP_TAGS | {"caption", "p", "ref-list", "fn-group", "ack"}
               for a in p.iterancestors()):
            continue
        yield p


def parse_jats(xml: bytes | str | Path) -> ParsedArticle:
    if isinstance(xml, Path):
        xml = xml.read_bytes()
    if isinstance(xml, str):
        xml = xml.encode()
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True, huge_tree=True)
    root = etree.fromstring(xml, parser)
    art = root if _local(root.tag) == "article" else root.find(".//article")
    if art is None:
        raise ValueError("no <article> element")
    meta = art.find("front/article-meta")
    if meta is None:
        raise ValueError("no <article-meta>")

    pa = ParsedArticle(article_type=art.get("article-type"))
    for aid in meta.findall("article-id"):
        kind, val = aid.get("pub-id-type"), norm_ws(aid.text or "")
        if kind in ("pmc", "pmcid"):
            pa.pmcid = val if val.startswith("PMC") else f"PMC{val}"
        elif kind == "pmid":
            pa.pmid = val
        elif kind == "doi":
            pa.doi = val
    title_el = meta.find("title-group/article-title")
    if title_el is not None:
        pa.title = norm_ws(flatten(title_el)[0])
    jt = art.find("front/journal-meta/journal-title-group/journal-title")
    pa.journal = norm_ws(jt.text) if jt is not None and jt.text else None

    for pd in meta.findall("pub-date"):
        kind = pd.get("pub-type") or "-".join(x for x in (pd.get("date-type"), pd.get("publication-format")) if x)
        val = _date_text(pd)
        if val:
            pa.pub_dates[kind or "pub"] = val
    for hd in meta.findall("history/date"):
        val = _date_text(hd)
        if val:
            pa.history_dates[hd.get("date-type", "history")] = val

    # abstract (main only, not graphical/teaser abstracts)
    counter = [0]
    for ab in meta.findall("abstract"):
        if ab.get("abstract-type") in ("graphical", "teaser", "video"):
            continue
        for p in _paragraphs(ab):
            raw, refs = flatten(p)
            pa.abstract += make_sentences(raw, refs, "a", counter, _sec_title(p) or "Abstract")

    # body
    counter = [0]
    body = art.find("body")
    if body is not None:
        for p in _paragraphs(body):
            section = _sec_title(p)
            if section and BACKMATTER_SECTION.search(section.split(" > ")[0]):
                continue
            raw, refs = flatten(p)
            pa.body += make_sentences(raw, refs, "s", counter, section)

    # figures (body + floats-group, not sub-articles)
    ordn = 0
    for fig in art.iter("fig"):
        if any(_local(a.tag) == "sub-article" for a in fig.iterancestors()):
            continue
        ordn += 1
        fig_id = fig.get("id") or f"fig{ordn}"
        label_el = fig.find("label")
        label = norm_ws("".join(label_el.itertext())) if label_el is not None else None
        cap_el = fig.find("caption")
        cap_raw_parts: list[str] = []
        has_bibr = False
        if cap_el is not None:
            for child in cap_el:
                if _local(child.tag) in ("title", "p"):
                    raw, _ = flatten(child)
                    cap_raw_parts.append(raw)
            has_bibr = any(x.get("ref-type") == "bibr" for x in cap_el.iter("xref"))
        cap_raw = " ".join(cap_raw_parts)
        cap_counter = [0]
        cap_sents = make_sentences(cap_raw, [], f"f{ordn}c", cap_counter, "Caption")
        graphics: list[str] = []
        for g in fig.iter("graphic"):
            href = g.get(XLINK)
            if href and href not in graphics:
                graphics.append(href)
        pa.figures.append(Figure(
            fig_id=fig_id, ord=ordn, label=label, caption=norm_ws(cap_raw), caption_sentences=cap_sents,
            panel_letters=caption_panel_letters(cap_raw), graphics=graphics, has_bibr_xref=has_bibr,
        ))
    return pa


_CAP_PANEL = re.compile(rf"(?<![A-Za-z])\(\s*({_LETTERS})\s*\)|(?:^|[.;]\s+)([A-Z])[.:)]\s")


def caption_panel_letters(caption: str) -> list[str]:
    """Panel letters named in a caption: '(A)', '(B, C)', '(D–F)', or 'A: …' at a sentence start.
    Only trusted if they form a sequence starting at A."""
    found: set[str] = set()
    for m in _CAP_PANEL.finditer(caption):
        spec = m.group(1) or m.group(2)
        found.update(_expand_letters(spec))
    letters = sorted(found)
    if not letters or letters[0] != "A":
        return []
    expected = [chr(ord("A") + i) for i in range(len(letters))]
    return letters if letters == expected else []


def is_case_section(section: str | None) -> bool:
    return bool(section and CASE_SECTION.search(section))
