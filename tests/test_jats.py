import datetime as dt
from pathlib import Path

import pytest

from pmcr.jats import caption_panel_letters, date_range, first_public, parse_jats, split_sentences

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def rcr():
    return parse_jats(FIX / "PMC13718293.1.xml")


def test_ids_and_dates(rcr):
    assert rcr.pmcid == "PMC13718293"
    assert rcr.pmid == "42960128"
    assert rcr.doi == "10.1016/j.radcr.2026.10.019"
    assert rcr.pub_dates["epub"] == "2026-10-23"
    assert "accepted" in rcr.history_dates  # history dates are not public dates


def test_figures_and_panels(rcr):
    figs = {f.label: f for f in rcr.figures}
    assert list(figs) == ["Fig. 1", "Fig. 2", "Fig. 3", "Fig. 4", "Fig. 5"]
    assert figs["Fig. 2"].graphics == ["gr2.webp"]
    assert figs["Fig. 2"].panel_letters == ["A", "B"]
    assert figs["Fig. 1"].panel_letters == []
    assert figs["Fig. 2"].caption.startswith("Conventional radiographs of the left foot")


def test_fig_xrefs_land_in_sentences(rcr):
    refd = {s.id: s for s in rcr.body if s.fig_refs}
    texts = " ".join(s.text for s in refd.values())
    assert "(Fig. 2)" in texts
    assert all(fid.startswith("fig") for s in refd.values() for fid in s.fig_refs)


def test_backmatter_sections_skipped(rcr):
    tops = {s.section.split(" > ")[0] for s in rcr.body if s.section}
    assert not any("contribution" in t.lower() or "availability" in t.lower() for t in tops)


def test_source_text_contains_everything(rcr):
    src = rcr.source_text()
    for s in rcr.body + rcr.abstract:
        assert s.text in src
    for f in rcr.figures:
        assert f.caption in src


@pytest.mark.parametrize("name", ["PMC13506679.1.xml", "PMC13511515.1.xml", "PMC13525738.1.xml"])
def test_other_publishers_parse(name):
    pa = parse_jats(FIX / name)
    assert pa.title and pa.body and pa.figures
    assert all(f.graphics for f in pa.figures)
    assert any(s.fig_refs for s in pa.body)


def test_sentence_split_keeps_abbreviations():
    text = "The mass (Fig. 2A) was 3.5 cm, e.g. large. A second lesion was seen. Dr. Smith agreed."
    sents = [text[a:b] for a, b in split_sentences(text)]
    assert sents == ["The mass (Fig. 2A) was 3.5 cm, e.g. large.", "A second lesion was seen.", "Dr. Smith agreed."]


def test_caption_panel_letters():
    assert caption_panel_letters("(A) Axial CT. (B, C) Coronal views. (D–F) Follow-up.") == list("ABCDEF")
    assert caption_panel_letters("Lesion(s) on CT (arrow).") == []
    assert caption_panel_letters("(B) only a later panel") == []
    assert caption_panel_letters("(a) Sagittal T2. (b) Axial T1.") == ["A", "B"]


def test_first_public_rules():
    # full date wins; collection (issue) dates are ignored
    assert first_public({"jats:epub": "2026-10-23", "jats:collection": "2026-01"}) == (dt.date(2026, 10, 23), True)
    # a partial date counts through its latest possible day
    assert first_public({"jats:epub": "2026-07-10", "jats:ppub": "2026-05"})[0] == dt.date(2026, 5, 31)
    # year-only print date does not pull a mid-year article before the cutoff
    assert first_public({"jats:epub": "2026-07-10", "jats:ppub": "2026"})[0] == dt.date(2026, 7, 10)
    assert date_range("2026-02") == (dt.date(2026, 2, 1), dt.date(2026, 2, 28))
