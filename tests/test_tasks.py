from collections import Counter
from pathlib import Path

from pmcr.jats import parse_jats
from pmcr.pipeline import validate_distractors, verify_link
from pmcr.tasks import PositionBalancer, diagnosis_options, modality_region_questions, paper_distractors

FIX = Path(__file__).parent / "fixtures"


def test_position_balance():
    bal = PositionBalancer(42)
    counts = Counter(bal.next("dx", 5) for _ in range(500))
    assert set(counts.values()) == {100}


def test_diagnosis_options_sources_and_answer():
    bal = PositionBalancer(1)
    o = diagnosis_options("Cuboid stress fracture", ["Peroneal tendinopathy", "Os peroneum syndrome", "Gout"],
                          ["Osteoid osteoma", "Ewing sarcoma"], "mixed", "item1", 1, bal, "dx")
    assert o["options"][o["answer_idx"]] == "Cuboid stress fracture"
    assert o["option_sources"][o["answer_idx"]] == "answer"
    src = Counter(o["option_sources"].values())
    assert src["answer"] == 1 and src["llm"] == 2 and src["papers"] == 2
    # not enough distractors -> no MCQ
    assert diagnosis_options("X", ["A"], [], "llm", "i", 1, bal, "dx") is None


def test_validate_distractors():
    keep, drop = validate_distractors("Cuboid stress fracture", [
        "Stress fracture of the cuboid", "Cuboid stress fracture.", "Peroneal tendinopathy",
        "Peroneal tendinopathy", "Osteoid osteoma", "Stress fracture",
    ])
    assert keep == ["Peroneal tendinopathy", "Osteoid osteoma"]
    assert "Stress fracture" in drop and "Stress fracture of the cuboid" in drop


def test_paper_distractors_tiers_and_exclusions():
    item = {"id": "a", "pmcid": "P1", "dx": "Glioblastoma", "modality": "MRI", "region": "Brain and head", "mesh": []}
    pool = [
        item,
        {"id": "b", "pmcid": "P2", "dx": "Meningioma", "modality": "MRI", "region": "Brain and head", "mesh": []},
        {"id": "c", "pmcid": "P3", "dx": "Glioblastoma multiforme", "modality": "MRI", "region": "Brain and head", "mesh": []},
        {"id": "d", "pmcid": "P1", "dx": "Brain abscess", "modality": "MRI", "region": "Brain and head", "mesh": []},
        {"id": "e", "pmcid": "P4", "dx": "Pituitary adenoma", "modality": "CT", "region": "Brain and head", "mesh": []},
        {"id": "f", "pmcid": "P5", "dx": "Lung adenocarcinoma", "modality": "CT", "region": "Chest", "mesh": []},
    ]
    out = paper_distractors(item, pool, seed=3, n=3)
    assert out[0] == "Meningioma"  # same modality + region first
    assert "Glioblastoma multiforme" not in out  # near-identical wording
    assert "Brain abscess" not in out  # same article
    assert "Lung adenocarcinoma" not in out  # neither modality nor region matches
    assert set(out) == {"Meningioma", "Pituitary adenoma"}


def test_option_display_casing():
    from pmcr.tasks import display
    assert display("cuboid stress fracture.") == "Cuboid stress fracture"
    assert display("MRI-negative epilepsy") == "MRI-negative epilepsy"
    bal = PositionBalancer(2)
    o = diagnosis_options("cuboid stress fracture", ["peroneal tendinopathy", "Gout", "Os peroneum syndrome", "Osteoid osteoma"],
                          [], "llm", "x", 2, bal, "dx")
    assert all(v[0].isupper() for v in o["options"].values())


def test_modality_region_questions():
    qs = modality_region_questions({"modality": "MRI", "region": "Spine", "plane": "Sagittal", "sequence": "T2-weighted"},
                                   "i", 1, PositionBalancer(1))
    assert [q["q"] for q in qs] == ["modality", "region", "plane", "sequence"]
    for q in qs:
        assert q["options"][q["answer_idx"]] == q["answer"]
    assert len(qs[2]["options"]) == 3


def test_verify_link_keeps_only_verbatim():
    pa = parse_jats(FIX / "PMC13718293.1.xml")
    smap = pa.sentence_map()
    fig = next(f for f in pa.figures if f.label == "Fig. 3")
    history = [s.id for s in pa.body if "year-old" in s.text][:1]
    imaging = next(s.id for s in pa.body if "MRI" in s.text)
    fake = {
        "figures": [{"fig": fig.fig_id, "describing": [imaging], "key_findings": [fig.caption_sentences[1].id]}],
        "diagnosis": {"phrase": "cuboid stress fracture", "sentence": "t0"},  # wrong case -> source casing kept
        "history": history + [imaging],
    }
    out = verify_link(fake, pa, [fig.fig_id])
    assert out["diagnosis"]["phrase"] == "Cuboid stress fracture"
    assert out["diagnosis"]["phrase"] in pa.title
    assert imaging not in out["history"]  # imaging sentence removed from the vignette
    f = out["figures"][fig.fig_id]
    assert any(d["source"] == "xref" for d in f["describing"])
    assert all(d["id"] in smap for d in f["describing"])

    fake["diagnosis"] = {"phrase": "a made-up diagnosis", "sentence": "t0"}
    assert verify_link(fake, pa, [fig.fig_id])["diagnosis"] is None
