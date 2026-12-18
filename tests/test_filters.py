from pathlib import Path

import pytest

from pmcr.config import load_config
from pmcr.filters import analyze_caption, leaks_diagnosis, mentions_imaging, prefilter_caption
from pmcr.jats import parse_jats
from pmcr.pipeline import _excluded

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def rcr_figs():
    return {f.label: f for f in parse_jats(FIX / "PMC13718293.1.xml").figures}


def test_timeline_chart_rejected(rcr_figs):
    f = rcr_figs["Fig. 1"]
    res = prefilter_caption(f.caption, f.label, f.has_bibr_xref)
    assert not res.keep and "chart" in res.reason


def test_radiographs_kept_with_annotations(rcr_figs):
    f = rcr_figs["Fig. 2"]
    res = prefilter_caption(f.caption, f.label, f.has_bibr_xref)
    assert res.keep
    labels = res.rules.as_dict()["labels"]
    assert labels["modality"] == "X-ray" and labels["region"] == "Lower limb"
    assert res.rules.annotations  # "Red arrows indicate the region of the cuboid"


@pytest.mark.parametrize("caption,expected", [
    ("Axial T2-weighted FLAIR MRI of the brain showing a lesion in the left frontal lobe",
     {"modality": "MRI", "region": "Brain and head", "plane": "Axial", "sequence": "FLAIR"}),
    ("Lumbar computed tomography.", {"modality": "CT", "region": "Spine"}),
    ("Chest radiograph showing a right lower lobe opacity.", {"modality": "X-ray", "region": "Chest"}),
    ("Coronal CT of the femoral head showing avascular necrosis.", {"modality": "CT", "region": "Lower limb", "plane": "Coronal"}),
    ("CT of the head of the pancreas showing a hypodense mass.", {"modality": "CT", "region": "Abdomen"}),
    ("Sagittal MRI of the thoracic spine.", {"modality": "MRI", "region": "Spine", "plane": "Sagittal"}),
])
def test_labels(caption, expected):
    labels = analyze_caption(caption).as_dict()["labels"]
    for k, v in expected.items():
        assert labels[k] == v, (k, labels)


@pytest.mark.parametrize("caption,keep", [
    ("H&E staining of the resected mass, ×200.", False),
    ("Ultrasound of the right kidney.", False),
    ("FDG-PET/CT showing intense uptake.", False),
    ("18F-fluorodeoxyglucose positron emission tomography-computed tomography scan of the femur.", False),
    ("Axial CT showing herniation of the gastric fundus into the thorax.", True),  # gastric fundus is not an eye fundus
    ("Contrast-enhanced CT (reproduced from Smith et al. with permission).", False),
    ("Fundus photograph of the left eye.", False),
    ("Spirometry curve.", False),
])
def test_prefilter(caption, keep):
    assert prefilter_caption(caption, None, False).keep is keep


def test_caption_citation_rejected():
    assert not prefilter_caption("Axial CT image of the chest.", None, has_bibr_xref=True).keep


def test_leak_checks():
    assert leaks_diagnosis("Suspected stress fracture of the cuboid.", "Cuboid stress fracture")
    assert not leaks_diagnosis("A 21-year-old runner presented with lateral foot pain.", "Cuboid stress fracture")
    assert mentions_imaging("MRI showed bone marrow edema.")
    assert not mentions_imaging("Her body mass index was 22.")


def test_animal_exclusion():
    cfg = load_config(Path(__file__).parents[1] / "config" / "pipeline.yml", env_file=None)
    assert _excluded(cfg, "The Journal of veterinary medical science", "Cardiac mass")
    assert _excluded(cfg, "Case Rep", "Osteosarcoma in a 7-year-old Labrador dog")
    assert not _excluded(cfg, "Cureus", "Cat scratch disease presenting as a neck mass")
    assert not _excluded(cfg, "Cureus", "Impacted maxillary canine on CBCT")


def test_animal_exclusion_keeps_cat_scratch_child():
    cfg = load_config(Path(__file__).parents[1] / "config" / "pipeline.yml", env_file=None)
    assert not _excluded(cfg, "Cureus", "Hepatosplenic Abscesses in a Child with Cat Scratch Disease")
    assert _excluded(cfg, "Case Rep", "Pulmonary mass in two cats")


def test_animal_exclusion_unicode_hyphen_and_mesh():
    cfg = load_config(Path(__file__).parents[1] / "config" / "pipeline.yml", env_file=None)
    assert _excluded(cfg, "J Med Primatol", "Whole Body CT in a Red‐Handed Howler Monkey")
    assert _excluded(cfg, "Some Journal", "Bone demineralization", mesh=["Animals", "Monkey Diseases"])
    assert not _excluded(cfg, "Some Journal", "Bone demineralization", mesh=["Animals", "Humans"])


@pytest.mark.parametrize("full,trimmed", [
    ("Traumatic Coronary Artery Dissection After a Fall From a Roof", "Traumatic Coronary Artery Dissection"),
    ("Retrograde jejunojejunal intussusception as a cause of small bowel obstruction after Roux-en-Y gastric bypass",
     "Retrograde jejunojejunal intussusception"),
    ("Rare case of quadricuspid aortic valve", "quadricuspid aortic valve"),
    ("Kienbock’s disease (Lichtman stage IIIB)", "Kienbock’s disease"),
    ("Left ventricular pseudoaneurysm (LVP)", "Left ventricular pseudoaneurysm"),
    ("adenomyosis in whom the levonorgestrel intrauterine release system was completely embedded in the myometrium",
     "adenomyosis"),
    ("OBC in the left breast, T0N3cM1(LYM), Stage IV TNBC", "OBC in the left breast"),
    ("spherical pneumonia caused by Chlamydia psittaci infection", "spherical pneumonia caused by Chlamydia psittaci infection"),
    ("Primary diffuse large B-cell lymphoma of the rectus abdominis muscle",
     "Primary diffuse large B-cell lymphoma of the rectus abdominis muscle"),
    ("chronic subdural hematoma", "chronic subdural hematoma"),
])
def test_trim_diagnosis(full, trimmed):
    from pmcr.filters import trim_diagnosis
    out, _ = trim_diagnosis(full)
    assert out == trimmed
    assert out in full


def test_uncertain_diagnosis():
    from pmcr.filters import is_uncertain_diagnosis
    assert is_uncertain_diagnosis("Clinically Suspected Fungal Laryngitis")
    assert is_uncertain_diagnosis("probable apomorphine-induced pneumonitis")
    assert not is_uncertain_diagnosis("Myeloid sarcoma")
