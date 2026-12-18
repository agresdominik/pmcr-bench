"""Rule-based caption analysis: modality, negatives, reuse, annotations, region, plane, MRI
sequence, and leak checks. Deterministic, so every label is traceable to caption words."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

I = re.IGNORECASE

MODALITIES = ("CT", "MRI", "X-ray")

MODALITY_PATTERNS: dict[str, list[re.Pattern]] = {
    "CT": [re.compile(p) for p in (
        r"\bCT\b", r"\bCTA\b", r"\b(?:HR|CE|NC|MD|MS|DE|PC|CB)CT\b", r"\bCT[- ]?(?:scan|angiogra|urogra|enterogra|colonogra)",
    )] + [re.compile(p, I) for p in (
        r"computed\s+tomogra", r"tomodensitom", r"cone[- ]beam", r"photon[- ]counting",
    )],
    "MRI": [re.compile(p) for p in (
        r"\bMRI\b", r"\bMRA\b", r"\bMRCP\b", r"\bMRV\b", r"\bFLAIR\b", r"\bDWI\b", r"\bSWI\b", r"\bSTIR\b",
        r"\bADC\b", r"\bT[12]\*?[- ]?(?:weighted|WI|W)\b", r"\bT[12]\*?\s+(?:post|pre|fat|FS|axial|coronal|sagittal|image|sequence)",
        r"\bMR\b(?=[- ]?(?:image|imaging|scan|angio|venogra|enterogra|urogra|arthrogra|spectroscop|cholangio|sequence|exam))",
    )] + [re.compile(p, I) for p in (
        r"magnetic\s+resonance", r"diffusion[- ]weighted", r"gadolinium", r"proton[- ]density",
        r"susceptibility[- ]weighted", r"fat[- ]suppressed", r"fat[- ]saturated",
    )],
    "X-ray": [re.compile(p) for p in (r"\bCXR\b", r"\bKUB\b", r"\bDSA\b")] + [re.compile(p, I) for p in (
        r"\bradiograph(?:s|y)?\b", r"\bx[- ]?rays?\b", r"\bplain\s+films?\b", r"\broentgen", r"orthopantomogra",
        r"panoramic\s+(?:radiograph|x)", r"mammogra", r"fluoroscop", r"digital\s+subtraction",
        r"catheter\s+angiogra", r"conventional\s+angiogra", r"invasive\s+coronary\s+angiogra",
        r"(?<!CT )(?<!CT-)(?<!tomography )(?<!MR )(?<!MR-)(?<!resonance )\b(?:coronary|cerebral)\s+angiogra",
        r"barium\s+(?:swallow|meal|enema|study)", r"esophagogra", r"hysterosalpingogra", r"urethrogra",
        r"cystogra", r"myelogra", r"sialogra", r"\bchest\s+films?\b",
    )],
}

NEGATIVE_PATTERNS: dict[str, list[re.Pattern]] = {
    "histology": [re.compile(p) for p in (r"\bH\s*&\s*E\b", r"\bHE\b", r"\bIHC\b")] + [re.compile(p, I) for p in (
        r"histolog", r"histopatholog", r"hematoxylin", r"haematoxylin", r"\beosin", r"immunohisto",
        r"immunostain", r"\bstain(?:s|ing|ed)?\b", r"microscop", r"magnification", r"cytolog", r"\bsmear",
        r"\bbiopsy\s+specimen", r"pathological\s+(?:examination|section|specimen)", r"\bslide",
    )],
    "endoscopy": [re.compile(p, I) for p in (
        r"endoscop", r"colonoscop", r"gastroscop", r"bronchoscop", r"cystoscop", r"laparoscop", r"arthroscop",
        r"hysteroscop", r"thoracoscop", r"duodenoscop", r"otoscop", r"laryngoscop",
    )],
    "photo": [re.compile(p) for p in (r"\bOCT\b",)] + [re.compile(p, I) for p in (
        r"photograph", r"\bphotos?\b", r"clinical\s+(?:image|picture|appearance|photo)", r"intra-?operative",
        r"\bgross(?:ly)?\b", r"macroscop", r"resected\s+specimen", r"surgical\s+specimen", r"\bspecimen\b",
        r"dermoscop", r"fundus\s+(?:photo\w*|image|imaging|examination|camera|autofluorescence)", r"fundoscop",
        r"ophthalmoscop", r"slit[- ]lamp", r"optical\s+coherence", r"\bskin\s+lesion", r"\brash\b",
    )],
    "ultrasound": [re.compile(p) for p in (r"\bUS\b", r"\bTTE\b", r"\bTEE\b", r"\bEUS\b", r"\bPOCUS\b")] + [
        re.compile(p, I) for p in (r"ultraso", r"sonogra", r"echocardiog", r"\bechogra", r"doppler", r"elastogra")],
    "nuclear": [re.compile(p) for p in (r"\bPET\b", r"\bSPECT\b", r"\bFDG\b", r"\bMIBG\b", r"\bPSMA\b")] + [
        re.compile(p, I) for p in (r"scintigra", r"\bbone\s+scan", r"radionuclide", r"nuclear\s+medicine",
                                   r"positron[- ]emission", r"fluorodeoxyglucose", r"\b18\s*F\b|\b18F-|\[18F\]",
                                   r"single[- ]photon", r"\bscintigraph", r"\bPET[-/]", r"\bSPECT[-/]",
                                   r"tc-?99m", r"99m\s*tc", r"octreo", r"gallium-?68", r"\bsestamibi")],
    "chart": [re.compile(p) for p in (r"\bECG\b", r"\bEKG\b", r"\bEEG\b", r"\bEMG\b")] + [re.compile(p, I) for p in (
        r"timeline", r"time\s+line", r"flow\s*-?chart", r"flow\s+diagram", r"schemat", r"\billustration",
        r"diagram", r"\bgraphs?\b", r"\bcharts?\b", r"algorithm", r"kaplan", r"\bcurves?\b", r"\bplots?\b",
        r"pedigree", r"electrocardiogra", r"electroencephalogra", r"electromyogra", r"audiogra", r"spirometr",
        r"western\s+blot", r"\bgel\b", r"sequencing", r"chromatogra", r"karyotyp", r"\btable\b", r"\bcartoon",
        r"\bdrawing", r"\bsketch", r"visual\s+field", r"\bmontage\s+of\s+photo",
    )],
}

REUSE_PATTERNS = [re.compile(p, I) for p in (
    r"reproduced", r"adapted\s+(?:from|with)", r"modified\s+(?:from|with|after)", r"with\s+(?:kind\s+)?permission",
    r"courtesy", r"reprinted", r"©", r"copyright", r"\bsource:\s", r"taken\s+from", r"previously\s+published",
)]

ANNOTATION_PATTERNS = [re.compile(p, I) for p in (
    r"\barrows?\b", r"arrowheads?", r"asterisks?", r"\bstars?\b", r"\bcircle[sd]?\b", r"\bovals?\b", r"\bdashed\b",
    r"\bdotted\b", r"\boutlined?\b", r"\bboxe?s?\b", r"\bboxed\b", r"\bcalipers?\b", r"\brectangles?\b",
    r"\bmarked\s+(?:with|by)\b", r"\bhighlighted\b", r"\bdelineat", r"\bline\s+indicat", r"\btriangles?\b",
)]

# Body-region taxonomy. Specific multi-word patterns come first; matched spans are blanked
# so that e.g. "thoracic spine" does not also count as chest.
REGIONS = (
    "Brain and head", "Face and neck", "Spine", "Chest", "Heart", "Breast",
    "Abdomen", "Pelvis", "Upper limb", "Lower limb",
)
_REGION_RULES: list[tuple[str | None, str]] = [
    # disambiguation first (None = consume without assigning)
    ("Lower limb", r"femoral\s+(?:head|neck|shaft|condyle)|(?:head|neck)\s+of\s+(?:the\s+)?femur|fibular\s+head"),
    ("Face and neck", r"optic\s+(?:disc|nerve)"),
    ("Pelvis", r"bladder\s+neck|neck\s+of\s+(?:the\s+)?bladder"),
    ("Abdomen", r"gallbladder\s+neck|pancreatic\s+neck|neck\s+of\s+(?:the\s+)?(?:pancreas|gallbladder)"),
    ("Upper limb", r"humeral\s+(?:head|neck|shaft)|radial\s+head|head\s+of\s+(?:the\s+)?(?:humerus|radius)"),
    ("Abdomen", r"head\s+of\s+(?:the\s+)?pancrea|pancreatic\s+head|abdominal\s+aorta|abdominal\s+wall"),
    ("Spine", r"(?:cervical|thoracic|lumbar|sacral|thoracolumbar|lumbosacral|cervicothoracic)\s+(?:spine|vertebra\w*|"
              r"spinal|cord|disc|level|segment)|spinal\s+cord|\b[CTLS]\d{1,2}\s*[-–/]\s*[CTLS]?\d{1,2}\b"
              r"|intervertebral|vertebra\w*|\bspine\b|\bspinal\b|\bsacrum\b|\bcoccyx\b|\bdiscs?\b|\blumbar\b"
              r"|thoracolumbar|lumbosacral|conus\s+medullaris|cauda\s+equina|thecal\s+sac|dural\s+sac"),
    ("Face and neck", r"cervical\s+(?:lymph|node|mass|region|soft\s+tissue)|neck|thyroid|parathyroid|larynx|laryng|"
                      r"pharyn|tonsil|parotid|submandibular|salivary|orbit\w*|ocular|optic\s+nerve|globe\b|"
                      r"maxill\w*|mandib\w*|paranasal|maxillary\s+sinus|frontal\s+sinus|ethmoid|sphenoid\s+sinus|"
                      r"sinonasal|nasal|nose|facial|face|temporal\s+bone|mastoid|dental|tooth|teeth|jaw|zygoma\w*|"
                      r"temporomandibular|\bTMJ\b|carotid|jugular|tongue|oral\s+cavity|palat\w*"),
    ("Heart", r"cardiac|heart|coronary|pericard\w*|myocard\w*|\batri(?:um|al)\b|ventricular\s+(?:wall|septum)|"
              r"left\s+ventric\w*|right\s+ventric\w*|aortic\s+valve|mitral|tricuspid"),
    ("Breast", r"breasts?|mammar\w*|mammogra\w*|axillary\s+tail"),
    ("Chest", r"chest|thora\w*|lungs?|pulmonar\w*|bronch\w*|pleura\w*|mediastin\w*|trachea\w*|ribs?\b|sternum|"
              r"sternal|hilar|hilum|thoracic\s+aorta|aortic\s+arch|esophag\w*|oesophag\w*|diaphragm\w*"),
    ("Brain and head", r"brain\w*|cerebr\w*|cerebell\w*|intracranial|cranial|cranium|skull|pituitar\w*|sellar?\b|"
                       r"hippocamp\w*|thalam\w*|basal\s+ganglia|frontal\s+lobe|temporal\s+lobe|parietal|occipital|"
                       r"\bpons\b|brainstem|brain\s+stem|meninge\w*|meningeal|subdural|epidural\s+hematoma|"
                       r"white\s+matter|gyr(?:us|i)|sulc(?:us|i)|lateral\s+ventric\w*|corpus\s+callosum|"
                       r"(?<!femoral )(?<!humeral )\bhead\b(?!\s+of)"),
    ("Pelvis", r"pelvi\w*|bladder|uter\w*|ovar\w*|adnex\w*|prostat\w*|rectum|rectal|seminal|scrot\w*|testi\w*|"
               r"vagina\w*|cervix\s+uteri|uterine\s+cervix|acetabul\w*|sacroiliac|iliac\s+(?:bone|wing|crest)|"
               r"pubic|pubis|ischi\w*|hip\b|hips\b|groin|inguinal|perine\w*"),
    ("Abdomen", r"abdom\w*|liver|hepat\w*|gallbladder|biliary|bile\s+duct|choledoch\w*|pancrea\w*|spleen|splen\w*|"
                r"kidneys?|renal|adrenal|stomach|gastric|bowel|intestin\w*|colon\w*|colic|jejun\w*|ileum|ileal|"
                r"duoden\w*|append\w*|mesenter\w*|peritone\w*|retroperiton\w*|cecum|caecum|sigmoid|portal\s+vein|"
                r"ureter\w*|omentum|omental"),
    ("Upper limb", r"shoulder|humer\w*|elbow|forearm|\bradius\b|\bulna\w*|wrist|hand|finger\w*|thumb|carpal|"
                   r"metacarp\w*|phalan\w*\s+of\s+the\s+hand|clavic\w*|scapul\w*|\barms?\b|rotator\s+cuff|"
                   r"glenoid|acromi\w*|olecranon"),
    ("Lower limb", r"femur|femor\w*|thigh|knee|patell\w*|tibia\w*|fibula\w*|ankle|foot|feet|toe|toes|hallux|"
                   r"calcane\w*|talus|talar|cuboid|navicular|cuneiform|metatars\w*|tarsal|\blegs?\b|calf|calves|"
                   r"achilles|meniscus|menisci|cruciate|popliteal|malleol\w*|lower\s+(?:limb|extremit\w*)"),
]
_REGION_RE = [(region, re.compile(rf"(?<![A-Za-z])(?:{pat})", I)) for region, pat in _REGION_RULES]

PLANES = ("Axial", "Coronal", "Sagittal")
_PLANE_RE = {
    "Axial": re.compile(r"\b(?:axial|transverse|transaxial)\b", I),
    "Coronal": re.compile(r"\bcoronal\b", I),
    "Sagittal": re.compile(r"\bsagittal\b", I),
}

SEQUENCES = ("T1-weighted", "T2-weighted", "FLAIR", "Diffusion-weighted (DWI)", "ADC map", "SWI / T2*",
             "STIR", "Proton density-weighted")
_SEQ_RE = {
    "T1-weighted": re.compile(r"\bT1(?:[- ]?(?:weighted|WI|W)\b|\s+(?:post|pre|fat|FS)|\b(?=.{0,20}(?:contrast|gadolinium)))"),
    "T2-weighted": re.compile(r"\bT2(?![*\d])(?:[- ]?(?:weighted|WI|W)\b|\s+(?:fat|FS|image|sequence))"),
    "FLAIR": re.compile(r"\bFLAIR\b|fluid[- ]attenuated", I),
    "Diffusion-weighted (DWI)": re.compile(r"\bDWI\b|diffusion[- ]weighted", I),
    "ADC map": re.compile(r"\bADC\b|apparent\s+diffusion", I),
    "SWI / T2*": re.compile(r"\bSWI\b|susceptibility[- ]weighted|\bT2\*", I),
    "STIR": re.compile(r"\bSTIR\b|short[- ]tau", I),
    "Proton density-weighted": re.compile(r"\bPD\b(?:[- ]?(?:weighted|W)|\s+fat)|proton[- ]density", I),
}

# imaging words that must not appear in a vignette (patient history before imaging)
_IMAGING_WORDS = re.compile(
    r"imag(?:e|es|ing)|scan|radiolog|radiograph|x-?ray|\bCT\b|\bMRI?\b|tomogra|magnetic\s+resonance|ultraso|sonogra|"
    r"\bPET\b|scintigra|angiogra|fluoroscop|mammogra|\bfig(?:ure)?s?\b|lesion|opacit|enhanc|hyperintens|"
    r"hypointens|hypodens|hyperdens|attenuation|signal|(?<!body )mass\b",
    I,
)

_STOP = {
    "with", "without", "the", "and", "of", "in", "on", "a", "an", "to", "for", "by", "from", "as", "or", "at",
    "left", "right", "bilateral", "acute", "chronic", "primary", "secondary", "rare", "case", "patient", "type",
    "disease", "syndrome", "associated", "related", "induced", "due", "presenting", "unusual", "atypical",
}


def _find(patterns: list[re.Pattern], text: str) -> list[str]:
    return [m.group(0) for p in patterns for m in [p.search(text)] if m]


@dataclass
class CaptionRules:
    modalities: list[str] = field(default_factory=list)
    modality_hits: dict[str, list[str]] = field(default_factory=dict)
    negatives: dict[str, list[str]] = field(default_factory=dict)
    reuse: list[str] = field(default_factory=list)
    annotations: list[str] = field(default_factory=list)
    regions: list[str] = field(default_factory=list)
    region_hits: dict[str, list[str]] = field(default_factory=dict)
    planes: list[str] = field(default_factory=list)
    sequences: list[str] = field(default_factory=list)

    @property
    def modality(self) -> str | None:
        return self.modalities[0] if len(self.modalities) == 1 else None

    @property
    def region(self) -> str | None:
        return self.regions[0] if len(self.regions) == 1 else None

    @property
    def plane(self) -> str | None:
        return self.planes[0] if len(self.planes) == 1 else None

    @property
    def sequence(self) -> str | None:
        return self.sequences[0] if len(self.sequences) == 1 and self.modality == "MRI" else None

    def as_dict(self) -> dict:
        return {
            "modalities": self.modalities, "modality_hits": self.modality_hits, "negatives": self.negatives,
            "reuse": self.reuse, "annotations": self.annotations, "regions": self.regions,
            "region_hits": self.region_hits, "planes": self.planes, "sequences": self.sequences,
            "labels": {"modality": self.modality, "region": self.region, "plane": self.plane,
                       "sequence": self.sequence},
        }


def analyze_caption(caption: str, label: str | None = None) -> CaptionRules:
    text = caption or ""
    r = CaptionRules()
    for mod, pats in MODALITY_PATTERNS.items():
        hits = _find(pats, text)
        if hits:
            r.modalities.append(mod)
            r.modality_hits[mod] = hits
    for cat, pats in NEGATIVE_PATTERNS.items():
        hits = _find(pats, text)
        if hits:
            r.negatives[cat] = hits
    r.reuse = _find(REUSE_PATTERNS, text)
    r.annotations = _find(ANNOTATION_PATTERNS, text)
    # regions: consume spans in rule order
    work = text
    for region, rx in _REGION_RE:
        for m in list(rx.finditer(work)):
            if region:
                r.region_hits.setdefault(region, []).append(m.group(0))
            work = work[:m.start()] + " " * (m.end() - m.start()) + work[m.end():]
    # the X-ray mammography pattern also names the breast
    r.regions = [reg for reg in REGIONS if reg in r.region_hits]
    r.planes = [p for p, rx in _PLANE_RE.items() if rx.search(text)]
    seqs = [s for s, rx in _SEQ_RE.items() if rx.search(text)]
    if "FLAIR" in seqs and "T2-weighted" in seqs and not re.search(r"\bT2[- ]?(?:weighted|WI|W)\b(?!.{0,5}FLAIR)", text):
        seqs.remove("T2-weighted")
    r.sequences = seqs
    return r


@dataclass
class PrefilterResult:
    keep: bool
    reason: str | None
    rules: CaptionRules


def prefilter_caption(caption: str, label: str | None, has_bibr_xref: bool) -> PrefilterResult:
    r = analyze_caption(caption, label)
    if not caption.strip():
        return PrefilterResult(False, "no caption", r)
    if not r.modalities:
        return PrefilterResult(False, "no CT/MRI/X-ray term in caption", r)
    if r.negatives:
        cats = ",".join(sorted(r.negatives))
        return PrefilterResult(False, f"non-radiology content ({cats})", r)
    if r.reuse:
        return PrefilterResult(False, "possibly reused figure (" + r.reuse[0] + ")", r)
    if has_bibr_xref:
        return PrefilterResult(False, "caption cites a reference (possibly reused figure)", r)
    return PrefilterResult(True, None, r)


# ---------------------------------------------------------------------------
# leak / similarity helpers

def norm_phrase(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower()).split())


def content_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {t for t in toks if len(t) >= 4 and t not in _STOP}


def token_jaccard(a: str, b: str) -> float:
    ta, tb = content_tokens(a), content_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def mentions_imaging(text: str) -> bool:
    return bool(_IMAGING_WORDS.search(text or ""))


def leaks_diagnosis(text: str, diagnosis: str) -> bool:
    """True if `text` names the diagnosis or any of its content words (len >= 5)."""
    low = (text or "").lower()
    if diagnosis and diagnosis.lower() in low:
        return True
    words = {t for t in content_tokens(diagnosis) if len(t) >= 5}
    toks = set(re.findall(r"[a-z0-9]+", low))
    return bool(words & toks)


# ---------------------------------------------------------------------------
# diagnosis phrase trimming (deterministic; the result is always a substring of the input)

_DX_LEAD = re.compile(
    r"^(?:(?:an?|the)\s+)?(?:(?:rare|unusual|atypical|uncommon|interesting|unique|first|novel)\s+)?"
    r"(?:(?:reported|clinical)\s+)?(?:case|presentation)\s+of\s+(?:(?:an?|the)\s+)?", I)
_DX_PAREN = re.compile(r"\s*\([^()]*\)\s*$")
_DX_CUT = re.compile(
    r"\s+(?:presenting\s+(?:with|as)|masquerading\s+as|mimicking|after|following|in\s+(?:a|an|whom|the\s+setting\s+of)|"
    r"as\s+(?:a|an)\s+(?:\w+\s+)?cause\s+of|associated\s+with|due\s+to|secondary\s+to|complicated\s+by|with)\s+"
    r"|\s*[,:;]\s+|\s+[-–—]\s+", I)
_DX_UNCERTAIN = re.compile(r"\b(?:suspected|presumed|presumptive|probable|possible|likely|query|questionable)\b", I)
DX_MAX_WORDS = 6


def trim_diagnosis(phrase: str) -> tuple[str, list[str]]:
    """Shorten a verbatim diagnosis phrase to the disease name by cutting context clauses.
    Returns (trimmed, rules applied). Only slices the input, so it stays verbatim."""
    out, rules = phrase.strip(), []
    m = _DX_LEAD.match(out)
    if m and m.end() < len(out):
        out, _ = out[m.end():], rules.append("lead")
    while True:
        m = _DX_PAREN.search(out)
        if m and m.start() > 0:
            out = out[:m.start()]
            rules.append("paren")
            continue
        if len(out.split()) <= DX_MAX_WORDS:
            break
        cut = _DX_CUT.search(out)
        if not cut or cut.start() == 0:
            break
        out = out[:cut.start()]
        rules.append("clause")
    return out.strip(" ,;:"), rules


def is_uncertain_diagnosis(phrase: str) -> bool:
    return bool(_DX_UNCERTAIN.search(phrase or ""))
