"""Versioned prompts and JSON schemas for the three LLM stages.

The LLM never writes reference text. vision_filter and link_and_pick only classify,
link and select; distractors is the one stage that writes text (tagged source=llm).
Bump a version whenever its prompt or schema changes; it is stored on every item.
"""

from __future__ import annotations

import hashlib
import json

# ---------------------------------------------------------------------------
# vision filter

VISION_VERSION = "vision_filter/1"
VISION_TYPES = [
    "CT", "MRI", "X-ray", "ultrasound", "nuclear medicine / PET", "clinical photo",
    "histology / microscopy", "endoscopy", "chart / diagram / text", "other",
]
VISION_SYSTEM = (
    "You sort figures from medical case reports for a radiology image dataset. "
    "Report only what is visible in the image. Do not interpret findings or suggest diagnoses."
)
VISION_PROMPT = (
    "Classify this figure.\n"
    "- image_types: every kind of image present in the figure (several if it is a composite).\n"
    "- panel_count: number of separate image panels.\n"
    "- has_arrows_or_markers: arrows, arrowheads, asterisks, circles, boxes or similar overlays pointing at something.\n"
    "- has_burned_in_text: readable text inside the image area beyond single panel letters (e.g. labels, sequence names, measurements).\n"
    "- quality: good, acceptable or poor (poor = too small, blurry or cropped to be readable).\n"
    "Answer with JSON only."
)
VISION_SCHEMA = {
    "type": "object",
    "properties": {
        "image_types": {"type": "array", "items": {"type": "string", "enum": VISION_TYPES}, "minItems": 1, "maxItems": 4},
        "panel_count": {"type": "integer", "minimum": 1, "maximum": 30},
        "has_arrows_or_markers": {"type": "boolean"},
        "has_burned_in_text": {"type": "boolean"},
        "quality": {"type": "string", "enum": ["good", "acceptable", "poor"]},
    },
    "required": ["image_types", "panel_count", "has_arrows_or_markers", "has_burned_in_text", "quality"],
    "additionalProperties": False,
}

# ---------------------------------------------------------------------------
# link and pick (text only)

LINK_VERSION = "link_and_pick/3"
LINK_SYSTEM = (
    "You link figures to the text of a medical case report. You never write new text. "
    "You only return sentence IDs from the document, and phrases copied character for character from it."
)
LINK_INSTRUCTIONS = """Tasks:
1. For each figure listed under FIGURES:
   - "describing": IDs of abstract/body sentences that describe what this figure shows (the imaging study or findings in it). Include sentences that cite the figure and sentences about the same imaging examination. Empty list if none.
   - "key_findings": IDs (caption sentence IDs of this figure, or IDs from its "describing" list) that state an abnormal imaging finding visible in this figure. Empty list if none.
2. "diagnosis": the patient's final diagnosis, with the ID of the sentence you copied it from. Copy the shortest phrase that names the disease or condition (usually 1-6 words) exactly as written. Leave out context such as "presenting with ...", "after ...", "in a ... patient", "rare case of", staging, and abbreviations in parentheses. Use the spelled-out disease name, not an abbreviation (e.g. "undifferentiated pleomorphic sarcoma", not "UPS"). Prefer the title or the sentence stating the confirmed/final diagnosis. Use null if the report gives no definite diagnosis.
3. "history": IDs of sentences that describe the patient before any imaging: age, sex, symptoms, history, examination, laboratory results. Leave out any sentence that mentions imaging, imaging results or the diagnosis.
Answer with JSON only."""


def link_schema(sentence_ids: list[str], fig_ids: list[str], caption_ids: list[str]) -> dict:
    text_ids = {"type": "string", "enum": sentence_ids}
    finding_ids = {"type": "string", "enum": sentence_ids + caption_ids}
    return {
        "type": "object",
        "properties": {
            "figures": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "fig": {"type": "string", "enum": fig_ids},
                        "describing": {"type": "array", "items": text_ids, "maxItems": 15},
                        "key_findings": {"type": "array", "items": finding_ids, "maxItems": 10},
                    },
                    "required": ["fig", "describing", "key_findings"],
                    "additionalProperties": False,
                },
                "maxItems": len(fig_ids),
            },
            "diagnosis": {
                "anyOf": [
                    {"type": "null"},
                    {
                        "type": "object",
                        "properties": {"phrase": {"type": "string"}, "sentence": {"type": "string", "enum": ["t0"] + sentence_ids}},
                        "required": ["phrase", "sentence"],
                        "additionalProperties": False,
                    },
                ]
            },
            "history": {"type": "array", "items": text_ids, "maxItems": 20},
        },
        "required": ["figures", "diagnosis", "history"],
        "additionalProperties": False,
    }


# ---------------------------------------------------------------------------
# distractors (the only LLM-written text; tagged source=llm)

DISTRACTOR_VERSION = "distractors/2"
DISTRACTOR_N = 6
DISTRACTOR_SYSTEM = "You write answer options for a radiology multiple-choice quiz."
DISTRACTOR_PROMPT = """Imaging: {modality} of the {region}.
Correct diagnosis: "{diagnosis}"

List {n} other diagnoses a radiologist could realistically consider for this kind of image (differential diagnoses).
Rules: each must be a different condition from the correct diagnosis and from each other; no synonyms, subtypes or broader categories of the correct diagnosis; write each as a short disease name like the correct diagnosis (at most 6 words), without imaging descriptions or "with ..." clauses; no explanations.
Answer with JSON only."""
DISTRACTOR_SCHEMA = {
    "type": "object",
    "properties": {"distractors": {"type": "array", "items": {"type": "string"}, "minItems": DISTRACTOR_N, "maxItems": DISTRACTOR_N}},
    "required": ["distractors"],
    "additionalProperties": False,
}


def fingerprint() -> dict[str, str]:
    """Versions plus a short hash of the actual prompt text, for provenance."""
    def h(*parts) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:10]
    return {
        VISION_VERSION: h(VISION_SYSTEM, VISION_PROMPT, VISION_SCHEMA),
        LINK_VERSION: h(LINK_SYSTEM, LINK_INSTRUCTIONS),
        DISTRACTOR_VERSION: h(DISTRACTOR_SYSTEM, DISTRACTOR_PROMPT, DISTRACTOR_SCHEMA),
    }
