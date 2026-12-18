"""Task builders. Question wording is fixed templates; answers and references are the
authors' text (or rule-derived labels from it). Only distractors tagged source=llm are
LLM-written."""

from __future__ import annotations

import random
from collections import deque

from .filters import PLANES, REGIONS, SEQUENCES, norm_phrase, token_jaccard

LETTERS = "ABCDE"

MODALITY_DISPLAY = {"CT": "CT", "MRI": "MRI", "X-ray": "X-ray (radiograph)"}
MODALITY_OPTIONS = ["CT", "MRI", "X-ray (radiograph)", "Ultrasound", "PET / nuclear medicine"]

Q_MODALITY = "Which imaging modality was used to acquire this image?"
Q_REGION = "Which body region is shown in this image?"
Q_PLANE = "In which plane is this image displayed?"
Q_SEQUENCE = "Which MRI sequence is shown in this image?"
Q_DIAGNOSIS = "What is the most likely diagnosis based on this image?"
Q_VIGNETTE = "Given the clinical history and the image, what is the most likely diagnosis?"
Q_FINDINGS = "Describe the abnormal imaging findings visible in this image."

# MeSH descriptors too generic to show two diagnoses are the same concept
GENERIC_MESH = {
    "humans", "male", "female", "adult", "aged", "middle aged", "child", "adolescent", "infant", "young adult",
    "tomography, x-ray computed", "magnetic resonance imaging", "radiography", "diagnosis, differential",
    "treatment outcome", "case reports", "diagnostic imaging", "aged, 80 and over", "child, preschool",
}


class PositionBalancer:
    """Spreads the correct answer evenly over A..E (per question type), in a seeded order."""

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.queues: dict[tuple[str, int], deque] = {}

    def next(self, key: str, k: int) -> int:
        q = self.queues.setdefault((key, k), deque())
        if not q:
            block = list(range(k))
            self.rng.shuffle(block)
            q.extend(block)
        return q.popleft()


def display(text: str) -> str:
    """Uniform option style so casing/punctuation can't reveal which option is the verbatim answer:
    first letter upper-cased (acronyms untouched), trailing punctuation removed."""
    t = text.strip().rstrip(" .;,:")
    return t[:1].upper() + t[1:] if t[:1].islower() else t


def assemble(answer: str, distractors: list[tuple[str, str]], pos: int, rng: random.Random) -> dict:
    """Options dict with the answer at `pos`; distractors are (text, source)."""
    others = distractors[:]
    rng.shuffle(others)
    seq = others[:pos] + [(answer, "answer")] + others[pos:]
    letters = LETTERS[: len(seq)]
    return {
        "options": {l: t for l, (t, _) in zip(letters, seq)},
        "option_sources": {l: s for l, (_, s) in zip(letters, seq)},
        "answer": answer,
        "answer_idx": letters[pos],
    }


def modality_region_questions(labels: dict, item_id: str, seed: int, bal: PositionBalancer) -> list[dict]:
    rng = random.Random(f"{seed}:{item_id}:mr")
    out = []

    def add(q: str, question: str, answer: str, pool: list[str], k: int) -> None:
        others = [(o, "taxonomy") for o in pool if o != answer]
        rng.shuffle(others)
        others = others[: k - 1]
        pos = bal.next(f"mr:{q}", len(others) + 1)
        out.append({"q": q, "question": question, **assemble(answer, others, pos, rng)})

    mod = labels.get("modality")
    if mod:
        add("modality", Q_MODALITY, MODALITY_DISPLAY[mod], MODALITY_OPTIONS, 5)
    if labels.get("region"):
        add("region", Q_REGION, labels["region"], list(REGIONS), 5)
    if labels.get("plane") and mod in ("CT", "MRI"):
        add("plane", Q_PLANE, labels["plane"], list(PLANES), 3)
    if labels.get("sequence"):
        add("sequence", Q_SEQUENCE, labels["sequence"], list(SEQUENCES), 5)
    return out


def paper_distractors(item: dict, pool: list[dict], seed: int, n: int = 4) -> list[str]:
    """Diagnoses of other items: same modality+region first, then same region, same modality, any.
    Excludes same article, near-identical wording and shared MeSH disease concepts."""
    dx = item["dx"]
    a_norm = norm_phrase(dx)
    a_mesh = {m.lower() for m in item.get("mesh", [])} - GENERIC_MESH
    rng = random.Random(f"{seed}:{item['id']}:papers")

    def ok(other: dict) -> bool:
        o_norm = norm_phrase(other["dx"])
        if other["pmcid"] == item["pmcid"] or not o_norm or o_norm == a_norm:
            return False
        if o_norm in a_norm or a_norm in o_norm or token_jaccard(other["dx"], dx) >= 0.5:
            return False
        o_mesh = {m.lower() for m in other.get("mesh", [])} - GENERIC_MESH
        return not (a_mesh & o_mesh)

    # Region must match (region = the article's main body region). Without a known region there are no
    # 'papers' distractors: modality alone or "any article" gives off-topic options (a stroke for a wrist case).
    tiers = [
        lambda o: o["modality"] == item["modality"] and o["region"] == item["region"] and item["region"],
        lambda o: o["region"] == item["region"] and item["region"],
    ]
    chosen: list[str] = []
    seen = {a_norm}
    for tier in tiers:
        cands = [o for o in pool if tier(o) and ok(o)]
        rng.shuffle(cands)
        for o in cands:
            n_o = norm_phrase(o["dx"])
            if n_o in seen or any(token_jaccard(o["dx"], c) >= 0.5 for c in chosen):
                continue
            chosen.append(o["dx"])
            seen.add(n_o)
            if len(chosen) == n:
                return chosen
    return chosen


def diagnosis_options(dx: str, llm_pool: list[str], paper_pool: list[str], mode: str, item_id: str,
                      seed: int, bal: PositionBalancer, key: str) -> dict | None:
    rng = random.Random(f"{seed}:{item_id}:{key}")
    llm = [(d, "llm") for d in llm_pool]
    papers = [(d, "papers") for d in paper_pool]
    rng.shuffle(llm)
    if mode == "llm":
        picked = llm[:4]
    elif mode == "papers":
        picked = papers[:4]
    else:
        picked = llm[:2] + papers[:2]
        rest = llm[2:] + papers[2:]
        for extra in rest:
            if len(picked) >= 4:
                break
            if extra not in picked:
                picked.append(extra)
    # drop distractors that duplicate each other across sources
    uniq, seen = [], {norm_phrase(dx)}
    for t, s in picked:
        if norm_phrase(t) not in seen:
            uniq.append((t, s))
            seen.add(norm_phrase(t))
    if len(uniq) < 4:
        return None
    pos = bal.next(key, 5)
    return assemble(display(dx), [(display(t), s) for t, s in uniq[:4]], pos, rng)
