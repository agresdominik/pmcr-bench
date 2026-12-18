# pmcr: post-cutoff radiology image dataset from PubMed Central

`pmcr` collects CT, MRI and X-ray figures from **open-access case reports in PubMed Central that were first
published after a cutoff date** (default 2026-06-01, after the newest evaluated model). It pairs each figure
with the authors' own words: the caption, the sentences describing it, the diagnosis and the patient history.
Because the articles are newer than every model, they cannot be in any model's training data.

It is standalone: it writes a self-contained dataset folder that any evaluation harness can read.

> This is a temporal hold-out of **public** data, not closed data. Models released after the cutoff may have
> seen these articles.

## What the configured LLM does (and doesn't)

The configured LLM (local llama-server/Qwen3.6 by default, or Mistral) **only reads and links**:

| Stage | LLM output | Used as |
|---|---|---|
| `vision` | image type, panel count, arrows, quality | keep/drop + `filter_meta` only |
| `link` | sentence IDs and phrases | verified verbatim against the XML, otherwise discarded |
| `generate` | MCQ distractor candidates | options tagged `source: llm` (swap with `--distractors papers`) |

Every reference, answer, history and diagnosis is article text. Modality, region, plane and MRI sequence
labels come from deterministic caption rules. `pmcr verify` checks all of this on the exported folder.

The vision filter only rejects non-radiology content (photos, histology, charts, ultrasound, PET). It never
drops an item because it disagrees with the caption about CT vs MRI vs X-ray; that would keep only the images
Qwen classifies correctly and inflate its score on the modality question.

Diagnoses: the LLM picks a phrase; code then trims it deterministically to the disease name (cuts context such
as "… after a fall from a roof", "rare case of …", "(LVP)"), so the answer is still an exact substring of the
article (`text.diagnosis.phrase`; the full pick is in `phrase_full`). Hedged diagnoses ("suspected",
"probable", …) are flagged `uncertain` and left out of the MCQ and vignette tasks. MCQ options share one
casing style so the verbatim answer can't be spotted by its capitalization. Distractors from other papers must
come from an article with the same body region.

## Setup

```bash
uv sync                    # add --group review for the review UI
cp .env.example .env       # then configure local llama-server or Mistral
```

On this NixOS machine, if Python fails with `libz.so.1: cannot open shared object file`, run commands with
`LD_LIBRARY_PATH=$NIX_LD_LIBRARY_PATH` (only needed when LD_LIBRARY_PATH is already set by another app).

### Mistral API instead of local llama-server

Set these values in `.env` (replace the model placeholder with your chosen model):

```dotenv
LLM_PROVIDER=mistral
LLM_BASE_URL=https://api.mistral.ai/v1
LLM_MODEL=your-vision-capable-model-id
MISTRAL_API_KEY=your-api-key
```

`LLM_API_KEY` is also accepted instead of `MISTRAL_API_KEY`. The model must support structured JSON outputs;
the full pipeline also requires vision input. Use `--skip-vision` if your chosen model is text-only. Mistral
requests send article text and images to Mistral's API; the default local llama-server keeps them on your machine.

No other accounts are needed: Europe PMC search and the PMC Cloud bucket (`pmc-oa-opendata`, read over HTTPS)
are anonymous.

## Run

Pilot (50 articles, all tasks):

```bash
uv run pmcr run --limit 50
```

Only some tasks (only the stages they need run; e.g. `modality_region` needs no `link`/`generate`):

```bash
uv run pmcr run --limit 50 --tasks mcq_diagnosis
```

Stage by stage (each is resumable; re-running continues where it stopped):

```bash
uv run pmcr search --limit 1500   # Europe PMC: OA case reports, date window, CT/MRI/X-ray terms
uv run pmcr fetch                 # PMC metadata + JATS XML; license, retraction, preprint checks
uv run pmcr parse                 # dates (cutoff), figures; skips veterinary/animal cases
uv run pmcr prefilter             # caption rules: CT/MRI/X-ray only, no histology/photos/charts/reused figures
uv run pmcr download              # images -> PNG, size check, dedupe
uv run pmcr vision                # LLM image check (--skip-vision to rely on caption rules)
uv run pmcr link                  # LLM links figures <-> sentences, picks verbatim diagnosis/history
uv run pmcr generate              # LLM distractor candidates
uv run pmcr export --out datasets/pilot
uv run pmcr verify datasets/pilot
uv run pmcr stats                 # funnel: how many rows each stage kept/rejected and why
uv run pmcr retry                 # re-queue rows that failed with an error
```

Export options: `--tasks`, `--limit N` (seeded subset), `--seed`, `--distractors llm|papers|mixed`,
`--status auto,accepted`.

Spot-check (decisions go to `work/reviews.jsonl`; rejected items are left out of the next export):

```bash
uv sync --group review
uv run pmcr review datasets/pilot --sample 100
```

## Output

```
datasets/<name>/
  items.jsonl          one item per figure, with every task variant and the verbatim source text
  tasks/
    modality_region.jsonl   MCQ: modality / body region / plane / MRI sequence (fixed option sets)
    mcq_diagnosis.jsonl     image -> diagnosis A–E (answer = authors' diagnosis phrase; all options share one casing style)
    vignette.jsonl          history + image -> diagnosis (MCQ and open variants)
    open_findings.jsonl     "describe the findings" + reference (caption, key findings, describing sentences)
  images/              PNGs
  manifest.csv         pmcid, version, fig_id, license, date, DOI, sha256 — enough to rebuild the set
  datacard.md          counts, licenses, months, review stats, filter funnel, provenance
  provenance.json
```

Task row example (`tasks/mcq_diagnosis.jsonl`):

```json
{"id": "pmcr-PMC13718293-fig0003#dx", "task": "mcq_diagnosis", "image": "images/PMC13718293_fig0003.png",
 "question": "What is the most likely diagnosis based on this image?",
 "options": {"A": "…", "B": "cuboid stress fracture", "C": "…", "D": "…", "E": "…"},
 "answer": "cuboid stress fracture", "answer_idx": "B",
 "option_sources": {"A": "llm", "B": "answer", "C": "papers", "D": "llm", "E": "papers"},
 "meta": {"pmcid": "PMC13718293", "license": "CC BY", "first_public": "2026-10-23", "modality": "MRI", "…": "…"}}
```

## Contamination safeguards

- `first_public` = earliest of the JATS publication dates, Europe PMC first-publication / e-publication /
  first-index dates and any same-title preprint. Partial dates count through their latest possible day.
- Captions that say *reproduced / adapted from / courtesy / with permission*, or that cite a reference, are dropped.
- Exact and perceptual-hash duplicates are dropped.
- Retracted articles and disallowed licenses are skipped.

## Known limitations

- Captions describe the main finding only; open-ended judges should score key findings, not completeness.
- Arrows and markers in many case-report figures hint at the location. Items carry `has_annotations` so
  results can be reported both ways.
- Compound figures are kept whole.
- Body regions are coarse (10 classes), so a distractor from another paper can be region-matched but still
  clinically far (an occult breast cancer with neck nodes next to a jaw cyst).
- Sometimes the diagnosis is the primary disease rather than what the image shows (ovarian carcinoma on a
  cardiac MRI of its metastasis); the answer can then stand out from same-region distractors.
- Case reports are often rare diseases; the vignette variant adds the clinical history.
- By default, the vision filter and link step use Qwen3.6, which is also an evaluated model. The configured
  LLM's role is limited to filtering and selecting text, and every distractor records its source.

## Config

`config/pipeline.yml`: cutoff, search window and terms, licenses, LLM settings per stage, tasks, distractor
mode, output folder. `.env` overrides `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, and the provider API key
(`LLM_API_KEY`, `LLAMA_API_KEY`, or `MISTRAL_API_KEY`).

## Tests

```bash
uv run pytest
```

Fixtures in `tests/fixtures/` are CC BY articles from PMC (Radiology Case Reports, Frontiers in Surgery,
Reports (MDPI), Cureus).
