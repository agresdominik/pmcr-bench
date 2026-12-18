# pmcr

`pmcr` is a Python command-line tool for building **self-contained radiology evaluation datasets** from
open-access case reports in PubMed Central (PMC). By default, it collects CT, MRI, and X-ray figures first
published on or after a configurable cutoff and pairs each figure with verbatim article text: captions,
describing sentences, diagnoses, and patient histories.

It is intended for reproducible dataset construction and model evaluation, not as a general-purpose web
scraper. Search uses the official Europe PMC REST API; article and media retrieval uses the PMC Cloud Service.

> **Temporal holdout caveat:** the cutoff is a contamination-reduction aid, not a guarantee. This is public
> data, not closed data, and models released after the cutoff may have seen these articles.

## Features

- Configurable publication-date, search, license, and image-quality filters
- Resumable SQLite-backed pipeline with per-stage progress reporting
- Deterministic caption labels and exact/perceptual-hash deduplication
- Optional LLM-assisted image filtering, text linking, and distractor generation
- Verbatim-source checks and provenance for exported answers and references
- JSONL task files, PNG images, a manifest, a datacard, and provenance metadata
- Export verification, funnel statistics, retry handling, and an optional review UI

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- Network access to Europe PMC and the PMC Cloud Service
- Optionally, an LLM provider for the `vision`, `link`, and `generate` stages
- Optionally, Gradio for the review UI (`uv sync --group review`)

Europe PMC search and the PMC Cloud bucket are anonymously accessible. An LLM provider may require an account,
API key, and payment. An LLM is not needed when vision is skipped and the selected tasks require neither
linking nor LLM-generated distractors.

## Quick start

```bash
uv sync
# Create .env from .env.example if needed, then edit it and config/pipeline.yml.
uv run pmcr run --limit 10 --out datasets/example
uv run pmcr verify datasets/example
```

The supplied configuration is a starting point. Choose a cutoff, search window, licenses, tasks, and LLM
provider appropriate for your project before running a larger build.

In this command, `--limit 10` means **up to 10 newly discovered candidate articles during search**. It does
not mean 10 images, 10 final dataset rows, or 10 LLM requests. Each article can contain multiple figures, and
filtering can remove some or all of them. Later stages also process eligible work already present in the
selected state database.

For an isolated pilot with separate intermediate state:

```bash
uv run pmcr --work work-example run --limit 10 --out datasets/example
```

Without `--out`, the default output is `datasets/pmcr-<cutoff>-<build-date>/`.

## Data licensing and appropriate use

**Open access does not mean public domain.** PMC articles and figures can have different licenses, and an
open-access article may contain third-party images with separate restrictions. `pmcr` filters metadata license
codes, but it cannot grant rights or guarantee that every figure is cleared for your intended use.

Before building or redistributing a dataset:

- Read the license and credit information for each article and figure.
- Check whether your use is commercial, whether adaptations are allowed, and whether share-alike or
  attribution conditions apply.
- Be particularly careful with `NC` (noncommercial), `ND` (no derivatives), and `SA` (share-alike) licenses.
- Use the official Europe PMC and PMC retrieval services and follow their rate limits and terms. Do not
  systematically scrape the main PMC website.
- Preserve source attribution and provenance. PMC Cloud also has conditions concerning NLM acknowledgment,
  trademarks, endorsement, and redistribution of current data.

The supplied license list is not a legal recommendation. A more conservative starting point for projects that
need permissive commercial reuse is:

```yaml
licenses: ["CC0", "CC BY"]
```

Even then, check third-party figure credits. See the [PMC Copyright Notice](https://pmc.ncbi.nlm.nih.gov/about/copyright/),
[PMC Open Access Subset](https://pmc.ncbi.nlm.nih.gov/tools/openftlist/), and
[PMC Cloud terms](https://pmc-oa-opendata.s3.amazonaws.com/README.txt). This section is general information,
not legal advice; consult your institution when necessary.

## Configuration

The main configuration file is `config/pipeline.yml`.

| Setting | Purpose |
|---|---|
| `cutoff` | Minimum `first_public` date for included articles |
| `window_start`, `window_end` | Europe PMC search window; defaults to cutoff through today |
| `search` | Publication types, text/MeSH terms, journals, extra query, and preprint checks |
| `licenses` | Allowed PMC metadata license codes, matched case-insensitively |
| `min_image_side` | Minimum image width and height in pixels |
| `phash_max_distance` | Perceptual-hash duplicate threshold; `0` means identical hashes only |
| `http_concurrency` | Maximum concurrent HTTP workers |
| `llm` | Provider connection, model, timeout, image size, seed, and per-stage settings |
| `tasks` | Task types to build |
| `distractors` | `llm`, `papers`, or `mixed` |
| `seed` | Seed for deterministic sampling and answer-position balancing |
| `work_dir` | Intermediate database, caches, and reviews; defaults to `work` |
| `out_dir` | Optional default export directory |

The CLI also accepts `--config`, `--work`, and `--cutoff YYYY-MM-DD` before the command name.

### LLM providers

Environment variables in `.env` override the corresponding LLM configuration values:

| Variable | Meaning |
|---|---|
| `LLM_PROVIDER` | `llama` (default) or `mistral` |
| `LLM_BASE_URL` | OpenAI-compatible `/v1` base URL |
| `LLM_MODEL` | Model identifier |
| `LLM_API_KEY` | Generic API key |
| `LLAMA_API_KEY` | Alternative key name for the `llama` provider |
| `MISTRAL_API_KEY` | Provider-specific key for `mistral` |

Example for a local llama-server-compatible endpoint:

```dotenv
LLM_PROVIDER=llama
LLM_BASE_URL=http://localhost:8080/v1
LLM_MODEL=your-local-model-id
LLM_API_KEY=your-local-key
```

Example for Mistral:

```dotenv
LLM_PROVIDER=mistral
LLM_BASE_URL=https://api.mistral.ai/v1
LLM_MODEL=your-model-id
MISTRAL_API_KEY=your-api-key
```

`LLM_API_KEY` can be used instead of `MISTRAL_API_KEY`. The model must support structured JSON outputs; the
full pipeline also requires vision input. Use `--skip-vision` for a text-only model. Hosted providers receive
the article text and images sent in requests; a local endpoint keeps those requests on your machine. Other
OpenAI-compatible services may require a provider adapter. Do not commit `.env` or credentials.

## Pipeline

Each stage reads eligible rows from the state database and writes the next status, or records a rejection or
error. This makes stages resumable after interruption.

| Stage | What it does |
|---|---|
| `search` | Finds candidate articles through Europe PMC and inserts new PMCID records as `found` |
| `fetch` | Retrieves PMC metadata and JATS XML; checks versions, retraction, licenses, and possible preprints |
| `parse` | Extracts publication dates, article sentences, figures, and captions; applies cutoff and animal-study exclusions |
| `prefilter` | Applies deterministic caption rules and derives modality, region, plane, sequence, and annotation labels |
| `download` | Downloads media, converts images to PNG, checks size, and removes duplicates |
| `vision` | Optionally uses an LLM to classify image type, quality, panels, markers, and burned-in text |
| `link` | Uses an LLM to propose figure/sentence links, diagnoses, and history, then verifies them against the XML |
| `generate` | Validates LLM-proposed MCQ distractor candidates and records their source |
| `export` | Assembles tasks and writes the self-contained dataset folder |

`pmcr run` executes the pipeline and then exports. It skips `link` or `generate` when the selected tasks and
distractor mode do not need them. Long-running stages display per-stage progress bars; there is no single
overall pipeline percentage.

For manual control, the stages are also available as separate commands:

```bash
uv run pmcr search --limit 100
uv run pmcr fetch
uv run pmcr parse
uv run pmcr prefilter
uv run pmcr download
uv run pmcr vision
uv run pmcr link
uv run pmcr generate
uv run pmcr export --out datasets/example
uv run pmcr verify datasets/example
```

Use `uv run pmcr <command> --help` for stage-specific options.

## Tasks and output

Available task types are:

- **`modality_region`** — fixed-option questions about modality, body region, plane, and MRI sequence when
  those labels are available
- **`mcq_diagnosis`** — image-to-diagnosis multiple-choice questions with five options
- **`vignette`** — patient history plus image to diagnosis, with open and/or multiple-choice variants
- **`open_findings`** — “describe the findings” prompts with caption, key-finding, and describing-sentence
  references

Diagnosis answers, references, histories, and diagnosis phrases are derived from verbatim article text.
Modality, region, plane, and MRI sequence labels come from deterministic caption rules. Only explicitly tagged
distractors may be LLM-written. Paper-derived distractors are region-matched when region information is
available, and answer positions and option casing are normalized to reduce accidental cues.

An export has this structure:

```text
datasets/<name>/
  items.jsonl          # one record per exported figure, including source text and task variants
  tasks/
    modality_region.jsonl
    mcq_diagnosis.jsonl
    vignette.jsonl
    open_findings.jsonl
  images/              # exported PNG figures
  manifest.csv         # source identifiers, licenses, dates, DOIs, and image hashes
  datacard.md          # counts, licenses, dates, review statistics, and filter funnel
  provenance.json      # cutoff, provider/model, prompts, seed, and build metadata
```

JSONL files contain one JSON object per line. Task files are written only for tasks with exported rows. The
folder is intended to be portable: an evaluation harness can consume the images and JSONL files without the
intermediate `work/` directory.

`export` supports `--tasks`, `--limit N` (a seeded subset of exported items), `--seed`,
`--distractors llm|papers|mixed`, and `--status auto,accepted`. This export `--limit` is different from
`run --limit`, which controls new search candidates.

## State, verification, and review

Intermediate data is stored separately from the final export:

```text
work/
  state.db             # SQLite article/figure statuses and metadata
  xml/                 # cached JATS article XML
  media/               # original downloaded media
  images/              # normalized working PNGs
  reviews.jsonl        # manual review decisions
```

A plain `pmcr run` writes the final export at the end. If it stops earlier, rerunning resumes from `state.db`.
Use a different `--work` directory for an independent build.

Useful operational commands:

```bash
uv run pmcr verify datasets/example  # check cutoff, images, verbatim text, and task provenance
uv run pmcr stats                    # show the article/figure filtering funnel
uv run pmcr retry                    # re-queue rows recorded with an error
uv sync --group review               # install the optional review UI dependency
uv run pmcr review datasets/example --sample 100
```

Verification can use cached XML or retrieve source XML when necessary. Review decisions are stored in
`work/reviews.jsonl`; rejected items are omitted from subsequent exports by default.

## Safeguards and limitations

### Contamination and provenance safeguards

- `first_public` considers JATS dates, Europe PMC dates, and same-title preprints. Partial month/year dates
  are represented by their latest possible day when comparing dates.
- Retracted articles and licenses outside the configured allowlist are skipped.
- Captions indicating reproduced/adapted/courtesy/permission material or citation references are filtered.
- Exact and configurable perceptual-hash duplicates are removed.
- LLM-selected text is checked against the source XML; invalid links or non-verbatim phrases are discarded.
- Diagnosis phrases are trimmed deterministically while remaining verbatim; hedged diagnoses are flagged
  `uncertain` and omitted from MCQ and vignette tasks.
- The vision filter does not reject an item merely because the model disagrees with the caption about CT versus
  MRI versus X-ray, reducing modality-classification selection bias.
- Exported provenance records the provider, model, prompt versions, seed, and source identifiers.

### Known limitations

- Captions often describe the main finding only; open-ended evaluation should not assume complete findings.
- Arrows and markers can reveal the location of a finding. Items carry `has_annotations` so results can be
  reported with and without them.
- Compound figures are kept whole.
- Body-region labels are coarse, so region-matched distractors can still be clinically distant.
- A report's primary diagnosis may not be the finding visible in a particular image.
- Case reports often concern rare diseases, which can make diagnosis tasks unrepresentative of routine practice.
- LLM-assisted filtering and linking can introduce selection or extraction bias. Spot-check a sample and record
  the provider/model used; hosted providers also receive the data sent in requests.

## Development

```bash
uv sync --group dev
uv run pytest
```

The test fixtures are PMC articles included for parser and task-testing purposes. Check their source notices
and licenses before reusing them outside the test suite.
