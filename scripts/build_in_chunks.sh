#!/usr/bin/env bash
# Full pmcr build in chunks. After every chunk the dataset folder is exported and verified, so a usable,
# growing dataset exists while the long LLM stages run. Resumable: stop it any time and run it again.
#
#   scripts/build_in_chunks.sh                 # defaults: OUT=datasets/pmcr-full CHUNK=300
#   OUT=datasets/x CHUNK=100 scripts/build_in_chunks.sh
#
# Expects search/fetch/parse/prefilter/download to have run (pmcr search --limit N && pmcr fetch && ...).
set -euo pipefail
cd "$(dirname "$0")/.."
# NixOS: uv's Python finds zlib etc. through nix-ld (only matters if another app set LD_LIBRARY_PATH)
if [ -n "${NIX_LD_LIBRARY_PATH:-}" ]; then export LD_LIBRARY_PATH="$NIX_LD_LIBRARY_PATH"; fi

OUT=${OUT:-datasets/pmcr-full}
CHUNK=${CHUNK:-300}

remaining() {
  uv run python -c "from pathlib import Path; from pmcr.db import DB
print(DB(Path('work/state.db')).conn.execute(\"select count(*) from figures where status='downloaded'\").fetchone()[0])"
}
step() { echo "[$(date '+%F %T')] $*"; }

chunk() {
  uv run pmcr vision --limit "$CHUNK"
  uv run pmcr link
  uv run pmcr generate
  uv run pmcr export --out "$OUT"
  uv run pmcr verify "$OUT"
}

while [ "$(remaining)" -gt 0 ]; do
  step "chunk start: $(remaining) figures left for the vision filter"
  chunk
done
step "re-queueing rows that failed once"
uv run pmcr retry
while [ "$(remaining)" -gt 0 ]; do chunk; done
uv run pmcr link
uv run pmcr generate
uv run pmcr export --out "$OUT"
uv run pmcr verify "$OUT"
uv run pmcr stats
step "done: dataset in $OUT"
