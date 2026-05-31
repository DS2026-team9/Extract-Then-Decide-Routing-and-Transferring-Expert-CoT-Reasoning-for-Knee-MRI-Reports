#!/usr/bin/env bash
# HTCondor wrapper: re-evaluate existing H5 predictions (CPU only, no GPU).
#
# Use when predictions already exist and you only need updated metrics
# (e.g. after adding reasoning-quality evaluation).
#
# Submit example:
#   condor_submit scripts/evaluate_h5.sub \
#     -a 'environment = "RUN_ID=20260529T003512Z"'

set -euo pipefail

if [[ -n "${REPO_ROOT:-}" && -d "${REPO_ROOT}" ]]; then
  :
else
  REPO_ROOT="$HOME/ds2026-H5H6-ID9-team_9"
fi

if [[ ! -d "$REPO_ROOT" ]]; then
  echo "ERROR: repo directory not found: $REPO_ROOT (HOME=$HOME)" >&2
  exit 1
fi

RUN_ID="${RUN_ID:-}"
if [[ -z "$RUN_ID" ]]; then
  echo "ERROR: set RUN_ID to an existing folder under results/h5/" >&2
  exit 1
fi

DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/kneecot}"
SPLIT="${SPLIT:-test}"

RUN_DIR="$REPO_ROOT/results/h5/$RUN_ID"
DIRECT="$RUN_DIR/predictions_direct.jsonl"
COT="$RUN_DIR/predictions_cot.jsonl"
OUTPUT="$RUN_DIR/evaluation_summary.json"

cd "$REPO_ROOT"
mkdir -p logs

export PATH="$HOME/.local/bin:/opt/conda/bin:$PATH"
export PYTHONNOUSERSITE=1

PYTHON=""
if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PYTHON="$REPO_ROOT/.venv/bin/python"
elif command -v python3 >/dev/null; then
  PYTHON="python3"
fi

if [[ -z "$PYTHON" ]]; then
  echo "ERROR: python not found. Re-submit scripts/install_requirements.sub" >&2
  exit 1
fi

for path in "$DIRECT" "$COT"; do
  if [[ ! -f "$path" ]]; then
    echo "ERROR: missing prediction file: $path" >&2
    exit 1
  fi
done

echo "=== H5 evaluate-only on $(hostname) at $(date -Is) ==="
echo "Using Python: $PYTHON"
echo "RUN_ID: $RUN_ID"

"$PYTHON" -m code.evaluate_h5 \
  "$DIRECT" \
  "$COT" \
  --output-json "$OUTPUT" \
  --data-dir "$DATA_DIR" \
  --split "$SPLIT"

echo "Done. See $OUTPUT"
