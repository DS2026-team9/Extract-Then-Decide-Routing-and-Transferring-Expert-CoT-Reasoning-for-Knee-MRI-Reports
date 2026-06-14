#!/usr/bin/env bash
# HTCondor wrapper: McNemar + bootstrap CIs for H5 direct vs CoT (CPU only, no GPU).
#
# Submit example:
#   condor_submit scripts/analyze_h5_significance.sub \
#     -a 'environment = "RUN_ID=20260610T122238Z"'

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

RUN_ID="${RUN_ID:-20260610T122238Z}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-5000}"

RUN_DIR="$REPO_ROOT/results/h5/$RUN_ID"
DIRECT="$RUN_DIR/predictions_direct.jsonl"
COT="$RUN_DIR/predictions_cot.jsonl"
OUTPUT="$RUN_DIR/significance_analysis.json"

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

echo "=== H5 significance analysis on $(hostname) at $(date -Is) ==="
echo "Using Python: $PYTHON"
echo "RUN_ID: $RUN_ID"
echo "Bootstrap samples: $BOOTSTRAP_SAMPLES"

"$PYTHON" -m code.analyze_h5_significance \
  --direct "$DIRECT" \
  --cot "$COT" \
  --output-json "$OUTPUT" \
  --bootstrap-samples "$BOOTSTRAP_SAMPLES"

echo "Done. See $OUTPUT"
