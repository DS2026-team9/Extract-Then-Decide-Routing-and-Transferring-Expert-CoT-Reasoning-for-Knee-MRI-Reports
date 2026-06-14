#!/usr/bin/env bash
# HTCondor: H5 robustness — direct + CoT on 400 test cases (~5539 yes/no rows).
#
# Does not overwrite the official 200-case benchmark (h5_test_yesno.jsonl).

set -euo pipefail

if [[ -n "${REPO_ROOT:-}" && -d "${REPO_ROOT}" ]]; then
  :
else
  REPO_ROOT="$HOME/ds2026-H5H6-ID9-team_9"
fi

MAX_CASES="${MAX_CASES:-400}"
SKIP_CASES="${SKIP_CASES:-0}"
RUN_ID="${RUN_ID:-}"

cd "$REPO_ROOT"
mkdir -p logs results/h5 data/processed

if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.env"
  set +a
fi
export PATH="$HOME/.local/bin:/opt/conda/bin:$PATH"
export PYTHONNOUSERSITE=1

PYTHON=""
if [[ -x "$REPO_ROOT/.venv/bin/python" ]] \
  && "$REPO_ROOT/.venv/bin/python" -c "import torch, transformers" 2>/dev/null; then
  PYTHON="$REPO_ROOT/.venv/bin/python"
elif command -v python3 >/dev/null; then
  PYTHON="python3"
fi

if [[ -z "$PYTHON" ]]; then
  echo "ERROR: python/torch not found" >&2
  exit 1
fi

PROCESSED="$REPO_ROOT/data/processed/h5_test_yesno_${MAX_CASES}_skip${SKIP_CASES}.jsonl"
DATA_DIR="$REPO_ROOT/data/kneecot"

echo "=== H5 robustness ${MAX_CASES} cases (skip ${SKIP_CASES}) on $(hostname) at $(date -Is) ==="
echo "Using Python: $PYTHON"

"$PYTHON" -m code.prepare_data \
  --data-dir "$DATA_DIR" \
  --output "$PROCESSED" \
  --split test \
  --question-type yes_no \
  --max-cases "$MAX_CASES" \
  --skip-cases "$SKIP_CASES"

ROW_COUNT="$("$PYTHON" -c "print(sum(1 for _ in open('$PROCESSED')))")"
echo "Prepared $ROW_COUNT rows from $MAX_CASES cases -> $PROCESSED"

PIPELINE_ARGS=(
  --skip-prepare
  --processed-jsonl "$PROCESSED"
  --max-cases "$MAX_CASES"
)
if [[ -n "$RUN_ID" ]]; then
  PIPELINE_ARGS+=(--run-id "$RUN_ID")
fi

"$PYTHON" -m code.pipeline_h5 "${PIPELINE_ARGS[@]}"

# Resolve run dir (newest if RUN_ID unset)
if [[ -n "$RUN_ID" ]]; then
  RUN_DIR="$REPO_ROOT/results/h5/$RUN_ID"
else
  RUN_DIR="$(
    find "$REPO_ROOT/results/h5" -name predictions_direct.jsonl -printf '%T@ %h\n' 2>/dev/null \
      | sort -rn | head -1 | cut -d' ' -f2-
  )"
fi

DIRECT="$RUN_DIR/predictions_direct.jsonl"
COT="$RUN_DIR/predictions_cot.jsonl"
SIG_OUT="$RUN_DIR/significance_analysis.json"

if [[ -f "$DIRECT" && -f "$COT" ]]; then
  echo "Running paired significance analysis..."
  "$PYTHON" -m code.analyze_h5_significance \
    --direct "$DIRECT" \
    --cot "$COT" \
    --output-json "$SIG_OUT"
fi

echo "Done. Results: $RUN_DIR"
