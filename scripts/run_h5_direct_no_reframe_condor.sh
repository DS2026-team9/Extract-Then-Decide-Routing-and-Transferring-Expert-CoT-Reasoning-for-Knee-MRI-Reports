#!/usr/bin/env bash
# HTCondor wrapper: H5 direct ablation — no negation reframe / invert (GPU).
#
# Submit:
#   condor_submit scripts/run_h5_direct_no_reframe.sub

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

MAX_ROWS="${MAX_ROWS:-2744}"
RUN_ID="${RUN_ID:-}"
EVALUATE="${EVALUATE:-1}"

cd "$REPO_ROOT"
mkdir -p logs results/h5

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
  echo "ERROR: python/torch not found. Re-submit scripts/install_requirements.sub" >&2
  exit 1
fi

INPUT_JSONL="$REPO_ROOT/data/processed/h5_test_yesno.jsonl"
if [[ ! -f "$INPUT_JSONL" ]]; then
  echo "Preparing test JSONL..."
  "$PYTHON" -m code.prepare_data \
    --data-dir "$REPO_ROOT/data/kneecot" \
    --output "$INPUT_JSONL" \
    --split test \
    --question-type yes_no
fi

RUN_ARGS=(--prompt-type direct --direct-no-reframe --input-jsonl "$INPUT_JSONL" --max-rows "$MAX_ROWS")
if [[ -n "$RUN_ID" ]]; then
  RUN_ARGS+=(--run-id "$RUN_ID")
fi

echo "=== H5 direct no-reframe ablation on $(hostname) at $(date -Is) ==="
echo "Using Python: $PYTHON"
"$PYTHON" -m code.run_h5 "${RUN_ARGS[@]}"

if [[ "$EVALUATE" == "1" ]]; then
  if [[ -n "$RUN_ID" ]]; then
    OUT_DIR="$REPO_ROOT/results/h5/$RUN_ID"
  else
    OUT_DIR="$(find "$REPO_ROOT/results/h5" -name predictions_direct_no_reframe.jsonl -printf '%T@ %h\n' 2>/dev/null | sort -rn | head -1 | cut -d' ' -f2-)"
  fi
  NO_REFRAME="$OUT_DIR/predictions_direct_no_reframe.jsonl"
  OFFICIAL_DIR="$REPO_ROOT/results/h5/20260610T122238Z"
  DIRECT="$OFFICIAL_DIR/predictions_direct.jsonl"
  COT="$OFFICIAL_DIR/predictions_cot.jsonl"
  EVAL_OUT="$OUT_DIR/evaluation_ablation_no_reframe.json"

  EVAL_FILES=("$NO_REFRAME")
  if [[ -f "$DIRECT" ]]; then
    EVAL_FILES+=("$DIRECT")
  fi
  if [[ -f "$COT" ]]; then
    EVAL_FILES+=("$COT")
  fi

  echo "Evaluating: ${EVAL_FILES[*]}"
  "$PYTHON" -m code.evaluate_h5 \
    "${EVAL_FILES[@]}" \
    --output-json "$EVAL_OUT" \
    --data-dir "$REPO_ROOT/data/kneecot" \
    --split test \
    --skip-reasoning-quality
  echo "Saved $EVAL_OUT"
fi

echo "Done."
