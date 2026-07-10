#!/usr/bin/env bash
# HTCondor wrapper: H5 structured-CoT component ablations (GPU).
#
# Isolates where the structured-CoT gain comes from, using one shared generic
# template (cot.txt) as the base:
#   1. cot_generic_selfdecode     : generic CoT, model emits its own Yes/No   (pure LLM CoT)
#   2. cot_generic_deterministic  : generic CoT, Python rule-engine decides    (+ deterministic decoder)
#   (full structured CoT = routing + deterministic decoder, already run)
#
# Ladder: (1) --> (2) isolates the deterministic decoder;
#         (2) --> full structured CoT isolates question-type routing.
#
# Submit:
#   condor_submit scripts/run_h5_cot_ablations.sub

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
RUN_ID="${RUN_ID:-20260630T_h5_cot_ablations}"

cd "$REPO_ROOT"
mkdir -p logs "results/h5/$RUN_ID"

if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a; source "$REPO_ROOT/.env"; set +a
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

echo "=== H5 CoT ablations on $(hostname) at $(date -Is) ==="
echo "Using Python: $PYTHON"
"$PYTHON" -c "import torch; print('cuda', torch.cuda.is_available())"

OUT_DIR="$REPO_ROOT/results/h5/$RUN_ID"

echo "--- ablation 1/2: generic CoT + self-decode ---"
"$PYTHON" -m code.run_h5 \
  --prompt-type cot --cot-no-routing --cot-self-decode \
  --input-jsonl "$INPUT_JSONL" --run-id "$RUN_ID" --max-rows "$MAX_ROWS"

echo "--- ablation 2/2: generic CoT + deterministic decode ---"
"$PYTHON" -m code.run_h5 \
  --prompt-type cot --cot-no-routing \
  --input-jsonl "$INPUT_JSONL" --run-id "$RUN_ID" --max-rows "$MAX_ROWS"

# Evaluate both ablations alongside the official direct + full-CoT predictions.
OFFICIAL_DIR="$REPO_ROOT/results/h5/20260610T122238Z"
EVAL_FILES=(
  "$OUT_DIR/predictions_cot_generic_selfdecode.jsonl"
  "$OUT_DIR/predictions_cot_generic_deterministic.jsonl"
)
[[ -f "$OFFICIAL_DIR/predictions_direct.jsonl" ]] && EVAL_FILES+=("$OFFICIAL_DIR/predictions_direct.jsonl")
[[ -f "$OFFICIAL_DIR/predictions_cot.jsonl" ]]    && EVAL_FILES+=("$OFFICIAL_DIR/predictions_cot.jsonl")

echo "--- evaluating: ${EVAL_FILES[*]} ---"
"$PYTHON" -m code.evaluate_h5 \
  "${EVAL_FILES[@]}" \
  --output-json "$OUT_DIR/evaluation_cot_ablations.json" \
  --data-dir "$REPO_ROOT/data/kneecot" \
  --split test \
  --skip-reasoning-quality

echo "Done. Results in results/h5/$RUN_ID/"
