#!/usr/bin/env bash
# HTCondor wrapper: stronger H6 few-shot baselines for the WITS rebuttal.
# Runs three few-shot configurations on the official benchmark and evaluates each:
#   1. k=4 random demonstrations
#   2. k=6 random demonstrations
#   3. k=6 question-type-matched demonstrations (parallels structured-CoT routing)
# No training. Reuses the existing SFT demo pool and the 2-shot result for comparison.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$HOME/ds2026-H5H6-ID9-team_9}"
if [[ ! -d "$REPO_ROOT" ]]; then
  echo "ERROR: repo directory not found: $REPO_ROOT" >&2
  exit 1
fi

MAX_ROWS="${MAX_ROWS:-2744}"
RUN_ID="${RUN_ID:-20260628T_h6_fewshot_strength}"

cd "$REPO_ROOT"
mkdir -p logs "results/h6/$RUN_ID"

if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a; source "$REPO_ROOT/.env"; set +a
fi
export PATH="$HOME/.local/bin:/opt/conda/bin:$PATH"
export PYTHONNOUSERSITE=1

PYTHON=""
for candidate in "$REPO_ROOT/.venv/bin/python" /opt/conda/bin/python3 python3; do
  if [[ -x "$candidate" ]] && "$candidate" -c "import torch, transformers, peft" 2>/dev/null; then
    PYTHON="$candidate"; break
  fi
done
if [[ -z "$PYTHON" ]]; then
  echo "ERROR: torch/transformers/peft not found. Re-submit scripts/install_requirements.sub" >&2
  exit 1
fi

echo "=== H6 few-shot strength sweep on $(hostname) at $(date -Is) ==="
echo "Using Python: $PYTHON"
"$PYTHON" -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

TEST_JSONL="$REPO_ROOT/data/processed/h5_test_yesno.jsonl"
FEWSHOT_JSONL="$REPO_ROOT/data/processed/h6/h6_train_sft.jsonl"
RESULT_DIR="$REPO_ROOT/results/h6/$RUN_ID"

run_one () {
  local tag="$1" k="$2" strategy="$3"
  local out="$RESULT_DIR/predictions_${tag}.jsonl"
  echo "--- few-shot inference: $tag (k=$k strategy=$strategy max_rows=$MAX_ROWS) ---"
  "$PYTHON" -m code.run_h6 \
    --task vqa \
    --mode fewshot \
    --input-jsonl "$TEST_JSONL" \
    --fewshot-jsonl "$FEWSHOT_JSONL" \
    --run-id "$RUN_ID" \
    --output "$out" \
    --max-rows "$MAX_ROWS" \
    --fewshot-k "$k" \
    --fewshot-strategy "$strategy"
  echo "--- eval: $tag ---"
  "$PYTHON" -m code.evaluate_h6 \
    "$out" \
    --data-dir "$REPO_ROOT/data/kneecot" \
    --split test \
    --skip-reasoning-quality \
    --output-json "$RESULT_DIR/evaluation_${tag}.json"
}

run_one "fewshot_k4_random"      4 random
run_one "fewshot_k6_random"      6 random
run_one "fewshot_k6_typematched" 6 type_matched

echo "Done. Results in results/h6/$RUN_ID/"
