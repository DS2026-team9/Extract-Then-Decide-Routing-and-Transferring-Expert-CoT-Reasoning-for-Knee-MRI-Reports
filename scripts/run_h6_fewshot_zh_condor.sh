#!/usr/bin/env bash
# HTCondor wrapper: re-run few-shot with Chinese-language reasoning instruction,
# so its reasoning matches the (Chinese) gold rationale and other methods. Then
# re-check accuracy and re-score semantic similarity apples-to-apples.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$HOME/ds2026-H5H6-ID9-team_9}"
if [[ ! -d "$REPO_ROOT" ]]; then
  echo "ERROR: repo directory not found: $REPO_ROOT" >&2
  exit 1
fi

MAX_ROWS="${MAX_ROWS:-2744}"
RUN_ID="${RUN_ID:-20260701T_h6_fewshot_zh}"

cd "$REPO_ROOT"
mkdir -p logs "results/h6/$RUN_ID" "results/reasoning/$RUN_ID"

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
  echo "ERROR: torch/transformers/peft not found." >&2
  exit 1
fi
echo "Using Python: $PYTHON"

TEST_JSONL="$REPO_ROOT/data/processed/h5_test_yesno.jsonl"
FEWSHOT_JSONL="$REPO_ROOT/data/processed/h6/h6_train_sft.jsonl"
FEWSHOT_OUT="$REPO_ROOT/results/h6/$RUN_ID/predictions_h6_fewshot_vqa.jsonl"

echo "=== few-shot (Chinese reasoning) re-run on $(hostname) at $(date -Is) ==="
"$PYTHON" -m code.run_h6 \
  --task vqa --mode fewshot \
  --input-jsonl "$TEST_JSONL" \
  --fewshot-jsonl "$FEWSHOT_JSONL" \
  --run-id "$RUN_ID" \
  --output "$FEWSHOT_OUT" \
  --max-rows "$MAX_ROWS"

echo "--- accuracy check (should stay ~0.909) ---"
"$PYTHON" -m code.evaluate_h6 \
  "$FEWSHOT_OUT" \
  --data-dir "$REPO_ROOT/data/kneecot" --split test --skip-reasoning-quality \
  --output-json "$REPO_ROOT/results/h6/$RUN_ID/evaluation_fewshot_zh.json"

echo "--- semantic re-score (new few-shot vs existing CoT + QLoRA) ---"
"$PYTHON" -m code.score_semantic_reasoning \
  "$FEWSHOT_OUT" \
  "$REPO_ROOT/results/h5/20260614T190654Z/predictions_cot.jsonl" \
  "$REPO_ROOT/results/h6/20260610T125125Z/predictions_h6_finetuned_vqa.jsonl" \
  --output-json "$REPO_ROOT/results/reasoning/$RUN_ID/semantic_reasoning.json"

echo "Done. Results in results/h6/$RUN_ID/ and results/reasoning/$RUN_ID/"
