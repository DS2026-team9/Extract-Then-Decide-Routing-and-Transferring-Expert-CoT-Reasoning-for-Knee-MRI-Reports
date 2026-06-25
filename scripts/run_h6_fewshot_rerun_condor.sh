#!/usr/bin/env bash
# HTCondor wrapper: H6 few-shot VQA re-run only (no training).
# Uses existing SFT JSONL for demos and existing FT+report predictions for joint eval.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$HOME/ds2026-H5H6-ID9-team_9}"
if [[ ! -d "$REPO_ROOT" ]]; then
  echo "ERROR: repo directory not found: $REPO_ROOT" >&2
  exit 1
fi

MAX_ROWS="${MAX_ROWS:-2744}"
RUN_ID="${RUN_ID:-20260614T_h6_fewshot_fix}"
OFFICIAL_H6_RUN="${OFFICIAL_H6_RUN:-20260610T125125Z}"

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

echo "=== H6 few-shot rerun on $(hostname) at $(date -Is) ==="
echo "Using Python: $PYTHON"
"$PYTHON" -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

FEWSHOT_OUT="$REPO_ROOT/results/h6/$RUN_ID/predictions_h6_fewshot_vqa.jsonl"
TEST_JSONL="$REPO_ROOT/data/processed/h5_test_yesno.jsonl"
FEWSHOT_JSONL="$REPO_ROOT/data/processed/h6/h6_train_sft.jsonl"

echo "--- H6 few-shot VQA inference (max_rows=$MAX_ROWS) ---"
"$PYTHON" -m code.run_h6 \
  --task vqa \
  --mode fewshot \
  --input-jsonl "$TEST_JSONL" \
  --fewshot-jsonl "$FEWSHOT_JSONL" \
  --run-id "$RUN_ID" \
  --output "$FEWSHOT_OUT" \
  --max-rows "$MAX_ROWS"

# Evaluate fewshot alongside official FT + report predictions for a joint summary.
OFFICIAL_DIR="$REPO_ROOT/results/h6/$OFFICIAL_H6_RUN"
FT_VQA="$OFFICIAL_DIR/predictions_h6_finetuned_vqa.jsonl"
REPORT="$OFFICIAL_DIR/predictions_h6_report.jsonl"

EVAL_TARGETS=("$FEWSHOT_OUT")
[[ -f "$FT_VQA" ]]  && EVAL_TARGETS+=("$FT_VQA")
[[ -f "$REPORT" ]]  && EVAL_TARGETS+=("$REPORT")

echo "--- H6 evaluation (fewshot + official FT + report) ---"
"$PYTHON" -m code.evaluate_h6 \
  "${EVAL_TARGETS[@]}" \
  --data-dir "$REPO_ROOT/data/kneecot" \
  --split test \
  --output-json "$REPO_ROOT/results/h6/$RUN_ID/evaluation_summary.json"

echo "Done. Results in results/h6/$RUN_ID/"
