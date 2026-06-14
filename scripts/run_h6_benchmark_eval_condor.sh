#!/usr/bin/env bash
# HTCondor: H6 official benchmark — fine-tuned vs few-shot VQA on 200 test cases.
#
# Runs both modes with the existing adapter, then evaluates with H5-style subgroup tables.

set -euo pipefail

if [[ -n "${REPO_ROOT:-}" && -d "${REPO_ROOT}" ]]; then
  :
else
  REPO_ROOT="$HOME/ds2026-H5H6-ID9-team_9"
fi

MAX_CASES="${MAX_CASES:-200}"
MAX_ROWS="${MAX_ROWS:-2744}"
RUN_ID="${RUN_ID:-}"
ADAPTER_DIR="${ADAPTER_DIR:-$REPO_ROOT/checkpoints/h6/20260610T125125Z}"
if [[ "$ADAPTER_DIR" == *'$HOME'* ]]; then
  ADAPTER_DIR="$REPO_ROOT/checkpoints/h6/20260610T125125Z"
fi

cd "$REPO_ROOT"
mkdir -p logs results/h6 data/processed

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
  && "$REPO_ROOT/.venv/bin/python" -c "import torch, transformers, peft" 2>/dev/null; then
  PYTHON="$REPO_ROOT/.venv/bin/python"
elif command -v python3 >/dev/null; then
  PYTHON="python3"
fi

if [[ -z "$PYTHON" ]]; then
  echo "ERROR: python/torch not found" >&2
  exit 1
fi

if [[ ! -d "$ADAPTER_DIR" ]]; then
  echo "ERROR: adapter not found: $ADAPTER_DIR" >&2
  exit 1
fi

DATA_DIR="$REPO_ROOT/data/kneecot"
PROCESSED="$REPO_ROOT/data/processed/h5_test_yesno.jsonl"

if [[ -z "$RUN_ID" ]]; then
  RUN_ID="h6_benchmark_${MAX_CASES}"
fi
RUN_DIR="$REPO_ROOT/results/h6/$RUN_ID"
mkdir -p "$RUN_DIR"

echo "=== H6 benchmark FT vs few-shot (${MAX_CASES} cases) on $(hostname) at $(date -Is) ==="
echo "Using Python: $PYTHON"
"$PYTHON" -c "import torch, transformers, peft; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "Adapter: $ADAPTER_DIR"
echo "Run dir: $RUN_DIR"

"$PYTHON" -m code.prepare_data \
  --data-dir "$DATA_DIR" \
  --output "$PROCESSED" \
  --split test \
  --question-type yes_no \
  --max-cases "$MAX_CASES"

ROW_COUNT="$("$PYTHON" -c "print(sum(1 for _ in open('$PROCESSED')))")"
echo "Test JSONL: $ROW_COUNT rows -> $PROCESSED"

COMMON=(
  --run-id "$RUN_ID"
  --input-jsonl "$PROCESSED"
  --fewshot-jsonl "$REPO_ROOT/data/processed/h6/h6_train_sft.jsonl"
  --max-rows "$MAX_ROWS"
)

FT_OUT="$RUN_DIR/predictions_h6_finetuned_vqa.jsonl"
"$PYTHON" -m code.run_h6 \
  --task vqa \
  --mode finetuned \
  --adapter-dir "$ADAPTER_DIR" \
  --model Qwen/Qwen2.5-7B-Instruct \
  --output "$FT_OUT" \
  "${COMMON[@]}"

FS_OUT="$RUN_DIR/predictions_h6_fewshot_vqa.jsonl"
"$PYTHON" -m code.run_h6 \
  --task vqa \
  --mode fewshot \
  --output "$FS_OUT" \
  "${COMMON[@]}"

EVAL_OUT="$RUN_DIR/evaluation_summary.json"
"$PYTHON" -m code.evaluate_h6 \
  "$FT_OUT" "$FS_OUT" \
  --data-dir "$DATA_DIR" \
  --split test \
  --output-json "$EVAL_OUT"

echo "Done. $EVAL_OUT"
