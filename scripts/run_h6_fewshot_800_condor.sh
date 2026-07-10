#!/usr/bin/env bash
# HTCondor wrapper: few-shot (k=2) on the 800-case benchmark, run as two 400-case
# chunks and pooled, so few-shot is evaluated on the same set as direct/CoT/QLoRA.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$HOME/ds2026-H5H6-ID9-team_9}"
if [[ ! -d "$REPO_ROOT" ]]; then
  echo "ERROR: repo directory not found: $REPO_ROOT" >&2
  exit 1
fi

RUN_ID="${RUN_ID:-20260702T_h6_fewshot_800}"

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
  echo "ERROR: torch/transformers/peft not found." >&2
  exit 1
fi
echo "Using Python: $PYTHON"

FEWSHOT_JSONL="$REPO_ROOT/data/processed/h6/h6_train_sft.jsonl"
CHUNK_A="$REPO_ROOT/data/processed/h5_test_yesno_400_skip0.jsonl"
CHUNK_B="$REPO_ROOT/data/processed/h5_test_yesno_400_skip400.jsonl"
OUT_A="$REPO_ROOT/results/h6/$RUN_ID/predictions_h6_fewshot_vqa_chunkA.jsonl"
OUT_B="$REPO_ROOT/results/h6/$RUN_ID/predictions_h6_fewshot_vqa_chunkB.jsonl"
OUT_POOLED="$REPO_ROOT/results/h6/$RUN_ID/predictions_h6_fewshot_vqa.jsonl"

echo "=== few-shot 800-case (chunk A) on $(hostname) at $(date -Is) ==="
"$PYTHON" -m code.run_h6 --task vqa --mode fewshot \
  --input-jsonl "$CHUNK_A" --fewshot-jsonl "$FEWSHOT_JSONL" \
  --run-id "$RUN_ID" --output "$OUT_A"

echo "=== few-shot 800-case (chunk B) ==="
"$PYTHON" -m code.run_h6 --task vqa --mode fewshot \
  --input-jsonl "$CHUNK_B" --fewshot-jsonl "$FEWSHOT_JSONL" \
  --run-id "$RUN_ID" --output "$OUT_B"

echo "--- pooling chunks ---"
cat "$OUT_A" "$OUT_B" > "$OUT_POOLED"

echo "--- accuracy on pooled 800-case set ---"
"$PYTHON" -m code.evaluate_h6 "$OUT_POOLED" \
  --data-dir "$REPO_ROOT/data/kneecot" --split test --skip-reasoning-quality \
  --output-json "$REPO_ROOT/results/h6/$RUN_ID/evaluation_fewshot_800.json"

echo "Done. Pooled predictions: $OUT_POOLED"
