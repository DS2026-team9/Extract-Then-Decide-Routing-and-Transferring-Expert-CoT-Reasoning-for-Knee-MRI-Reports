#!/usr/bin/env bash
# HTCondor wrapper: semantic (embedding cosine) reasoning similarity scoring.
# Compares each method's reasoning to the per-question gold rationale by meaning.
# CPU-only; no training or GPU inference.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$HOME/ds2026-H5H6-ID9-team_9}"
if [[ ! -d "$REPO_ROOT" ]]; then
  echo "ERROR: repo directory not found: $REPO_ROOT" >&2
  exit 1
fi

RUN_ID="${RUN_ID:-20260701T_semantic_reasoning}"
EMBED_MODEL="${EMBED_MODEL:-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2}"

cd "$REPO_ROOT"
mkdir -p logs "results/reasoning/$RUN_ID"

if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a; source "$REPO_ROOT/.env"; set +a
fi
export PATH="$HOME/.local/bin:/opt/conda/bin:$PATH"
export PYTHONNOUSERSITE=1

PYTHON=""
for candidate in "$REPO_ROOT/.venv/bin/python" /opt/conda/bin/python3 python3; do
  if [[ -x "$candidate" ]] && "$candidate" -c "import torch, transformers" 2>/dev/null; then
    PYTHON="$candidate"; break
  fi
done
if [[ -z "$PYTHON" ]]; then
  echo "ERROR: torch/transformers not found." >&2
  exit 1
fi
echo "Using Python: $PYTHON"

# sentence-transformers is optional (HF mean-pooling fallback exists); install if missing.
if ! "$PYTHON" -c "import sentence_transformers" 2>/dev/null; then
  echo "Installing sentence-transformers..."
  "$PYTHON" -m pip install --quiet sentence-transformers 2>/dev/null || \
    echo "pip install failed; will use transformers mean-pooling fallback."
fi

STRUCT_COT="$REPO_ROOT/results/h5/20260614T190654Z/predictions_cot.jsonl"
FEWSHOT="$REPO_ROOT/results/h6/20260614T_h6_fewshot_fix/predictions_h6_fewshot_vqa.jsonl"
QLORA="$REPO_ROOT/results/h6/20260610T125125Z/predictions_h6_finetuned_vqa.jsonl"

echo "=== Semantic reasoning scoring on $(hostname) at $(date -Is) ==="
"$PYTHON" -m code.score_semantic_reasoning \
  "$STRUCT_COT" "$FEWSHOT" "$QLORA" \
  --model "$EMBED_MODEL" \
  --output-json "$REPO_ROOT/results/reasoning/$RUN_ID/semantic_reasoning.json"

echo "Done. Results in results/reasoning/$RUN_ID/"
