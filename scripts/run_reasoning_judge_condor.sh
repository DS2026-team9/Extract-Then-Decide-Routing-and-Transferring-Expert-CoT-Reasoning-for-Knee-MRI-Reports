#!/usr/bin/env bash
# HTCondor wrapper: reference-based LLM-as-Judge for reasoning quality (RQ2).
# Uses a LOCAL open-source model (Qwen2.5-7B-Instruct) as judge - no external API.
# A bilingual judge scores English or Chinese reasoning against the Chinese gold
# rationale by meaning, so it is fair across languages (unlike embedding cosine).

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$HOME/ds2026-H5H6-ID9-team_9}"
if [[ ! -d "$REPO_ROOT" ]]; then
  echo "ERROR: repo directory not found: $REPO_ROOT" >&2
  exit 1
fi

RUN_ID="${RUN_ID:-20260701T_reasoning_judge}"
PER_METHOD="${PER_METHOD:-60}"
BACKEND="${BACKEND:-qwen}"
# Independent open-weights judge (different family from the evaluated Qwen2.5-7B
# backbone) to avoid self-preference bias. Empty -> falls back to DEFAULT_MODEL.
JUDGE_MODEL="${JUDGE_MODEL:-01-ai/Yi-1.5-9B-Chat}"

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

# Yi/Llama SentencePiece tokenizers need protobuf (Qwen's BPE tokenizer did not).
# sentencepiece is already in the venv; ensure protobuf too.
if ! "$PYTHON" -c "import google.protobuf" 2>/dev/null; then
  echo "Installing protobuf (missing) ..."
  "$PYTHON" -m pip install --quiet protobuf
fi

STRUCT_COT="$REPO_ROOT/results/h5/20260614T190654Z/predictions_cot.jsonl"
FEWSHOT="$REPO_ROOT/results/h6/20260614T_h6_fewshot_fix/predictions_h6_fewshot_vqa.jsonl"
QLORA="$REPO_ROOT/results/h6/20260610T125125Z/predictions_h6_finetuned_vqa.jsonl"

echo "=== Reasoning LLM-judge ($BACKEND, judge=$JUDGE_MODEL, per_method=$PER_METHOD) on $(hostname) at $(date -Is) ==="
"$PYTHON" -m code.judge_reasoning \
  --predictions \
    "$STRUCT_COT:structured_cot" \
    "$FEWSHOT:fewshot" \
    "$QLORA:qlora" \
  --backend "$BACKEND" \
  --judge-model "$JUDGE_MODEL" \
  --per-method "$PER_METHOD" \
  --output-json "$REPO_ROOT/results/reasoning/$RUN_ID/judge_scores.json"

echo "Done. Results in results/reasoning/$RUN_ID/"
