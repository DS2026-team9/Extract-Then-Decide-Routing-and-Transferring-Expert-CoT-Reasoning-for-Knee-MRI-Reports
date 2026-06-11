#!/usr/bin/env bash
# HTCondor wrapper for the H6 pipeline (runs on a GPU worker node).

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

MAX_REPORT_CASES="${MAX_REPORT_CASES:-2000}"
MAX_VQA_EXAMPLES="${MAX_VQA_EXAMPLES:-3000}"
MAX_ROWS="${MAX_ROWS:-2744}"
MAX_REPORT_EVAL_CASES="${MAX_REPORT_EVAL_CASES:-200}"
RUN_ID="${RUN_ID:-}"
SKIP_PREPARE="${SKIP_PREPARE:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_INFERENCE="${SKIP_INFERENCE:-0}"
SKIP_FEWSHOT="${SKIP_FEWSHOT:-0}"
ADAPTER_DIR="${ADAPTER_DIR:-}"

cd "$REPO_ROOT"
mkdir -p logs checkpoints/h6 results/h6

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
  && "$REPO_ROOT/.venv/bin/python" -c "import torch, transformers, peft, trl" 2>/dev/null; then
  PYTHON="$REPO_ROOT/.venv/bin/python"
elif [[ -x /opt/conda/bin/python3 ]] \
  && /opt/conda/bin/python3 -c "import torch, transformers, peft, trl" 2>/dev/null; then
  PYTHON="/opt/conda/bin/python3"
elif command -v python3 >/dev/null \
  && python3 -c "import torch, transformers, peft, trl" 2>/dev/null; then
  PYTHON="python3"
fi

if [[ -z "$PYTHON" ]]; then
  echo "ERROR: torch/transformers/peft/trl not found. Re-submit scripts/install_requirements.sub" >&2
  exit 1
fi

echo "=== H6 pipeline on $(hostname) at $(date -Is) ==="
echo "Using Python: $PYTHON"
"$PYTHON" -c "import torch, transformers, peft, trl; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('transformers', transformers.__version__)"

PIPELINE_ARGS=(
  --max-report-cases "$MAX_REPORT_CASES"
  --max-vqa-examples "$MAX_VQA_EXAMPLES"
  --max-rows "$MAX_ROWS"
  --max-report-eval-cases "$MAX_REPORT_EVAL_CASES"
)
if [[ "$SKIP_PREPARE" == "1" ]]; then
  PIPELINE_ARGS+=(--skip-prepare)
fi
if [[ "$SKIP_TRAIN" == "1" ]]; then
  PIPELINE_ARGS+=(--skip-train)
fi
if [[ "$SKIP_INFERENCE" == "1" ]]; then
  PIPELINE_ARGS+=(--skip-inference)
fi
if [[ "$SKIP_FEWSHOT" == "1" ]]; then
  PIPELINE_ARGS+=(--skip-fewshot)
fi
if [[ -n "$RUN_ID" ]]; then
  PIPELINE_ARGS+=(--run-id "$RUN_ID")
fi
if [[ -n "$ADAPTER_DIR" ]]; then
  PIPELINE_ARGS+=(--adapter-dir "$ADAPTER_DIR")
fi

"$PYTHON" -m code.pipeline_h6 "${PIPELINE_ARGS[@]}"

echo "Done. See results/h6/ and checkpoints/h6/"
