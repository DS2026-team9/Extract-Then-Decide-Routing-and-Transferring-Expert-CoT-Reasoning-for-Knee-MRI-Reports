#!/usr/bin/env bash
# HTCondor wrapper for the H5 pipeline (runs on a GPU worker node).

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

MAX_CASES="${MAX_CASES:-50}"
MAX_ROWS="${MAX_ROWS:-200}"
RUN_ID="${RUN_ID:-}"
SKIP_PREPARE="${SKIP_PREPARE:-0}"
SKIP_INFERENCE="${SKIP_INFERENCE:-0}"

cd "$REPO_ROOT"
mkdir -p logs

if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.env"
  set +a
fi
export PATH="$HOME/.local/bin:/opt/conda/bin:$PATH"
export PYTHONNOUSERSITE=1

# Prefer project venv (install_requirements.sub); ignore ~/.local user packages.
PYTHON=""
if [[ -x "$REPO_ROOT/.venv/bin/python" ]] \
  && "$REPO_ROOT/.venv/bin/python" -c "import torch, transformers" 2>/dev/null; then
  PYTHON="$REPO_ROOT/.venv/bin/python"
elif [[ -x /opt/conda/bin/python3 ]] \
  && /opt/conda/bin/python3 -c "import torch, transformers" 2>/dev/null; then
  PYTHON="/opt/conda/bin/python3"
elif command -v python3 >/dev/null \
  && python3 -c "import torch, transformers" 2>/dev/null; then
  PYTHON="python3"
fi

if [[ -z "$PYTHON" ]]; then
  echo "ERROR: torch/transformers not found. Re-submit scripts/install_requirements.sub" >&2
  exit 1
fi

if ! "$PYTHON" -c "from packaging.version import Version; import transformers; exit(0 if Version(transformers.__version__) < Version('5.0') else 1)"; then
  echo "ERROR: transformers>=5 needs torch>=2.6 for this model's .bin weights." >&2
  echo "Re-submit scripts/install_requirements.sub (requirements pin transformers<5.0)." >&2
  exit 1
fi

echo "=== H5 pipeline on $(hostname) at $(date -Is) ==="
echo "Using Python: $PYTHON"
"$PYTHON" -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('transformers', transformers.__version__)"

PIPELINE_ARGS=(--max-cases "$MAX_CASES" --max-rows "$MAX_ROWS")
if [[ "$SKIP_PREPARE" == "1" ]]; then
  PIPELINE_ARGS+=(--skip-prepare)
fi
if [[ "$SKIP_INFERENCE" == "1" ]]; then
  PIPELINE_ARGS+=(--skip-inference)
fi
if [[ -n "$RUN_ID" ]]; then
  PIPELINE_ARGS+=(--run-id "$RUN_ID")
fi

"$PYTHON" -m code.pipeline_h5 "${PIPELINE_ARGS[@]}"

echo "Done. See results/h5/"
