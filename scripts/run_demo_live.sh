#!/usr/bin/env bash
# HTCondor wrapper: run the Streamlit demo INSIDE a GPU container so the Live
# Inference tab can load Qwen + the QLoRA adapter. Streamlit runs in the
# foreground (keeps the job alive); reach it with condor_ssh_to_job port-forward.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$HOME/ds2026-H5H6-ID9-team_9}"
cd "$REPO_ROOT"
export PATH="$HOME/.local/bin:/opt/conda/bin:$PATH"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
PORT="${DEMO_PORT:-8501}"

# Use the project venv (has torch + transformers + peft + bitsandbytes); fall back
# to the container python if needed.
PY="$REPO_ROOT/.venv/bin/python"
if ! "$PY" -c "import torch, transformers" 2>/dev/null; then
  PY="$(command -v python3)"
fi
echo "Using python: $PY"

# Streamlit isn't in the ML venv by default — install it there so one interpreter
# has both the web app and the model stack.
if ! "$PY" -c "import streamlit" 2>/dev/null; then
  echo "Installing streamlit into the venv…"
  "$PY" -m pip install --quiet streamlit
fi

echo "=== Demo server starting on $(hostname -f) port $PORT at $(date -Is) ==="
exec "$PY" -m streamlit run demo/app.py \
  --server.address 0.0.0.0 --server.port "$PORT" --server.headless true \
  --browser.gatherUsageStats false \
  --server.enableCORS false --server.enableXsrfProtection false
