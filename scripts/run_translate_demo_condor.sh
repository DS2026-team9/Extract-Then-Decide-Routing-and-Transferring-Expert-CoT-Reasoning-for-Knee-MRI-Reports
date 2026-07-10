#!/usr/bin/env bash
# HTCondor wrapper: translate the demo cases (Chinese -> English) with local Qwen.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$HOME/ds2026-H5H6-ID9-team_9}"
if [[ ! -d "$REPO_ROOT" ]]; then
  echo "ERROR: repo directory not found: $REPO_ROOT" >&2
  exit 1
fi
cd "$REPO_ROOT"
mkdir -p logs

if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a; source "$REPO_ROOT/.env"; set +a
fi
export PATH="$HOME/.local/bin:/opt/conda/bin:$PATH"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1   # stream progress live to the .out log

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

echo "=== Translating demo cases on $(hostname) at $(date -Is) ==="
"$PYTHON" -m demo.translate_demo
echo "Done. Output: demo/data/cases_en.jsonl"
