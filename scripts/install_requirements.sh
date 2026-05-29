#!/usr/bin/env bash
# Run inside an HTCondor docker job on a worker node (not on conduit login nodes).
# Installs Python dependencies into the project venv under $HOME (persisted via WantGPUHomeMounted).

set -euo pipefail

# Condor's environment = "REPO_ROOT=$(HOME)/..." does not expand $(HOME) correctly.
# Always resolve from $HOME unless REPO_ROOT is a valid existing directory.
if [[ -n "${REPO_ROOT:-}" && -d "${REPO_ROOT}" ]]; then
  :
else
  REPO_ROOT="$HOME/ds2026-H5H6-ID9-team_9"
fi

if [[ ! -d "$REPO_ROOT" ]]; then
  echo "ERROR: repo directory not found: $REPO_ROOT" >&2
  echo "HOME=$HOME" >&2
  echo "Set REPO_ROOT to your clone path or clone the repo under ~/ds2026-H5H6-ID9-team_9" >&2
  exit 1
fi

VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"

cd "$REPO_ROOT"
mkdir -p logs

echo "=== install_requirements.sh ==="
echo "Host: $(hostname)"
echo "Date: $(date -Is)"
echo "Repo: $REPO_ROOT"

BASE_PYTHON="$(command -v python3 || command -v python)"
echo "Base Python: $BASE_PYTHON"
"$BASE_PYTHON" --version

if [[ ! -f requirements.txt ]]; then
  echo "ERROR: requirements.txt not found in $REPO_ROOT" >&2
  exit 1
fi

venv_is_usable() {
  [[ -x "$VENV_DIR/bin/python" ]] || return 1
  "$VENV_DIR/bin/python" - "$VENV_DIR" <<'PY'
import sys
from pathlib import Path

venv = Path(sys.argv[1]).resolve()
if Path(sys.prefix).resolve() != venv:
    raise SystemExit(f"venv prefix mismatch: {sys.prefix} != {venv}")
PY
}

# Login-node venvs often point at /usr/bin/python3.11, which is absent in Docker workers.
if [[ "${FORCE_VENV_RECREATE:-0}" == "1" ]] || ! venv_is_usable; then
  echo "Creating fresh venv at $VENV_DIR with $BASE_PYTHON"
  rm -rf "$VENV_DIR"
  "$BASE_PYTHON" -m venv "$VENV_DIR"
fi

VENV_PYTHON="$VENV_DIR/bin/python"
export PYTHONNOUSERSITE=1

echo "Venv Python: $VENV_PYTHON"
"$VENV_PYTHON" --version

# Upgrade pip only inside the venv; do not touch conda/system wheel/setuptools.
"$VENV_PYTHON" -m pip install --upgrade pip

echo "Installing PyTorch (CUDA wheels) ..."
"$VENV_PYTHON" -m pip install torch --index-url "$TORCH_INDEX"

echo "Installing remaining requirements ..."
"$VENV_PYTHON" -m pip install -r requirements.txt

echo "Verifying imports ..."
"$VENV_PYTHON" - <<'PY'
import torch
import transformers
from packaging.version import Version

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("transformers:", transformers.__version__)
if Version(transformers.__version__) >= Version("5.0"):
    raise SystemExit(
        "transformers>=5 requires torch>=2.6 for .bin checkpoints; "
        "reinstall with pinned requirements.txt (transformers<5.0)."
    )
PY

echo "Done. Use: $VENV_PYTHON -m code.pipeline_h5"
