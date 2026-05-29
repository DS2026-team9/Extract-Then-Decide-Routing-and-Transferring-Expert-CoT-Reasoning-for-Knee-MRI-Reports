#!/usr/bin/env bash
# Download KneeCoT JSON annotations from Hugging Face (requires approved access).
#
# Setup token first (on conduit2):
#   bash scripts/hf_save_token.sh
#
# Usage:
#   bash scripts/download_kneecot.sh [target_dir]
#
# Uses the project .venv (avoids PEP 668 / externally-managed-environment on conduit2).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${1:-$REPO_ROOT/data/kneecot}"
VENV_DIR="$REPO_ROOT/.venv"
PYTHON="$VENV_DIR/bin/python"

if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.env"
  set +a
fi

if [[ ! -x "$PYTHON" ]]; then
  echo "Creating project venv at $VENV_DIR ..."
  python3 -m venv "$VENV_DIR"
fi

if ! "$PYTHON" -c "import huggingface_hub, tqdm" 2>/dev/null; then
  echo "Installing huggingface_hub + tqdm into .venv (small, OK on login node) ..."
  "$PYTHON" -m pip install --upgrade pip
  "$PYTHON" -m pip install 'huggingface_hub>=0.20' tqdm
fi

mkdir -p "$TARGET_DIR"

echo "Downloading KneeCoT to $TARGET_DIR ..."
echo "This may take a while (~675 MB JSON only; .nii volumes are skipped)."

"$PYTHON" - <<PY
from pathlib import Path
from huggingface_hub import snapshot_download

target = Path("${TARGET_DIR}")
snapshot_download(
    repo_id="YiHui0124/KneeCoT",
    repo_type="dataset",
    local_dir=str(target),
    local_dir_use_symlinks=False,
    allow_patterns=["**/*.json"],
)
print("Download complete:", target)
PY

echo "Verify layout: $TARGET_DIR/train_data/ and $TARGET_DIR/test_data/"
