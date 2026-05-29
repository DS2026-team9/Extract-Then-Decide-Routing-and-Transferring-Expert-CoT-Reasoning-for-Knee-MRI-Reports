#!/usr/bin/env bash
# Save Hugging Face token on conduit (login node). Safe to run on conduit2 — no torch/GPU.
#
# Usage:
#   bash scripts/hf_save_token.sh
#   HF_TOKEN=hf_xxx bash scripts/hf_save_token.sh

set -euo pipefail

TOKEN="${HF_TOKEN:-}"
if [[ -z "$TOKEN" ]]; then
  read -rsp "Paste Hugging Face token (input hidden): " TOKEN
  echo
fi

if [[ -z "$TOKEN" ]]; then
  echo "ERROR: no token provided." >&2
  exit 1
fi

mkdir -p "$HOME/.cache/huggingface"
printf '%s' "$TOKEN" > "$HOME/.cache/huggingface/token"
chmod 600 "$HOME/.cache/huggingface/token"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$REPO_ROOT/.env"
if [[ -f "$ENV_FILE" ]] && grep -q '^HF_TOKEN=' "$ENV_FILE"; then
  sed -i "s|^HF_TOKEN=.*|HF_TOKEN=$TOKEN|" "$ENV_FILE"
else
  echo "HF_TOKEN=$TOKEN" >> "$ENV_FILE"
fi

echo "Token saved to:"
echo "  $HOME/.cache/huggingface/token"
echo "  $ENV_FILE"
echo "Get a token: https://huggingface.co/settings/tokens"
