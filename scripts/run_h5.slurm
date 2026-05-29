#!/usr/bin/env bash
# Submit H5 pipeline to a GPU compute node (do NOT run on conduit/conduit2).
#
# Usage:
#   export SLURM_PARTITION=your-gpu-partition   # set from course/HPC docs
#   sbatch scripts/run_h5.slurm
#
# Optional overrides:
#   sbatch --export=ALL,MAX_CASES=50,MAX_ROWS=200 scripts/run_h5.slurm

#SBATCH --job-name=h5-pipeline
#SBATCH --output=logs/h5_%j.out
#SBATCH --error=logs/h5_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --partition=${SLURM_PARTITION:-gpu}

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"

mkdir -p logs

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

if [[ -f .venv/bin/activate ]]; then
  source .venv/bin/activate
else
  echo "Missing .venv — create it on a compute node first:" >&2
  echo "  python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt" >&2
  exit 1
fi

MAX_CASES="${MAX_CASES:-50}"
MAX_ROWS="${MAX_ROWS:-200}"

python3 -m code.pipeline_h5 \
  --max-cases "$MAX_CASES" \
  --max-rows "$MAX_ROWS"

echo "Done. Results under results/h5/"
