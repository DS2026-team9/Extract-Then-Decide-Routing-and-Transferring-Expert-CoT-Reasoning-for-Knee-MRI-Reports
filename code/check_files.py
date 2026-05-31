#!/usr/bin/env python3
"""Verify that all expected H5 pipeline files exist."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED = [
    "README.md",
    "requirements.txt",
    "h5_CoT_template.md",
    ".env.example",
    "data/README.md",
    "data/.gitkeep",
    "data/processed/.gitkeep",
    "scripts/run_h5.slurm",
    "scripts/install_requirements.sh",
    "scripts/install_requirements.sub",
    "scripts/run_h5_condor.sh",
    "scripts/run_h5.sub",
    "scripts/evaluate_h5_condor.sh",
    "scripts/evaluate_h5.sub",
    "scripts/download_kneecot.sh",
    "scripts/hf_save_token.sh",
    "code/__init__.py",
    "code/prepare_data.py",
    "code/run_h5.py",
    "code/evaluate_h5.py",
    "code/pipeline_h5.py",
    "code/prompts/direct.txt",
    "code/prompts/cot.txt",
    "code/prompts/cot_system.txt",
    "code/lib/__init__.py",
    "code/lib/config.py",
    "code/lib/data_loader.py",
    "code/lib/prompts.py",
    "code/lib/parsing.py",
    "code/lib/predictions_io.py",
    "code/lib/metrics.py",
    "code/lib/negation.py",
    "code/lib/reasoning_quality.py",
    "code/lib/inference.py",
    "code/tests/sample_case.json.example",
    "code/tests/test_smoke.py",
    "results/.gitkeep",
    "results/h5/.gitkeep",
    "logs/.gitkeep",
]


def main() -> int:
    missing = [rel for rel in EXPECTED if not (REPO_ROOT / rel).is_file()]
    if missing:
        print("Missing files:")
        for path in missing:
            print(f"  - {path}")
        return 1

    print(f"All {len(EXPECTED)} expected H5 pipeline files present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
