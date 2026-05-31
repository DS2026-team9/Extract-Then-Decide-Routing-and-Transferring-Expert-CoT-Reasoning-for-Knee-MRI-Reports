#!/usr/bin/env python3
"""End-to-end H5 pipeline: prepare data, run direct + CoT, evaluate."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from code.lib.config import DEFAULT_DATA_DIR, DEFAULT_MODEL, DEFAULT_PROCESSED_DIR, DEFAULT_RESULTS_DIR, MAX_NEW_TOKENS_COT, MAX_NEW_TOKENS_DIRECT
from code.lib.run_utils import default_run_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full H5 pipeline.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--processed-jsonl",
        type=Path,
        default=DEFAULT_PROCESSED_DIR / "h5_test_yesno.jsonl",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-new-tokens-direct", type=int, default=MAX_NEW_TOKENS_DIRECT)
    parser.add_argument("--max-new-tokens-cot", type=int, default=MAX_NEW_TOKENS_COT)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--skip-inference", action="store_true")
    parser.add_argument("--no-4bit", action="store_true")
    return parser.parse_args()


def _run(command: list[str]) -> None:
    print(f"\n$ {' '.join(command)}")
    subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    run_id = args.run_id or default_run_id()
    run_dir = DEFAULT_RESULTS_DIR / run_id
    direct_path = run_dir / "predictions_direct.jsonl"
    cot_path = run_dir / "predictions_cot.jsonl"
    eval_path = run_dir / "evaluation_summary.json"

    if not args.skip_prepare:
        prepare_cmd = [
            sys.executable,
            "-m",
            "code.prepare_data",
            "--data-dir",
            str(args.data_dir),
            "--output",
            str(args.processed_jsonl),
            "--split",
            args.split,
            "--question-type",
            "yes_no",
        ]
        if args.max_cases is not None:
            prepare_cmd.extend(["--max-cases", str(args.max_cases)])
        _run(prepare_cmd)

    if not args.skip_inference:
        direct_common = [
            "--input-jsonl",
            str(args.processed_jsonl),
            "--run-id",
            run_id,
            "--model",
            args.model,
            "--max-new-tokens",
            str(args.max_new_tokens_direct),
            "--temperature",
            str(args.temperature),
        ]
        cot_common = [
            "--input-jsonl",
            str(args.processed_jsonl),
            "--run-id",
            run_id,
            "--model",
            args.model,
            "--max-new-tokens",
            str(args.max_new_tokens_cot),
            "--temperature",
            str(args.temperature),
        ]
        if args.max_rows is not None:
            direct_common.extend(["--max-rows", str(args.max_rows)])
            cot_common.extend(["--max-rows", str(args.max_rows)])
        if args.no_4bit:
            direct_common.append("--no-4bit")
            cot_common.append("--no-4bit")

        _run([sys.executable, "-m", "code.run_h5", "--prompt-type", "direct", *direct_common])
        _run([sys.executable, "-m", "code.run_h5", "--prompt-type", "cot", *cot_common])

    _run(
        [
            sys.executable,
            "-m",
            "code.evaluate_h5",
            str(direct_path),
            str(cot_path),
            "--output-json",
            str(eval_path),
            "--data-dir",
            str(args.data_dir),
            "--split",
            args.split,
        ]
    )

    manifest = {
        "run_id": run_id,
        "data_dir": str(args.data_dir),
        "processed_jsonl": str(args.processed_jsonl),
        "predictions_direct": str(direct_path),
        "predictions_cot": str(cot_path),
        "evaluation_summary": str(eval_path),
        "model": args.model,
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nPipeline complete. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
