#!/usr/bin/env python3
"""End-to-end H6 pipeline: prepare SFT data, train QLoRA, infer, evaluate."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from code.lib.config import DEFAULT_DATA_DIR, DEFAULT_PROCESSED_DIR
from code.lib.h6_config import (
    DEFAULT_H6_CHECKPOINTS_DIR,
    DEFAULT_H6_PROCESSED_DIR,
    DEFAULT_H6_RESULTS_DIR,
    H6_FT_BASE_MODEL,
    H6_MAX_REPORT_CASES,
    H6_MAX_VQA_EXAMPLES,
)
from code.lib.run_utils import default_run_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the H6 fine-tuning experiment pipeline.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=DEFAULT_H6_PROCESSED_DIR / "h6_train_sft.jsonl",
    )
    parser.add_argument(
        "--test-jsonl",
        type=Path,
        default=DEFAULT_PROCESSED_DIR / "h5_test_yesno.jsonl",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--model", default=H6_FT_BASE_MODEL)
    parser.add_argument("--max-report-cases", type=int, default=H6_MAX_REPORT_CASES)
    parser.add_argument("--max-vqa-examples", type=int, default=H6_MAX_VQA_EXAMPLES)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-report-eval-cases", type=int, default=200)
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-inference", action="store_true")
    parser.add_argument("--skip-fewshot", action="store_true")
    parser.add_argument("--no-4bit", action="store_true")
    return parser.parse_args()


def _run(command: list[str]) -> None:
    print(f"\n$ {' '.join(command)}")
    subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    run_id = args.run_id or default_run_id()
    run_dir = DEFAULT_H6_RESULTS_DIR / run_id
    adapter_dir = args.adapter_dir or (DEFAULT_H6_CHECKPOINTS_DIR / run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_prepare:
        _run(
            [
                sys.executable,
                "-m",
                "code.prepare_h6_data",
                "--data-dir",
                str(args.data_dir),
                "--output",
                str(args.train_jsonl),
                "--max-report-cases",
                str(args.max_report_cases),
                "--max-vqa-examples",
                str(args.max_vqa_examples),
            ]
        )
        if not args.test_jsonl.is_file():
            _run(
                [
                    sys.executable,
                    "-m",
                    "code.prepare_data",
                    "--data-dir",
                    str(args.data_dir),
                    "--output",
                    str(args.test_jsonl),
                    "--split",
                    "test",
                    "--question-type",
                    "yes_no",
                ]
            )

    if not args.skip_train:
        _run(
            [
                sys.executable,
                "-m",
                "code.train_h6",
                "--train-jsonl",
                str(args.train_jsonl),
                "--output-dir",
                str(adapter_dir),
                "--run-id",
                run_id,
                "--model",
                args.model,
            ]
        )

    ft_vqa_path = run_dir / "predictions_h6_finetuned_vqa.jsonl"
    fewshot_vqa_path = run_dir / "predictions_h6_fewshot_vqa.jsonl"
    report_path = run_dir / "predictions_h6_report.jsonl"
    eval_path = run_dir / "evaluation_summary.json"

    if not args.skip_inference:
        common = [
            "--run-id",
            run_id,
            "--input-jsonl",
            str(args.test_jsonl),
            "--fewshot-jsonl",
            str(args.train_jsonl),
        ]
        if args.max_rows is not None:
            common.extend(["--max-rows", str(args.max_rows)])
        if args.no_4bit:
            common.append("--no-4bit")

        _run(
            [
                sys.executable,
                "-m",
                "code.run_h6",
                "--task",
                "vqa",
                "--mode",
                "finetuned",
                "--adapter-dir",
                str(adapter_dir),
                "--model",
                args.model,
                "--output",
                str(ft_vqa_path),
                *common,
            ]
        )

        if not args.skip_fewshot:
            _run(
                [
                    sys.executable,
                    "-m",
                    "code.run_h6",
                    "--task",
                    "vqa",
                    "--mode",
                    "fewshot",
                    "--output",
                    str(fewshot_vqa_path),
                    *common,
                ]
            )

        _run(
            [
                sys.executable,
                "-m",
                "code.run_h6",
                "--task",
                "report",
                "--mode",
                "finetuned",
                "--adapter-dir",
                str(adapter_dir),
                "--model",
                args.model,
                "--data-dir",
                str(args.data_dir),
                "--output",
                str(report_path),
                "--max-cases",
                str(args.max_report_eval_cases),
            ]
        )

    eval_targets = [str(ft_vqa_path), str(report_path)]
    if not args.skip_fewshot and fewshot_vqa_path.is_file():
        eval_targets.insert(1, str(fewshot_vqa_path))

    _run(
        [
            sys.executable,
            "-m",
            "code.evaluate_h6",
            *eval_targets,
            "--data-dir",
            str(args.data_dir),
            "--split",
            "test",
            "--output-json",
            str(eval_path),
        ]
    )

    manifest = {
        "run_id": run_id,
        "train_jsonl": str(args.train_jsonl),
        "test_jsonl": str(args.test_jsonl),
        "adapter_dir": str(adapter_dir),
        "predictions_finetuned_vqa": str(ft_vqa_path),
        "predictions_fewshot_vqa": str(fewshot_vqa_path),
        "predictions_report": str(report_path),
        "evaluation_summary": str(eval_path),
        "model": args.model,
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nH6 pipeline complete. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
