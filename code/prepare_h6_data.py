#!/usr/bin/env python3
"""Prepare H6 supervised fine-tuning JSONL from KneeCoT CoT annotations."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from code.lib.config import DEFAULT_DATA_DIR
from code.lib.h6_config import (
    DEFAULT_H6_PROCESSED_DIR,
    H6_MAX_REPORT_CASES,
    H6_MAX_VQA_EXAMPLES,
)
from code.lib.h6_dataset import build_h6_sft_examples, save_sft_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build H6 SFT JSONL from KneeCoT.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_H6_PROCESSED_DIR / "h6_train_sft.jsonl",
    )
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--max-report-cases", type=int, default=H6_MAX_REPORT_CASES)
    parser.add_argument("--max-vqa-examples", type=int, default=H6_MAX_VQA_EXAMPLES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["vqa_cot", "report_cot"],
        default=["vqa_cot", "report_cot"],
    )
    parser.add_argument("--metadata-output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    examples = build_h6_sft_examples(
        args.data_dir,
        split=args.split,
        max_report_cases=args.max_report_cases,
        max_vqa_examples=args.max_vqa_examples,
        seed=args.seed,
        tasks=set(args.tasks),
    )
    save_sft_jsonl(examples, args.output)

    task_counts = Counter(example.task for example in examples)
    metadata = {
        "output": str(args.output),
        "split": args.split,
        "n_examples": len(examples),
        "task_counts": dict(task_counts),
        "max_report_cases": args.max_report_cases,
        "max_vqa_examples": args.max_vqa_examples,
        "seed": args.seed,
    }
    metadata_path = args.metadata_output or args.output.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(examples)} SFT examples to {args.output}")
    print(f"Task counts: {dict(task_counts)}")


if __name__ == "__main__":
    main()
