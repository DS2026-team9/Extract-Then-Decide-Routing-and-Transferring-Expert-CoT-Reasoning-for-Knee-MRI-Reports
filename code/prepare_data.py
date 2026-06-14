#!/usr/bin/env python3
"""Prepare flat VQA rows from KneeCoT JSON files."""

from __future__ import annotations

import argparse
from pathlib import Path

from code.lib.config import DEFAULT_DATA_DIR, DEFAULT_PROCESSED_DIR
from code.lib.data_loader import load_vqa_rows, save_rows_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare H5 VQA rows from KneeCoT JSON.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PROCESSED_DIR / "h5_test_yesno.jsonl",
    )
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--question-type", default="yes_no")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument(
        "--skip-cases",
        type=int,
        default=0,
        help="Skip this many cases (file order) before collecting max-cases.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    question_types = {item.strip() for item in args.question_type.split(",") if item.strip()}
    rows = load_vqa_rows(
        args.data_dir,
        split=args.split,
        question_types=question_types,
        max_cases=args.max_cases,
        skip_cases=args.skip_cases,
    )
    save_rows_jsonl(rows, args.output)
    case_count = len({row.case_id for row in rows})
    print(f"Saved {len(rows)} rows from {case_count} cases to {args.output}")


if __name__ == "__main__":
    main()
