#!/usr/bin/env python3
"""Evaluate H5 prediction files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from code.lib.data_loader import complexity_group
from code.lib.metrics import format_metrics_table, summarize_predictions
from code.lib.predictions_io import load_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate H5 yes/no predictions.")
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def _prompt_type_from_path(path: Path, records: list[dict]) -> str:
    if records and records[0].get("prompt_type"):
        return str(records[0]["prompt_type"])
    name = path.stem
    if name.startswith("predictions_"):
        return name.replace("predictions_", "", 1)
    return name


def main() -> None:
    args = parse_args()
    summary: dict[str, object] = {"overall": {}, "complexity": {}, "ambiguity": {}}
    overall_rows: dict[str, dict] = {}

    for path in args.predictions:
        records = load_predictions(path)
        prompt_type = _prompt_type_from_path(path, records)
        overall = summarize_predictions(records)
        overall_rows[prompt_type] = overall
        summary["overall"][prompt_type] = overall
        summary["complexity"][prompt_type] = {
            group: summarize_predictions(
                [
                    item
                    for item in records
                    if complexity_group(int(item.get("complexity_score", 0))) == group
                ]
            )
            for group in ("simple", "moderate", "complex")
        }
        summary["ambiguity"][prompt_type] = {
            "ambiguous": summarize_predictions([r for r in records if r.get("is_ambiguous")]),
            "non_ambiguous": summarize_predictions([r for r in records if not r.get("is_ambiguous")]),
        }

    print("=== H5 Overall (yes/no) ===")
    print(format_metrics_table(overall_rows))

    for prompt_type in overall_rows:
        print(f"\n=== Complexity subgroups ({prompt_type}) ===")
        print(format_metrics_table(summary["complexity"][prompt_type]))  # type: ignore[arg-type]
        print(f"\n=== Ambiguity subgroups ({prompt_type}) ===")
        print(format_metrics_table(summary["ambiguity"][prompt_type]))  # type: ignore[arg-type]

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation summary to {args.output_json}")


if __name__ == "__main__":
    main()
