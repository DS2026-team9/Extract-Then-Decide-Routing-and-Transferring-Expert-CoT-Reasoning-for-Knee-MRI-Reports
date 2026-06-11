#!/usr/bin/env python3
"""Evaluate H6 VQA and report-generation outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from code.lib.metrics import format_metrics_table, summarize_predictions
from code.lib.predictions_io import load_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate H6 outputs.")
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument(
        "--report-metrics",
        action="store_true",
        help="Summarize report-generation CoT similarity (expects h6_report predictions).",
    )
    return parser.parse_args()


def _label_from_path(path: Path, records: list[dict]) -> str:
    if records and records[0].get("prompt_type"):
        return str(records[0]["prompt_type"])
    return path.stem


def _summarize_report_predictions(records: list[dict]) -> dict:
    similarities = [
        float(record["cot_similarity"])
        for record in records
        if record.get("cot_similarity") is not None
    ]
    return {
        "n_cases": len(records),
        "mean_cot_similarity": (sum(similarities) / len(similarities)) if similarities else None,
    }


def main() -> None:
    args = parse_args()
    summary: dict[str, object] = {"vqa": {}, "report": {}}

    for path in args.predictions:
        records = load_predictions(path)
        label = _label_from_path(path, records)
        if args.report_metrics or (records and records[0].get("gold_cot_2")):
            summary["report"][label] = _summarize_report_predictions(records)
        else:
            summary["vqa"][label] = summarize_predictions(records)

    if summary["vqa"]:
        print("\n=== H6 VQA metrics ===")
        rows = {label: metrics for label, metrics in summary["vqa"].items()}
        print(format_metrics_table(rows))

    if summary["report"]:
        print("\n=== H6 report metrics ===")
        for label, metrics in summary["report"].items():
            mean_sim = metrics.get("mean_cot_similarity")
            sim_text = f"{mean_sim:.4f}" if mean_sim is not None else "n/a"
            print(f"{label:24s} cases={metrics['n_cases']} mean_cot_similarity={sim_text}")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved summary to {args.output_json}")


if __name__ == "__main__":
    main()
