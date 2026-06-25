#!/usr/bin/env python3
"""Evaluate H6 VQA and report-generation outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from code.lib.config import DEFAULT_DATA_DIR
from code.lib.data_loader import complexity_group, load_case_cot_references
from code.lib.metrics import format_metrics_table, summarize_predictions
from code.lib.parsing import parse_h6_vqa_answer
from code.lib.predictions_io import load_predictions
from code.lib.reasoning_quality import format_reasoning_quality_table, summarize_reasoning_quality


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate H6 outputs.")
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="KneeCoT root for loading case-level CoT_1/CoT_2 reference annotations.",
    )
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument(
        "--skip-reasoning-quality",
        action="store_true",
        help="Skip CoT reasoning quality metrics for VQA predictions.",
    )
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


def _display_label(label: str) -> str:
    if label == "h6_finetuned":
        return "finetuned"
    if label == "h6_fewshot":
        return "fewshot"
    return label


def _is_vqa_prediction(label: str, records: list[dict]) -> bool:
    if label == "h6_report":
        return False
    if records and records[0].get("gold_cot_2"):
        return False
    return label.startswith("h6_") or bool(records and records[0].get("gold_yes_no"))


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


def _reparse_h6_vqa_predictions(records: list[dict]) -> list[dict]:
    updated: list[dict] = []
    for record in records:
        row = dict(record)
        prompt_type = str(row.get("prompt_type", ""))
        raw_output = row.get("raw_output")
        if prompt_type.startswith("h6_") and prompt_type != "h6_report" and isinstance(raw_output, str):
            parsed = parse_h6_vqa_answer(raw_output)
            if row.get("label_inverted"):
                from code.lib.negation import invert_yes_no
                parsed = invert_yes_no(parsed)
            row["pred_yes_no"] = parsed
        updated.append(row)
    return updated


def _load_cot_references(data_dir: Path, split: str) -> dict[str, tuple[str, str]]:
    if not (data_dir / f"{split}_data").is_dir():
        return {}
    return load_case_cot_references(data_dir, split=split)


def main() -> None:
    args = parse_args()
    summary: dict[str, object] = {
        "vqa": {},
        "complexity": {},
        "ambiguity": {},
        "reasoning_quality": {},
        "report": {},
    }
    overall_rows: dict[str, dict] = {}
    reasoning_rows: dict[str, dict] = {}

    cot_references = None
    if not args.skip_reasoning_quality:
        cot_references = _load_cot_references(args.data_dir, args.split)

    for path in args.predictions:
        records = load_predictions(path)
        label = _label_from_path(path, records)
        if args.report_metrics or (records and records[0].get("gold_cot_2")):
            summary["report"][label] = _summarize_report_predictions(records)
            continue

        if not _is_vqa_prediction(label, records):
            continue

        vqa_records = _reparse_h6_vqa_predictions(records)
        display = _display_label(label)
        overall = summarize_predictions(vqa_records)
        overall_rows[display] = overall
        summary["vqa"][label] = overall
        summary["complexity"][display] = {
            group: summarize_predictions(
                [
                    item
                    for item in vqa_records
                    if complexity_group(int(item.get("complexity_score", 0))) == group
                ]
            )
            for group in ("simple", "moderate", "complex")
        }
        summary["ambiguity"][display] = {
            "ambiguous": summarize_predictions([r for r in vqa_records if r.get("is_ambiguous")]),
            "non_ambiguous": summarize_predictions([r for r in vqa_records if not r.get("is_ambiguous")]),
        }

        if not args.skip_reasoning_quality:
            rq = summarize_reasoning_quality(vqa_records, cot_references=cot_references)
            reasoning_rows[display] = rq
            summary["reasoning_quality"][label] = rq

    if overall_rows:
        print("=== H6 Overall (yes/no) ===")
        print(format_metrics_table(overall_rows))

        if reasoning_rows:
            print("\n=== H6 Reasoning Quality (CoT) ===")
            print(
                "AnatRel = anatomical relevance | Consist = reason-answer consistency | "
                "Contrad = contradiction rate | CoTSim = similarity to gold CoT_1/CoT_2"
            )
            print(format_reasoning_quality_table(reasoning_rows))

        for prompt_type in overall_rows:
            print(f"\n=== Complexity subgroups ({prompt_type}) ===")
            print(format_metrics_table(summary["complexity"][prompt_type]))  # type: ignore[arg-type]
            print(f"\n=== Ambiguity subgroups ({prompt_type}) ===")
            print(format_metrics_table(summary["ambiguity"][prompt_type]))  # type: ignore[arg-type]

    if summary["report"]:
        print("\n=== H6 report metrics ===")
        for label, metrics in summary["report"].items():
            mean_sim = metrics.get("mean_cot_similarity")
            sim_text = f"{mean_sim:.4f}" if mean_sim is not None else "n/a"
            print(f"{label:24s} cases={metrics['n_cases']} mean_cot_similarity={sim_text}")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation summary to {args.output_json}")


if __name__ == "__main__":
    main()
