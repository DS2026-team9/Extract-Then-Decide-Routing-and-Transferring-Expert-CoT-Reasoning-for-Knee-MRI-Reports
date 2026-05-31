#!/usr/bin/env python3
"""Evaluate H5 prediction files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from code.lib.config import DEFAULT_DATA_DIR
from code.lib.data_loader import complexity_group, load_case_cot_references
from code.lib.hybrid import build_disagreement_resolved
from code.lib.metrics import format_metrics_table, summarize_predictions
from code.lib.predictions_io import load_predictions
from code.lib.reasoning_quality import format_reasoning_quality_table, summarize_reasoning_quality


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate H5 yes/no predictions.")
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
        help="Skip CoT reasoning quality metrics.",
    )
    parser.add_argument(
        "--resolve-disagreement",
        nargs=2,
        metavar=("DIRECT", "COT"),
        type=Path,
        help="Build hybrid disagreement-resolved metrics from direct + CoT prediction files.",
    )
    return parser.parse_args()


def _prompt_type_from_path(path: Path, records: list[dict]) -> str:
    if records and records[0].get("prompt_type"):
        return str(records[0]["prompt_type"])
    name = path.stem
    if name.startswith("predictions_"):
        return name.replace("predictions_", "", 1)
    return name


def _load_cot_references(data_dir: Path, split: str) -> dict[str, tuple[str, str]]:
    if not (data_dir / f"{split}_data").is_dir():
        return {}
    return load_case_cot_references(data_dir, split=split)


def main() -> None:
    args = parse_args()
    summary: dict[str, object] = {
        "overall": {},
        "complexity": {},
        "ambiguity": {},
        "reasoning_quality": {},
    }
    overall_rows: dict[str, dict] = {}
    reasoning_rows: dict[str, dict] = {}

    cot_references = None
    if not args.skip_reasoning_quality:
        cot_references = _load_cot_references(args.data_dir, args.split)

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

        if prompt_type == "cot" and not args.skip_reasoning_quality:
            rq = summarize_reasoning_quality(records, cot_references=cot_references)
            reasoning_rows[prompt_type] = rq
            summary["reasoning_quality"][prompt_type] = rq

    if args.resolve_disagreement:
        direct_path, cot_path = args.resolve_disagreement
        direct_records = load_predictions(direct_path)
        cot_records = load_predictions(cot_path)
        hybrid_records = build_disagreement_resolved(direct_records, cot_records)
        hybrid_overall = summarize_predictions(hybrid_records)
        overall_rows["hybrid_disagreement"] = hybrid_overall
        summary["overall"]["hybrid_disagreement"] = hybrid_overall
        summary["complexity"]["hybrid_disagreement"] = {
            group: summarize_predictions(
                [
                    item
                    for item in hybrid_records
                    if complexity_group(int(item.get("complexity_score", 0))) == group
                ]
            )
            for group in ("simple", "moderate", "complex")
        }
        strategies = {}
        for item in hybrid_records:
            key = str(item.get("hybrid_strategy", "unknown"))
            strategies[key] = strategies.get(key, 0) + 1
        summary["hybrid_disagreement_strategies"] = strategies

    print("=== H5 Overall (yes/no) ===")
    print(format_metrics_table(overall_rows))

    if reasoning_rows:
        print("\n=== H5 Reasoning Quality (CoT) ===")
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

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation summary to {args.output_json}")


if __name__ == "__main__":
    main()
