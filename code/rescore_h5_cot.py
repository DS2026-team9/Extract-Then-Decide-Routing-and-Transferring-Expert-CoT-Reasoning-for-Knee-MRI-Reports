#!/usr/bin/env python3
"""Re-apply CoT post-processing rules to saved predictions (no GPU)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from code.lib.inference import _finalize_prediction
from code.lib.metrics import format_metrics_table, summarize_predictions
from code.lib.predictions_io import load_predictions, save_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rescore H5 CoT predictions with latest extract-then-decide rules.",
    )
    parser.add_argument("predictions_cot", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Defaults to <input_dir>/predictions_cot_rescored.jsonl",
    )
    parser.add_argument(
        "--predictions-direct",
        type=Path,
        default=None,
        help="Optional direct file for comparison table.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def rescore_records(records: list[dict]) -> list[dict]:
    rescored: list[dict] = []
    for record in records:
        pred, repair = _finalize_prediction(
            question=str(record.get("question", "")),
            model_question=str(record.get("model_question", record.get("question", ""))),
            raw_output=str(record.get("raw_output", "")),
            prompt_type="cot",
            question_reframed=bool(record.get("question_reframed")),
        )
        rescored.append(
            {
                **record,
                "pred_yes_no_original": record.get("pred_yes_no"),
                "pred_yes_no": pred,
                "pred_repair": repair,
            }
        )
    return rescored


def main() -> None:
    args = parse_args()
    records = load_predictions(args.predictions_cot)
    rescored = rescore_records(records)

    output = args.output or args.predictions_cot.with_name("predictions_cot_rescored.jsonl")
    save_predictions(rescored, output)

    summary = {
        "input": str(args.predictions_cot),
        "output": str(output),
        "cot_original": summarize_predictions(records),
        "cot_rescored": summarize_predictions(rescored),
    }
    if args.predictions_direct and args.predictions_direct.is_file():
        summary["direct"] = summarize_predictions(load_predictions(args.predictions_direct))

    print("\n=== CoT rescore ===")
    rows = {
        "cot_original": summary["cot_original"],
        "cot_rescored": summary["cot_rescored"],
    }
    if "direct" in summary:
        rows = {"direct": summary["direct"], **rows}
    print(format_metrics_table(rows))

    n_fixed = sum(
        1
        for before, after in zip(records, rescored, strict=True)
        if before.get("pred_yes_no") not in {"Yes", "No"}
        and after.get("pred_yes_no") in {"Yes", "No"}
    )
    n_still_unparsed = sum(
        1 for record in rescored if record.get("pred_yes_no") not in {"Yes", "No"}
    )
    print(f"Recovered unparsed rows: {n_fixed}")
    print(f"Still unparsed: {n_still_unparsed}")
    print(f"Saved rescored predictions to {output}")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved summary to {args.output_json}")


if __name__ == "__main__":
    main()
