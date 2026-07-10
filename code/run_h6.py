#!/usr/bin/env python3
"""Run H6 inference (fine-tuned adapter or few-shot baseline)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from code.lib.config import DEFAULT_DATA_DIR, DEFAULT_PROCESSED_DIR
from code.lib.data_loader import load_rows_jsonl
from code.lib.h6_config import (
    DEFAULT_H6_PROCESSED_DIR,
    DEFAULT_H6_RESULTS_DIR,
    H6_FEWSHOT_BASE_MODEL,
    H6_FEWSHOT_EXAMPLE_CASES,
    H6_FT_BASE_MODEL,
    H6_MAX_NEW_TOKENS_REPORT,
    H6_MAX_NEW_TOKENS_VQA,
)
from code.lib.h6_inference import run_h6_report_inference, run_h6_vqa_inference, save_predictions
from code.lib.run_utils import default_run_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run H6 inference.")
    parser.add_argument(
        "--task",
        choices=["vqa", "report"],
        required=True,
        help="vqa = yes/no VQA; report = case-level diagnostic reasoning",
    )
    parser.add_argument(
        "--mode",
        choices=["finetuned", "fewshot"],
        default="finetuned",
        help="finetuned uses QLoRA adapter; fewshot uses in-context CoT examples",
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=DEFAULT_PROCESSED_DIR / "h5_test_yesno.jsonl",
        help="VQA rows for --task vqa",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--fewshot-jsonl", type=Path, default=DEFAULT_H6_PROCESSED_DIR / "h6_train_sft.jsonl")
    parser.add_argument("--model", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument(
        "--fewshot-k",
        type=int,
        default=H6_FEWSHOT_EXAMPLE_CASES,
        help="Number of in-context demonstrations for few-shot mode.",
    )
    parser.add_argument(
        "--fewshot-strategy",
        choices=["random", "type_matched"],
        default="random",
        help="random: one fixed demo set; type_matched: demos from the query's CoT-variant bucket.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_id = args.run_id or default_run_id()
    run_dir = DEFAULT_H6_RESULTS_DIR / run_id

    if args.task == "vqa":
        if args.mode == "finetuned" and args.adapter_dir is None:
            raise ValueError("--adapter-dir is required for finetuned VQA inference")
        if not args.input_jsonl.is_file():
            raise FileNotFoundError(
                f"Input JSONL not found: {args.input_jsonl}\n"
                "Run: python3 -m code.prepare_data --split test --question-type yes_no"
            )
        output = args.output or run_dir / f"predictions_h6_{args.mode}_vqa.jsonl"
        rows = load_rows_jsonl(args.input_jsonl)
        max_new_tokens = args.max_new_tokens or H6_MAX_NEW_TOKENS_VQA
        predictions = run_h6_vqa_inference(
            rows,
            mode=args.mode,
            model_name=args.model,
            adapter_dir=str(args.adapter_dir) if args.adapter_dir else None,
            fewshot_jsonl=str(args.fewshot_jsonl) if args.mode == "fewshot" else None,
            load_in_4bit=not args.no_4bit,
            max_new_tokens=max_new_tokens,
            temperature=args.temperature,
            limit=args.max_rows,
            n_examples=args.fewshot_k,
            fewshot_strategy=args.fewshot_strategy,
        )
    else:
        if args.adapter_dir is None:
            raise ValueError("--adapter-dir is required for report inference")
        output = args.output or run_dir / "predictions_h6_report.jsonl"
        max_new_tokens = args.max_new_tokens or H6_MAX_NEW_TOKENS_REPORT
        predictions = run_h6_report_inference(
            args.data_dir,
            adapter_dir=str(args.adapter_dir),
            model_name=args.model,
            split="test",
            max_cases=args.max_cases,
            load_in_4bit=not args.no_4bit,
            max_new_tokens=max_new_tokens,
            temperature=args.temperature,
        )

    save_predictions(predictions, output)
    metadata = {
        "run_id": run_id,
        "task": args.task,
        "mode": args.mode,
        "model": args.model
        or (H6_FT_BASE_MODEL if args.mode == "finetuned" else H6_FEWSHOT_BASE_MODEL),
        "adapter_dir": str(args.adapter_dir) if args.adapter_dir else None,
        "output": str(output),
        "n_predictions": len(predictions),
    }
    metadata_path = output.parent / f"metadata_h6_{args.task}_{args.mode}.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(predictions)} predictions to {output}")


if __name__ == "__main__":
    main()
