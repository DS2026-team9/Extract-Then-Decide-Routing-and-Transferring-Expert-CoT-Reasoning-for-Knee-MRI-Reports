#!/usr/bin/env python3
"""Run H5 inference for direct or CoT prompting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from code.lib.config import DEFAULT_MODEL, DEFAULT_PROCESSED_DIR, DEFAULT_RESULTS_DIR
from code.lib.data_loader import load_rows_jsonl
from code.lib.run_utils import default_run_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run H5 inference (direct or cot).")
    parser.add_argument("--prompt-type", choices=["direct", "cot", "hybrid"], required=True)
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=DEFAULT_PROCESSED_DIR / "h5_test_yesno.jsonl",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--direct-no-reframe",
        action="store_true",
        help="Direct ablation only: use original question with no reframe/invert.",
    )
    parser.add_argument(
        "--cot-no-routing",
        action="store_true",
        help="CoT ablation: disable question-type routing; use the generic cot.txt template for all questions.",
    )
    parser.add_argument(
        "--cot-self-decode",
        action="store_true",
        help="CoT ablation: use the model's own FINAL_DIAGNOSIS instead of the deterministic extract-then-decide labeler.",
    )
    return parser.parse_args()


def main(args: argparse.Namespace | None = None) -> None:
    from code.lib.inference import run_inference, save_predictions

    args = args or parse_args()
    if args.direct_no_reframe and args.prompt_type != "direct":
        raise ValueError("--direct-no-reframe applies only to --prompt-type direct")
    if (args.cot_no_routing or args.cot_self_decode) and args.prompt_type != "cot":
        raise ValueError("--cot-no-routing/--cot-self-decode apply only to --prompt-type cot")

    ablation_tag = ""
    if args.cot_no_routing and args.cot_self_decode:
        ablation_tag = "cot_generic_selfdecode"
    elif args.cot_no_routing:
        ablation_tag = "cot_generic_deterministic"
    elif args.cot_self_decode:
        ablation_tag = "cot_routed_selfdecode"

    run_id = args.run_id or default_run_id()
    if args.output is not None:
        output = args.output
    elif args.direct_no_reframe:
        output = DEFAULT_RESULTS_DIR / run_id / "predictions_direct_no_reframe.jsonl"
    elif ablation_tag:
        output = DEFAULT_RESULTS_DIR / run_id / f"predictions_{ablation_tag}.jsonl"
    else:
        output = DEFAULT_RESULTS_DIR / run_id / f"predictions_{args.prompt_type}.jsonl"

    if args.skip_existing and output.is_file():
        print(f"Skipping existing predictions: {output}")
        return

    if not args.input_jsonl.is_file():
        raise FileNotFoundError(
            f"Input JSONL not found: {args.input_jsonl}\n"
            "Run: python3 -m code.prepare_data --data-dir data/kneecot"
        )

    rows = load_rows_jsonl(args.input_jsonl)
    predictions = run_inference(
        rows,
        prompt_type=args.prompt_type,
        model_name=args.model,
        load_in_4bit=not args.no_4bit,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        limit=args.max_rows,
        direct_no_reframe=args.direct_no_reframe,
        cot_force_variant="cot" if args.cot_no_routing else None,
        cot_extract_then_decide=False if args.cot_self_decode else None,
    )
    save_predictions(predictions, output)

    metadata = {
        "run_id": run_id,
        "prompt_type": "direct_no_reframe" if args.direct_no_reframe else args.prompt_type,
        "direct_no_reframe": args.direct_no_reframe,
        "model": args.model,
        "input_jsonl": str(args.input_jsonl),
        "output": str(output),
        "n_predictions": len(predictions),
    }
    meta_name = "direct_no_reframe" if args.direct_no_reframe else (ablation_tag or args.prompt_type)
    metadata_path = output.parent / f"metadata_{meta_name}.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(predictions)} predictions to {output}")


if __name__ == "__main__":
    main(parse_args())
