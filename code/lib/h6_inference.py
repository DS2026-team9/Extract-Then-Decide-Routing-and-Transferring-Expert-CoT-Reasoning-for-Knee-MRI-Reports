"""H6 inference: fine-tuned QLoRA adapter or few-shot baseline."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from code.lib.data_loader import VQARow
from code.lib.h6_config import (
    H6_FEWSHOT_BASE_MODEL,
    H6_FEWSHOT_EXAMPLE_CASES,
    H6_FT_BASE_MODEL,
    H6_MAX_NEW_TOKENS_REPORT,
    H6_MAX_NEW_TOKENS_VQA,
)
from code.lib.h6_dataset import (
    SFTExample,
    bucket_demonstrations_by_variant,
    build_fewshot_vqa_prompt,
    build_report_sft_example,
    build_vqa_sft_example,
    iter_report_eval_cases,
    load_sft_jsonl,
    select_fewshot_demonstrations,
    select_fewshot_demonstrations_type_matched,
)
from code.lib.inference import (
    _build_model_and_tokenizer,
    generate_response,
)
from code.lib.negation import invert_yes_no, model_question_for_prompt
from code.lib.parsing import parse_h6_vqa_answer
from code.lib.predictions_io import save_predictions
from code.lib.prompts import load_prompt_template, render_prompt
from code.lib.reasoning_quality import cot_reference_similarity


def _load_model(
    *,
    model_name: str,
    adapter_dir: str | None,
    load_in_4bit: bool,
):
    torch, model, tokenizer = _build_model_and_tokenizer(
        model_name,
        load_in_4bit=load_in_4bit,
        device_map="auto",
    )
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir)
        model.eval()
    return torch, model, tokenizer


def _parse_vqa_prediction(raw_output: str) -> str | None:
    pred = parse_h6_vqa_answer(raw_output)
    if pred in {"Yes", "No"}:
        return pred
    return None


def run_h6_vqa_inference(
    rows: list[VQARow],
    *,
    mode: str,
    model_name: str | None = None,
    adapter_dir: str | None = None,
    fewshot_jsonl: str | None = None,
    load_in_4bit: bool = True,
    max_new_tokens: int = H6_MAX_NEW_TOKENS_VQA,
    temperature: float = 0.0,
    top_p: float = 1.0,
    limit: int | None = None,
    n_examples: int = H6_FEWSHOT_EXAMPLE_CASES,
    fewshot_strategy: str = "random",
) -> list[dict[str, Any]]:
    if mode == "finetuned":
        base_model = model_name or H6_FT_BASE_MODEL
    elif mode == "fewshot":
        base_model = model_name or H6_FEWSHOT_BASE_MODEL
    else:
        raise ValueError(f"Unsupported H6 VQA mode: {mode}")

    demonstrations: list[SFTExample] = []
    demo_buckets: dict[str, list[SFTExample]] | None = None
    if mode == "fewshot":
        if not fewshot_jsonl:
            raise ValueError("fewshot_jsonl is required for few-shot H6 inference")
        demo_records = load_sft_jsonl(fewshot_jsonl)
        demo_examples = [
            SFTExample(
                task=record["task"],
                case_id=record["case_id"],
                split=record.get("split", "train"),
                system_prompt=record["system_prompt"],
                user_prompt=record["user_prompt"],
                assistant_response=record["assistant_response"],
            )
            for record in demo_records
            if record.get("task") == "vqa_cot"
        ]
        if fewshot_strategy == "type_matched":
            # Demos are selected per-row from the query's CoT-variant bucket.
            demo_buckets = bucket_demonstrations_by_variant(demo_examples)
        else:
            # Random: one fixed demonstration set shared across all queries.
            demonstrations = select_fewshot_demonstrations(
                demo_examples,
                n_examples=n_examples,
            )

    torch, model, tokenizer = _load_model(
        model_name=base_model,
        adapter_dir=adapter_dir if mode == "finetuned" else None,
        load_in_4bit=load_in_4bit,
    )

    from tqdm import tqdm

    selected = rows[:limit] if limit is not None else rows
    predictions: list[dict[str, Any]] = []
    vqa_system = load_prompt_template("h6_vqa_system").strip()

    for row in tqdm(selected, desc=f"H6 VQA ({mode})"):
        model_question, question_reframed, _, original_question = model_question_for_prompt(row.question)
        if mode == "fewshot":
            # Use reframed question so the model sees a standard "does pathology exist?" form,
            # matching H5-direct's treatment. Prediction is inverted back below.
            if demo_buckets is not None:
                row_demos = select_fewshot_demonstrations_type_matched(
                    demo_buckets,
                    row.question,
                    n_examples=n_examples,
                )
            else:
                row_demos = demonstrations
            system_prompt, user_prompt = build_fewshot_vqa_prompt(
                case_id=row.case_id,
                examination_method=row.examination_method,
                mr_findings=row.mr_findings,
                question=model_question,
                demonstrations=row_demos,
            )
        else:
            # Fine-tuned model was trained on original (un-reframed) questions; keep as-is.
            user_prompt = render_prompt(
                load_prompt_template("h6_vqa_user"),
                serial_number=row.case_id,
                examination_method=row.examination_method,
                mr_findings=row.mr_findings,
                question=original_question,
            )
            system_prompt = vqa_system

        raw_output = generate_response(
            torch,
            model,
            tokenizer,
            user_prompt,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        pred_yes_no = _parse_vqa_prediction(raw_output)
        if mode == "fewshot" and question_reframed and pred_yes_no:
            pred_yes_no = invert_yes_no(pred_yes_no)

        predictions.append(
            {
                **asdict(row),
                "prompt_type": f"h6_{mode}",
                "model_name": base_model,
                "adapter_dir": adapter_dir,
                "prompt": user_prompt,
                "system_prompt": system_prompt,
                "original_question": original_question,
                "model_question": model_question,
                "question_reframed": question_reframed,
                "label_inverted": mode == "fewshot" and question_reframed,
                "fewshot_k": n_examples if mode == "fewshot" else None,
                "fewshot_strategy": fewshot_strategy if mode == "fewshot" else None,
                "raw_output": raw_output,
                "pred_yes_no": pred_yes_no,
            }
        )

    return predictions


def run_h6_report_inference(
    data_dir,
    *,
    adapter_dir: str,
    model_name: str | None = None,
    split: str = "test",
    max_cases: int | None = None,
    load_in_4bit: bool = True,
    max_new_tokens: int = H6_MAX_NEW_TOKENS_REPORT,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> list[dict[str, Any]]:
    base_model = model_name or H6_FT_BASE_MODEL
    torch, model, tokenizer = _load_model(
        model_name=base_model,
        adapter_dir=adapter_dir,
        load_in_4bit=load_in_4bit,
    )

    from tqdm import tqdm

    report_system = load_prompt_template("h6_report_system").strip()
    predictions: list[dict[str, Any]] = []
    cases = list(iter_report_eval_cases(data_dir, split=split, max_cases=max_cases))

    for case_id, examination_method, mr_findings, cot_1, cot_2 in tqdm(
        cases,
        desc="H6 report generation",
    ):
        user_prompt = render_prompt(
            load_prompt_template("h6_report_user"),
            serial_number=case_id,
            examination_method=examination_method,
            mr_findings=mr_findings,
            question="",
        )
        raw_output = generate_response(
            torch,
            model,
            tokenizer,
            user_prompt,
            system_prompt=report_system,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        similarity_2 = cot_reference_similarity(raw_output, cot_1, cot_2)
        predictions.append(
            {
                "case_id": case_id,
                "split": split,
                "examination_method": examination_method,
                "mr_findings": mr_findings,
                "gold_cot_1": cot_1,
                "gold_cot_2": cot_2,
                "prompt_type": "h6_report",
                "model_name": base_model,
                "adapter_dir": adapter_dir,
                "prompt": user_prompt,
                "raw_output": raw_output,
                "cot_similarity": similarity_2,
            }
        )

    return predictions


__all__ = [
    "run_h6_vqa_inference",
    "run_h6_report_inference",
    "save_predictions",
]
