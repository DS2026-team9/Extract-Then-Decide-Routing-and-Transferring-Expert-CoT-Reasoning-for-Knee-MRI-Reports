"""Run H5 inference (default: Qwen2.5-7B-Instruct; also supports OpenBioLLM)."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from code.lib.config import (
    COT_ASSISTANT_PREFILL,
    COT_CONSISTENCY_REPAIR,
    COT_POLARITY_REPAIR,
    COT_PREFER_ORIGINAL_ANSWER_FIELD,
    COT_REPETITION_PENALTY,
    COT_STOP_STRINGS,
    DEFAULT_MODEL,
    MAX_NEW_TOKENS_COT,
    MAX_NEW_TOKENS_COT_STAGE2,
    MAX_NEW_TOKENS_DIRECT,
)
from code.lib.data_loader import VQARow
from code.lib.negation import align_pred_with_finding_status, invert_yes_no, model_question_for_prompt
from code.lib.polarity import (
    apply_evidence_threshold_repair,
    classify_question_type,
    classify_question_subtype,
    expected_yes_no,
    extract_structured_cot_fields,
    repair_from_structured_fields,
    should_route_to_direct,
)
from code.lib.parsing import (
    extract_final_diagnosis,
    extract_reasoning_chain,
    extract_yes_no,
    normalize_model_output,
    resolve_reasoning_text,
)
from code.lib.predictions_io import save_predictions
from code.lib.prompts import load_prompt_template, render_prompt
from code.lib.reasoning_quality import reason_answer_contradiction
from code.lib.run_utils import default_run_id


def _require_torch():
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for inference. Install on a GPU compute node:\n"
            "  pip install -r requirements.txt"
        ) from exc
    return torch, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def _build_model_and_tokenizer(
    model_name: str,
    *,
    load_in_4bit: bool,
    device_map: str,
):
    torch, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig = _require_torch()

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": device_map,
    }
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.eval()
    return torch, model, tokenizer


def _eos_token_ids(tokenizer) -> list[int]:
    ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        ids.append(int(tokenizer.eos_token_id))
    extra_tokens = ["<|eot_id|>", "<|endoftext|>"]
    im_end = "<|" + "im_end" + "|>"
    extra_tokens.insert(1, im_end)
    for token in extra_tokens:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if isinstance(token_id, int) and token_id >= 0 and token_id not in ids:
            ids.append(token_id)
    return ids


def _llama3_instruct_prompt(user_prompt: str, *, system_prompt: str | None = None) -> str:
    begin = "<|" + "begin_of_text" + "|>"
    start = "<|" + "start_header_id" + "|>"
    end = "<|" + "end_header_id" + "|>"
    eot = "<|" + "eot_id" + "|>"
    parts = [begin]
    if system_prompt:
        parts.append(f"{start}system{end}\n\n{system_prompt}{eot}")
    parts.append(f"{start}user{end}\n\n{user_prompt}{eot}")
    parts.append(f"{start}assistant{end}\n\n")
    return "".join(parts)


def _format_chat_prompt(
    tokenizer,
    user_prompt: str,
    *,
    system_prompt: str | None = None,
) -> str:
    if getattr(tokenizer, "chat_template", None):
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return _llama3_instruct_prompt(user_prompt, system_prompt=system_prompt)


def _generate_from_formatted(
    torch,
    model,
    tokenizer,
    formatted: str,
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    stop_strings: list[str] | None = None,
    repetition_penalty: float = 1.0,
) -> str:
    inputs = tokenizer(formatted, return_tensors="pt")
    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": _eos_token_ids(tokenizer),
    }
    if repetition_penalty != 1.0:
        generate_kwargs["repetition_penalty"] = repetition_penalty
    if temperature > 0:
        generate_kwargs["temperature"] = temperature
        generate_kwargs["top_p"] = top_p
    if stop_strings:
        generate_kwargs["stop_strings"] = stop_strings
        generate_kwargs["tokenizer"] = tokenizer

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generate_kwargs)

    new_tokens = output_ids[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def generate_response(
    torch,
    model,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    system_prompt: str | None = None,
    assistant_prefill: str | None = None,
    stop_strings: list[str] | None = None,
    repetition_penalty: float = 1.0,
) -> str:
    formatted = _format_chat_prompt(tokenizer, prompt, system_prompt=system_prompt)
    if assistant_prefill:
        formatted += assistant_prefill

    decoded = _generate_from_formatted(
        torch,
        model,
        tokenizer,
        formatted,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        stop_strings=stop_strings,
        repetition_penalty=repetition_penalty,
    )

    if assistant_prefill and not decoded.lstrip().upper().startswith("<REASONING_CHAIN"):
        decoded = assistant_prefill + decoded
    return normalize_model_output(decoded, assistant_prefill=assistant_prefill or None)


def generate_cot_response(
    torch,
    model,
    tokenizer,
    prompt: str,
    *,
    system_prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> tuple[str, str]:
    """Two-stage CoT: reason first; if XML incomplete, force a short FINAL_DIAGNOSIS pass."""
    formatted = _format_chat_prompt(tokenizer, prompt, system_prompt=system_prompt)
    if COT_ASSISTANT_PREFILL:
        formatted += COT_ASSISTANT_PREFILL

    stage1 = _generate_from_formatted(
        torch,
        model,
        tokenizer,
        formatted,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        stop_strings=COT_STOP_STRINGS,
        repetition_penalty=COT_REPETITION_PENALTY,
    )

    if COT_ASSISTANT_PREFILL and not stage1.lstrip().upper().startswith("<REASONING_CHAIN"):
        stage1 = COT_ASSISTANT_PREFILL + stage1

    stage1_clean = normalize_model_output(stage1, assistant_prefill=COT_ASSISTANT_PREFILL or None)
    if extract_yes_no(stage1_clean, prompt_type="cot"):
        return stage1_clean, "single_pass"

    if "</REASONING_CHAIN>" not in stage1_clean.upper():
        closure = stage1_clean.rstrip() + "\n</REASONING_CHAIN>\n<FINAL_DIAGNOSIS>"
    else:
        closure = stage1_clean.rstrip() + "\n<FINAL_DIAGNOSIS>"

    stage2_prefix = formatted + closure
    stage2 = _generate_from_formatted(
        torch,
        model,
        tokenizer,
        stage2_prefix,
        max_new_tokens=MAX_NEW_TOKENS_COT_STAGE2,
        temperature=temperature,
        top_p=top_p,
        stop_strings=["</FINAL_DIAGNOSIS>", "\n"],
        repetition_penalty=1.0,
    )

    if "</REASONING_CHAIN>" not in stage1_clean.upper():
        full = stage1_clean.rstrip() + "\n</REASONING_CHAIN>\n<FINAL_DIAGNOSIS>" + stage2
    else:
        full = stage1_clean.rstrip() + "\n<FINAL_DIAGNOSIS>" + stage2

    if not full.upper().endswith("</FINAL_DIAGNOSIS>") and "</FINAL_DIAGNOSIS>" not in stage2:
        full = full.rstrip() + "</FINAL_DIAGNOSIS>"

    return normalize_model_output(full, assistant_prefill=COT_ASSISTANT_PREFILL or None), "two_stage"


def _finalize_prediction(
    *,
    question: str,
    model_question: str,
    raw_output: str,
    prompt_type: str,
    question_reframed: bool,
) -> tuple[str | None, str | None]:
    """Map model output to gold-aligned Yes/No; polarity repair for structured CoT."""
    repair: str | None = None
    fields = extract_structured_cot_fields(raw_output) if prompt_type == "cot" else {}
    model_pred = extract_yes_no(raw_output, prompt_type=prompt_type)

    if prompt_type == "cot" and COT_PREFER_ORIGINAL_ANSWER_FIELD:
        original_answer = fields.get("QUESTION_ANSWER_TO_ORIGINAL_QUESTION")
        if original_answer in {"Yes", "No"}:
            model_pred = original_answer
            repair = "original_answer_field"
            thresholded, threshold_tag = apply_evidence_threshold_repair(question, model_pred, fields)
            if threshold_tag:
                return thresholded, threshold_tag
            if COT_POLARITY_REPAIR:
                q_type = fields.get("QUESTION_TYPE") or classify_question_type(question)
                subtype = fields.get("QUESTION_SUBTYPE") or classify_question_subtype(question)
                med = fields.get("MEDICAL_STATUS", "")
                strength = fields.get("EVIDENCE_STRENGTH", "")
                expected = (
                    expected_yes_no(
                        q_type,
                        med,
                        evidence_strength=strength or None,
                        question_subtype=subtype,
                        question=question,
                    )
                    if med
                    else None
                )
                if expected and expected != model_pred:
                    model_pred = expected
                    repair = "structured_field_repair"
            return model_pred, repair

    if prompt_type == "cot" and COT_CONSISTENCY_REPAIR and model_pred:
        check_question = model_question if question_reframed else question
        stub = {"question": check_question, "raw_output": raw_output}
        reasoning = resolve_reasoning_text(stub)
        if reasoning and reason_answer_contradiction(check_question, reasoning, model_pred):
            flipped = invert_yes_no(model_pred)
            if flipped:
                model_pred = flipped
                repair = "consistency_repair"

    if prompt_type == "cot" and model_pred and question_reframed:
        aligned = align_pred_with_finding_status(model_pred, raw_output)
        if aligned != model_pred:
            model_pred = aligned
            repair = repair or "finding_status_repair"

    if question_reframed and model_pred:
        model_pred = invert_yes_no(model_pred)

    if prompt_type == "cot" and COT_POLARITY_REPAIR and model_pred:
        repaired, tag = repair_from_structured_fields(
            question=question,
            model_pred=model_pred,
            raw_output=raw_output,
            question_reframed=question_reframed,
        )
        if tag and repaired:
            model_pred = repaired
            repair = repair or tag

    return model_pred, repair


def run_inference(
    rows: list[VQARow],
    *,
    prompt_type: str,
    model_name: str = DEFAULT_MODEL,
    load_in_4bit: bool = True,
    device_map: str = "auto",
    max_new_tokens: int | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    limit: int | None = None,
    routing: str | None = None,
) -> list[dict[str, Any]]:
    template_direct = load_prompt_template("direct")
    template_cot = load_prompt_template("cot")
    system_prompt = load_prompt_template("cot_system").strip()
    if max_new_tokens is None:
        max_new_tokens = MAX_NEW_TOKENS_COT if prompt_type in {"cot", "hybrid"} else MAX_NEW_TOKENS_DIRECT

    torch, model, tokenizer = _build_model_and_tokenizer(
        model_name,
        load_in_4bit=load_in_4bit,
        device_map=device_map,
    )

    from tqdm import tqdm

    selected = rows[:limit] if limit is not None else rows
    predictions: list[dict[str, Any]] = []

    for row in tqdm(selected, desc=f"H5 inference ({prompt_type})"):
        model_question, question_reframed, question_block, original_question = model_question_for_prompt(
            row.question
        )

        if prompt_type == "hybrid" or routing == "hybrid":
            effective_type = "direct" if should_route_to_direct(row.question) else "cot"
        else:
            effective_type = prompt_type

        template = template_direct if effective_type == "direct" else template_cot

        if effective_type == "direct":
            negation_note = ""
            if question_reframed:
                negation_note = (
                    "Note: The question below is phrased in standard form (asking whether a finding IS present). "
                    "Answer Yes if the condition IS present in the MR findings; No if it is NOT present.\n\n"
                )
            prompt = render_prompt(
                template,
                serial_number=row.case_id,
                examination_method=row.examination_method,
                mr_findings=row.mr_findings,
                question=model_question,
                negation_note=negation_note,
            )
            token_limit = MAX_NEW_TOKENS_DIRECT
        else:
            prompt = render_prompt(
                template,
                serial_number=row.case_id,
                examination_method=row.examination_method,
                mr_findings=row.mr_findings,
                question=original_question,
                question_block=question_block,
            )
            token_limit = max_new_tokens

        cot_generation_mode = None
        if effective_type == "cot":
            raw_output, cot_generation_mode = generate_cot_response(
                torch,
                model,
                tokenizer,
                prompt,
                system_prompt=system_prompt,
                max_new_tokens=token_limit,
                temperature=temperature,
                top_p=top_p,
            )
        else:
            raw_output = generate_response(
                torch,
                model,
                tokenizer,
                prompt,
                max_new_tokens=token_limit,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=COT_REPETITION_PENALTY,
            )

        pred_yes_no, pred_repair = _finalize_prediction(
            question=row.question,
            model_question=model_question,
            raw_output=raw_output,
            prompt_type=effective_type,
            question_reframed=question_reframed,
        )

        structured_fields = extract_structured_cot_fields(raw_output) if effective_type == "cot" else {}

        record: dict[str, Any] = {
            **asdict(row),
            "prompt_type": prompt_type if prompt_type != "hybrid" else effective_type,
            "routing_mode": prompt_type if prompt_type == "hybrid" else routing,
            "routed_to": effective_type if prompt_type == "hybrid" or routing == "hybrid" else None,
            "question_type_heuristic": classify_question_type(row.question),
            "question_subtype_heuristic": classify_question_subtype(row.question),
            "model_name": model_name,
            "prompt": prompt,
            "original_question": original_question,
            "model_question": model_question,
            "question_reframed": question_reframed,
            "raw_output": raw_output,
            "reasoning_chain": extract_reasoning_chain(raw_output),
            "final_diagnosis": extract_final_diagnosis(raw_output),
            "pred_yes_no": pred_yes_no,
        }
        if structured_fields:
            record["cot_structured_fields"] = structured_fields
        if cot_generation_mode:
            record["cot_generation_mode"] = cot_generation_mode
        if pred_repair:
            record["pred_repair"] = pred_repair
        predictions.append(record)

    return predictions


__all__ = ["default_run_id", "generate_response", "generate_cot_response", "run_inference", "save_predictions"]
