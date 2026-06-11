#!/usr/bin/env python3
"""QLoRA fine-tuning for H6 on KneeCoT structured CoT annotations."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

from code.lib.h6_config import (
    DEFAULT_H6_CHECKPOINTS_DIR,
    DEFAULT_H6_PROCESSED_DIR,
    H6_FT_BASE_MODEL,
    H6_GRADIENT_ACCUMULATION_STEPS,
    H6_LEARNING_RATE,
    H6_LOGGING_STEPS,
    H6_LORA_ALPHA,
    H6_LORA_DROPOUT,
    H6_LORA_R,
    H6_LORA_TARGET_MODULES,
    H6_MAX_SEQ_LENGTH,
    H6_PER_DEVICE_BATCH_SIZE,
    H6_SAVE_STEPS,
    H6_TRAIN_EPOCHS,
    H6_WARMUP_RATIO,
)
from code.lib.h6_dataset import load_sft_jsonl
from code.lib.run_utils import default_run_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train H6 QLoRA adapter.")
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=DEFAULT_H6_PROCESSED_DIR / "h6_train_sft.jsonl",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--model", default=H6_FT_BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=H6_TRAIN_EPOCHS)
    parser.add_argument("--max-seq-length", type=int, default=H6_MAX_SEQ_LENGTH)
    parser.add_argument("--learning-rate", type=float, default=H6_LEARNING_RATE)
    parser.add_argument("--batch-size", type=int, default=H6_PER_DEVICE_BATCH_SIZE)
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=H6_GRADIENT_ACCUMULATION_STEPS,
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _require_training_deps():
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            TrainingArguments,
        )
        from trl import SFTTrainer

        try:
            from trl import SFTConfig
        except ImportError:
            SFTConfig = None
    except ImportError as exc:
        raise ImportError(
            "H6 training requires peft, trl, and datasets. Install on a GPU worker:\n"
            "  pip install -r requirements.txt"
        ) from exc
    return (
        torch,
        Dataset,
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
        SFTTrainer,
        SFTConfig,
    )


def _format_example(tokenizer, record: dict) -> str:
    messages = record.get("messages")
    if not messages:
        messages = [
            {"role": "system", "content": record["system_prompt"]},
            {"role": "user", "content": record["user_prompt"]},
            {"role": "assistant", "content": record["assistant_response"]},
        ]
    return tokenizer.apply_chat_template(messages, tokenize=False)


def _amp_settings(torch) -> dict[str, bool]:
    """P100 (cc 6.x) cannot use bf16 AMP; fp16 AMP still hits bf16 grads with QLoRA+TRL."""
    if torch.cuda.is_available():
        major, _minor = torch.cuda.get_device_capability(0)
        if major < 8:
            return {"fp16": False, "bf16": False}
    return {"fp16": True, "bf16": False}


def _build_training_args(
    *,
    SFTConfig,
    TrainingArguments,
    output_dir: Path,
    args: argparse.Namespace,
    amp: dict[str, bool],
):
    common = dict(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=H6_WARMUP_RATIO,
        logging_steps=H6_LOGGING_STEPS,
        save_steps=H6_SAVE_STEPS,
        save_total_limit=2,
        fp16=amp["fp16"],
        bf16=amp["bf16"],
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
    )
    if SFTConfig is not None:
        config_kwargs = dict(common)
        sig = inspect.signature(SFTConfig.__init__)
        if "bf16" in sig.parameters:
            config_kwargs["bf16"] = amp["bf16"]
        if "fp16" in sig.parameters:
            config_kwargs["fp16"] = amp["fp16"]
        if "max_length" in sig.parameters:
            config_kwargs["max_length"] = args.max_seq_length
        elif "max_seq_length" in sig.parameters:
            config_kwargs["max_seq_length"] = args.max_seq_length
        return SFTConfig(**config_kwargs)
    return TrainingArguments(**common)


def _build_sft_trainer(
    *,
    SFTTrainer,
    SFTConfig,
    model,
    training_args,
    dataset,
    tokenizer,
    max_seq_length: int,
):
    if SFTConfig is not None:
        return SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            processing_class=tokenizer,
        )
    return SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
    )


def main() -> None:
    args = parse_args()
    if not args.train_jsonl.is_file():
        raise FileNotFoundError(
            f"Training JSONL not found: {args.train_jsonl}\n"
            "Run: python3 -m code.prepare_h6_data"
        )

    run_id = args.run_id or default_run_id()
    output_dir = args.output_dir or (DEFAULT_H6_CHECKPOINTS_DIR / run_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    (
        torch,
        Dataset,
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
        SFTTrainer,
        SFTConfig,
    ) = _require_training_deps()

    amp = _amp_settings(torch)
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        print(f"GPU: {name} (cc {cap[0]}.{cap[1]}) — fp16={amp['fp16']} bf16={amp['bf16']}")

    records = load_sft_jsonl(args.train_jsonl)
    if not records:
        raise ValueError(f"No training records found in {args.train_jsonl}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        dtype=torch.float16,
    )
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=H6_LORA_R,
        lora_alpha=H6_LORA_ALPHA,
        lora_dropout=H6_LORA_DROPOUT,
        target_modules=list(H6_LORA_TARGET_MODULES),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    if not amp["fp16"] and not amp["bf16"]:
        for param in model.parameters():
            if param.requires_grad:
                param.data = param.data.float()

    formatted_records = [{"text": _format_example(tokenizer, record)} for record in records]
    dataset = Dataset.from_list(formatted_records)

    training_args = _build_training_args(
        SFTConfig=SFTConfig,
        TrainingArguments=TrainingArguments,
        output_dir=output_dir,
        args=args,
        amp=amp,
    )

    trainer = _build_sft_trainer(
        SFTTrainer=SFTTrainer,
        SFTConfig=SFTConfig,
        model=model,
        training_args=training_args,
        dataset=dataset,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
    )
    trainer.train()
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    metadata = {
        "run_id": run_id,
        "base_model": args.model,
        "train_jsonl": str(args.train_jsonl),
        "output_dir": str(output_dir),
        "n_examples": len(records),
        "epochs": args.epochs,
        "max_seq_length": args.max_seq_length,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "lora_r": H6_LORA_R,
        "lora_alpha": H6_LORA_ALPHA,
        "fp16": amp["fp16"],
        "bf16": amp["bf16"],
    }
    (output_dir / "h6_train_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(f"Saved adapter to {output_dir}")


if __name__ == "__main__":
    main()
