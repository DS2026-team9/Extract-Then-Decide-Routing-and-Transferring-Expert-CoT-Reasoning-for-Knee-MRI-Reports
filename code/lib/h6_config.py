"""H6 fine-tuning experiment defaults (scoped to teaching P100 budget)."""

from pathlib import Path

from code.lib.config import (
    DEFAULT_DATA_DIR,
    DEFAULT_MODEL,
    OPENBIOLLM_MODEL,
    REPO_ROOT,
)

DEFAULT_H6_PROCESSED_DIR = REPO_ROOT / "data" / "processed" / "h6"
DEFAULT_H6_RESULTS_DIR = REPO_ROOT / "results" / "h6"
DEFAULT_H6_CHECKPOINTS_DIR = REPO_ROOT / "checkpoints" / "h6"

# Fine-tune this model (same family as H5 for a clean prompting vs SFT comparison).
H6_FT_BASE_MODEL = DEFAULT_MODEL

# Few-shot baseline: slightly larger medical-domain model, no adapter.
H6_FEWSHOT_BASE_MODEL = OPENBIOLLM_MODEL

# QLoRA — full fine-tuning does not fit on 16 GB P100 with 7B+ models.
H6_LORA_R = 16
H6_LORA_ALPHA = 32
H6_LORA_DROPOUT = 0.05
H6_LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")

H6_MAX_SEQ_LENGTH = 2048
H6_TRAIN_EPOCHS = 2
H6_LEARNING_RATE = 2e-4
H6_PER_DEVICE_BATCH_SIZE = 1
H6_GRADIENT_ACCUMULATION_STEPS = 8
H6_WARMUP_RATIO = 0.03
H6_LOGGING_STEPS = 20
H6_SAVE_STEPS = 200

# Default training subset — ~5k mixed examples ≈ 6–10 h on one P100.
H6_MAX_REPORT_CASES = 2000
H6_MAX_VQA_EXAMPLES = 3000
H6_FEWSHOT_EXAMPLE_CASES = 2

H6_MAX_NEW_TOKENS_VQA = 256
H6_MAX_NEW_TOKENS_REPORT = 1024

DEFAULT_DATA_DIR_H6 = DEFAULT_DATA_DIR
