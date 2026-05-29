from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = REPO_ROOT / "code"
PROMPTS_DIR = CODE_ROOT / "prompts"
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "kneecot"
DEFAULT_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "h5"

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
OPENBIOLLM_MODEL = "aaditya/Llama3-OpenBioLLM-8B"

MAX_NEW_TOKENS_DIRECT = 128
MAX_NEW_TOKENS_COT = 300
MAX_NEW_TOKENS_COT_STAGE2 = 8
COT_REPETITION_PENALTY = 1.15

# Full format lives in cot.txt; no assistant prefill (avoids long numbered-list drift).
COT_ASSISTANT_PREFILL = ""

COT_STOP_STRINGS = [
    "</FINAL_DIAGNOSIS>",
    "Treatment",
    "References",
    "Note:",
]

TASK_LABEL_FIELDS = [
    "Meniscus Injury",
    "Ligament Injury",
    "Osteochondral Lesion",
    "Patellofemoral Joint Lesion",
    "Joint Effusion",
    "Cystic Lesion",
]

TASK_LABEL_FIELDS_ZH = [
    "半月板损伤",
    "韧带损伤",
    "骨软骨病变",
    "髌股关节病变",
    "关节积液",
    "囊性病变",
]

AMBIGUITY_MARKERS = [
    "possible",
    "suspected",
    "suggestive",
    "mild",
    "subtle",
    "questionable",
    "unclear",
    "limited",
    "partial",
    "degenerative",
    "not well evaluated",
    # Chinese variants in KneeCoT JSON
    "可能",
    "疑似",
    "可疑",
    "轻度",
    "少许",
    "稍",
    "不明确",
    "不清",
    "部分",
    "退行性",
]
