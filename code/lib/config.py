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
MAX_NEW_TOKENS_COT = 400
MAX_NEW_TOKENS_COT_STAGE2 = 8
COT_REPETITION_PENALTY = 1.15
COT_CONSISTENCY_REPAIR = False
COT_POLARITY_REPAIR = True
COT_PREFER_ORIGINAL_ANSWER_FIELD = False
COT_EXTRACT_THEN_DECIDE = True

# Full format lives in cot.txt; no assistant prefill (avoids long numbered-list drift).
COT_ASSISTANT_PREFILL = ""

COT_STOP_STRINGS = [
    "</FINAL_DIAGNOSIS>",
    "Treatment",
    "References",
    "Note:",
]

# Anatomy groups for reasoning-quality checks (English + Chinese synonyms).
ANATOMY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "acl": ("acl", "anterior cruciate ligament", "前交叉韧带"),
    "pcl": ("pcl", "posterior cruciate ligament", "后交叉韧带"),
    "mcl": ("mcl", "medial collateral ligament", "内侧副韧带"),
    "lcl": ("lcl", "lateral collateral ligament", "外侧副韧带"),
    "medial_meniscus": ("medial meniscus", "内侧半月板"),
    "lateral_meniscus": ("lateral meniscus", "外侧半月板"),
    "meniscus": ("meniscus", "menisci", "半月板"),
    "cartilage": ("cartilage", "osteochondral", "软骨", "骨软骨"),
    "patella": ("patella", "patellofemoral", "髌骨", "髌股", "髌下"),
    "effusion": ("effusion", "joint fluid", "积液", "关节积液"),
    "bone": ("bone", "femur", "tibia", "股骨", "胫骨", "骨质", "髁"),
    "cyst": ("cyst", "囊肿", "囊性"),
    "muscle": ("muscle", "tendon", "肌肉", "肌腱", "肌间隙"),
    "synovium": ("synovium", "synovial", "滑膜"),
}

NEGATED_QUESTION_MARKERS = (
    "是否未见",
    "是否正常",
    "是否完整",
    "是否没有",
    "未见明显",
    "未见明确",
    "unremarkable",
    "without abnormality",
    "no obvious abnorm",
    "no clear abnorm",
    "intact with no",
)

# Yes in KneeCoT = structure is normal/intact/smooth; model gets reframed + inverted label.
POSITIVE_NORMALCY_MARKERS = (
    "是否光整",
    "是否光滑",
    "是否连续",
    "是否整齐",
)

PATHOLOGY_POSITIVE_MARKERS = (
    "injury",
    "tear",
    "rupture",
    "abnormal",
    "increased signal",
    "effusion",
    "damage",
    " lesion",
    "swelling",
    "discontinuity",
    "损伤",
    "撕裂",
    "异常",
    "高信号",
    "积液",
    "断裂",
    "增粗",
    "模糊",
    "病变",
)

PATHOLOGY_NEGATIVE_MARKERS = (
    "intact",
    "normal",
    "unremarkable",
    "no tear",
    "no injury",
    "no abnorm",
    "未见",
    "正常",
    "完整",
    "连续",
    "未明确异常",
    "未见明显",
    "未见明确",
    "无异常",
)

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
