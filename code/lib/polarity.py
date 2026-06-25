"""Question-type classification and polarity repair for structured CoT outputs."""

from __future__ import annotations

import re

from code.lib.config import (
    AMBIGUITY_MARKERS,
    NEGATED_QUESTION_MARKERS,
    PATHOLOGY_POSITIVE_MARKERS,
    POSITIVE_NORMALCY_MARKERS,
)
from code.lib.negation import requires_label_inversion

QUESTION_TYPES = (
    "pathology_exists",
    "normality_confirmed",
    "absence_confirmed",
    "morphology_normal",
    "morphology_abnormal",
    "unclear",
)

QUESTION_SUBTYPES = (
    "general_presence",
    "threshold_condition",
    "grade_condition",
    "continuity_condition",
    "surface_reach_or_extension",
    "severe_diagnosis",
    "normality_condition",
)

MEDICAL_STATUSES = ("normal", "abnormal", "not_mentioned", "unclear")

EVIDENCE_STRENGTHS = (
    "explicit_positive",
    "explicit_negative",
    "partial_or_indirect",
    "absent",
    "unclear",
)

THRESHOLD_SUBTYPES = frozenset(
    {
        "threshold_condition",
        "grade_condition",
        "surface_reach_or_extension",
        "severe_diagnosis",
    }
)

_PATHOLOGY_EXISTENCE_MARKERS = (
    "是否存在",
    "是否有",
    "是否出现",
    "能否看到",
    "是否可见",
    "是否见",
    "是否显示",
    "是否含有",
    "是否伴有",
    "是否考虑",
    "有没有",
    "is there",
    "does ",
    "can ",
    "present",
    "seen",
    "show",
    "have ",
)

_PATHOLOGY_VISIBILITY_MARKERS = (
    "是否较明显",
    "是否明显",
    "是否稍",
    "是否略",
    "是否轻度",
    "是否少量",
    "是否信号",
    "稍高信号",
    "高信号",
)

_MORPHOLOGY_ABNORMAL_MARKERS = (
    "是否异常",
    "是否损伤",
    "是否撕裂",
    "是否断裂",
    "是否增粗",
    "是否增厚",
    "是否水肿",
    "是否不规则",
    "是否不光整",
    "是否不光滑",
    "是否不连续",
    "abnormal",
    "damaged",
    "torn",
    "irregular",
    "injured",
)

_THRESHOLD_QUESTION_MARKERS = (
    "达关节面",
    "关节面边缘",
    "累及关节面",
    "达关节面边缘",
    "延伸至",
    "延伸到",
    "III度",
    "III 度",
    "三度",
    "Ⅰ度",
    "I度",
    "II度",
    "Ⅱ度",
    "全层",
    "完全撕裂",
    "complete tear",
    "full-thickness",
    "full thickness",
    "恶性",
    "malignant",
    "severe injury",
    "严重损伤",
    "连续性中断",
    "中断",
    "较前",
    "较明显",
    "增多",
    "减少",
    "加重",
    "减轻",
    "grade ",
    "grade-",
)

_COMPARISON_THRESHOLD_RE = re.compile(
    r"是否(?:较前|较明显|较多|较少|增多|减少|加重|减轻)"
    r"|较.{0,20}明显"
    r"|是否(?:仅为|仅(?:为)?)[^？?]{0,12}(?:级|度)"
    r"|是否(?:达|达到|超过|大于|小于|累及)"
    r"|[IⅠⅡⅢ1-3]\s*度"
    r"|(?:III|II|I)\s*度"
    r"|grade\s*[123]",
    re.IGNORECASE,
)

# Lexical locks: question surface form overrides model QUESTION_TYPE (Fix 1).
_LEXICAL_ABSENCE = re.compile(r"是否(?:未见|无|未发现|没有)(?!.*正常)")
_LEXICAL_NORMALITY = re.compile(r"是否(?:正常|清晰|尚可)(?!.*(?:异常|损伤|撕裂|增高|减低))")
_LEXICAL_MORPHOLOGY_NORMAL = re.compile(r"是否(?:光整|规则|完整|平整|均匀|对称|饱满|光滑|连续|完全正常)")
_LEXICAL_MORPHOLOGY_ABNORMAL = re.compile(r"是否(?:欠光整|不(?:光整|规则|完整|连续|光滑))")
_LEXICAL_PATHOLOGY_EXISTS = re.compile(
    r"是否(?:存在|有|出现|发现|累及)|是否有|是否存在|是否见(?![^\？?]{0,8}(?:未|无))"
)

_NEGATIVE_EVIDENCE_RE = re.compile(
    r"未见|未发现|正常|光整|清晰|尚可|无明显|未见异常|未见明确异常|未探及|无异常|无明确异常|完全正常"
)
_POSITIVE_EVIDENCE_RE = re.compile(
    r"信号(?:增高|减低|异常)|(?:稍|轻度)?高信号|长T2(?:WI)?(?:信号|高信号)?|片状(?:长)?T2"
    r"|T2WI(?:高信号|信号(?:增高|异常)?)|损伤|撕裂|积液|水肿|增厚|增粗|渗出|增生|内固定物|骨道"
    r"|骨性突起|欠光整|不规则|不连续|异常|破坏|侵蚀|狭窄|病变|溢出|受累|伪影"
)

_CONTINUITY_NORMality_MARKERS = (
    "连续性是否清晰",
    "是否连续",
    "continuity clear",
    "continuity is clear",
)

_STRUCTURED_FIELD_NAMES = (
    "CLINICAL_REASONING",
    "QUESTION_TYPE",
    "ORIGINAL_QUESTION_TYPE",
    "QUESTION_SUBTYPE",
    "QUESTION_CONDITION",
    "MEDICAL_STATUS",
    "FINDING_STATUS",
    "EVIDENCE_STRENGTH",
    "REPORT_EVIDENCE",
    "QUESTION_ANSWER",
    "QUESTION_ANSWER_TO_ORIGINAL_QUESTION",
    "ANSWER_RULE",
)

_FIELD_LINE = re.compile(
    r"^(?:<{0,1})(" + "|".join(_STRUCTURED_FIELD_NAMES) + r")(?:>{0,1}):\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_FIELD_TAG = re.compile(
    r"<(" + "|".join(_STRUCTURED_FIELD_NAMES) + r")>\s*(.*?)\s*</\1>",
    re.IGNORECASE | re.DOTALL,
)

# Model outputs often use hyphens / mixed case (e.g. <ORIGINAL-question_type>).
_LOOSE_FIELD_SPECS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "CLINICAL_REASONING",
        re.compile(
            r"(?is)"
            r"(?:<CLINICAL[_-]REASONING\s*>\s*(?P<v1>.*?)\s*</CLINICAL[_-]REASONING>"
            r"|^CLINICAL[_-]?REASONING\s*:\s*(?P<v2>.+)$)",
            re.MULTILINE,
        ),
    ),
    (
        "QUESTION_TYPE",
        re.compile(
            r"(?is)"
            r"(?:<ORIGINAL[_-]QUESTION[_-]TYPE\s*>\s*(?P<v1>.*?)\s*</[^>]+>"
            r"|<QUESTION[_-]TYPE\s*>\s*(?P<v2>.*?)\s*</[^>]+>"
            r"|^ORIGINAL[_-]?QUESTION[_-]?TYPE\s*:\s*(?P<v3>.+)$"
            r"|^QUESTION[_-]?TYPE\s*:\s*(?P<v4>.+)$)",
            re.MULTILINE,
        ),
    ),
    (
        "QUESTION_SUBTYPE",
        re.compile(
            r"(?is)"
            r"(?:<QUESTION[_-]SUBTYPE\s*>\s*(?P<v1>.*?)\s*</[^>]+>"
            r"|^QUESTION[_-]?SUBTYPE\s*:\s*(?P<v2>.+)$)",
            re.MULTILINE,
        ),
    ),
    (
        "MEDICAL_STATUS",
        re.compile(
            r"(?is)"
            r"(?:<MEDICAL[_-]STATUS\s*>\s*(?P<v1>.*?)\s*</MEDICAL[^>]*>"
            r"|^MEDICAL[_-]?STATUS\s*:\s*(?P<v2>.+)$)",
            re.MULTILINE,
        ),
    ),
    (
        "EVIDENCE_STRENGTH",
        re.compile(
            r"(?is)"
            r"(?:<EVIDENCE[_-]STRENGTH\s*>\s*(?P<v1>.*?)\s*</EVIDENCE[^>]*>"
            r"|^EVIDENCE[_-]?STRENGTH\s*:\s*(?P<v2>.+)$)",
            re.MULTILINE,
        ),
    ),
    (
        "REPORT_EVIDENCE",
        re.compile(
            r"(?is)"
            r"(?:<REPORT[_-]EVIDENCE\s*>\s*(?P<v1>.*?)\s*</REPORT[^>]*>"
            r"|^REPORT[_-]?EVIDENCE\s*:\s*(?P<v2>.+)$"
            r"|<REPORT_EVIDENCE>(?P<v3>.*?)</REPORT_EVIDENCE>)",
            re.MULTILINE,
        ),
    ),
)


def _first_loose_match(match: re.Match[str]) -> str | None:
    for name in match.groupdict():
        value = match.group(name)
        if value and value.strip():
            return value.strip()
    return None


def _extract_loose_fields(raw_output: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for key, pattern in _LOOSE_FIELD_SPECS:
        for match in pattern.finditer(raw_output):
            value = _first_loose_match(match)
            if value and key not in fields:
                fields[key] = value
    return fields


def _lexical_lock_question_type(question: str) -> str | None:
    """Force question type from surface wording before trusting model fields."""
    text = question.strip()
    if question_requires_threshold(text):
        return None

    if any(m in text for m in NEGATED_QUESTION_MARKERS) or _LEXICAL_ABSENCE.search(text):
        return "absence_confirmed"

    if any(m in text for m in _CONTINUITY_NORMality_MARKERS):
        return "normality_confirmed"

    if _LEXICAL_NORMALITY.search(text):
        return "normality_confirmed"

    if any(m in text for m in POSITIVE_NORMALCY_MARKERS) or _LEXICAL_MORPHOLOGY_NORMAL.search(text):
        return "morphology_normal"

    if _LEXICAL_MORPHOLOGY_ABNORMAL.search(text):
        return "morphology_abnormal"

    if _LEXICAL_PATHOLOGY_EXISTS.search(text) or "是否受累" in text:
        return "pathology_exists"

    if re.search(r"信号是否(?:增高|减低|异常)|是否(?:形态)?(?:增厚|增粗).*(?:信号)?(?:增高|异常)?", text):
        return "pathology_exists"

    return None


def infer_medical_status_from_evidence(evidence_text: str) -> str | None:
    """Infer MEDICAL_STATUS from REPORT_EVIDENCE when model omitted the field."""
    text = evidence_text.strip()
    if not text:
        return None

    neg = bool(_NEGATIVE_EVIDENCE_RE.search(text))
    pos = bool(_POSITIVE_EVIDENCE_RE.search(text))
    if neg and not pos:
        return "normal"
    if pos and not neg:
        return "abnormal"
    return None


def _ensure_medical_status(fields: dict[str, str]) -> str | None:
    """Fill missing/unclear MEDICAL_STATUS from REPORT_EVIDENCE. Returns repair tag if inferred."""
    current = fields.get("MEDICAL_STATUS")
    if current and current not in {"unclear", ""}:
        return None

    evidence = fields.get("REPORT_EVIDENCE", "")
    inferred = infer_medical_status_from_evidence(evidence)
    if inferred:
        fields["MEDICAL_STATUS"] = inferred
        return "extract_evidence_status"
    return None


def existence_like_question(question: str) -> bool:
    """True when question asks whether a finding/sign is present (pathology-existence style)."""
    text = question.strip()
    lower = text.lower()

    if requires_label_inversion(text):
        return False

    q_type = classify_question_type(question)
    if q_type in {"absence_confirmed", "normality_confirmed", "morphology_normal"}:
        return False

    if any(m in text or m in lower for m in _PATHOLOGY_EXISTENCE_MARKERS):
        return True
    if any(m in text for m in _PATHOLOGY_VISIBILITY_MARKERS):
        return True
    if any(m in text for m in _MORPHOLOGY_ABNORMAL_MARKERS):
        return True
    if question_requires_threshold(text):
        return True
    return False


def _resolve_question_type_for_decision(question: str, fields: dict[str, str]) -> str:
    locked = _lexical_lock_question_type(question)
    if locked:
        return locked

    q_type = fields.get("QUESTION_TYPE") or ""
    if q_type and q_type != "unclear":
        return q_type

    q_type = classify_question_type(question)
    if q_type != "unclear":
        return q_type

    if existence_like_question(question):
        return "pathology_exists"
    return "unclear"


def classify_question_type(question: str) -> str:
    """Heuristic question-type label from the original question text."""
    text = question.strip()
    lower = text.lower()

    if any(m in text for m in NEGATED_QUESTION_MARKERS) or re.search(
        r"\b(no obvious|no clear|without obvious|without clear|not seen|absent)\b",
        lower,
    ):
        return "absence_confirmed"

    if any(m in text for m in _CONTINUITY_NORMality_MARKERS) or re.search(
        r"continuity.{0,20}clear",
        lower,
    ):
        return "normality_confirmed"

    if any(m in text for m in POSITIVE_NORMALCY_MARKERS) or re.search(
        r"\b(smooth|intact|continuous|regular|unremarkable)\b",
        lower,
    ):
        return "morphology_normal"

    if any(m in text for m in _MORPHOLOGY_ABNORMAL_MARKERS):
        return "morphology_abnormal"

    if "是否正常" in text or re.search(r"\b(is|are)\s+.{0,60}\bnormal\b", lower):
        return "normality_confirmed"

    if "是否清晰" in text and not any(m in text for m in PATHOLOGY_POSITIVE_MARKERS):
        return "normality_confirmed"

    if any(m in text for m in ("是否达", "是否达到", "是否累及", "是否延伸至", "是否延伸到", "是否受累")):
        return "pathology_exists"

    if any(m in text or m in lower for m in _PATHOLOGY_EXISTENCE_MARKERS):
        return "pathology_exists"

    if any(m in text for m in _PATHOLOGY_VISIBILITY_MARKERS):
        return "pathology_exists"

    return "unclear"


def classify_question_subtype(question: str) -> str:
    """Finer subtype for threshold and continuity rules."""
    text = question.strip()
    lower = text.lower()
    q_type = classify_question_type(question)

    if q_type in {"normality_confirmed", "morphology_normal", "absence_confirmed"}:
        if any(m in text for m in _CONTINUITY_NORMality_MARKERS) or "连续性" in text:
            return "continuity_condition"
        return "normality_condition"

    if any(m in text or m in lower for m in ("恶性", "malignant")):
        return "severe_diagnosis"
    if any(m in text for m in ("III度", "III 度", "三度", "grade III", "grade 3")):
        return "grade_condition"
    if any(m in text for m in ("达关节面", "关节面边缘", "累及关节面", "articular surface")):
        return "surface_reach_or_extension"
    if question_requires_threshold(text):
        return "threshold_condition"
    return "general_presence"


def question_requires_threshold(question: str) -> bool:
    text = question.strip()
    lower = text.lower()
    if _COMPARISON_THRESHOLD_RE.search(text):
        return True
    return any(m in text or m in lower for m in _THRESHOLD_QUESTION_MARKERS)


def select_cot_prompt_variant(question: str) -> str:
    """Pick question-type-specific CoT extract template (CoT arm only)."""
    if question_requires_threshold(question) or classify_question_subtype(question) in THRESHOLD_SUBTYPES:
        return "cot_threshold"
    if requires_label_inversion(question):
        return "cot_negation"
    return "cot_pathology"


def decide_yes_no_from_extraction(question: str, fields: dict[str, str]) -> tuple[str | None, str | None]:
    """Compute gold-aligned Yes/No from extracted fields only (no model Yes/No)."""
    if not fields.get("MEDICAL_STATUS"):
        return None, None

    question_type = _resolve_question_type_for_decision(question, fields)
    subtype = fields.get("QUESTION_SUBTYPE") or classify_question_subtype(question)
    medical_status = fields["MEDICAL_STATUS"]
    strength = fields.get("EVIDENCE_STRENGTH", "")

    expected = expected_yes_no(
        question_type,
        medical_status,
        evidence_strength=strength or None,
        question_subtype=subtype,
        question=question,
    )
    if expected is not None:
        return expected, "extract_decide"

    if medical_status == "not_mentioned" and question_type == "pathology_exists":
        return "No", "extract_decide_not_mentioned"

    if medical_status in {"unclear", "not_mentioned"}:
        if subtype in THRESHOLD_SUBTYPES or question_requires_threshold(question):
            return "No", "extract_decide_conservative"
        return None, "extract_decide_unclear"

    if medical_status == "abnormal" and existence_like_question(question):
        return "Yes", "extract_decide_existence_fallback"

    if medical_status == "normal" and existence_like_question(question):
        return "No", "extract_decide_existence_fallback"

    return None, "extract_decide_unclear"


def finalize_cot_prediction(
    *,
    question: str,
    raw_output: str,
) -> tuple[str | None, str | None]:
    """CoT arm: extract fields from output, decide Yes/No in code."""
    fields = extract_structured_cot_fields(raw_output)
    status_tag = _ensure_medical_status(fields)
    pred, repair = decide_yes_no_from_extraction(question, fields)

    if pred in {"Yes", "No"}:
        thresholded, threshold_tag = apply_evidence_threshold_repair(question, pred, fields)
        if threshold_tag:
            return thresholded, threshold_tag
        if status_tag and repair == "extract_decide":
            return pred, status_tag
        return pred, repair

    # Legacy fallback: models that still emit FINAL_DIAGNOSIS
    from code.lib.parsing import extract_yes_no

    legacy = extract_yes_no(raw_output, prompt_type="cot")
    if legacy in {"Yes", "No"}:
        return legacy, "legacy_final_diagnosis"

    med = fields.get("MEDICAL_STATUS")
    if med in {"normal", "abnormal"} and existence_like_question(question):
        pred = "Yes" if med == "abnormal" else "No"
        return pred, "extract_status_fallback"

    return None, None


def should_route_to_direct(question: str) -> bool:
    """Hybrid router: simple pathology-existence questions → direct prompting."""
    text = question.strip()
    lower = text.lower()

    if requires_label_inversion(text):
        return False
    if question_requires_threshold(text):
        return False
    if any(marker in text or marker in lower for marker in AMBIGUITY_MARKERS):
        return False
    if any(marker in text for marker in NEGATED_QUESTION_MARKERS):
        return False
    if any(marker in text for marker in POSITIVE_NORMALCY_MARKERS):
        return False
    if classify_question_subtype(text) != "general_presence":
        return False

    has_existence = any(m in text or m in lower for m in _PATHOLOGY_EXISTENCE_MARKERS)
    if not has_existence:
        return False

    pathology_like = any(m in text or m in lower for m in PATHOLOGY_POSITIVE_MARKERS)
    return pathology_like or "是否存在" in text or "是否有" in text


def extract_structured_cot_fields(raw_output: str) -> dict[str, str]:
    """Parse structured CoT fields from model output."""
    fields: dict[str, str] = {}
    for match in _FIELD_TAG.finditer(raw_output):
        key = match.group(1).upper()
        value = match.group(2).strip()
        if value:
            fields[key] = value

    for match in _FIELD_LINE.finditer(raw_output):
        key = match.group(1).upper()
        value = match.group(2).strip()
        if value and key not in fields:
            fields[key] = value

    for key, value in _extract_loose_fields(raw_output).items():
        if value and key not in fields:
            fields[key] = value

    if "REPORT_EVIDENCE" not in fields:
        open_evidence = re.search(r"(?is)<REPORT[_-]?EVIDENCE\s*>\s*([^<]+)", raw_output)
        if open_evidence:
            fields["REPORT_EVIDENCE"] = open_evidence.group(1).strip().rstrip(".")

    if "MEDICAL_STATUS" not in fields:
        open_status = re.search(r"(?is)<MEDICAL[_-]?STATUS\s*>\s*([^<]+)", raw_output)
        if open_status:
            fields["MEDICAL_STATUS"] = open_status.group(1).strip()

    if "MEDICAL_STATUS" not in fields:
        underscore = re.search(
            r"(?is)_MEDICAL[_-]?STATUS[_:\s]+(?P<status>abnormal|normal|not_mentioned|unclear)",
            raw_output,
        )
        if underscore:
            fields["MEDICAL_STATUS"] = underscore.group("status")

    if "MEDICAL_STATUS" not in fields:
        quoted = re.search(
            r"(?is)/?MEDICAL[_-]?STATUS\s*\"(?P<status>abnormal|normal|not_mentioned|unclear)\"",
            raw_output,
        )
        if quoted:
            fields["MEDICAL_STATUS"] = quoted.group("status")

    for field_name, pattern in (
        ("REPORT_EVIDENCE", r"/?REPORT[_-]?EVIDENCE\s*\"(?P<v>[^\"]+)\""),
        ("QUESTION_TYPE", r"/?ORIGINAL[_-]?QUESTION[_-]?TYPE\s*\"(?P<v>[^\"]+)\""),
        ("QUESTION_SUBTYPE", r"/?QUESTION[_-]?SUBTYPE\s*\"(?P<v>[^\"]+)\""),
    ):
        if field_name not in fields:
            match = re.search(pattern, raw_output, re.IGNORECASE)
            if match:
                fields[field_name] = match.group("v").strip()

    if "FINDING_STATUS" in fields and "MEDICAL_STATUS" not in fields:
        status = fields["FINDING_STATUS"].lower()
        if status == "normal":
            fields["MEDICAL_STATUS"] = "normal"
        elif status == "abnormal":
            fields["MEDICAL_STATUS"] = "abnormal"
        else:
            fields["MEDICAL_STATUS"] = "unclear"

    q_type = fields.get("QUESTION_TYPE") or fields.get("ORIGINAL_QUESTION_TYPE")
    if q_type:
        fields["QUESTION_TYPE"] = _normalize_question_type(q_type)

    if fields.get("QUESTION_SUBTYPE"):
        fields["QUESTION_SUBTYPE"] = _normalize_question_subtype(fields["QUESTION_SUBTYPE"])

    med = fields.get("MEDICAL_STATUS")
    if med:
        fields["MEDICAL_STATUS"] = _normalize_medical_status(med)

    strength = fields.get("EVIDENCE_STRENGTH")
    if strength:
        fields["EVIDENCE_STRENGTH"] = _normalize_evidence_strength(strength)

    for answer_key in ("QUESTION_ANSWER_TO_ORIGINAL_QUESTION", "QUESTION_ANSWER"):
        if answer_key in fields:
            fields[answer_key] = _normalize_yes_no(fields[answer_key])

    return fields


def _normalize_question_type(value: str) -> str:
    stripped = value.strip()
    chinese = {
        "病理存在": "pathology_exists",
        "正常确认": "normality_confirmed",
        "缺席确认": "absence_confirmed",
        "形态正常": "morphology_normal",
        "形态异常": "morphology_abnormal",
    }
    if stripped in chinese:
        return chinese[stripped]

    token = re.sub(r"[^a-z_]", "", value.lower().replace("-", "_"))
    for q_type in QUESTION_TYPES:
        if token == q_type or token.startswith(q_type):
            return q_type
    aliases = {
        "pathology": "pathology_exists",
        "pathlogy": "pathology_exists",
        "normality": "normality_confirmed",
        "absence": "absence_confirmed",
        "morphologynormal": "morphology_normal",
        "morphologyabnormal": "morphology_abnormal",
    }
    return aliases.get(token, "unclear")


def _normalize_question_subtype(value: str) -> str:
    stripped = value.strip()
    chinese = {
        "一般存在": "general_presence",
        "一般存在情况": "general_presence",
        "阈值条件": "threshold_condition",
        "等级条件": "grade_condition",
    }
    if stripped in chinese:
        return chinese[stripped]

    token = re.sub(r"[^a-z_]", "", value.lower().replace("-", "_"))
    for subtype in QUESTION_SUBTYPES:
        if token == subtype or token.startswith(subtype):
            return subtype
    aliases = {
        "general": "general_presence",
        "threshold": "threshold_condition",
        "grade": "grade_condition",
        "continuity": "continuity_condition",
        "surfacereach": "surface_reach_or_extension",
        "surface": "surface_reach_or_extension",
        "severe": "severe_diagnosis",
        "normality": "normality_condition",
    }
    return aliases.get(token, "general_presence")


def _normalize_medical_status(value: str) -> str:
    stripped = value.strip()
    chinese = {
        "正常": "normal",
        "异常": "abnormal",
        "未提及": "not_mentioned",
        "不清楚": "unclear",
    }
    if stripped in chinese:
        return chinese[stripped]

    token = re.sub(r"[^a-z_]", "", value.lower().replace("-", "_"))
    for status in MEDICAL_STATUSES:
        if token == status or token.startswith(status):
            return status
    if "not" in token and "mention" in token:
        return "not_mentioned"
    return "unclear"


def _normalize_evidence_strength(value: str) -> str:
    token = re.sub(r"[^a-z_]", "", value.lower().replace("-", "_"))
    for strength in EVIDENCE_STRENGTHS:
        if token == strength or token.startswith(strength):
            return strength
    if "partial" in token or "indirect" in token or "weak" in token:
        return "partial_or_indirect"
    if "explicit" in token and "neg" in token:
        return "explicit_negative"
    if "explicit" in token and "pos" in token:
        return "explicit_positive"
    if "absent" in token or "notmentioned" in token:
        return "absent"
    return "unclear"


def _normalize_yes_no(value: str) -> str:
    match = re.search(r"\b(yes|no)\b", value, re.IGNORECASE)
    if match:
        return match.group(1).capitalize()
    return value.strip()


def expected_yes_no(
    question_type: str,
    medical_status: str,
    *,
    evidence_strength: str | None = None,
    question_subtype: str | None = None,
    question: str = "",
) -> str | None:
    """Deterministic answer from question type + medical status + evidence strength."""
    subtype = question_subtype or classify_question_subtype(question)
    strength = evidence_strength or "unclear"
    threshold_like = subtype in THRESHOLD_SUBTYPES or question_requires_threshold(question)

    if threshold_like and question_type == "pathology_exists":
        if strength == "explicit_positive":
            return "Yes" if medical_status == "abnormal" else "No"
        if strength in {"explicit_negative", "absent", "partial_or_indirect", "unclear"}:
            return "No"
        if medical_status in {"unclear", "not_mentioned"}:
            return "No"
        if medical_status == "abnormal" and strength != "explicit_positive":
            return "No"
        return "No"

    if medical_status in {"unclear", "not_mentioned"}:
        return None

    q = question_type
    m = medical_status

    if q == "pathology_exists":
        return "Yes" if m == "abnormal" else "No"
    if q in {"normality_confirmed", "morphology_normal", "absence_confirmed"}:
        return "Yes" if m == "normal" else "No"
    if q == "morphology_abnormal":
        return "Yes" if m == "abnormal" else "No"
    return None


def cot_has_explicit_positive_evidence(fields: dict[str, str], question: str) -> bool:
    """True when CoT structured fields justify overriding direct No with CoT Yes."""
    strength = fields.get("EVIDENCE_STRENGTH", "")
    subtype = fields.get("QUESTION_SUBTYPE") or classify_question_subtype(question)
    q_type = fields.get("QUESTION_TYPE") or classify_question_type(question)
    if q_type == "unclear":
        return False
    if strength != "explicit_positive":
        return False
    if subtype in THRESHOLD_SUBTYPES or question_requires_threshold(question):
        return bool(fields.get("QUESTION_CONDITION", "").strip())
    return True


def apply_evidence_threshold_repair(
    question: str,
    model_pred: str | None,
    fields: dict[str, str],
) -> tuple[str | None, str | None]:
    """Conservative repair for over-positive pathology on threshold questions."""
    if model_pred != "Yes":
        return model_pred, None

    subtype = fields.get("QUESTION_SUBTYPE") or classify_question_subtype(question)
    strength = fields.get("EVIDENCE_STRENGTH", "unclear")
    q_type = fields.get("QUESTION_TYPE") or classify_question_type(question)

    threshold_like = (
        subtype in THRESHOLD_SUBTYPES
        or question_requires_threshold(question)
        or (q_type == "pathology_exists" and subtype != "general_presence")
    )
    if not threshold_like:
        return model_pred, None

    if strength in {"partial_or_indirect", "absent", "unclear", "explicit_negative", ""}:
        return "No", "threshold_repair"
    if strength != "explicit_positive":
        return "No", "threshold_repair"
    return model_pred, None


def repair_from_structured_fields(
    *,
    question: str,
    model_pred: str | None,
    raw_output: str,
    question_reframed: bool,
) -> tuple[str | None, str | None]:
    """Apply rule-based repair using structured CoT fields."""
    fields = extract_structured_cot_fields(raw_output)
    decided, repair = decide_yes_no_from_extraction(question, fields)
    if decided in {"Yes", "No"}:
        thresholded, threshold_tag = apply_evidence_threshold_repair(question, decided, fields)
        if threshold_tag:
            return thresholded, threshold_tag
        return decided, repair
    return model_pred, repair


def resolve_disagreement(
    *,
    question: str,
    direct_pred: str | None,
    cot_pred: str | None,
    cot_raw_output: str,
    question_reframed: bool,
) -> tuple[str | None, str]:
    """Conservative hybrid resolver: direct No beats CoT Yes unless explicit evidence."""
    if direct_pred == cot_pred:
        return direct_pred, "agree"

    fields = extract_structured_cot_fields(cot_raw_output)
    q_type = fields.get("QUESTION_TYPE") or classify_question_type(question)
    strength = fields.get("EVIDENCE_STRENGTH", "")

    if direct_pred == "No" and cot_pred == "Yes":
        if cot_has_explicit_positive_evidence(fields, question):
            return "Yes", "cot_explicit_positive"
        return "No", "direct_no_conservative"

    if direct_pred == "Yes" and cot_pred == "No":
        polarity_sensitive = q_type in {
            "absence_confirmed",
            "normality_confirmed",
            "morphology_normal",
            "morphology_abnormal",
        } or question_reframed or question_requires_threshold(question)
        if polarity_sensitive and strength in {"explicit_negative", "absent", "partial_or_indirect"}:
            return "No", "cot_explicit_negative"
        repaired, _ = repair_from_structured_fields(
            question=question,
            model_pred=cot_pred,
            raw_output=cot_raw_output,
            question_reframed=question_reframed,
        )
        if repaired == "No" and q_type != "unclear":
            return "No", "cot_structured"
        return "Yes", "direct_yes_conservative"

    if direct_pred in {"Yes", "No"}:
        return direct_pred, "fallback_direct"
    return cot_pred, "fallback_cot"
