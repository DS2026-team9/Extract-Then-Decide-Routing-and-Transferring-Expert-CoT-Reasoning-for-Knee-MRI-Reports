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
    "有没有",
    "is there",
    "does ",
    "can ",
    "present",
    "seen",
    "show",
    "have ",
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
)

_CONTINUITY_NORMality_MARKERS = (
    "连续性是否清晰",
    "是否连续",
    "continuity clear",
    "continuity is clear",
)

_STRUCTURED_FIELD_NAMES = (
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

    if any(m in text for m in ("是否达", "是否达到", "是否累及", "是否延伸至", "是否延伸到")):
        return "pathology_exists"

    if any(m in text or m in lower for m in _PATHOLOGY_EXISTENCE_MARKERS):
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
    return any(m in text or m in lower for m in _THRESHOLD_QUESTION_MARKERS)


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
    token = re.sub(r"[^a-z_]", "", value.lower().replace("-", "_"))
    for q_type in QUESTION_TYPES:
        if token == q_type or token.startswith(q_type):
            return q_type
    aliases = {
        "pathology": "pathology_exists",
        "normality": "normality_confirmed",
        "absence": "absence_confirmed",
        "morphologynormal": "morphology_normal",
        "morphologyabnormal": "morphology_abnormal",
    }
    return aliases.get(token, "unclear")


def _normalize_question_subtype(value: str) -> str:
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
    repair: str | None = None

    question_type = fields.get("QUESTION_TYPE") or classify_question_type(question)
    subtype = fields.get("QUESTION_SUBTYPE") or classify_question_subtype(question)
    medical_status = fields.get("MEDICAL_STATUS", "")
    strength = fields.get("EVIDENCE_STRENGTH", "")

    original_answer = fields.get("QUESTION_ANSWER_TO_ORIGINAL_QUESTION")
    if original_answer in {"Yes", "No"}:
        model_pred = original_answer
        repair = "original_answer_field"

    thresholded, threshold_tag = apply_evidence_threshold_repair(question, model_pred, fields)
    if threshold_tag:
        return thresholded, threshold_tag

    expected = expected_yes_no(
        question_type,
        medical_status,
        evidence_strength=strength or None,
        question_subtype=subtype,
        question=question,
    )
    if expected is not None and model_pred and model_pred != expected:
        return expected, "structured_field_repair"
    if expected is not None and model_pred is None:
        return expected, "structured_field_repair"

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
