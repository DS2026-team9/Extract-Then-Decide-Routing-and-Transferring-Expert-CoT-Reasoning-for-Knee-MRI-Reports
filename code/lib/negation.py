"""Detect and reframe KneeCoT yes/no questions that need label inversion."""

from __future__ import annotations

import re

from code.lib.config import NEGATED_QUESTION_MARKERS, POSITIVE_NORMALCY_MARKERS

# Rewrite to standard "pathology present?" form; invert model Yes/No back to KneeCoT labels.
_REFRAME_INVERT_RULES: tuple[tuple[str, str], ...] = (
    # Double negation / absence phrasing
    ("是否未见", "是否存在"),
    ("是否未有", "是否存在"),
    ("是否没有", "是否存在"),
    ("是否正常", "是否异常"),
    # Intact / smooth / continuity phrasing (Yes in KneeCoT = normal → ask about abnormality)
    ("是否光整", "是否不光整"),
    ("是否完整", "是否存在不连续"),
    ("是否连续", "是否存在不连续"),
    ("是否光滑", "是否不光滑"),
)

_EN_UNREMARKABLE = re.compile(
    r"\b(is|are)\b(.{0,80}?)\bunremarkable\b",
    re.IGNORECASE,
)
_EN_INTACT = re.compile(
    r"\b(is|are)\b(.{0,80}?)\bintact\b",
    re.IGNORECASE,
)
_EN_SMOOTH = re.compile(
    r"\b(is|are)\b(.{0,80}?)\bsmooth\b",
    re.IGNORECASE,
)
_EN_NO_OBVIOUS = re.compile(
    r"\b(no obvious|no clear|without obvious|without clear)\b",
    re.IGNORECASE,
)

_FINDING_STATUS = re.compile(
    r"FINDING_STATUS:\s*(normal|abnormal|unclear)\b",
    re.IGNORECASE,
)


def is_negated_question(question: str) -> bool:
    """Legacy name: questions using negation or inverted label logic."""
    return requires_label_inversion(question)


def requires_label_inversion(question: str) -> bool:
    text = question.strip()
    lower = text.lower()
    if any(marker.lower() in lower or marker in text for marker in NEGATED_QUESTION_MARKERS):
        return True
    if any(marker in text for marker in POSITIVE_NORMALCY_MARKERS):
        return True
    if _EN_UNREMARKABLE.search(text) or _EN_NO_OBVIOUS.search(text):
        return True
    if _EN_INTACT.search(text) or _EN_SMOOTH.search(text):
        return True
    return any(source in text for source, _ in _REFRAME_INVERT_RULES)


def reframe_question(question: str) -> tuple[str, bool]:
    """Return model-facing question text and whether the answer must be inverted."""
    if not requires_label_inversion(question):
        return question, False

    reframed = question
    for source, target in _REFRAME_INVERT_RULES:
        if source in reframed:
            reframed = reframed.replace(source, target)

    if reframed != question:
        return reframed, True

    hint = (
        f"{question}\n"
        "[Answer using standard wording: Yes = the condition asked about IS present; "
        "No = it is NOT present.]"
    )
    return hint, True


# Backwards-compatible alias
reframe_negated_question = reframe_question


def extract_finding_status(text: str) -> str | None:
    match = _FINDING_STATUS.search(text)
    if not match:
        return None
    return match.group(1).lower()


def align_pred_with_finding_status(model_pred: str | None, raw_output: str) -> str | None:
    """If FINDING_STATUS contradicts model_pred on a reframed question, fix model_pred."""
    if not model_pred:
        return model_pred
    status = extract_finding_status(raw_output)
    if status == "normal" and model_pred == "Yes":
        return "No"
    if status == "abnormal" and model_pred == "No":
        return "Yes"
    return model_pred


def invert_yes_no(answer: str | None) -> str | None:
    if answer == "Yes":
        return "No"
    if answer == "No":
        return "Yes"
    return None


def model_question_for_prompt(question: str) -> tuple[str, bool, str, str]:
    """Return normalized question, reframed flag, prompt block, and original question."""
    original = question.strip()
    normalized, reframed = reframe_question(original)

    if reframed:
        question_block = (
            f"Original question:\n{original}\n\n"
            f"Normalized medical question (for reasoning only):\n{normalized}\n\n"
            "Important: QUESTION_ANSWER_TO_ORIGINAL_QUESTION and FINAL_DIAGNOSIS must answer "
            "the ORIGINAL question above, not the normalized question.\n"
        )
    else:
        question_block = f"Original question:\n{original}\n"

    return normalized, reframed, question_block, original


def model_question_for_prompt_legacy(question: str) -> tuple[str, bool, str]:
    """Backwards-compatible wrapper."""
    normalized, reframed, question_block, _ = model_question_for_prompt(question)
    note = question_block if reframed else ""
    return normalized, reframed, note
