"""Extract structured predictions from model outputs."""

from __future__ import annotations

import re
from typing import Any

from code.lib.data_loader import parse_yes_no

REASONING_PATTERN = re.compile(
    r"<REASONING_CHAIN>(.*?)</REASONING_CHAIN>",
    re.IGNORECASE | re.DOTALL,
)
FINAL_DIAGNOSIS_PATTERN = re.compile(
    r"<\s*FINAL[\s_]?DIAGNOSIS\s*>\s*(.*?)(?:<\s*/\s*FINAL[\s_]?DIAGNOSIS\s*>|$)",
    re.IGNORECASE | re.DOTALL,
)
FINAL_DIAGNOSIS_SPLIT = re.compile(r"<\s*FINAL[\s_]?DIAGNOSIS", re.IGNORECASE)
YES_NO_PATTERN = re.compile(r"\b(yes|no)\b", re.IGNORECASE)
H6_VQA_PREFIX = re.compile(
    r"^(Yes|No|是|否)(?:[。.\s:：]|$)",
    re.IGNORECASE,
)
H6_REASONING_ANSWER = re.compile(
    r"(?is)^(?:reasoning\s*:\s*)?(.*?)(?:\n\s*)?answer\s*:\s*(?:yes|no|是|否)\s*$"
)

_ECHO_PREFIXES = (
    "Case ID:",
    "Examination Method:",
    "Examination:",
    "MR Findings:",
    "Findings:",
    "Question:",
    "Report [",
    "You are a biomedical",
    "You are an expert",
    "Answer the question",
    "Answer the clinical",
)


def extract_reasoning_chain(text: str) -> str | None:
    match = REASONING_PATTERN.search(text)
    if match:
        body = match.group(1).strip()
        if body:
            return body

    # Models often omit <REASONING_CHAIN> but still emit OBSERVATION/RELEVANCE/CONCLUSION.
    parts = FINAL_DIAGNOSIS_SPLIT.split(text, maxsplit=1)
    if len(parts) > 1:
        body = parts[0].strip()
        body = re.sub(r"</REASONING_CHAIN>\s*$", "", body, flags=re.IGNORECASE).strip()
        if "OBSERVATION:" in body.upper() or body.upper().startswith("OBSERVATION:"):
            return body or None
    return None


def extract_final_diagnosis(text: str) -> str | None:
    matches = list(FINAL_DIAGNOSIS_PATTERN.finditer(text))
    if not matches:
        return None
    body = matches[-1].group(1).strip()
    return body or None


def normalize_model_output(text: str, *, assistant_prefill: str | None = None) -> str:
    stripped = text.strip()

    # If the model echoed the prompt before the XML, cut to the first tag.
    for marker in (
        "<REASONING_CHAIN>",
        "<reasoning_chain>",
        "<FINAL_DIAGNOSIS>",
        "<final_diagnosis>",
        "<FINAL DIAGNOSIS>",
    ):
        idx = stripped.find(marker)
        if idx > 0 and any(stripped[:idx].lstrip().startswith(p) for p in _ECHO_PREFIXES):
            stripped = stripped[idx:].strip()
            break

    # Keep the prefilled opening tag so <REASONING_CHAIN> extraction works downstream.
    if assistant_prefill and not stripped.upper().startswith(
        ("<REASONING_CHAIN", assistant_prefill.upper())
    ):
        stripped = assistant_prefill + stripped

    if any(stripped.startswith(prefix) for prefix in _ECHO_PREFIXES):
        for marker in ("<REASONING_CHAIN>", "<FINAL_DIAGNOSIS>", "<FINAL DIAGNOSIS>", "OBSERVATION:"):
            idx = stripped.find(marker)
            if idx >= 0:
                return stripped[idx:].strip()
        return ""

    return stripped


def extract_h6_reasoning_text(text: str) -> str | None:
    """Best-effort reasoning text from H6 VQA outputs (no XML tags)."""
    normalized = normalize_model_output(text).strip()
    if not normalized:
        return None

    match = H6_REASONING_ANSWER.match(normalized)
    if match:
        body = match.group(1).strip()
        if body:
            return body

    prefix = H6_VQA_PREFIX.match(normalized)
    if prefix:
        body = normalized[prefix.end() :].strip()
        return body or None

    parts = re.split(r"(?im)\n\s*answer\s*:\s*(?:yes|no|是|否)\s*$", normalized, maxsplit=1)
    if len(parts) > 1:
        body = parts[0].strip()
        body = re.sub(r"(?is)^reasoning\s*:\s*", "", body).strip()
        return body or None

    return normalized


def resolve_reasoning_text(record: dict[str, Any] | str) -> str | None:
    """Return best-effort reasoning text from a prediction row or raw string."""
    if isinstance(record, str):
        reasoning = extract_reasoning_chain(normalize_model_output(record))
        return reasoning or extract_h6_reasoning_text(record)

    existing = record.get("reasoning_chain")
    if isinstance(existing, str) and existing.strip():
        return existing.strip()

    raw = record.get("raw_output")
    if isinstance(raw, str) and raw.strip():
        normalized = normalize_model_output(raw)
        reasoning = extract_reasoning_chain(normalized)
        if reasoning:
            return reasoning
        if str(record.get("prompt_type", "")).startswith("h6_"):
            return extract_h6_reasoning_text(raw)
    return None


def extract_yes_no(text: str, *, prompt_type: str) -> str | None:
    normalized = normalize_model_output(text)
    if not normalized:
        return None

    if prompt_type == "cot":
        final = extract_final_diagnosis(normalized)
        if final:
            parsed = _yes_no_from_span(final)
            if parsed:
                return parsed

        reasoning = extract_reasoning_chain(normalized)
        if reasoning:
            parsed = _yes_no_from_span(reasoning)
            if parsed:
                return parsed

        if re.search(r"FINAL[\s_]?DIAGNOSIS", normalized, re.I) or "<REASONING_CHAIN>" in normalized.upper():
            return _yes_no_from_span(normalized)
        return None

    return _yes_no_from_span(normalized)


def _yes_no_from_span(text: str) -> str | None:
    parsed = parse_yes_no(text)
    if parsed:
        return parsed

    match = YES_NO_PATTERN.search(text)
    if match:
        return match.group(1).capitalize()
    return None


def parse_h6_vqa_answer(text: str) -> str | None:
    """Parse H6 fine-tuned / few-shot answers (leading Yes/No in KneeCoT gold format)."""
    normalized = normalize_model_output(text).strip()
    if not normalized:
        return None

    match = H6_VQA_PREFIX.match(normalized)
    if match:
        token = match.group(1)
        return "Yes" if token.lower() in {"yes", "是"} else "No"

    return extract_yes_no(normalized, prompt_type="direct")
