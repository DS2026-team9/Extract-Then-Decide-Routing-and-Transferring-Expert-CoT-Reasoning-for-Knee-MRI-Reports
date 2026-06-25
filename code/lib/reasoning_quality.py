"""Rule-based reasoning quality metrics for CoT predictions."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from code.lib.config import (
    ANATOMY_SYNONYMS,
    PATHOLOGY_NEGATIVE_MARKERS,
    PATHOLOGY_POSITIVE_MARKERS,
)
from code.lib.negation import is_negated_question
from code.lib.parsing import resolve_reasoning_text

_CONCLUSION_ANSWER = re.compile(
    r"CONCLUSION:.*?Answer:\s*(Yes|No)\b",
    re.IGNORECASE | re.DOTALL,
)
_TOKEN = re.compile(r"[a-zA-Z0-9\u4e00-\u9fff]+")


def anatomy_groups_in_text(text: str) -> set[str]:
    lower = text.lower()
    matched: set[str] = set()
    for group, synonyms in ANATOMY_SYNONYMS.items():
        for synonym in synonyms:
            if synonym.lower() in lower or synonym in text:
                matched.add(group)
                break
    return matched


def anatomical_relevance(question: str, reasoning: str | None) -> bool | None:
    """True if reasoning mentions an anatomy group referenced in the question."""
    if not reasoning or not reasoning.strip():
        return None
    expected = anatomy_groups_in_text(question)
    if not expected:
        return None
    mentioned = anatomy_groups_in_text(reasoning)
    return bool(expected & mentioned)


def _marker_score(text: str, markers: tuple[str, ...]) -> int:
    lower = text.lower()
    return sum(1 for marker in markers if marker.lower() in lower or marker in text)


def pathology_polarity(text: str) -> str:
    """Rough polarity: pathology present, absent, or neutral."""
    pos = _marker_score(text, PATHOLOGY_POSITIVE_MARKERS)
    neg = _marker_score(text, PATHOLOGY_NEGATIVE_MARKERS)
    if pos > neg:
        return "pathology_present"
    if neg > pos:
        return "pathology_absent"
    return "neutral"


def expected_polarity_for_answer(question: str, answer: str) -> str:
    """What pathology polarity should reasoning show for this question + Yes/No answer."""
    negated = is_negated_question(question)
    if answer == "Yes":
        return "pathology_absent" if negated else "pathology_present"
    return "pathology_present" if negated else "pathology_absent"


def reason_answer_consistent(
    question: str,
    reasoning: str | None,
    pred_yes_no: str | None,
) -> bool | None:
    if not reasoning or not pred_yes_no:
        return None
    expected = expected_polarity_for_answer(question, pred_yes_no)
    actual = pathology_polarity(reasoning)
    if actual == "neutral":
        return True
    return actual == expected


def reason_answer_contradiction(
    question: str,
    reasoning: str | None,
    pred_yes_no: str | None,
) -> bool | None:
    """Strong inconsistency: opposite pathology polarity or CONCLUSION Answer differs from pred."""
    if not reasoning or not pred_yes_no:
        return None

    conclusion_match = _CONCLUSION_ANSWER.search(reasoning)
    if conclusion_match:
        stated = conclusion_match.group(1).capitalize()
        if stated != pred_yes_no:
            return True

    expected = expected_polarity_for_answer(question, pred_yes_no)
    actual = pathology_polarity(reasoning)
    if actual == "neutral":
        return False
    return actual != expected


def _tokenize(text: str) -> set[str]:
    return {tok.lower() for tok in _TOKEN.findall(text) if len(tok) > 1}


def jaccard_similarity(a: str, b: str) -> float:
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def rouge_l_recall(reference: str, hypothesis: str) -> float:
    ref_tokens = _TOKEN.findall(reference.lower())
    hyp_tokens = _TOKEN.findall(hypothesis.lower())
    if not ref_tokens or not hyp_tokens:
        return 0.0
    matcher = SequenceMatcher(None, ref_tokens, hyp_tokens)
    match = matcher.find_longest_match(0, len(ref_tokens), 0, len(hyp_tokens))
    return match.size / len(ref_tokens)


def cot_reference_similarity(
    reasoning: str | None,
    gold_cot_1: str | None,
    gold_cot_2: str | None,
) -> float | None:
    """max(Jaccard, ROUGE-L recall) against CoT_1 or CoT_2 (case-level references)."""
    if not reasoning or not (gold_cot_1 or gold_cot_2):
        return None
    scores: list[float] = []
    for reference in (gold_cot_1, gold_cot_2):
        if not reference:
            continue
        scores.append(
            max(
                jaccard_similarity(reasoning, reference),
                rouge_l_recall(reference, reasoning),
            )
        )
    return max(scores) if scores else None


def reasoning_chain_length(reasoning: str | None) -> int | None:
    if not reasoning:
        return None
    return len(_TOKEN.findall(reasoning))


def score_record(
    record: dict[str, Any],
    *,
    gold_cot_1: str | None = None,
    gold_cot_2: str | None = None,
) -> dict[str, Any]:
    """Compute per-row reasoning quality fields (CoT predictions only)."""
    question = str(record.get("question") or "")
    pred = record.get("pred_yes_no")
    reasoning = resolve_reasoning_text(record)

    # Prefer the free-text CLINICAL_REASONING field for similarity scoring when present,
    # since the surrounding structured fields dilute similarity against gold CoT prose.
    clinical_reasoning = str(record.get("clinical_reasoning") or "").strip()
    similarity_text = clinical_reasoning if clinical_reasoning else reasoning

    return {
        "anatomical_relevance": anatomical_relevance(question, reasoning),
        "reason_answer_consistent": reason_answer_consistent(question, reasoning, pred),
        "reason_answer_contradiction": reason_answer_contradiction(question, reasoning, pred),
        "cot_similarity": cot_reference_similarity(similarity_text, gold_cot_1, gold_cot_2),
        "reasoning_token_count": reasoning_chain_length(reasoning),
        "question_is_negated": is_negated_question(question),
        "reasoning_polarity": pathology_polarity(reasoning) if reasoning else None,
    }


def _rate(values: list[bool | None], *, positive: bool = True) -> float | None:
    scored = [v for v in values if v is not None]
    if not scored:
        return None
    if positive:
        return sum(1 for v in scored if v) / len(scored)
    return sum(1 for v in scored if v) / len(scored)


def summarize_reasoning_quality(
    records: list[dict[str, Any]],
    *,
    cot_references: dict[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Aggregate reasoning quality metrics over CoT prediction rows."""
    cot_refs = cot_references or {}
    scored_rows: list[dict[str, Any]] = []

    for record in records:
        case_id = str(record.get("case_id") or "")
        ref = cot_refs.get(case_id, (None, None))
        metrics = score_record(record, gold_cot_1=ref[0], gold_cot_2=ref[1])
        scored_rows.append(metrics)

    n = len(records)
    relevance = [m["anatomical_relevance"] for m in scored_rows]
    consistency = [m["reason_answer_consistent"] for m in scored_rows]
    contradictions = [m["reason_answer_contradiction"] for m in scored_rows]
    similarities = [m["cot_similarity"] for m in scored_rows if m["cot_similarity"] is not None]
    lengths = [m["reasoning_token_count"] for m in scored_rows if m["reasoning_token_count"] is not None]

    n_scored = sum(
        1
        for m in scored_rows
        if m["anatomical_relevance"] is not None or m["reason_answer_consistent"] is not None
    )

    return {
        "n_total": n,
        "n_scored": n_scored,
        "anatomical_relevance_rate": _rate(relevance),
        "reason_answer_consistency_rate": _rate(consistency),
        "contradiction_rate": _rate(contradictions),
        "mean_cot_similarity": (sum(similarities) / len(similarities)) if similarities else None,
        "mean_reasoning_token_count": (sum(lengths) / len(lengths)) if lengths else None,
        "n_with_cot_reference": len(similarities),
    }


def format_reasoning_quality_table(rows: dict[str, dict[str, Any]]) -> str:
    header = (
        f"{'Prompt':<10} {'N':>6} {'AnatRel':>8} {'Consist':>8} "
        f"{'Contrad':>8} {'CoTSim':>8} {'AvgTok':>8}"
    )
    lines = [header, "-" * len(header)]
    for prompt_type, metrics in rows.items():
        if metrics.get("n_scored", 0) == 0:
            lines.append(f"{prompt_type:<10} {metrics.get('n_total', 0):>6} {'-':>8} {'-':>8} {'-':>8} {'-':>8} {'-':>8}")
            continue

        def fmt(key: str) -> str:
            val = metrics.get(key)
            return f"{val:.3f}" if isinstance(val, (int, float)) else "-"

        lines.append(
            f"{prompt_type:<10} {metrics['n_scored']:>6} "
            f"{fmt('anatomical_relevance_rate'):>8} "
            f"{fmt('reason_answer_consistency_rate'):>8} "
            f"{fmt('contradiction_rate'):>8} "
            f"{fmt('mean_cot_similarity'):>8} "
            f"{fmt('mean_reasoning_token_count'):>8}"
        )
    return "\n".join(lines)
