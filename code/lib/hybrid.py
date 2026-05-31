"""Build hybrid predictions from direct + CoT runs."""

from __future__ import annotations

from typing import Any

from code.lib.polarity import resolve_disagreement


def _row_key(record: dict[str, Any]) -> tuple[str, str]:
    return str(record.get("case_id", "")), str(record.get("question", ""))


def build_disagreement_resolved(
    direct_records: list[dict[str, Any]],
    cot_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge direct and CoT with rule-based resolver on disagreement."""
    cot_by_key = {_row_key(r): r for r in cot_records}
    merged: list[dict[str, Any]] = []

    for direct in direct_records:
        key = _row_key(direct)
        cot = cot_by_key.get(key)
        if not cot:
            continue

        direct_pred = direct.get("pred_yes_no")
        cot_pred = cot.get("pred_yes_no")
        resolved, strategy = resolve_disagreement(
            question=str(direct.get("question", "")),
            direct_pred=direct_pred if direct_pred in {"Yes", "No"} else None,
            cot_pred=cot_pred if cot_pred in {"Yes", "No"} else None,
            cot_raw_output=str(cot.get("raw_output", "")),
            question_reframed=bool(cot.get("question_reframed")),
        )

        merged.append(
            {
                **direct,
                "prompt_type": "hybrid_disagreement",
                "pred_yes_no": resolved,
                "direct_pred": direct_pred,
                "cot_pred": cot_pred,
                "hybrid_strategy": strategy,
            }
        )

    return merged


def build_hybrid_routed(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize hybrid-routed inference output for evaluation."""
    return [{**r, "prompt_type": "hybrid_routed"} for r in records]
