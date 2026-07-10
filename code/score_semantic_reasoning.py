#!/usr/bin/env python3
"""Score reasoning by semantic similarity to the per-question gold rationale.

For each prediction, compares the model's reasoning text against the gold answer
rationale for that same question (Yes/No prefix stripped) using multilingual
sentence-embedding cosine similarity. Aggregates mean similarity per method and
by complexity subgroup. This is the semantic counterpart to the lexical
CoT-similarity metric.

Usage:
  python -m code.score_semantic_reasoning \
      results/h5/<run>/predictions_cot.jsonl \
      results/h6/<run>/predictions_h6_fewshot_vqa.jsonl \
      results/h6/<run>/predictions_h6_finetuned_vqa.jsonl \
      --output-json results/semantic_reasoning.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from code.lib.data_loader import complexity_group
from code.lib.parsing import resolve_reasoning_text
from code.lib.predictions_io import load_predictions
from code.lib.semantic_similarity import DEFAULT_EMBED_MODEL, semantic_similarities

_GOLD_PREFIX = re.compile(r"^(Yes|No)[。.]?\s*", re.IGNORECASE)
_XML_TAG = re.compile(r"</?[A-Z_]+>")
_CJK = re.compile(r"[一-鿿]")
_LATIN = re.compile(r"[a-zA-Z]")


def _cjk_fraction(text: str) -> float:
    """Share of alphabetic content that is Chinese (vs Latin). 1.0 = all Chinese."""
    n_cjk = len(_CJK.findall(text))
    n_lat = len(_LATIN.findall(text))
    total = n_cjk + n_lat
    return (n_cjk / total) if total else 0.0


def _gold_rationale(record: dict) -> str:
    gold = str(record.get("gold_answer") or "")
    return _GOLD_PREFIX.sub("", gold).strip()


def _model_reasoning(record: dict) -> str:
    """Prefer the parsed clinical_reasoning field; fall back to the raw chain, tags stripped."""
    text = str(record.get("clinical_reasoning") or "").strip()
    if not text:
        text = (resolve_reasoning_text(record) or "").strip()
    return _XML_TAG.sub(" ", text).strip()


def _method_label(records: list[dict], path: Path) -> str:
    if records and records[0].get("prompt_type"):
        return str(records[0]["prompt_type"])
    return path.stem


def _mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def score_file(path: Path, model_name: str) -> dict:
    records = load_predictions(path)
    scored: list[tuple[dict, str, str]] = []
    for rec in records:
        reasoning = _model_reasoning(rec)
        rationale = _gold_rationale(rec)
        if reasoning and rationale:
            scored.append((rec, reasoning, rationale))

    pairs = [(r, g) for _, r, g in scored]
    sims = semantic_similarities(pairs, model_name=model_name)

    by_group: dict[str, list[float]] = {"simple": [], "moderate": [], "complex": []}
    for (rec, _, _), sim in zip(scored, sims):
        grp = complexity_group(int(rec.get("complexity_score", 0)))
        by_group.setdefault(grp, []).append(sim)

    # Language transparency: how much of each method's reasoning is Chinese vs English,
    # and same-language (Chinese-vs-Chinese) similarity, so the cross-lingual few-shot
    # penalty is visible rather than hidden.
    cjk_fracs = [_cjk_fraction(r) for _, r, _ in scored]
    same_lang = [sim for (_, r, _), sim in zip(scored, sims) if _cjk_fraction(r) >= 0.5]

    return {
        "n_total": len(records),
        "n_scored": len(scored),
        "mean_semantic_similarity": _mean(sims),
        "mean_reasoning_cjk_fraction": _mean(cjk_fracs),
        "n_chinese_reasoning": sum(1 for f in cjk_fracs if f >= 0.5),
        "mean_semantic_similarity_chinese_only": _mean(same_lang),
        "by_complexity": {g: _mean(v) for g, v in by_group.items()},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Semantic reasoning similarity scorer.")
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--model", default=DEFAULT_EMBED_MODEL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary: dict[str, dict] = {}
    print(f"Embedding model: {args.model}\n")
    header = (
        f"{'Method':<20}{'nScored':>8}{'SemSim':>8}{'%Chin':>7}{'SemSim_zh':>10}"
        f"{'Simple':>8}{'Moder':>8}{'Complex':>8}"
    )
    print(header)
    print("-" * len(header))
    for path in args.predictions:
        records = load_predictions(path)
        label = _method_label(records, path)
        result = score_file(path, args.model)
        summary[label] = result
        g = result["by_complexity"]

        def f(x: float | None) -> str:
            return f"{x:.3f}" if x is not None else "-"

        pct_zh = 100.0 * (result["n_chinese_reasoning"] / max(1, result["n_scored"]))
        print(
            f"{label:<20}{result['n_scored']:>8}"
            f"{f(result['mean_semantic_similarity']):>8}"
            f"{pct_zh:>6.0f}%"
            f"{f(result['mean_semantic_similarity_chinese_only']):>10}"
            f"{f(g.get('simple')):>8}{f(g.get('moderate')):>8}{f(g.get('complex')):>8}"
        )

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved semantic reasoning summary to {args.output_json}")


if __name__ == "__main__":
    main()
