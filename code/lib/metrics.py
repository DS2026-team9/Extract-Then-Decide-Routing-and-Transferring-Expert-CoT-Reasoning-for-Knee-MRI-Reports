"""Evaluation metrics for H5 yes/no VQA."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any


@dataclass
class YesNoMetrics:
    n: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    macro_f1: float
    confusion: list[list[int]]
    labels: list[str]
    report: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "macro_f1": self.macro_f1,
            "confusion_matrix": self.confusion,
            "labels": self.labels,
            "classification_report": self.report,
        }


def _binary_counts(gold: list[str], pred: list[str], positive_label: str) -> dict[str, int]:
    counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    negative_label = "No" if positive_label == "Yes" else "Yes"
    for g, p in zip(gold, pred):
        if g == positive_label and p == positive_label:
            counts["tp"] += 1
        elif g == negative_label and p == positive_label:
            counts["fp"] += 1
        elif g == negative_label and p == negative_label:
            counts["tn"] += 1
        elif g == positive_label and p == negative_label:
            counts["fn"] += 1
    return counts


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def _f1(precision: float, recall: float) -> float:
    return _safe_div(2 * precision * recall, precision + recall)


def compute_yes_no_metrics(
    gold: list[str],
    pred: list[str],
    *,
    positive_label: str = "Yes",
) -> YesNoMetrics:
    if not gold:
        raise ValueError("No labeled examples to evaluate.")

    labels = sorted(set(gold) | set(pred))
    matrix = {label: Counter() for label in labels}
    for g, p in zip(gold, pred):
        matrix[g][p] += 1

    confusion = [[matrix[g][p] for p in labels] for g in labels]
    correct = sum(1 for g, p in zip(gold, pred) if g == p)
    accuracy = _safe_div(correct, len(gold))

    yes_counts = _binary_counts(gold, pred, positive_label="Yes")
    no_counts = _binary_counts(gold, pred, positive_label="No")

    yes_precision = _safe_div(yes_counts["tp"], yes_counts["tp"] + yes_counts["fp"])
    yes_recall = _safe_div(yes_counts["tp"], yes_counts["tp"] + yes_counts["fn"])
    yes_f1 = _f1(yes_precision, yes_recall)

    no_precision = _safe_div(no_counts["tp"], no_counts["tp"] + no_counts["fp"])
    no_recall = _safe_div(no_counts["tp"], no_counts["tp"] + no_counts["fn"])
    no_f1 = _f1(no_precision, no_recall)

    macro_f1 = (yes_f1 + no_f1) / 2
    report = {
        "Yes": {
            "precision": yes_precision,
            "recall": yes_recall,
            "f1-score": yes_f1,
            "support": sum(1 for g in gold if g == "Yes"),
        },
        "No": {
            "precision": no_precision,
            "recall": no_recall,
            "f1-score": no_f1,
            "support": sum(1 for g in gold if g == "No"),
        },
    }

    return YesNoMetrics(
        n=len(gold),
        accuracy=accuracy,
        precision=yes_precision,
        recall=yes_recall,
        f1=yes_f1,
        macro_f1=macro_f1,
        confusion=confusion,
        labels=labels,
        report=report,
    )


def summarize_predictions(records: list[dict[str, Any]]) -> dict[str, Any]:
    parsed = [r for r in records if r.get("pred_yes_no") and r.get("gold_yes_no")]
    unparsed = len(records) - len(parsed)
    n_total = len(records)

    if not parsed:
        return {
            "n_total": n_total,
            "n_parsed": 0,
            "n_unparsed": unparsed,
            "parse_rate": 0.0,
        }

    gold = [r["gold_yes_no"] for r in parsed]
    pred = [r["pred_yes_no"] for r in parsed]
    metrics = compute_yes_no_metrics(gold, pred)

    correct = sum(1 for g, p in zip(gold, pred) if g == p)
    # Coverage-penalized: unparsed rows count as wrong over all gold-labeled rows.
    n_gold = sum(1 for r in records if r.get("gold_yes_no"))
    accuracy_coverage = float(correct / n_gold) if n_gold else 0.0

    out: dict[str, Any] = {
        "n_total": n_total,
        "n_parsed": len(parsed),
        "n_unparsed": unparsed,
        "parse_rate": float(len(parsed) / n_total) if n_total else 0.0,
        "accuracy_coverage_penalized": accuracy_coverage,
        **metrics.to_dict(),
    }
    modes = [r.get("cot_generation_mode") for r in records if r.get("cot_generation_mode")]
    if modes:
        out["cot_generation_modes"] = dict(Counter(modes))
    return out


def format_metrics_table(rows: dict[str, dict[str, Any]]) -> str:
    header = (
        f"{'Prompt':<10} {'N':>6} {'Cov%':>6} {'Acc':>8} "
        f"{'AccCov':>8} {'MacroF1':>8} {'YesF1':>8} {'NoF1':>8}"
    )
    lines = [header, "-" * len(header)]
    for prompt_type, metrics in rows.items():
        if metrics.get("n_parsed", 0) == 0:
            lines.append(
                f"{prompt_type:<10} {metrics.get('n_total', 0):>6} "
                f"{'-':>6} {'-':>8} {'-':>8} {'-':>8} {'-':>8} {'-':>8}"
            )
            continue
        report = metrics.get("classification_report", {})
        yes_f1 = report.get("Yes", {}).get("f1-score", 0.0)
        no_f1 = report.get("No", {}).get("f1-score", 0.0)
        cov = metrics.get("parse_rate", 0.0) * 100
        acc_cov = metrics.get("accuracy_coverage_penalized", 0.0)
        lines.append(
            f"{prompt_type:<10} {metrics['n_parsed']:>6} {cov:>6.1f} "
            f"{metrics['accuracy']:>8.3f} {acc_cov:>8.3f} {metrics['macro_f1']:>8.3f} "
            f"{yes_f1:>8.3f} {no_f1:>8.3f}"
        )
    return "\n".join(lines)
