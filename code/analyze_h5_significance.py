#!/usr/bin/env python3
"""Paired significance analysis for H5 direct vs CoT (CPU-only, no GPU)."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

from code.lib.config import DEFAULT_RESULTS_DIR
from code.lib.data_loader import complexity_group
from code.lib.polarity import select_cot_prompt_variant
from code.lib.predictions_io import load_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="McNemar + bootstrap CIs for H5 direct vs CoT.")
    parser.add_argument(
        "--direct",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "20260610T122238Z" / "predictions_direct.jsonl",
    )
    parser.add_argument(
        "--cot",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "20260610T122238Z" / "predictions_cot.jsonl",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--min-pair-ratio", type=float, default=0.98)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _row_key(record: dict[str, Any], occurrence: int) -> str:
    """Unique per-row key: case + question + nth occurrence within that group."""
    case_id = record.get("case_id", "")
    question = record.get("question", "")
    return f"{case_id}||{question}||{occurrence}"


def _keyed(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Assign each row a unique key, disambiguating repeats by file order."""
    seen: Counter[tuple[Any, Any]] = Counter()
    keyed: dict[str, dict[str, Any]] = {}
    for r in records:
        base = (r.get("case_id", ""), r.get("question", ""))
        occ = seen[base]
        seen[base] += 1
        keyed[_row_key(r, occ)] = r
    return keyed


def _pair_rows(
    direct: list[dict],
    cot: list[dict],
    *,
    min_pair_ratio: float = 0.98,
) -> list[tuple[dict, dict]]:
    direct_by_key = _keyed(direct)
    cot_by_key = _keyed(cot)
    common = sorted(set(direct_by_key) & set(cot_by_key))

    n_pairs = len(common)
    expected = max(len(direct), len(cot))
    missing_d = len(direct) - n_pairs
    missing_c = len(cot) - n_pairs
    if missing_d or missing_c:
        print(f"Pairing: {n_pairs} paired ({missing_d} direct-only, {missing_c} cot-only)")

    if n_pairs < min_pair_ratio * expected:
        raise ValueError(
            f"Only paired {n_pairs}/{expected} rows ({n_pairs / expected:.1%}). "
            f"Join key is likely non-unique — check that case_id is present in both "
            f"prediction files. Refusing to run significance on a partial sample."
        )

    return [(direct_by_key[k], cot_by_key[k]) for k in common]


def _is_correct(record: dict[str, Any]) -> bool:
    gold = record.get("gold_yes_no")
    pred = record.get("pred_yes_no")
    return gold in {"Yes", "No"} and pred in {"Yes", "No"} and pred == gold


def _acc_cov(records: list[dict[str, Any]]) -> float:
    if not records:
        return 0.0
    return sum(1 for r in records if _is_correct(r)) / len(records)


def mcnemar_test(direct_correct: bool, cot_correct: bool) -> dict[str, Any]:
    """Return discordant counts and p-value (exact binomial if scipy available, else chi-square)."""
    # b = direct wrong, cot correct; c = direct correct, cot wrong
    pairs: list[tuple[bool, bool]] = list(zip(direct_correct, cot_correct))
    b = sum(1 for d, c in pairs if (not d) and c)
    c = sum(1 for d, co in pairs if d and (not co))
    n_discordant = b + c

    result: dict[str, Any] = {
        "direct_wrong_cot_correct": b,
        "direct_correct_cot_wrong": c,
        "n_discordant": n_discordant,
        "n_paired": len(pairs),
    }

    if n_discordant == 0:
        result["p_value"] = 1.0
        result["method"] = "none"
        return result

    try:
        from scipy.stats import binomtest

        p_value = float(binomtest(min(b, c), n=n_discordant, p=0.5, alternative="two-sided").pvalue)
        result["p_value"] = p_value
        result["method"] = "exact_binomial"
    except ImportError:
        chi2 = (abs(b - c) - 1) ** 2 / n_discordant if n_discordant else 0.0
        # chi-square(1 df) survival function
        p_value = math.erfc(math.sqrt(chi2 / 2.0))
        result["chi2"] = chi2
        result["p_value"] = p_value
        result["method"] = "mcnemar_chi2_cc"

    return result


def _correct_flags(records: list[dict[str, Any]]) -> list[bool]:
    return [_is_correct(r) for r in records]


def bootstrap_acc_cov(
    records: list[dict[str, Any]],
    *,
    n_samples: int,
    seed: int,
) -> dict[str, float]:
    flags = _correct_flags(records)
    return _bootstrap_mean(flags, n_samples=n_samples, seed=seed)


def bootstrap_diff(
    direct: list[dict],
    cot: list[dict],
    *,
    n_samples: int,
    seed: int,
) -> dict[str, float]:
    d_flags = _correct_flags(direct)
    c_flags = _correct_flags(cot)
    diff_samples = _bootstrap_diff_from_flags(d_flags, c_flags, n_samples=n_samples, seed=seed)
    diff_samples.sort()
    lo_idx = int(0.025 * n_samples)
    hi_idx = int(0.975 * n_samples)
    return {
        "mean_diff_cot_minus_direct": sum(diff_samples) / len(diff_samples),
        "ci_low": diff_samples[lo_idx],
        "ci_high": diff_samples[min(hi_idx, n_samples - 1)],
    }


def _bootstrap_mean(flags: list[bool], *, n_samples: int, seed: int) -> dict[str, float]:
    n = len(flags)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    try:
        import numpy as np

        rng = np.random.default_rng(seed)
        arr = np.asarray(flags, dtype=np.float64)
        idx = rng.integers(0, n, size=(n_samples, n))
        samples = arr[idx].mean(axis=1)
        samples.sort()
        lo_idx = int(0.025 * n_samples)
        hi_idx = int(0.975 * n_samples)
        return {
            "mean": float(samples.mean()),
            "ci_low": float(samples[lo_idx]),
            "ci_high": float(samples[min(hi_idx, n_samples - 1)]),
        }
    except ImportError:
        rng = random.Random(seed)
        samples: list[float] = []
        for _ in range(n_samples):
            samples.append(sum(flags[rng.randrange(n)] for _ in range(n)) / n)
        samples.sort()
        lo_idx = int(0.025 * n_samples)
        hi_idx = int(0.975 * n_samples)
        return {
            "mean": sum(samples) / len(samples),
            "ci_low": samples[lo_idx],
            "ci_high": samples[min(hi_idx, n_samples - 1)],
        }


def _bootstrap_diff_from_flags(
    d_flags: list[bool],
    c_flags: list[bool],
    *,
    n_samples: int,
    seed: int,
) -> list[float]:
    n = len(d_flags)
    try:
        import numpy as np

        rng = np.random.default_rng(seed)
        d_arr = np.asarray(d_flags, dtype=np.float64)
        c_arr = np.asarray(c_flags, dtype=np.float64)
        idx = rng.integers(0, n, size=(n_samples, n))
        return list((c_arr[idx].mean(axis=1) - d_arr[idx].mean(axis=1)).tolist())
    except ImportError:
        rng = random.Random(seed)
        diffs: list[float] = []
        for _ in range(n_samples):
            idx = [rng.randrange(n) for _ in range(n)]
            d_acc = sum(d_flags[i] for i in idx) / n
            c_acc = sum(c_flags[i] for i in idx) / n
            diffs.append(c_acc - d_acc)
        diffs.sort()
        return diffs


def head_to_head(pairs: list[tuple[dict, dict]]) -> dict[str, int]:
    counts = Counter()
    for d_row, c_row in pairs:
        d_ok = _is_correct(d_row)
        c_ok = _is_correct(c_row)
        if d_ok and c_ok:
            counts["both_correct"] += 1
        elif d_ok:
            counts["direct_only"] += 1
        elif c_ok:
            counts["cot_only"] += 1
        else:
            counts["both_wrong"] += 1
        if not c_row.get("pred_yes_no") in {"Yes", "No"}:
            counts["cot_unparsed"] += 1
    return dict(counts)


def no_class_errors(pairs: list[tuple[dict, dict]]) -> dict[str, Any]:
    """Summarize errors where gold=No."""
    gold_no = [(d, c) for d, c in pairs if d.get("gold_yes_no") == "No"]
    direct_wrong = sum(1 for d, _ in gold_no if not _is_correct(d))
    cot_wrong = sum(1 for _, c in gold_no if not _is_correct(c))
    either_wrong = sum(1 for d, c in gold_no if (not _is_correct(d)) or (not _is_correct(c)))

    cot_fp_by_variant: Counter[str] = Counter()
    cot_fn_by_variant: Counter[str] = Counter()
    for d_row, c_row in gold_no:
        if _is_correct(c_row):
            continue
        variant = c_row.get("cot_prompt_variant") or select_cot_prompt_variant(str(d_row.get("question", "")))
        pred = c_row.get("pred_yes_no")
        if pred == "Yes":
            cot_fp_by_variant[variant] += 1
        elif pred == "No":
            cot_fn_by_variant[variant] += 1
        else:
            cot_fp_by_variant[f"{variant}_unparsed"] += 1

    return {
        "n_gold_no": len(gold_no),
        "direct_wrong": direct_wrong,
        "cot_wrong": cot_wrong,
        "either_wrong": either_wrong,
        "cot_false_yes_by_variant": dict(cot_fp_by_variant),
        "cot_false_no_by_variant": dict(cot_fn_by_variant),
    }


def subgroup_analysis(
    pairs: list[tuple[dict, dict]],
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for group in ("simple", "moderate", "complex"):
        sub = [
            (d, c)
            for d, c in pairs
            if complexity_group(int(d.get("complexity_score", 0))) == group
        ]
        if not sub:
            continue
        d_recs = [d for d, _ in sub]
        c_recs = [c for _, c in sub]
        d_ok = [_is_correct(d) for d in d_recs]
        c_ok = [_is_correct(c) for c in c_recs]
        out[group] = {
            "n": len(sub),
            "direct_acc_cov": _acc_cov(d_recs),
            "cot_acc_cov": _acc_cov(c_recs),
            "diff_pp": (_acc_cov(c_recs) - _acc_cov(d_recs)) * 100,
            "mcnemar": mcnemar_test(d_ok, c_ok),
            "bootstrap_direct": bootstrap_acc_cov(d_recs, n_samples=n_bootstrap, seed=seed + 1),
            "bootstrap_cot": bootstrap_acc_cov(c_recs, n_samples=n_bootstrap, seed=seed + 2),
            "bootstrap_diff": bootstrap_diff(d_recs, c_recs, n_samples=n_bootstrap, seed=seed + 3),
        }
    return out


def main() -> None:
    args = parse_args()
    direct = load_predictions(args.direct)
    cot = load_predictions(args.cot)
    pairs = _pair_rows(direct, cot, min_pair_ratio=args.min_pair_ratio)

    d_recs = [d for d, _ in pairs]
    c_recs = [c for _, c in pairs]
    d_ok = [_is_correct(d) for d in d_recs]
    c_ok = [_is_correct(c) for c in c_recs]

    summary: dict[str, Any] = {
        "direct_path": str(args.direct),
        "cot_path": str(args.cot),
        "n_paired": len(pairs),
        "overall": {
            "direct_acc_cov": _acc_cov(d_recs),
            "cot_acc_cov": _acc_cov(c_recs),
            "diff_pp": (_acc_cov(c_recs) - _acc_cov(d_recs)) * 100,
            "mcnemar": mcnemar_test(d_ok, c_ok),
            "bootstrap_direct": bootstrap_acc_cov(d_recs, n_samples=args.bootstrap_samples, seed=args.seed),
            "bootstrap_cot": bootstrap_acc_cov(c_recs, n_samples=args.bootstrap_samples, seed=args.seed + 10),
            "bootstrap_diff_cot_minus_direct": bootstrap_diff(
                d_recs, c_recs, n_samples=args.bootstrap_samples, seed=args.seed + 20
            ),
        },
        "head_to_head": head_to_head(pairs),
        "no_class_errors": no_class_errors(pairs),
        "complexity_subgroups": subgroup_analysis(pairs, n_bootstrap=args.bootstrap_samples, seed=args.seed + 100),
    }

    print("=== H5 paired significance (direct vs CoT) ===\n")
    ov = summary["overall"]
    print(f"Paired rows: {summary['n_paired']}")
    print(f"Direct AccCov: {ov['direct_acc_cov']:.4f}  [{ov['bootstrap_direct']['ci_low']:.4f}, {ov['bootstrap_direct']['ci_high']:.4f}]")
    print(f"CoT AccCov:    {ov['cot_acc_cov']:.4f}  [{ov['bootstrap_cot']['ci_low']:.4f}, {ov['bootstrap_cot']['ci_high']:.4f}]")
    print(f"Diff (CoT−Direct): {ov['diff_pp']:+.2f} pp  [{ov['bootstrap_diff_cot_minus_direct']['ci_low']*100:+.2f}, {ov['bootstrap_diff_cot_minus_direct']['ci_high']*100:+.2f}] pp")

    mc = ov["mcnemar"]
    sig = "significant" if mc["p_value"] < 0.05 else "not significant"
    print(
        f"\nMcNemar ({mc['method']}): direct-only wins {mc['direct_correct_cot_wrong']}, "
        f"cot-only wins {mc['direct_wrong_cot_correct']}, p={mc['p_value']:.4g} ({sig} at α=0.05)"
    )

    print("\n=== Head-to-head ===")
    for k, v in summary["head_to_head"].items():
        print(f"  {k}: {v}")

    print("\n=== Complexity subgroups (AccCov + McNemar) ===")
    for group, stats in summary["complexity_subgroups"].items():
        m = stats["mcnemar"]
        print(
            f"  {group:8s} n={stats['n']:4d}  direct={stats['direct_acc_cov']:.3f}  cot={stats['cot_acc_cov']:.3f}  "
            f"diff={stats['diff_pp']:+.1f}pp  p={m['p_value']:.4g}"
        )

    print("\n=== Gold=No errors ===")
    ne = summary["no_class_errors"]
    print(f"  n_gold_no={ne['n_gold_no']}  direct_wrong={ne['direct_wrong']}  cot_wrong={ne['cot_wrong']}")
    print(f"  CoT false-Yes by variant: {ne['cot_false_yes_by_variant']}")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved {args.output_json}")


if __name__ == "__main__":
    main()
