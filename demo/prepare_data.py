#!/usr/bin/env python3
"""Join the four pipeline prediction files into one portable file for the demo.

Run this once on the cluster (where the results/ files live):

    python demo/prepare_data.py

It writes demo/data/cases.jsonl, a self-contained file the Streamlit app reads.
Copy the whole demo/ folder to your laptop to run the cached explorer offline.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# The four pipelines, all sharing (case_id, original_question) keys.
SOURCES = {
    "direct":         REPO / "results/h5/20260614T190654Z/predictions_direct.jsonl",
    "structured_cot": REPO / "results/h5/20260614T190654Z/predictions_cot.jsonl",
    "fewshot":        REPO / "results/h6/20260614T_h6_fewshot_fix/predictions_h6_fewshot_vqa.jsonl",
    "qlora":          REPO / "results/h6/20260610T125125Z/predictions_h6_finetuned_vqa.jsonl",
}

OUT = REPO / "demo/data/cases.jsonl"


def _key(rec: dict) -> tuple:
    return (rec.get("case_id"), rec.get("original_question") or rec.get("question"))


def _load(path: Path) -> dict[tuple, dict]:
    return {_key(json.loads(l)): json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def main() -> None:
    tables = {}
    for name, path in SOURCES.items():
        if not path.exists():
            raise SystemExit(f"Missing prediction file for '{name}': {path}")
        tables[name] = _load(path)
        print(f"{name:16s} {len(tables[name])} rows")

    # Anchor on structured_cot (carries the richest per-case context + audit fields).
    anchor = tables["structured_cot"]
    OUT.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with OUT.open("w", encoding="utf-8") as f:
        for key, cot in anchor.items():
            if any(key not in tables[p] for p in SOURCES):
                continue  # keep only rows present in all four pipelines
            direct, few, qlo = tables["direct"][key], tables["fewshot"][key], tables["qlora"][key]

            rec = {
                "case_id": cot.get("case_id"),
                "question": cot.get("original_question") or cot.get("question"),
                "examination_method": cot.get("examination_method", ""),
                "mr_findings": cot.get("mr_findings", ""),
                "gold_answer": cot.get("gold_answer", ""),
                "gold_yes_no": cot.get("gold_yes_no"),
                "complexity_score": cot.get("complexity_score", 0),
                "is_ambiguous": bool(cot.get("is_ambiguous", False)),
                "pipelines": {
                    "direct": {
                        "pred": direct.get("pred_yes_no"),
                        "output": direct.get("raw_output", ""),
                    },
                    "structured_cot": {
                        "pred": cot.get("pred_yes_no"),
                        "output": cot.get("clinical_reasoning") or cot.get("raw_output", ""),
                        "raw_output": cot.get("raw_output", ""),
                        "routed_to": cot.get("cot_prompt_variant"),
                        "structured_fields": cot.get("cot_structured_fields") or {},
                        "decode_mode": cot.get("pred_repair"),
                        "question_reframed": bool(cot.get("question_reframed", False)),
                    },
                    "fewshot": {
                        "pred": few.get("pred_yes_no"),
                        "output": few.get("raw_output", ""),
                    },
                    "qlora": {
                        "pred": qlo.get("pred_yes_no"),
                        "output": qlo.get("raw_output", ""),
                    },
                },
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1

    print(f"\nWrote {n} joined cases to {OUT}")


if __name__ == "__main__":
    main()
