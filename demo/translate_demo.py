#!/usr/bin/env python3
"""Translate the demo cases (Chinese -> English) with the local Qwen backbone.

Curates the most demo-worthy cases (structured CoT correct where direct is wrong),
translates every displayed Chinese field once (deduplicated), and writes
demo/data/cases_en.jsonl with English in place and the original under *_zh.

Run via Condor (needs the GPU + model):  condor_submit scripts/run_translate_demo.sub
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
IN = REPO / "demo/data/cases.jsonl"
OUT = REPO / "demo/data/cases_en.jsonl"

CJK = re.compile(r"[一-鿿]")
FIELD_RE = re.compile(r"([A-Z_]{3,})\s*:\s*([^\n<]+)")
EVIDENCE_KEYS = ("TARGET_FINDING", "REPORT_EVIDENCE", "CLINICAL_REASONING", "EVIDENCE_STRENGTH")

TRANSLATE_SYSTEM = (
    "You are a professional medical translator specializing in radiology. Translate "
    "Chinese knee-MRI report text into concise, accurate clinical English. Output ONLY "
    "the English translation, with no preamble, quotes, notes, or the original text."
)
_PREFIX = re.compile(r"^\s*(translation|english)\s*[:：]\s*", re.IGNORECASE)


def has_cjk(s: str | None) -> bool:
    return bool(CJK.search(s or ""))


def full_fields(sc: dict) -> dict:
    fields = dict(sc.get("structured_fields") or {})
    for m in FIELD_RE.finditer(sc.get("raw_output") or ""):
        fields.setdefault(m.group(1).strip(), m.group(2).strip())
    return fields


def curate(cases: list[dict], cap: int = 200) -> list[dict]:
    def pred(c, k):
        return c["pipelines"][k]["pred"]

    wins = [
        c for c in cases
        if pred(c, "structured_cot") == c["gold_yes_no"]
        and pred(c, "direct") != c["gold_yes_no"] and pred(c, "direct") is not None
        and (c["pipelines"]["structured_cot"]["structured_fields"] or {}).get("MEDICAL_STATUS")
    ]
    wins.sort(key=lambda c: -c["complexity_score"])
    return wins[:cap]


def main() -> None:
    from code.lib.config import DEFAULT_MODEL
    from code.lib.inference import _build_model_and_tokenizer, generate_response

    cases = [json.loads(l) for l in IN.read_text(encoding="utf-8").splitlines() if l.strip()]
    subset = curate(cases)
    print(f"Curated {len(subset)} demo cases from {len(cases)} total.")

    # Collect unique Chinese strings across everything we display.
    strings: set[str] = set()
    for c in subset:
        for s in (c["mr_findings"], c["question"], c["gold_answer"], c.get("examination_method", "")):
            if has_cjk(s):
                strings.add(s)
        for k in ("direct", "structured_cot", "fewshot", "qlora"):
            out = c["pipelines"][k].get("output")
            if has_cjk(out):
                strings.add(out)
        for v in full_fields(c["pipelines"]["structured_cot"]).values():
            if has_cjk(v):
                strings.add(v)

    strings = sorted(strings, key=len)
    print(f"{len(strings)} unique Chinese strings to translate.")

    torch, model, tokenizer = _build_model_and_tokenizer(
        DEFAULT_MODEL, load_in_4bit=True, device_map="auto"
    )

    def translate(text: str) -> str:
        out = generate_response(
            torch, model, tokenizer, text,
            max_new_tokens=min(512, 64 + len(text)),
            temperature=0.0, top_p=1.0, system_prompt=TRANSLATE_SYSTEM,
        )
        return _PREFIX.sub("", out.strip().strip('"')).strip()

    tmap: dict[str, str] = {}
    for i, s in enumerate(strings, 1):
        tmap[s] = translate(s)
        if i % 25 == 0:
            print(f"  translated {i}/{len(strings)}")

    def tr(s):
        return tmap.get(s, s) if has_cjk(s) else s

    # Write enriched cases: English in place, original under *_zh.
    with OUT.open("w", encoding="utf-8") as f:
        for c in subset:
            for key in ("mr_findings", "question", "gold_answer", "examination_method"):
                c[key + "_zh"] = c.get(key, "")
                c[key] = tr(c.get(key, ""))
            for k in ("direct", "structured_cot", "fewshot", "qlora"):
                p = c["pipelines"][k]
                p["output_zh"] = p.get("output", "")
                p["output"] = tr(p.get("output", ""))
            sc = c["pipelines"]["structured_cot"]
            zh_fields = full_fields(sc)
            sc["structured_fields_zh"] = zh_fields
            sc["structured_fields"] = {k: tr(v) for k, v in zh_fields.items()}
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(subset)} translated cases to {OUT}")


if __name__ == "__main__":
    main()
