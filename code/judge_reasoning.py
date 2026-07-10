#!/usr/bin/env python3
"""Reference-based LLM-as-Judge for reasoning quality (RQ2 validation sample).

Scores a stratified sample of model reasoning chains against the per-question
gold rationale on a 1-5 clinical-agreement scale, following the reference-based
LLM-w-Rationale protocol (MedThink-Bench, npj Digit. Med. 2025), which aligns
with expert judgment far better than text-overlap metrics.

Backends:
  --backend qwen       local Qwen2.5-7B-Instruct in-container (default; note the
                       self-family bias limitation in the paper)
  --backend anthropic  Anthropic API (needs ANTHROPIC_API_KEY) - independent judge
  --backend openai     OpenAI API (needs OPENAI_API_KEY) - independent judge

Usage:
  python -m code.judge_reasoning \
      --predictions results/h5/<run>/predictions_cot.jsonl:structured_cot \
                    results/h6/<run>/predictions_h6_fewshot_vqa.jsonl:fewshot \
                    results/h6/<run>/predictions_h6_finetuned_vqa.jsonl:qlora \
      --per-method 50 --backend qwen \
      --output-json results/reasoning/judge.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from pathlib import Path

from code.lib.data_loader import complexity_group
from code.lib.parsing import resolve_reasoning_text
from code.lib.predictions_io import load_predictions

_GOLD_PREFIX = re.compile(r"^(Yes|No)[。.]?\s*", re.IGNORECASE)
_XML_TAG = re.compile(r"</?[A-Z_]+>")
_SCORE_RE = re.compile(r'"?score"?\s*[:=]\s*([1-5])')

JUDGE_SYSTEM = (
    "You are a musculoskeletal radiologist evaluating the quality of AI-generated "
    "diagnostic reasoning for knee MRI questions. You are strict, fair, and concise."
)

JUDGE_TEMPLATE = """Question: {question}

MR Findings:
{findings}

Reference expert rationale (gold): {gold}

Model reasoning to evaluate: {reasoning}

Rate how well the MODEL REASONING reaches a clinically valid conclusion that is
consistent with the reference expert rationale, on a 1-5 scale:
5 = fully consistent; cites the correct findings and reasoning, no errors
4 = mostly consistent; minor omission or imprecision
3 = partially consistent; correct direction but missing key evidence
2 = weakly related; vague or largely unsupported
1 = inconsistent or contradicts the reference

Respond ONLY as compact JSON: {{"score": <1-5>, "reason": "<one short sentence>"}}"""


def _gold_rationale(rec: dict) -> str:
    return _GOLD_PREFIX.sub("", str(rec.get("gold_answer") or "")).strip()


def _model_reasoning(rec: dict) -> str:
    text = str(rec.get("clinical_reasoning") or "").strip()
    if not text:
        text = (resolve_reasoning_text(rec) or "").strip()
    return _XML_TAG.sub(" ", text).strip()


def _sample(records: list[dict], per_method: int, seed: int) -> list[dict]:
    """Stratified sample across complexity groups."""
    usable = [r for r in records if _model_reasoning(r) and _gold_rationale(r)]
    buckets: dict[str, list[dict]] = {}
    for r in usable:
        buckets.setdefault(complexity_group(int(r.get("complexity_score", 0))), []).append(r)
    rng = random.Random(seed)
    take = max(1, per_method // max(1, len(buckets)))
    out: list[dict] = []
    for group, items in buckets.items():
        rng.shuffle(items)
        out.extend(items[:take])
    rng.shuffle(out)
    return out[:per_method]


def _parse_score(text: str) -> int | None:
    try:
        obj = json.loads(text[text.index("{") : text.rindex("}") + 1])
        s = int(obj.get("score"))
        return s if 1 <= s <= 5 else None
    except Exception:
        m = _SCORE_RE.search(text)
        return int(m.group(1)) if m else None


def _make_backend(name: str, judge_model: str | None = None):
    if name == "anthropic":
        import anthropic

        client = anthropic.Anthropic()

        def call(prompt: str) -> str:
            msg = client.messages.create(
                model="claude-opus-4-8",
                max_tokens=120,
                system=JUDGE_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

        return call

    if name == "openai":
        from openai import OpenAI

        client = OpenAI()

        def call(prompt: str) -> str:
            r = client.chat.completions.create(
                model="gpt-4o",
                max_tokens=120,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
            )
            return r.choices[0].message.content or ""

        return call

    # local open-weights judge. Default to an INDEPENDENT model (different family
    # from the evaluated Qwen2.5-7B backbone) to avoid self-preference bias.
    from code.lib.config import DEFAULT_MODEL
    from code.lib.inference import _build_model_and_tokenizer, generate_response

    model_id = judge_model or DEFAULT_MODEL
    print(f"[judge] loading local judge model: {model_id}")
    torch, model, tokenizer = _build_model_and_tokenizer(
        model_id, load_in_4bit=True, device_map="auto"
    )

    def call(prompt: str) -> str:
        return generate_response(
            torch, model, tokenizer, prompt,
            max_new_tokens=120, temperature=0.0, top_p=1.0,
            system_prompt=JUDGE_SYSTEM,
        )

    return call


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reference-based LLM-as-Judge for reasoning quality.")
    p.add_argument("--predictions", nargs="+", required=True,
                   help="path:label entries, e.g. preds.jsonl:structured_cot")
    p.add_argument("--per-method", type=int, default=50)
    p.add_argument("--backend", choices=["qwen", "anthropic", "openai"], default="qwen")
    p.add_argument("--judge-model", default=None,
                   help="HF id for the local judge (independent of the eval model, "
                        "e.g. 01-ai/Yi-1.5-9B-Chat). Only used by the local backend.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    call = _make_backend(args.backend, args.judge_model)
    summary: dict[str, dict] = {}

    for spec in args.predictions:
        path_str, _, label = spec.partition(":")
        path = Path(path_str)
        records = load_predictions(path)
        label = label or path.stem
        sample = _sample(records, args.per_method, args.seed)

        scores: list[int] = []
        details: list[dict] = []
        for rec in sample:
            prompt = JUDGE_TEMPLATE.format(
                question=rec.get("original_question") or rec.get("question", ""),
                findings=str(rec.get("mr_findings", ""))[:1200],
                gold=_gold_rationale(rec),
                reasoning=_model_reasoning(rec),
            )
            raw = call(prompt)
            score = _parse_score(raw)
            if score is not None:
                scores.append(score)
            details.append({"case_id": rec.get("case_id"), "score": score})

        summary[label] = {
            "n_sampled": len(sample),
            "n_scored": len(scores),
            "mean_judge_score": statistics.mean(scores) if scores else None,
            "score_distribution": {s: scores.count(s) for s in range(1, 6)},
            "details": details,
        }
        m = summary[label]["mean_judge_score"]
        print(f"{label:<20} n={len(scores):>3} mean_judge_score={m if m is None else round(m, 3)}")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved judge summary to {args.output_json}")


if __name__ == "__main__":
    main()
