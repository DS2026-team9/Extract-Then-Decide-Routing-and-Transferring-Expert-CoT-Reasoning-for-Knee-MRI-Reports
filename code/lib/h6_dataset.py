"""Build H6 supervised fine-tuning examples from KneeCoT CoT annotations."""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

from code.lib.data_loader import (
    VQARow,
    _case_id,
    _first_value,
    _iter_json_files,
    _load_case,
    complexity_score,
    load_vqa_rows,
)
from code.lib.h6_config import H6_MAX_REPORT_CASES, H6_MAX_VQA_EXAMPLES
from code.lib.prompts import load_prompt_template, render_prompt


@dataclass
class SFTExample:
    task: str
    case_id: str
    split: str
    system_prompt: str
    user_prompt: str
    assistant_response: str
    complexity_score: int = 0
    question_type: str = ""

    def to_messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.user_prompt},
            {"role": "assistant", "content": self.assistant_response},
        ]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["messages"] = self.to_messages()
        return payload


def _case_fields(case: dict[str, Any], path: Path) -> tuple[str, str, str]:
    cid = _case_id(case, path)
    examination_method = str(_first_value(case, "Examination Method", "检查方法") or "").strip()
    mr_findings = str(_first_value(case, "MR Findings", "MR表现") or "").strip()
    return cid, examination_method, mr_findings


def _case_cot_2(case: dict[str, Any]) -> str:
    qa_root = _first_value(case, "Q&A Data", "问答数据")
    if not isinstance(qa_root, dict):
        return ""
    return str(_first_value(qa_root, "CoT_2", "cot_2") or "").strip()


def _render_vqa_user(
    *,
    case_id: str,
    examination_method: str,
    mr_findings: str,
    question: str,
) -> str:
    template = load_prompt_template("h6_vqa_user")
    return render_prompt(
        template,
        serial_number=case_id,
        examination_method=examination_method,
        mr_findings=mr_findings,
        question=question,
    )


def _render_report_user(
    *,
    case_id: str,
    examination_method: str,
    mr_findings: str,
) -> str:
    template = load_prompt_template("h6_report_user")
    return render_prompt(
        template,
        serial_number=case_id,
        examination_method=examination_method,
        mr_findings=mr_findings,
        question="",
    )


def build_vqa_sft_example(row: VQARow) -> SFTExample | None:
    if row.gold_yes_no not in {"Yes", "No"}:
        return None
    system_prompt = load_prompt_template("h6_vqa_system").strip()
    user_prompt = _render_vqa_user(
        case_id=row.case_id,
        examination_method=row.examination_method,
        mr_findings=row.mr_findings,
        question=row.question,
    )
    assistant_response = row.gold_answer.strip()
    if not assistant_response:
        return None
    return SFTExample(
        task="vqa_cot",
        case_id=row.case_id,
        split=row.split,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        assistant_response=assistant_response,
        complexity_score=row.complexity_score,
        question_type=row.question_type,
    )


def build_report_sft_example(
    *,
    case_id: str,
    split: str,
    examination_method: str,
    mr_findings: str,
    cot_2: str,
    complexity: int,
) -> SFTExample | None:
    if not mr_findings or not cot_2:
        return None
    system_prompt = load_prompt_template("h6_report_system").strip()
    user_prompt = _render_report_user(
        case_id=case_id,
        examination_method=examination_method,
        mr_findings=mr_findings,
    )
    return SFTExample(
        task="report_cot",
        case_id=case_id,
        split=split,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        assistant_response=cot_2,
        complexity_score=complexity,
    )


def _stratified_sample(rows: list[VQARow], limit: int, seed: int) -> list[VQARow]:
    if limit <= 0 or len(rows) <= limit:
        return rows
    rng = random.Random(seed)
    by_complexity: dict[int, list[VQARow]] = {}
    for row in rows:
        by_complexity.setdefault(row.complexity_score, []).append(row)
    selected: list[VQARow] = []
    per_bucket = max(1, limit // max(len(by_complexity), 1))
    for bucket_rows in by_complexity.values():
        rng.shuffle(bucket_rows)
        selected.extend(bucket_rows[:per_bucket])
    if len(selected) < limit:
        remaining = [row for row in rows if row not in selected]
        rng.shuffle(remaining)
        selected.extend(remaining[: limit - len(selected)])
    return selected[:limit]


def _sample_case_paths(paths: list[Path], limit: int, seed: int) -> list[Path]:
    if limit <= 0 or len(paths) <= limit:
        return paths
    rng = random.Random(seed)
    shuffled = list(paths)
    rng.shuffle(shuffled)
    return shuffled[:limit]


def build_h6_sft_examples(
    data_dir: Path,
    *,
    split: str = "train",
    max_report_cases: int = H6_MAX_REPORT_CASES,
    max_vqa_examples: int = H6_MAX_VQA_EXAMPLES,
    seed: int = 42,
    tasks: set[str] | None = None,
) -> list[SFTExample]:
    enabled = tasks or {"vqa_cot", "report_cot"}
    examples: list[SFTExample] = []

    if "vqa_cot" in enabled:
        vqa_rows = load_vqa_rows(
            data_dir,
            split=split,
            question_types={"yes_no"},
        )
        sampled_rows = _stratified_sample(vqa_rows, max_vqa_examples, seed)
        for row in sampled_rows:
            example = build_vqa_sft_example(row)
            if example:
                examples.append(example)

    if "report_cot" in enabled:
        case_paths = list(_iter_json_files(data_dir, split))
        sampled_paths = _sample_case_paths(case_paths, max_report_cases, seed + 1)
        for path in sampled_paths:
            case = _load_case(path)
            cid, examination_method, mr_findings = _case_fields(case, path)
            cot_2 = _case_cot_2(case)
            example = build_report_sft_example(
                case_id=cid,
                split=split,
                examination_method=examination_method,
                mr_findings=mr_findings,
                cot_2=cot_2,
                complexity=complexity_score(case),
            )
            if example:
                examples.append(example)

    rng = random.Random(seed + 2)
    rng.shuffle(examples)
    return examples


def save_sft_jsonl(examples: list[SFTExample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example.to_dict(), ensure_ascii=False) + "\n")


def load_sft_jsonl(path: Path | str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    jsonl_path = Path(path)
    with jsonl_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_fewshot_vqa_prompt(
    *,
    case_id: str,
    examination_method: str,
    mr_findings: str,
    question: str,
    demonstrations: list[SFTExample],
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) with embedded CoT demonstrations."""
    system_prompt = load_prompt_template("h6_vqa_system").strip()
    demo_blocks: list[str] = []
    for idx, demo in enumerate(demonstrations, start=1):
        demo_blocks.append(
            f"Example {idx}:\n"
            f"{demo.user_prompt.strip()}\n"
            f"Reference answer:\n{demo.assistant_response.strip()}"
        )
    user_prompt = (
        "Use the same reasoning style as the examples below.\n\n"
        + "\n\n".join(demo_blocks)
        + "\n\nNow answer this case:\n"
        + _render_vqa_user(
            case_id=case_id,
            examination_method=examination_method,
            mr_findings=mr_findings,
            question=question,
        )
    )
    return system_prompt, user_prompt


def select_fewshot_demonstrations(
    examples: list[SFTExample],
    *,
    n_examples: int,
    seed: int = 42,
) -> list[SFTExample]:
    vqa_examples = [example for example in examples if example.task == "vqa_cot"]
    rng = random.Random(seed)
    rng.shuffle(vqa_examples)
    return vqa_examples[:n_examples]


_DEMO_QUESTION_RE = re.compile(r"Question:\s*(.+)")


def _demo_question(example: SFTExample) -> str:
    """Recover the demonstration's question text from its rendered user prompt."""
    match = _DEMO_QUESTION_RE.search(example.user_prompt)
    return match.group(1).strip() if match else ""


def bucket_demonstrations_by_variant(
    examples: list[SFTExample],
) -> dict[str, list[SFTExample]]:
    """Group vqa_cot demos by structured-CoT prompt variant (pathology/negation/threshold).

    Uses the same router as the structured-CoT arm so that type-matched few-shot
    demonstrations parallel the question-type routing used elsewhere.
    """
    from code.lib.polarity import select_cot_prompt_variant

    buckets: dict[str, list[SFTExample]] = {}
    for example in examples:
        if example.task != "vqa_cot":
            continue
        variant = select_cot_prompt_variant(_demo_question(example))
        buckets.setdefault(variant, []).append(example)
    return buckets


def select_fewshot_demonstrations_type_matched(
    buckets: dict[str, list[SFTExample]],
    query_question: str,
    *,
    n_examples: int,
    seed: int = 42,
) -> list[SFTExample]:
    """Pick demos from the query's CoT-variant bucket, topping up globally if short."""
    from code.lib.polarity import select_cot_prompt_variant

    variant = select_cot_prompt_variant(query_question)
    rng = random.Random(seed + abs(hash(variant)) % 10_000)
    pool = list(buckets.get(variant, []))
    rng.shuffle(pool)
    chosen = pool[:n_examples]
    if len(chosen) < n_examples:
        leftovers = [ex for b in buckets.values() for ex in b if ex not in chosen]
        rng.shuffle(leftovers)
        chosen.extend(leftovers[: n_examples - len(chosen)])
    return chosen


def iter_report_eval_cases(
    data_dir: Path,
    *,
    split: str = "test",
    max_cases: int | None = None,
) -> Iterator[tuple[str, str, str, str, str]]:
    """Yield (case_id, exam_method, mr_findings, cot_1, cot_2) for report evaluation."""
    count = 0
    for path in _iter_json_files(data_dir, split):
        case = _load_case(path)
        cid, examination_method, mr_findings = _case_fields(case, path)
        qa_root = _first_value(case, "Q&A Data", "问答数据")
        if not isinstance(qa_root, dict):
            continue
        cot_1 = str(_first_value(qa_root, "CoT_1", "cot_1") or "").strip()
        cot_2 = str(_first_value(qa_root, "CoT_2", "cot_2") or "").strip()
        if not mr_findings or not cot_2:
            continue
        yield cid, examination_method, mr_findings, cot_1, cot_2
        count += 1
        if max_cases is not None and count >= max_cases:
            break
