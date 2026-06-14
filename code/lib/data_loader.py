"""Load KneeCoT JSON cases and expand them into flat VQA rows."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

from code.lib.config import (
    AMBIGUITY_MARKERS,
    TASK_LABEL_FIELDS,
    TASK_LABEL_FIELDS_ZH,
)


@dataclass
class VQARow:
    case_id: str
    question: str
    question_type: str
    examination_method: str
    mr_findings: str
    gold_answer: str
    gold_yes_no: str | None
    complexity_score: int
    is_ambiguous: bool
    split: str


def _first_value(case: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in case and case[key] not in (None, ""):
            return case[key]
    return None


def _nested_task_labels(case: dict[str, Any]) -> dict[str, Any]:
    for outer in ("Label", "标签"):
        label = case.get(outer)
        if not isinstance(label, dict):
            continue
        for inner in ("Label", "标签"):
            inner_label = label.get(inner)
            if not isinstance(inner_label, dict):
                continue
            for task_key in ("Task Label", "任务标签"):
                task = inner_label.get(task_key)
                if isinstance(task, dict):
                    return task
    return {}


def _qa_pairs(case: dict[str, Any]) -> list[dict[str, Any]]:
    qa_root = _first_value(case, "Q&A Data", "问答数据")
    if not isinstance(qa_root, dict):
        return []
    pairs = _first_value(qa_root, "QA Pairs", "qa_pairs")
    if isinstance(pairs, list):
        return [pair for pair in pairs if isinstance(pair, dict)]
    return []


def _pair_field(pair: dict[str, Any], *keys: str) -> str:
    value = _first_value(pair, *keys)
    return str(value or "").strip()


def _iter_json_files(data_dir: Path, split: str) -> Iterator[Path]:
    split_dir = data_dir / f"{split}_data"
    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"Expected split directory not found: {split_dir}\n"
            f"Place KneeCoT under {data_dir} with train_data/ and test_data/."
        )
    yield from sorted(split_dir.rglob("*.json"))


def _load_case(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _case_id(case: dict[str, Any], path: Path) -> str:
    return str(_first_value(case, "Serial Number", "顺序编号") or path.parent.name)


def complexity_score(case: dict[str, Any]) -> int:
    task = _nested_task_labels(case)
    count = 0
    for field in TASK_LABEL_FIELDS:
        if task.get(field) is True:
            count += 1
    for field in TASK_LABEL_FIELDS_ZH:
        if task.get(field) is True:
            count += 1
    return count


def is_ambiguous_case(case: dict[str, Any]) -> bool:
    findings = str(_first_value(case, "MR Findings", "MR表现") or "").lower()
    return any(marker.lower() in findings for marker in AMBIGUITY_MARKERS)


def parse_yes_no(answer: str) -> str | None:
    text = answer.strip()
    lower = text.lower()
    if lower.startswith("yes") or text.startswith("是"):
        return "Yes"
    if lower.startswith("no") or text.startswith("否"):
        return "No"
    return None


def expand_case_to_rows(
    case: dict[str, Any],
    *,
    case_id: str,
    split: str,
    question_types: set[str] | None = None,
) -> list[VQARow]:
    qa_pairs = _qa_pairs(case)
    if not qa_pairs:
        return []

    complexity = complexity_score(case)
    ambiguous = is_ambiguous_case(case)
    examination_method = str(_first_value(case, "Examination Method", "检查方法") or "").strip()
    mr_findings = str(_first_value(case, "MR Findings", "MR表现") or "").strip()

    rows: list[VQARow] = []
    for pair in qa_pairs:
        q_type = _pair_field(pair, "Type", "type")
        if question_types and q_type not in question_types:
            continue

        question = _pair_field(pair, "Question", "question")
        gold_answer = _pair_field(pair, "Answer", "answer")
        if not question or not gold_answer:
            continue

        rows.append(
            VQARow(
                case_id=case_id,
                question=question,
                question_type=q_type,
                examination_method=examination_method,
                mr_findings=mr_findings,
                gold_answer=gold_answer,
                gold_yes_no=parse_yes_no(gold_answer),
                complexity_score=complexity,
                is_ambiguous=ambiguous,
                split=split,
            )
        )
    return rows


def load_vqa_rows(
    data_dir: Path,
    *,
    split: str = "test",
    question_types: set[str] | None = None,
    max_cases: int | None = None,
    skip_cases: int = 0,
    case_ids: set[str] | None = None,
) -> list[VQARow]:
    rows: list[VQARow] = []
    seen_cases = 0
    skipped = 0

    for json_path in _iter_json_files(data_dir, split):
        case = _load_case(json_path)
        cid = _case_id(case, json_path)
        if case_ids and cid not in case_ids:
            continue

        case_rows = expand_case_to_rows(
            case,
            case_id=cid,
            split=split,
            question_types=question_types,
        )
        if not case_rows:
            continue

        if skipped < skip_cases:
            skipped += 1
            continue

        rows.extend(case_rows)
        seen_cases += 1
        if max_cases is not None and seen_cases >= max_cases:
            break

    return rows


def save_rows_jsonl(rows: list[VQARow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")


def load_rows_jsonl(path: Path) -> list[VQARow]:
    rows: list[VQARow] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            rows.append(VQARow(**payload))
    return rows


def load_case_cot_references(
    data_dir: Path,
    *,
    split: str = "test",
) -> dict[str, tuple[str, str]]:
    """Load case-level KneeCoT reference CoT_1 / CoT_2 annotations keyed by case ID."""
    references: dict[str, tuple[str, str]] = {}
    for json_path in _iter_json_files(data_dir, split):
        case = _load_case(json_path)
        cid = _case_id(case, json_path)
        qa_root = _first_value(case, "Q&A Data", "问答数据")
        if not isinstance(qa_root, dict):
            continue
        cot_1 = str(_first_value(qa_root, "CoT_1", "cot_1") or "").strip()
        cot_2 = str(_first_value(qa_root, "CoT_2", "cot_2") or "").strip()
        if cot_1 or cot_2:
            references[cid] = (cot_1, cot_2)
    return references


def complexity_group(score: int) -> str:
    if score <= 1:
        return "simple"
    if score == 2:
        return "moderate"
    return "complex"
