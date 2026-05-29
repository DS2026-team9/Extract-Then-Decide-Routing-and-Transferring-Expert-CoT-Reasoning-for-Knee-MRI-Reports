"""Smoke tests for H5 pipeline (no GPU required)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import json

from code.lib.data_loader import load_vqa_rows, parse_yes_no
from code.lib.metrics import compute_yes_no_metrics
from code.lib.parsing import extract_reasoning_chain, extract_yes_no
from code.lib.prompts import load_prompt_template, render_prompt

SAMPLE_CASE = REPO_ROOT / "code" / "tests" / "sample_case.json.example"


def test_parse_yes_no():
    assert parse_yes_no("Yes. Imaging shows ACL injury.") == "Yes"
    assert parse_yes_no("No. ACL appears intact.") == "No"


def test_cot_parsing():
    output = """<REASONING_CHAIN>
OBSERVATION: ACL signal is increased.
RELEVANCE: This relates to ACL injury.
CONCLUSION: The question asks whether ACL injury is present. Answer: Yes
</REASONING_CHAIN>
<FINAL_DIAGNOSIS>Yes</FINAL_DIAGNOSIS>"""
    assert extract_yes_no(output, prompt_type="cot") == "Yes"
    assert extract_reasoning_chain(output) is not None
    assert "OBSERVATION:" in extract_reasoning_chain(output)

    unclosed = """<REASONING_CHAIN>
OBSERVATION: ACL appears intact.
RELEVANCE: No tear signal.
CONCLUSION: Answer: No
</REASONING_CHAIN>
<FINAL_DIAGNOSIS>No"""
    assert extract_yes_no(unclosed, prompt_type="cot") == "No"

    two_stage = """<REASONING_CHAIN>
OBSERVATION: Meniscus signal normal.
RELEVANCE: No tear described.
CONCLUSION: Answer: No
</REASONING_CHAIN>
<FINAL_DIAGNOSIS>No</FINAL_DIAGNOSIS>"""
    assert extract_yes_no(two_stage, prompt_type="cot") == "No"

    prose_only = "The patient's knee shows no ACL tear and no abnormal signal."
    assert extract_yes_no(prose_only, prompt_type="cot") is None


def test_echo_normalization():
    from code.lib.parsing import normalize_model_output

    echoed = "Case ID: GJB1\nExamination: MRI\n<REASONING_CHAIN>\nx\n</REASONING_CHAIN>\n<FINAL_DIAGNOSIS>\nYes\n</FINAL_DIAGNOSIS>"
    cleaned = normalize_model_output(echoed)
    assert cleaned.startswith("<REASONING_CHAIN>")
    assert extract_yes_no(cleaned, prompt_type="cot") == "Yes"


def test_prompt_render():
    template = load_prompt_template("cot")
    prompt = render_prompt(
        template,
        serial_number="GJB1",
        examination_method="MRI knee",
        mr_findings="ACL signal increase",
        question="Is there ACL injury?",
    )
    assert "OBSERVATION:" in prompt
    assert "ACL injury?" in prompt
    assert "Case ID:" not in prompt

    system = load_prompt_template("cot_system")
    assert "negated" in system.lower()
    assert "是否未见明显异常" in system


def test_load_sample_case():
    data_dir = REPO_ROOT / "data" / "kneecot"
    if not (data_dir / "test_data").is_dir():
        # Bootstrap one case from example for local smoke test
        case_dir = data_dir / "test_data" / "GJB0001137"
        case_dir.mkdir(parents=True, exist_ok=True)
        case_path = case_dir / "case.json"
        if not case_path.is_file() and SAMPLE_CASE.is_file():
            case_path.write_text(SAMPLE_CASE.read_text(encoding="utf-8"), encoding="utf-8")

    rows = load_vqa_rows(data_dir, split="test", question_types={"yes_no"}, max_cases=1)
    assert rows
    assert rows[0].gold_yes_no in {"Yes", "No"}


def test_metrics():
    metrics = compute_yes_no_metrics(["Yes", "No", "Yes"], ["Yes", "Yes", "Yes"])
    assert metrics.accuracy > 0


def test_coverage_penalized_metrics():
    from code.lib.metrics import summarize_predictions

    records = [
        {"gold_yes_no": "Yes", "pred_yes_no": "Yes"},
        {"gold_yes_no": "No", "pred_yes_no": "No"},
        {"gold_yes_no": "Yes", "pred_yes_no": None},
    ]
    summary = summarize_predictions(records)
    assert summary["n_parsed"] == 2
    assert summary["parse_rate"] == 2 / 3
    # 2 correct / 3 gold-labeled rows
    assert abs(summary["accuracy_coverage_penalized"] - 2 / 3) < 1e-9
    # parsed-only accuracy ignores the unparsed row
    assert summary["accuracy"] == 1.0


if __name__ == "__main__":
    test_parse_yes_no()
    test_cot_parsing()
    test_echo_normalization()
    test_prompt_render()
    test_load_sample_case()
    test_metrics()
    test_coverage_penalized_metrics()
    print("All smoke tests passed.")
