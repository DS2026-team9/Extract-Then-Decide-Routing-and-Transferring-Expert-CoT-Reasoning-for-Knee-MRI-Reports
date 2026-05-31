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
TARGET_FINDING: ACL
ORIGINAL_QUESTION_TYPE: pathology_exists
REPORT_EVIDENCE: ACL signal is increased.
MEDICAL_STATUS: abnormal
ANSWER_RULE: pathology_exists + abnormal -> Yes
QUESTION_ANSWER_TO_ORIGINAL_QUESTION: Yes
</REASONING_CHAIN>
<ANSWER_CHECK>
ORIGINAL_QUESTION_ANSWERED: Yes
CONSISTENT_WITH_RULE: Yes
</ANSWER_CHECK>
<FINAL_DIAGNOSIS>Yes</FINAL_DIAGNOSIS>"""
    assert extract_yes_no(output, prompt_type="cot") == "Yes"
    assert extract_reasoning_chain(output) is not None
    assert "TARGET_FINDING:" in extract_reasoning_chain(output)

    legacy = """<REASONING_CHAIN>
OBSERVATION: ACL signal is increased.
RELEVANCE: This relates to ACL injury.
CONCLUSION: The question asks whether ACL injury is present. Answer: Yes
</REASONING_CHAIN>
<FINAL_DIAGNOSIS>Yes</FINAL_DIAGNOSIS>"""
    assert extract_yes_no(legacy, prompt_type="cot") == "Yes"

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
        question_block="Original question:\nIs there ACL injury?\n",
    )
    assert "TARGET_FINDING:" in prompt
    assert "QUESTION_CONDITION:" in prompt
    assert "ACL injury?" in prompt
    assert "Case ID:" not in prompt

    system = load_prompt_template("cot_system")
    assert "ORIGINAL QUESTION" in system


def test_negation_reframe():
    from code.lib.negation import invert_yes_no, model_question_for_prompt, reframe_negated_question, requires_label_inversion
    from code.lib.negation import align_pred_with_finding_status

    q = "该患者本次膝关节 MRI 检查，后交叉韧带是否未见明确异常？"
    reframed, changed = reframe_negated_question(q)
    assert changed
    assert "是否存在" in reframed
    assert "是否未见" not in reframed

    model_q, reframed_flag, question_block, original = model_question_for_prompt(q)
    assert reframed_flag
    assert "ORIGINAL question" in question_block or "Original question" in question_block
    assert original == q

    q2 = "该患者本次膝关节 MRI 检查，右侧膝关节各骨对合是否正常？"
    reframed2, _ = reframe_negated_question(q2)
    assert "是否异常" in reframed2

    q3 = "该患者本次膝关节 MRI 检查，关节面软骨是否光整？"
    reframed3, changed3 = reframe_negated_question(q3)
    assert changed3
    assert "是否不光整" in reframed3

    assert requires_label_inversion(q3)
    assert invert_yes_no("Yes") == "No"
    assert invert_yes_no("No") == "Yes"

    from code.lib.inference import _finalize_prediction

    raw = (
        "OBSERVATION: 后交叉韧带信号正常。\n"
        "RELEVANCE: 无异常。\n"
        "FINDING_STATUS: normal\n"
        "CONCLUSION: Answer: No\n"
        "<FINAL_DIAGNOSIS>No</FINAL_DIAGNOSIS>"
    )
    pred, repair = _finalize_prediction(
        question=q,
        model_question=reframed,
        raw_output=raw,
        prompt_type="cot",
        question_reframed=True,
    )
    assert pred == "Yes"
    assert repair is None

    q_smooth = "该患者本次膝关节 MRI 检查，关节面软骨是否光整？"
    raw_smooth = (
        "OBSERVATION: Joint surface cartilage appears smooth.\n"
        "RELEVANCE: No irregularity described.\n"
        "FINDING_STATUS: normal\n"
        "CONCLUSION: Answer: Yes\n"
        "<FINAL_DIAGNOSIS>Yes</FINAL_DIAGNOSIS>"
    )
    reframed_smooth, _ = reframe_negated_question(q_smooth)
    assert align_pred_with_finding_status("Yes", raw_smooth) == "No"
    pred_smooth, _ = _finalize_prediction(
        question=q_smooth,
        model_question=reframed_smooth,
        raw_output=raw_smooth,
        prompt_type="cot",
        question_reframed=True,
    )
    assert pred_smooth == "Yes"


def test_polarity_repair():
    from code.lib.inference import _finalize_prediction
    from code.lib.polarity import (
        classify_question_type,
        expected_yes_no,
        extract_structured_cot_fields,
        repair_from_structured_fields,
        should_route_to_direct,
    )

    q = "该患者本次膝关节 MRI 检查，关节面软骨是否光整？"
    assert classify_question_type(q) == "morphology_normal"
    assert not should_route_to_direct(q)

    raw = """<REASONING_CHAIN>
TARGET_FINDING: joint surface cartilage
ORIGINAL_QUESTION_TYPE: morphology_normal
REPORT_EVIDENCE: Cartilage appears smooth.
MEDICAL_STATUS: normal
ANSWER_RULE: morphology_normal + normal -> Yes
QUESTION_ANSWER_TO_ORIGINAL_QUESTION: Yes
</REASONING_CHAIN>
<ANSWER_CHECK>
ORIGINAL_QUESTION_ANSWERED: Yes
CONSISTENT_WITH_RULE: Yes
</ANSWER_CHECK>
<FINAL_DIAGNOSIS>No</FINAL_DIAGNOSIS>"""

    fields = extract_structured_cot_fields(raw)
    assert fields["QUESTION_TYPE"] == "morphology_normal"
    assert fields["MEDICAL_STATUS"] == "normal"
    assert expected_yes_no("morphology_normal", "normal") == "Yes"

    pred, repair = _finalize_prediction(
        question=q,
        model_question="该患者本次膝关节 MRI 检查，关节面软骨是否不光整？",
        raw_output=raw,
        prompt_type="cot",
        question_reframed=True,
    )
    assert pred == "Yes"
    assert repair in {"original_answer_field", "structured_field_repair"}

    repaired, tag = repair_from_structured_fields(
        question=q,
        model_pred="No",
        raw_output="""<REASONING_CHAIN>
TARGET_FINDING: cartilage
ORIGINAL_QUESTION_TYPE: morphology_normal
REPORT_EVIDENCE: smooth cartilage
MEDICAL_STATUS: normal
ANSWER_RULE: morphology_normal + normal -> Yes
</REASONING_CHAIN>
<FINAL_DIAGNOSIS>No</FINAL_DIAGNOSIS>""",
        question_reframed=True,
    )
    assert repaired == "Yes"
    assert tag == "structured_field_repair"

    q_exist = "该患者本次膝关节 MRI 检查，前交叉韧带是否存在损伤？"
    assert should_route_to_direct(q_exist) or classify_question_type(q_exist) == "pathology_exists"


def test_threshold_repair():
    from code.lib.inference import _finalize_prediction
    from code.lib.polarity import (
        apply_evidence_threshold_repair,
        classify_question_subtype,
        classify_question_type,
        extract_structured_cot_fields,
        resolve_disagreement,
    )

    q = "该患者本次膝关节 MRI 检查，半月板内高信号是否达关节面边缘？"
    assert classify_question_type(q) == "pathology_exists"
    assert classify_question_subtype(q) == "surface_reach_or_extension"

    raw = """<REASONING_CHAIN>
TARGET_FINDING: meniscus
ORIGINAL_QUESTION_TYPE: pathology_exists
QUESTION_SUBTYPE: surface_reach_or_extension
QUESTION_CONDITION: meniscus high signal reaches the articular surface edge
REPORT_EVIDENCE: meniscus high signal is seen
EVIDENCE_STRENGTH: partial_or_indirect
MEDICAL_STATUS: abnormal
ANSWER_RULE: partial evidence is not enough
QUESTION_ANSWER_TO_ORIGINAL_QUESTION: Yes
</REASONING_CHAIN>
<FINAL_DIAGNOSIS>Yes</FINAL_DIAGNOSIS>"""

    fields = extract_structured_cot_fields(raw)
    repaired, tag = apply_evidence_threshold_repair(q, "Yes", fields)
    assert repaired == "No"
    assert tag == "threshold_repair"

    pred, repair = _finalize_prediction(
        question=q,
        model_question=q,
        raw_output=raw,
        prompt_type="cot",
        question_reframed=False,
    )
    assert pred == "No"
    assert repair == "threshold_repair"

    q_acl = "该患者本次膝关节 MRI 检查，前交叉韧带连续性是否清晰？"
    assert classify_question_type(q_acl) == "normality_confirmed"
    assert classify_question_subtype(q_acl) == "continuity_condition"

    resolved, strategy = resolve_disagreement(
        question=q,
        direct_pred="No",
        cot_pred="Yes",
        cot_raw_output=raw,
        question_reframed=False,
    )
    assert resolved == "No"
    assert strategy == "direct_no_conservative"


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


def test_parsing_malformed_cot():
    from code.lib.parsing import extract_final_diagnosis, extract_reasoning_chain, extract_yes_no

    raw = """OBSERVATION: 后交叉韧带未见明显异常信号。
RELEVANCE: 这表明后交叉韧带正常。
CONCLUSION: Answer: Yes
<FINAL DIAGNOSIS>Yes</FINAL_DIAGNOSIS>
</REASONING_CHAIN>
<FINAL_DIAGNOSIS>Yes</FINAL_DIAGNOSIS>"""
    assert extract_reasoning_chain(raw) is not None
    assert "OBSERVATION:" in extract_reasoning_chain(raw)
    assert extract_final_diagnosis(raw) == "Yes"
    assert extract_yes_no(raw, prompt_type="cot") == "Yes"


def test_reasoning_quality():
    from code.lib.reasoning_quality import (
        anatomical_relevance,
        reason_answer_consistent,
        reason_answer_contradiction,
        summarize_reasoning_quality,
    )

    consistent = {
        "case_id": "GJB1",
        "question": "Is there ACL injury?",
        "pred_yes_no": "Yes",
        "raw_output": (
            "OBSERVATION: ACL shows abnormal signal.\n"
            "RELEVANCE: Supports ACL injury.\n"
            "CONCLUSION: Answer: Yes\n"
            "<FINAL_DIAGNOSIS>Yes</FINAL_DIAGNOSIS>"
        ),
    }
    assert anatomical_relevance(consistent["question"], consistent["raw_output"]) is True
    assert reason_answer_consistent(consistent["question"], consistent["raw_output"], "Yes") is True
    assert reason_answer_contradiction(consistent["question"], consistent["raw_output"], "Yes") is False

    negated = {
        "case_id": "GJB2",
        "question": "该患者本次膝关节 MRI 检查，前交叉韧带是否未见明确异常？",
        "pred_yes_no": "No",
        "raw_output": (
            "OBSERVATION: 前交叉韧带未见明确异常。\n"
            "RELEVANCE: 正常结构。\n"
            "CONCLUSION: Answer: Yes\n"
            "<FINAL_DIAGNOSIS>No</FINAL_DIAGNOSIS>"
        ),
    }
    assert reason_answer_consistent(negated["question"], negated["raw_output"], "No") is False
    assert reason_answer_contradiction(negated["question"], negated["raw_output"], "No") is True

    summary = summarize_reasoning_quality([consistent, negated])
    assert summary["n_scored"] == 2
    assert summary["reason_answer_consistency_rate"] == 0.5
    assert summary["contradiction_rate"] == 0.5


if __name__ == "__main__":
    test_parse_yes_no()
    test_cot_parsing()
    test_echo_normalization()
    test_prompt_render()
    test_negation_reframe()
    test_polarity_repair()
    test_threshold_repair()
    test_load_sample_case()
    test_metrics()
    test_coverage_penalized_metrics()
    test_parsing_malformed_cot()
    test_reasoning_quality()
    print("All smoke tests passed.")
