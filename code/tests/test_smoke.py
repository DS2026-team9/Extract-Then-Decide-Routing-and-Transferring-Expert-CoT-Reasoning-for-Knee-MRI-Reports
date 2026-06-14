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
    template = load_prompt_template("cot_pathology")
    prompt = render_prompt(
        template,
        serial_number="GJB1",
        examination_method="MRI knee",
        mr_findings="ACL signal increase",
        question="Is there ACL injury?",
        question_block="Original question:\nIs there ACL injury?\n",
    )
    assert "TARGET_FINDING:" in prompt
    assert "ORIGINAL_QUESTION_TYPE:" in prompt
    assert "ACL injury?" in prompt
    assert "Do not output FINAL_DIAGNOSIS" in prompt

    system = load_prompt_template("cot_system")
    assert "extract" in system.lower()
    assert "FINAL_DIAGNOSIS" in system

    from code.lib.polarity import select_cot_prompt_variant

    q_neg = "该患者本次膝关节 MRI 检查，后交叉韧带是否未见明确异常？"
    assert select_cot_prompt_variant(q_neg) == "cot_negation"
    q_thr = "该患者本次膝关节 MRI 检查，半月板内高信号是否达关节面边缘？"
    assert select_cot_prompt_variant(q_thr) == "cot_threshold"
    q_path = "该患者本次膝关节 MRI 检查，前交叉韧带是否存在损伤？"
    assert select_cot_prompt_variant(q_path) == "cot_pathology"


def test_negation_reframe():
    from code.lib.negation import invert_yes_no, model_question_for_prompt, reframe_negated_question, requires_label_inversion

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
    assert repair == "extract_decide"

    q_smooth = "该患者本次膝关节 MRI 检查，关节面软骨是否光整？"
    raw_smooth = """<REASONING_CHAIN>
TARGET_FINDING: joint surface cartilage
ORIGINAL_QUESTION_TYPE: morphology_normal
REPORT_EVIDENCE: Joint surface cartilage appears smooth.
MEDICAL_STATUS: normal
</REASONING_CHAIN>"""
    reframed_smooth, _ = reframe_negated_question(q_smooth)
    pred_smooth, repair_smooth = _finalize_prediction(
        question=q_smooth,
        model_question=reframed_smooth,
        raw_output=raw_smooth,
        prompt_type="cot",
        question_reframed=True,
    )
    assert pred_smooth == "Yes"
    assert repair_smooth == "extract_decide"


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
    assert repair == "extract_decide"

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
    assert tag == "extract_decide"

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
    assert repair == "extract_decide"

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


def test_extract_then_decide_coverage_fixes():
    from code.lib.inference import _finalize_prediction
    from code.lib.polarity import (
        classify_question_type,
        extract_structured_cot_fields,
        existence_like_question,
    )

    q = "该患者本次膝关节 MRI 检查，关节周围软组织是否见渗出？"
    assert classify_question_type(q) == "pathology_exists"
    assert existence_like_question(q)

    raw_loose = """<REASONING_CHAIN>
TARGET_FINDING: 关节周围软组织
<ORIGINAL-question_type>pathology_exists</ORIGINAL-question_type>
QUESTION_SUBTYPE: general_presence
REPORT_EVIDENCE: 关节周围软组织见渗出。
<MEDICAL_STATUS>abnormal</MEDICAL_STATUS>
</REASONING_CHAIN>"""

    fields = extract_structured_cot_fields(raw_loose)
    assert fields["QUESTION_TYPE"] == "pathology_exists"
    assert fields["MEDICAL_STATUS"] == "abnormal"

    pred, repair = _finalize_prediction(
        question=q,
        model_question=q,
        raw_output=raw_loose,
        prompt_type="cot",
        question_reframed=False,
    )
    assert pred == "Yes"
    assert repair == "extract_decide"

    q_degree = "该患者本次膝关节 MRI 检查，关节周围软组织是否见渗出？"
    raw_degree = """<REASONING_CHAIN>
TARGET_FINDING: 关节周围软组织
QUESTION_SUBTYPE: general_presence
REPORT_EVIDENCE: 关节周围软组织见渗出。
MEDICAL_STATUS: abnormal
</REASONING_CHAIN>"""
    pred_degree, repair_degree = _finalize_prediction(
        question=q_degree,
        model_question=q_degree,
        raw_output=raw_degree,
        prompt_type="cot",
        question_reframed=False,
    )
    assert pred_degree == "Yes"
    assert repair_degree in {"extract_decide", "extract_decide_existence_fallback"}

    # Fix 1: lexical lock overrides wrong model QUESTION_TYPE (光整 + morphology_abnormal)
    q_smooth = "该患者本次膝关节 MRI 检查，关节面软骨是否光整？"
    raw_wrong_type = """<REASONING_CHAIN>
TARGET_FINDING: cartilage
ORIGINAL_QUESTION_TYPE: morphology_abnormal
REPORT_EVIDENCE: Cartilage surface irregularity noted.
MEDICAL_STATUS: abnormal
</REASONING_CHAIN>"""
    pred_smooth, repair_smooth = _finalize_prediction(
        question=q_smooth,
        model_question=q_smooth,
        raw_output=raw_wrong_type,
        prompt_type="cot",
        question_reframed=False,
    )
    assert pred_smooth == "No"
    assert repair_smooth == "extract_decide"

    # Fix 2: infer status from evidence when MEDICAL_STATUS missing
    q_signal = "该患者本次膝关节 MRI 检查，左股骨下段是否见少许稍高信号影？"
    raw_no_status = """<REASONING_CHAIN>
TARGET_FINDING: 股骨下段
ORIGINAL-question_type: pathology_exists
REPORT_EVIDENCE: 股骨下段见少许稍高信号影。
</REASONING_CHAIN>"""
    pred_signal, repair_signal = _finalize_prediction(
        question=q_signal,
        model_question=q_signal,
        raw_output=raw_no_status,
        prompt_type="cot",
        question_reframed=False,
    )
    assert pred_signal == "Yes"
    assert repair_signal == "extract_evidence_status"

    # Fix 3: comparison questions route to threshold prompt
    from code.lib.polarity import select_cot_prompt_variant

    assert select_cot_prompt_variant("该患者本次膝关节 MRI 检查，左膝关节积液是否较前增多？") == "cot_threshold"
    assert select_cot_prompt_variant("该患者本次膝关节 MRI 检查，半月板是否存在损伤？") == "cot_pathology"


def test_h6_sft_example_building():
    from code.lib.h6_dataset import (
        SFTExample,
        build_fewshot_vqa_prompt,
        build_h6_sft_examples,
        build_report_sft_example,
        build_vqa_sft_example,
    )
    from code.lib.data_loader import VQARow

    row = VQARow(
        case_id="GJB0001000",
        question="该患者本次膝关节 MRI 检查，左侧前交叉韧带是否存在异常信号？",
        question_type="yes_no",
        examination_method="MRI",
        mr_findings="ACL signal increased.",
        gold_answer="Yes。左侧前交叉韧带增粗。",
        gold_yes_no="Yes",
        complexity_score=2,
        is_ambiguous=False,
        split="train",
    )
    vqa_example = build_vqa_sft_example(row)
    assert vqa_example is not None
    assert vqa_example.task == "vqa_cot"
    assert len(vqa_example.to_messages()) == 3

    report_example = build_report_sft_example(
        case_id="GJB0001000",
        split="train",
        examination_method="MRI",
        mr_findings="ACL signal increased.",
        cot_2="Step 1: observation\nFinal diagnosis: ACL inflammation.",
        complexity=2,
    )
    assert report_example is not None
    assert report_example.task == "report_cot"

    system_prompt, user_prompt = build_fewshot_vqa_prompt(
        case_id=row.case_id,
        examination_method=row.examination_method,
        mr_findings=row.mr_findings,
        question=row.question,
        demonstrations=[vqa_example],
    )
    assert "Example 1" in user_prompt
    assert system_prompt

    data_dir = REPO_ROOT / "data" / "kneecot"
    if (data_dir / "train_data").is_dir():
        examples = build_h6_sft_examples(
            data_dir,
            split="train",
            max_report_cases=2,
            max_vqa_examples=3,
            seed=7,
        )
        assert examples
        assert {example.task for example in examples} <= {"vqa_cot", "report_cot"}


def test_unparsed_coverage_rescore_fixes():
    from code.lib.polarity import extract_structured_cot_fields, finalize_cot_prediction

    raw_underscore = """<TARGET_FINDING>髌骨骨质</TARGET_FINDING>
<ORIGINAL-question_type>pathology_exists</ORIGINAL-question_type>
<QUESTION_SUBTYPE>general_presence</QUESTION_SUBTYPE>
<REPORT_EVIDENCE>髌骨骨质可见片状长T2信号。</REPORT_EVIDENCE>
_MEDICAL_STATUS_abnormal_
</REASONING_CHAIN>"""
    fields = extract_structured_cot_fields(raw_underscore)
    assert fields["MEDICAL_STATUS"] == "abnormal"
    q = "该患者本次膝关节 MRI 检查，髌骨骨质是否存在异常信号？"
    pred, _ = finalize_cot_prediction(question=q, raw_output=raw_underscore)
    assert pred == "Yes"

    raw_chinese = """<REASONING_CHAIN>
TARGET_FINDING: 后交叉韧带
ORIGINAL-question_TYPE: 病理存在
QUESTION_SUBTYPE: 一般存在
REPORT_EVIDENCE: 前、后交叉韧带及胫腓侧副韧带未见异常。
MEDICAL_STATUS: 正常
</REASONING_CHAIN>"""
    q_pcl = "该患者本次膝关节 MRI 检查，后交叉韧带是否存在损伤？"
    pred_pcl, _ = finalize_cot_prediction(question=q_pcl, raw_output=raw_chinese)
    assert pred_pcl == "No"

    raw_signal = """<REASONING_CHAIN>
TARGET_FINDING: 后交叉韧带
REPORT_EVIDENCE: 后交叉韧带形态、行走未见明显异常，T2WI信号增高。
MEDICAL_STATUS: abnormal
</REASONING_CHAIN>"""
    q_signal = "该患者本次膝关节 MRI 检查，后交叉韧带 T2WI 信号是否增高？"
    pred_signal, _ = finalize_cot_prediction(question=q_signal, raw_output=raw_signal)
    assert pred_signal == "Yes"


def test_parse_h6_vqa_answer():
    from code.lib.parsing import parse_h6_vqa_answer

    assert parse_h6_vqa_answer("Yes。后交叉韧带形态、信号未见明显异常，连续性完整。") == "Yes"
    assert parse_h6_vqa_answer("No。半月板后角见撕裂信号。") == "No"
    assert parse_h6_vqa_answer("是。未见明显异常。") == "Yes"
    assert parse_h6_vqa_answer("否。存在异常信号。") == "No"


def test_load_sft_jsonl_accepts_str_path():
    import tempfile
    from pathlib import Path

    from code.lib.h6_dataset import load_sft_jsonl, save_sft_jsonl, SFTExample

    example = SFTExample(
        task="vqa_cot",
        case_id="GJB0001000",
        split="train",
        system_prompt="sys",
        user_prompt="user",
        assistant_response="Yes。",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "h6_train_sft.jsonl"
        save_sft_jsonl([example], path)
        records = load_sft_jsonl(str(path))
    assert len(records) == 1
    assert records[0]["task"] == "vqa_cot"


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
    test_extract_then_decide_coverage_fixes()
    test_h6_sft_example_building()
    test_unparsed_coverage_rescore_fixes()
    test_parse_h6_vqa_answer()
    test_load_sft_jsonl_accepts_str_path()
    print("All smoke tests passed.")
