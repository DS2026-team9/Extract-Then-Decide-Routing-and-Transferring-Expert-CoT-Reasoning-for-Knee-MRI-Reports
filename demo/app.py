#!/usr/bin/env python3
"""KneeCoT demo: auditable knee-MRI yes/no diagnosis.

Tab 1 (Case Explorer): browse real test cases, compare all four pipelines, and
inspect the structured-CoT extract-then-decide audit trail.
Tab 2 (Live Inference): run the structured-CoT pipeline on your own findings
(requires the model backend + this repo; cached tab works everywhere).

Run:  streamlit run demo/app.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
# Put the repo root on the path so `import code.lib...` resolves in the Live tab
# (and shadows Python's stdlib `code` module).
sys.path.insert(0, str(HERE.parent))
DATA_EN = HERE / "data" / "cases_en.jsonl"      # translated, curated (preferred)
DATA_ZH = HERE / "data" / "cases.jsonl"          # full Chinese (fallback)
DATA = DATA_EN if DATA_EN.exists() else DATA_ZH

FIELD_RE = re.compile(r"([A-Z_]{3,})\s*:\s*([^\n<]+)")
PIPELINES = [
    ("direct", "Direct"),
    ("structured_cot", "Structured CoT"),
    ("fewshot", "Few-shot CoT"),
    ("qlora", "QLoRA FT"),
]

st.set_page_config(page_title="KneeCoT — Auditable Knee-MRI Diagnosis", page_icon="🦵", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; max-width: 1180px;}
      .card {border:1px solid rgba(140,140,140,0.28); border-radius:12px;
             padding:16px 18px; background:rgba(140,140,140,0.07);}
      .card h4 {margin:0 0 8px 0; font-size:1rem; font-weight:600; opacity:0.8;}
      .badge {display:inline-block; padding:3px 12px; border-radius:12px;
              font-weight:600; font-size:0.9rem;}
      .ok  {background:#1f5132; color:#c8f2d4;}
      .bad {background:#5c1d1a; color:#f6c4c1;}
      .na  {background:rgba(140,140,140,0.22); color:inherit; opacity:0.9;}
      .stage {border:1px solid rgba(140,140,140,0.28); border-radius:10px;
              padding:12px 16px; background:rgba(140,140,140,0.07); margin-bottom:3px;}
      .stage .lbl {font-size:0.72rem; letter-spacing:.06em; text-transform:uppercase;
                   opacity:0.6; margin-bottom:3px;}
      .stage .val {font-size:1rem; line-height:1.55; color:inherit;}
      .arrow {text-align:center; opacity:0.45; font-size:1.3rem; line-height:1.15;}
      .reason {font-size:1rem; line-height:1.65; color:inherit; white-space:pre-wrap;}
      .kbucket {font-family:monospace; background:rgba(99,102,241,0.22); color:#c7d2fe;
                padding:2px 7px; border-radius:5px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_cases(mtime: float) -> list[dict]:  # mtime busts the cache when the file changes
    if not DATA.exists():
        return []
    return [json.loads(l) for l in DATA.read_text(encoding="utf-8").splitlines() if l.strip()]


def pick(rec: dict, key: str, show_zh: bool) -> str:
    """Return the Chinese or English variant of a field (falls back gracefully)."""
    if show_zh and rec.get(key + "_zh"):
        return rec[key + "_zh"]
    return rec.get(key, "")


def badge(pred, gold) -> str:
    if pred is None:
        return '<span class="badge na">— unparsed</span>'
    if gold is None:
        return f'<span class="badge na">{pred}</span>'
    cls = "ok" if pred == gold else "bad"
    mark = "✓" if pred == gold else "✗"
    return f'<span class="badge {cls}">{pred} {mark}</span>'


def get_fields(cot: dict, show_zh: bool) -> dict:
    """Evidence fields in the requested language, completed from raw_output if needed."""
    base = cot.get("structured_fields_zh") if show_zh else cot.get("structured_fields")
    fields = dict(base or cot.get("structured_fields") or {})
    if not fields.get("TARGET_FINDING"):  # untranslated fallback (Chinese raw_output)
        for m in FIELD_RE.finditer(cot.get("raw_output") or ""):
            fields.setdefault(m.group(1).strip(), m.group(2).strip())
    return fields


def audit_panel(cot: dict, gold, show_zh: bool) -> None:
    """Render the extract-then-decide trace as a vertical flow."""
    fields = get_fields(cot, show_zh)
    bucket = cot.get("routed_to") or "—"
    reframed = cot.get("question_reframed")

    def stage(label, value):
        st.markdown(
            f'<div class="stage"><div class="lbl">{label}</div>'
            f'<div class="val">{value}</div></div>',
            unsafe_allow_html=True,
        )

    def arrow():
        st.markdown('<div class="arrow">↓</div>', unsafe_allow_html=True)

    stage("1 · Question routing", f'reframed: {"yes" if reframed else "no"} &nbsp;→&nbsp; '
          f'bucket <span class="kbucket">{bucket}</span>')
    arrow()

    bits = [f'<b>{k}</b>: {fields[k]}' for k in
            ("TARGET_FINDING", "QUESTION_TYPE", "QUESTION_SUBTYPE", "REPORT_EVIDENCE",
             "MEDICAL_STATUS", "EVIDENCE_STRENGTH") if fields.get(k)]
    stage("2 · Extracted evidence (by the model)", "<br>".join(bits) or "—")
    arrow()

    stage("3 · Deterministic decision rule",
          f'decode: <span class="kbucket">{cot.get("decode_mode") or "extract_decide"}</span> '
          f'&nbsp;·&nbsp; label computed from question type + MEDICAL_STATUS'
          + (" + EVIDENCE_STRENGTH" if fields.get("EVIDENCE_STRENGTH") else ""))
    arrow()

    stage("4 · Final label", badge(cot.get("pred"), gold))

    if fields.get("CLINICAL_REASONING"):
        st.markdown('<div class="lbl" style="margin-top:10px;color:#8a8f98;font-size:0.72rem;'
                    'text-transform:uppercase;">Model rationale</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="reason">{fields["CLINICAL_REASONING"]}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ Header
st.title("🦵 KneeCoT — Auditable Knee-MRI Diagnosis")
st.caption("Structured Chain-of-Thought with an extract-then-decide labeler · Qwen2.5-7B backbone")

tab_explore, tab_live = st.tabs(["🔍  Case Explorer", "⚡  Live Inference"])

# ================================================================== TAB 1
with tab_explore:
    cases = load_cases(DATA.stat().st_mtime if DATA.exists() else 0.0)
    if not cases:
        st.error(f"No data found at `{DATA}`. Run `python demo/prepare_data.py` first.")
        st.stop()

    with st.sidebar:
        st.header("Display")
        show_zh = st.toggle("Show original Chinese (中文)", value=False)
        st.header("Filters")
        comp = st.select_slider("Complexity ≥", options=[0, 1, 2, 3, 4, 5, 6], value=0)
        amb = st.selectbox("Ambiguity", ["Any", "Ambiguous only", "Non-ambiguous only"])
        only_disagree = st.checkbox("Only cases where pipelines disagree", value=False)

    def keep(c):
        if c["complexity_score"] < comp:
            return False
        if amb == "Ambiguous only" and not c["is_ambiguous"]:
            return False
        if amb == "Non-ambiguous only" and c["is_ambiguous"]:
            return False
        if only_disagree:
            preds = {c["pipelines"][k]["pred"] for k, _ in PIPELINES}
            if len(preds) == 1:
                return False
        return True

    pool = [c for c in cases if keep(c)]
    st.write(f"**{len(pool)}** of {len(cases)} cases match the filters.")
    if not pool:
        st.stop()

    labels = [f'{c["case_id"]} · [{("A" if c["is_ambiguous"] else "N")}, cx{c["complexity_score"]}] '
              f'· {pick(c, "question", show_zh)[:70]}' for c in pool]
    idx = st.selectbox("Pick a case + question", range(len(pool)), format_func=lambda i: labels[i])
    case = pool[idx]

    left, right = st.columns([1.05, 1])
    with left:
        st.subheader("MR findings")
        st.markdown(f'<div class="card"><div class="reason">{pick(case, "mr_findings", show_zh)}</div></div>',
                    unsafe_allow_html=True)
        st.markdown(f'**Examination:** {pick(case, "examination_method", show_zh) or "—"}')
        st.markdown(f'**Question:** {pick(case, "question", show_zh)}')
        st.markdown(f'**Gold answer:** {badge(case["gold_yes_no"], case["gold_yes_no"])} '
                    f'&nbsp; <span style="color:#5f6368;">({pick(case, "gold_answer", show_zh)})</span>',
                    unsafe_allow_html=True)

    with right:
        st.subheader("Predictions at a glance")
        for key, name in PIPELINES:
            p = case["pipelines"][key]
            st.markdown(f'<div style="margin:5px 0;">{name} &nbsp; {badge(p["pred"], case["gold_yes_no"])}</div>',
                        unsafe_allow_html=True)

    st.divider()
    st.subheader("Inspect a pipeline")
    name_to_key = {name: key for key, name in PIPELINES}
    choice = st.segmented_control(
        "pipeline", list(name_to_key.keys()), default="Structured CoT",
        label_visibility="collapsed",
    ) or "Structured CoT"
    sel_key = name_to_key[choice]
    p = case["pipelines"][sel_key]

    st.markdown(f'**Prediction:** {badge(p["pred"], case["gold_yes_no"])}', unsafe_allow_html=True)
    reasoning = pick(p, "output", show_zh) or "<i>(no reasoning — direct prediction only)</i>"
    st.markdown(f'<div class="card"><div class="reason">{reasoning}</div></div>', unsafe_allow_html=True)

    if sel_key == "structured_cot":
        st.markdown("#### 🔬 Extract-then-decide audit trail")
        st.caption("Every prediction is traceable to specific evidence fields — the model extracts, "
                   "a transparent rule decides.")
        audit_panel(p, case["gold_yes_no"], show_zh)

# ================================================================== TAB 2
with tab_live:
    st.subheader("Compare all four methods on your own report")
    st.caption("Runs Direct, Structured CoT, Few-shot, and QLoRA on the same case so you can see "
               "each method's reasoning side-by-side. Requires the model backend (torch + Qwen2.5-7B "
               "+ the QLoRA adapter); the first run loads all four and takes a few minutes, then is "
               "cached per input.")

    default_findings = ("右侧膝关节各骨对合正常；内、外侧半月板前后角内可见条状T2WI高信号，"
                        "其中以内侧半月板后角稍明显，高信号未达半月板关节面边缘；"
                        "前交叉韧带增粗、边缘模糊，T2WI信号增高，连续性不清。")
    findings = st.text_area("MR findings", value=default_findings, height=140)
    exam = st.text_input("Examination method", value="膝关节MRI平扫")
    question = st.text_input("Yes/No question", value="前交叉韧带是否有损伤？")
    expected = st.radio("Expected answer (optional — enables ✓/✗)", ["Unknown", "Yes", "No"],
                        horizontal=True)
    go = st.button("▶  Run all four methods", type="primary")

    @st.cache_data(show_spinner=False)
    def run_all_live(findings: str, exam: str, question: str) -> dict:
        import gc
        from code.lib.data_loader import VQARow
        from code.lib.inference import run_inference
        from code.lib.h6_inference import run_h6_vqa_inference

        adapter = str(HERE.parent / "checkpoints/h6/20260610T125125Z")
        fewshot_jsonl = str(HERE.parent / "data/processed/h6/h6_train_sft.jsonl")

        def row():
            return VQARow(case_id="live", question=question, question_type="", examination_method=exam,
                          mr_findings=findings, gold_answer="", gold_yes_no=None,
                          complexity_score=0, is_ambiguous=False, split="test")

        def free():  # release GPU memory between the four model loads
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            gc.collect()

        out: dict = {}
        d = run_inference([row()], prompt_type="direct")[0]; free()
        out["direct"] = {"pred": d.get("pred_yes_no"), "output": d.get("raw_output", "")}

        c = run_inference([row()], prompt_type="cot")[0]; free()
        out["structured_cot"] = {
            "pred": c.get("pred_yes_no"),
            "output": c.get("clinical_reasoning") or c.get("raw_output", ""),
            "raw_output": c.get("raw_output", ""),
            "routed_to": c.get("cot_prompt_variant"),
            "structured_fields": c.get("cot_structured_fields") or {},
            "decode_mode": c.get("pred_repair"),
            "question_reframed": bool(c.get("question_reframed", False)),
        }

        fs = run_h6_vqa_inference([row()], mode="fewshot", fewshot_jsonl=fewshot_jsonl, n_examples=2)[0]; free()
        out["fewshot"] = {"pred": fs.get("pred_yes_no"), "output": fs.get("raw_output", "")}

        q = run_h6_vqa_inference([row()], mode="finetuned", adapter_dir=adapter)[0]; free()
        out["qlora"] = {"pred": q.get("pred_yes_no"), "output": q.get("raw_output", "")}
        return out

    if go:
        if not findings.strip() or not question.strip():
            st.warning("Enter both findings and a question.")
        else:
            gold = None if expected == "Unknown" else expected
            try:
                with st.spinner("Loading models + running Direct → Structured CoT → Few-shot → QLoRA…"):
                    res = run_all_live(findings, exam, question)

                st.subheader("Method comparison")
                cols = st.columns(2)
                for j, (key, name) in enumerate(PIPELINES):
                    p = res[key]
                    reasoning = p["output"] or "<i>(no reasoning — direct prediction only)</i>"
                    with cols[j % 2]:
                        st.markdown(
                            f'<div class="card"><h4>{name}</h4>{badge(p["pred"], gold)}'
                            f'<div class="reason" style="margin-top:8px;max-height:200px;overflow:auto;">'
                            f'{reasoning}</div></div>',
                            unsafe_allow_html=True,
                        )

                st.divider()
                st.subheader("🔬 Structured-CoT audit trail")
                st.caption("Only structured CoT exposes its evidence and decision rule — the others "
                           "give a label (and, for few-shot/QLoRA, free-text reasoning) you cannot audit.")
                audit_panel(res["structured_cot"], gold, show_zh=False)
            except Exception as e:  # noqa: BLE001 — surface any backend issue to the user
                st.error(
                    "Live inference is unavailable here (needs the model backend + QLoRA adapter). "
                    "Run this tab on a machine with the repo + GPU, or use the Case Explorer tab.\n\n"
                    f"Details: `{type(e).__name__}: {e}`"
                )
