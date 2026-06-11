# H6 experiment plan — supervised CoT fine-tuning on KneeCoT

## Hypothesis

A model **fine-tuned on a subset of KneeCoT’s structured CoT annotations** produces **higher-quality diagnostic reports** and **better VQA accuracy** than a **larger base model prompted with few-shot CoT examples**, at **lower inference cost** — testing whether supervised reasoning transfer is more efficient than in-context learning for knee MRI text reasoning.

## Scope (semester / teaching P100 budget)

| Constraint | Choice |
|------------|--------|
| GPU | Tesla P100 16 GB (thera/tenos teaching nodes) |
| Full fine-tuning | **Excluded** — does not fit 7B+ at usable batch size |
| Strategy | **QLoRA** (rank 16, 4-bit base) |
| Fine-tune base | **Qwen2.5-7B-Instruct** (same as H5 primary model) |
| Few-shot baseline | **Llama3-OpenBioLLM-8B** (larger, medical-pretrained, no adapter) |
| Training subset | **~5k examples** default: 2k report + 3k yes/no VQA |
| Training time | ~6–12 h on one P100 (2 epochs) |
| Inference | 4-bit greedy decode; cheaper than long few-shot prompts |

Full KneeCoT train split: **19,396 cases**, **~267k yes/no QA**, **~19k CoT_1/CoT_2** pairs. We deliberately **do not** train on all 720k QA rows — that would exceed the semester GPU budget without guaranteed gain.

## Experimental arms

| Arm | Description | Role |
|-----|-------------|------|
| **H6-FT** | Qwen2.5-7B + QLoRA on mixed SFT JSONL | Primary hypothesis model |
| **H6-FS** | OpenBioLLM-8B + 2 in-prompt VQA CoT demos | Larger few-shot baseline |
| **H5-CoT** (reference) | Qwen2.5-7B + hand-crafted extract-then-decide CoT | Prompting baseline from H5 |
| **H5-Direct** (reference) | Qwen2.5-7B + negation reframe | Strong VQA baseline |

## Supervised tasks (from CoT annotations)

### Task A — VQA with reasoning (`vqa_cot`)

- **Input:** MR findings + examination + question  
- **Target:** gold KneeCoT answer text (Yes/No + brief Chinese justification)  
- **Train:** up to 3,000 yes/no rows, stratified by complexity  
- **Eval:** same 2,744 yes/no test rows as H5 → **AccCov**, macro-F1  

### Task B — Diagnostic report reasoning (`report_cot`)

- **Input:** MR findings + examination  
- **Target:** gold **CoT_2** (Chinese structured 4-step reasoning)  
- **Train:** up to 2,000 cases  
- **Eval:** 200 held-out test cases → **mean CoT similarity** vs CoT_1/CoT_2 (reuse H5 reasoning-quality metric); optional PubMedBERT embedding similarity later  

Both tasks are mixed in one QLoRA adapter so the model learns shared knee-MRI reasoning style.

## What we are *not* doing (out of scope)

- Full-parameter fine-tuning of 8B+ models  
- Training on all 50k+ annotation rows at full length  
- 3D MRI / VLM inputs  
- RLHF / DPO second stage (optional extension only)  

## Success criteria

**Hypothesis supported if:**

1. **H6-FT VQA AccCov > H6-FS** on the full test set, with similar or lower tokens/query  
2. **H6-FT report similarity > H6-FS** (few-shot 8B without domain CoT SFT)  
3. Optionally: **H6-FT ≥ H5-CoT** VQA without hand-tuned polarity rules  

**Null result still publishable:** report that supervised transfer helps reports but not VQA (or vice versa), and quantify compute trade-off.

## Compute budget estimate

| Job | GPU-hours (approx.) |
|-----|---------------------|
| H6 smoke (30 VQA + 20 report train) | 0.5–1 |
| H6 default (~5k SFT, 2 epochs) | 6–12 |
| H6 inference (2744 VQA + 200 report + few-shot 8B) | 3–5 |
| **Total first full H6 run** | **~10–17 GPU-hours** |

Fits within typical teaching allocation if H5 already consumed ~5–10 hours.

## Pipeline commands

```bash
# Local / login node — build SFT JSONL only
python3 -m code.prepare_h6_data

# Full pipeline (GPU)
python3 -m code.pipeline_h6

# HTCondor
condor_submit scripts/run_h6.sub

# Smoke on cluster
condor_submit scripts/run_h6.sub -a 'environment = "MAX_REPORT_CASES=20 MAX_VQA_EXAMPLES=30 MAX_ROWS=30 MAX_REPORT_EVAL_CASES=10"'
```

## Paper framing

- **H5:** prompting vs CoT prompting (in-context reasoning design)  
- **H6:** supervised reasoning transfer vs few-shot ICL (efficiency + quality)  
- Link: H6 uses the **same CoT structure** KneeCoT annotators produced; H5 showed hand-crafted CoT rules can beat direct — H6 tests whether **learning from annotations** beats **engineering prompts** on a smaller model vs a larger one.

---

## Current status (June 2026)

| Phase | Status |
|-------|--------|
| SFT data prep | Done — 4,986 examples |
| QLoRA training | In progress — job 49169, checkpoint step 1000/1248 (`20260610T125125Z`) |
| H6 inference | **Pending** |
| H6 eval vs few-shot 8B | **Pending** |

Training loss at step 1000: ~0.43 (from ~2.3 at step 20). P100 fix: no AMP, fp32 LoRA weights.

See also: [REPORT.md](REPORT.md) §7 for full H6 status in the project report.
