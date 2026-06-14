# H6 experiment plan — fine-tuned & few-shot CoT (methods 2 & 3)

## Role in the paper

H6 provides **methods 2 and 3** in Oliver’s three-method CoT comparison:

| # | Method | Where | Few-shot? |
|---|--------|--------|-----------|
| 1 | **Bucketing** + extract-then-decide | H5 | **No** — fixed templates + rules |
| 2 | **QLoRA fine-tuning** | H6-FT | No |
| 3 | **In-context CoT demos** | H6-FS | **Yes** — 2 examples in prompt |

All on **Qwen2.5-7B-Instruct**. Direct prompting is the non-CoT baseline.

## Research question (H6 slice of RQ2)

How do **fine-tuning** and **few-shot CoT** compare to **bucketing** (H5) on the same 2,744-row VQA benchmark?

## Scope (semester / teaching P100 budget)

| Constraint | Choice |
|------------|--------|
| GPU | Tesla P100 16 GB (thera/tenos teaching nodes) |
| Full fine-tuning | **Excluded** — does not fit 7B+ at usable batch size |
| Strategy | **QLoRA** (rank 16, 4-bit base) |
| Fine-tune base | **Qwen2.5-7B-Instruct** (same as H5 primary model) |
| Few-shot baseline | **Qwen2.5-7B-Instruct** (same base as H5/H6-FT, no adapter) |
| Training subset | **~5k examples** default: 2k report + 3k yes/no VQA |
| Training time | ~6–12 h on one P100 (2 epochs) |
| Inference | 4-bit greedy decode; cheaper than long few-shot prompts |

Full KneeCoT train split: **19,396 cases**, **~267k yes/no QA**, **~19k CoT_1/CoT_2** pairs. We deliberately **do not** train on all 720k QA rows — that would exceed the semester GPU budget without guaranteed gain.

## Experimental arms

| Arm | Description | Role |
|-----|-------------|------|
| **H5-CoT** (reference) | Qwen 7B + bucketing + extract-then-decide | **Method 1** |
| **H6-FT** | Qwen 7B + QLoRA | **Method 2** |
| **H6-FS** | Qwen 7B + 2 in-prompt CoT demos | **Method 3** |
| **H5-Direct** (reference) | Qwen 7B + negation reframe | Non-CoT baseline |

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

**Strong paper outcome if:**

1. **H5 bucketing** significantly beats direct (done: +1.7 pp, *p* = 0.005)
2. **H6-FT** ≥ **H5-CoT** on VQA (done: 97.2% vs 93.8%)
3. **H6-FS on Qwen 7B** gives a fair few-shot baseline (job **49658** — in progress; discard OpenBioLLM-8B run from 49323)
4. Error analysis: pathology false-Yes on gold=No (bucketing) vs FT gains

**Null results still publishable:** e.g. FT helps VQA but not reports; few-shot matches bucketing without training; bucketing wins on interpretability at lower setup cost.

## Compute budget estimate

| Job | GPU-hours (approx.) |
|-----|---------------------|
| H6 smoke (30 VQA + 20 report train) | 0.5–1 |
| H6 default (~5k SFT, 2 epochs) | 6–12 |
| H6 inference (2744 VQA + 200 report + few-shot 7B) | 3–5 |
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

- **Three CoT methods** on one Qwen 7B model — matches Oliver’s meeting sketch.
- **Bucketing (H5) is not few-shot** — no in-prompt examples; it’s routed templates + Python rules.
- **H6-FS** is the actual few-shot arm — 2 CoT demos in the prompt.
- Old 49323 few-shot used **OpenBioLLM-8B** by mistake; **49658** re-runs on Qwen only.

---

## Current status (June 2026)

| Phase | Status |
|-------|--------|
| SFT data prep | Done — 4,986 examples |
| QLoRA training | Done — `20260610T125125Z` |
| H6-FT inference + eval | Done — **97.2% AccCov** |
| H6 report eval | Done — mean CoT sim 0.184 |
| H6-FS (Qwen 7B) | **Running** — job **49658** (49323 OpenBioLLM run invalid) |

See also: [REPORT.md](REPORT.md) §7 for full H6 status in the project report.
