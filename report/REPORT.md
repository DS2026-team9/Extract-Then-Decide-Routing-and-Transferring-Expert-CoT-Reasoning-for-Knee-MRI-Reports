# Project Report — Chain-of-Thought Reasoning for Knee MRI (KneeCoT)

**Course:** DS2026 Exam Track 1.0  
**Group:** Team 9  
**Team:** Anupam Varshney · Samuel Wächtersbach · Mah Nesaei Sabina 
**Date:** June 2026  

---

## 1. Summary

We study **text-only visual question answering** on the **KneeCoT** dataset: structured Chinese knee MRI reports with yes/no questions and expert chain-of-thought (CoT) annotations. No 3D MRI volumes are used.

**H5 (prompting):** We compare **direct Yes/No prompting** against **extract-then-decide CoT prompting** on Qwen2.5-7B-Instruct. CoT reaches **93.8% AccCov** vs **92.1%** for direct on 2,744 test rows (+1.7 pp), with gains on moderate and complex cases.

**H6 (supervised transfer):** We fine-tune the same 7B model with **QLoRA** on ~5k KneeCoT CoT annotations and compare against **few-shot OpenBioLLM-8B**. Training is implemented and running on Saarland HPC; **evaluation results are pending**.

Detailed methodology decisions are logged in `JOURNAL.md`. Implementation lives under `code/`.

---

## 2. Motivation and hypotheses

### H5 hypothesis
Structured CoT prompting improves yes/no VQA over direct prompting, especially on **complex or ambiguous** questions where label polarity and negation are hard.

### H6 hypothesis
A **smaller fine-tuned model** (7B + QLoRA on KneeCoT CoT annotations) produces **better VQA accuracy and report quality** than a **larger few-shot base model**, at **lower inference cost** — testing whether supervised reasoning transfer beats in-context learning.

### Why text-only JSON
KneeCoT provides rich annotations (MR findings, QA pairs, CoT_1/CoT_2). Full MRI volumes (~1 TB) exceed our storage and semester compute budget. The course scope allows JSON-based reasoning pipelines.

---

## 3. Dataset

**KneeCoT** — bilingual JSON cases with:

| Field | Use |
|-------|-----|
| MR findings (`MR表现`) | Model input |
| QA pairs (`问答数据`) | VQA questions and gold answers |
| CoT_1 / CoT_2 | Expert reasoning (H6 training targets, report eval) |
| Task labels | Complexity / pathology subgroup analysis |

**Our benchmark:** 200 test cases → **2,744 yes/no rows** (same slice for all H5/H6 VQA eval).

**Train split (H6):** 19,396 cases; we sample **~5k SFT examples** (3k VQA + ~2k report) rather than full ~720k QA pairs to fit teaching GPU budget.

---

## 4. Infrastructure

| Component | Choice |
|-----------|--------|
| HPC | Saarland HTCondor (teaching P100 16 GB, thera/tenos/idun) |
| Runtime | Docker PyTorch 2.5 + project `.venv` on GPU workers |
| Primary model | `Qwen/Qwen2.5-7B-Instruct` (4-bit inference) |
| H6 few-shot baseline | `aaditya/Llama3-OpenBioLLM-8B` |
| Primary metric | **AccCov** — unparsed outputs count as wrong |

---

## 5. H5 — Methodology

### 5.1 Direct prompting arm
- Single-turn Yes/No from MR report + question.
- **Negation reframe + label invert** for Chinese double-negation (e.g. “是否未见异常？” where Yes = normal).
- Unchanged throughout experiments — strong baseline.

### 5.2 CoT prompting arm (final design: extract-then-decide)

Early CoT used model-generated `FINAL_DIAGNOSIS` tags. That caused false negatives on negation/threshold questions and low parse rates. The **final pipeline** splits work into two stages:

1. **Extract (model):** Fill structured fields only — `MEDICAL_STATUS`, `EVIDENCE_STRENGTH`, `REPORT_EVIDENCE`, etc. No Yes/No from the model.
2. **Decide (Python):** `finalize_cot_prediction()` maps fields + question type to gold-aligned Yes/No via `polarity.py`.

**Three prompt variants** (routed by question text):

| Variant | Typical questions |
|---------|-------------------|
| `cot_negation` | 是否未见…, absence/normalcy |
| `cot_threshold` | 是否较前增多, grade, 较…明显 |
| `cot_pathology` | 是否存在…, general pathology |

### 5.3 Design decisions (why)

| Decision | Rationale |
|----------|-----------|
| Extract-then-decide | Model good at evidence; bad at KneeCoT polarity (Yes often = normal) |
| Python-side Yes/No | Same label semantics as gold; reproducible rules |
| Variant prompts | One template mis-routed comparison/grade questions |
| AccCov over parsed-only acc | 48933 showed 87% parse → 81% AccCov; parse gaps hide failure |
| Coverage post-processing | Malformed `_MEDICAL_STATUS_*` tags, Chinese status tokens, missing fields |

### 5.4 Evaluation
- **AccCov**, macro-F1, Yes/No F1
- Subgroups: complexity (simple / moderate / complex), ambiguity
- Reasoning quality: anatomical relevance, reason–answer consistency, contradiction rate
- Head-to-head: rows where only one arm is correct

---

## 6. H5 — Results

**Official run:** `run_id 20260610T122238Z` (Condor job **49161**, Qwen2.5-7B-Instruct, 4-bit, greedy).

### 6.1 Overall

| Arm | AccCov | Parse rate | Macro-F1 | No F1 |
|-----|--------|------------|----------|-------|
| Direct | **92.1%** | 100% | 0.908 | 0.874 |
| CoT | **93.8%** | ~100% (1 unparsed) | **0.925** | **0.893** |

### 6.2 Complexity subgroups (AccCov)

| Subgroup | Direct | CoT |
|----------|--------|-----|
| Simple (n≈248) | 96.0% | 96.0% |
| Moderate (n≈786) | 93.9% | **94.5%** |
| Complex (n≈1710) | 90.8% | **93.2%** |

### 6.3 Head-to-head
- Both correct: **2,420**
- Direct only: **108**
- CoT only: **154**
- Both wrong: 64
- CoT unparsed: 1 (meta laterality question)

### 6.4 Reasoning quality (CoT)
- Anatomical relevance: **99.8%**
- Reason–answer consistency: **99.2%**
- Contradiction rate: **0.8%**
- CoT similarity vs gold CoT_1/CoT_2: ~0.007 (expected — short extract fields, not full reports)

### 6.5 Iteration timeline

| Stage | CoT AccCov | Note |
|-------|------------|------|
| 48263 — model-side FINAL_DIAGNOSIS | 88.6% | Baseline structured CoT |
| 48933 — extract-then-decide v1 | 81.4% | Broken parse / coverage |
| 49100 — early coverage fixes | 92.0% | 47 unparsed pathology rows |
| **49161 — final pipeline** | **93.8%** | **Locked for report/paper** |

### 6.6 H5 conclusion
The original hypothesis is **partially to fully supported** depending on framing:
- **Overall:** CoT beats direct (+1.7 pp AccCov).
- **Complexity:** CoT wins on moderate and complex subgroups.
- **Variant-level:** Largest wins on negation and threshold routes; pathology routing remains the hardest bucket.

Hybrid disagreement resolution (~91.5%) was **not** reported as primary — conservative “direct wins on disagree” underperforms either arm alone, though arms are complementary (~309 rows where exactly one is correct).

---

## 7. H6 — Methodology and status

### 7.1 Design

| Arm | Description |
|-----|-------------|
| **H6-FT** | Qwen2.5-7B + QLoRA (rank 16, 4-bit base) on mixed SFT data |
| **H6-FS** | OpenBioLLM-8B + 2 in-prompt VQA CoT demonstrations |
| References | H5 direct (92.1%) and H5 CoT (93.8%) |

**SFT tasks (mixed in one adapter):**
- **vqa_cot:** MR + question → gold answer with brief reasoning (3,000 train rows)
- **report_cot:** MR + examination → gold CoT_2 report reasoning (~2,000 cases)

**Total prepared:** 4,986 examples → `data/processed/h6/h6_train_sft.jsonl`

### 7.2 Why these scope choices
- Full fine-tuning of 7B+ does not fit 16 GB P100.
- Full 720k QA SFT would exceed semester GPU hours without clear benefit.
- OpenBioLLM-8B is the course “larger base + ICL” baseline.
- Mixed VQA + report tasks share knee-MRI reasoning style in one adapter.

### 7.3 Implementation
- `prepare_h6_data.py`, `train_h6.py`, `run_h6.py`, `pipeline_h6.py`, `evaluate_h6.py`
- Condor: `scripts/run_h6.sub`
- Plan detail: `report/h6_plan.md`

### 7.4 Training status (June 2026)

| Job | Status |
|-----|--------|
| 49104 / 49159 / 49168 | Failed — TRL API + P100 bf16 AMP |
| **49169** (`20260610T125125Z`) | **Training in progress / checkpoint at step 1000/1248** |

Training fix for P100: disable AMP (fp32 LoRA weights). At step 1000: loss **~0.43**, token accuracy **~90%** (down from ~2.3 at step 20).

**Not yet done:** inference on 2,744 VQA test rows, 200-case report eval, few-shot 8B baseline → **no final H6 metrics**.

### 7.5 Planned evaluation
- VQA: AccCov / macro-F1 on same 2,744 rows as H5
- Report: mean CoT similarity vs CoT_1/CoT_2 on 200 test cases
- Compare H6-FT vs H6-FS vs H5 baselines; note inference token cost

---

## 8. Limitations

1. **Text-only** — no image signal; findings are pre-written report text.
2. **7B at 4-bit** — capacity and formatting limits; teaching GPUs only (P100).
3. **Hand-tuned polarity rules (H5)** — domain-specific post-processing, not end-to-end learned.
4. **CoT similarity metric** — low for extract-mode CoT; not comparable to full CoT_2 reports.
5. **H6 incomplete** — results section to be updated after inference job completes.
6. **Single primary model for H5** — OpenBioLLM comparison deferred to H6 few-shot arm.

---

## 9. Conclusions and next steps

**H5:** Extract-then-decide CoT with variant prompts and coverage-aware post-processing **matches and exceeds** direct prompting on our full KneeCoT yes/no benchmark. The main engineering insight is separating **evidence extraction** from **label decision** under inverted Chinese label semantics.

**H6:** Pipeline is built and QLoRA training is underway. We will test whether **supervised CoT transfer** beats **few-shot ICL** on a larger medical model.

**Next steps:**
1. Complete H6 training (49169) → inference → evaluate
2. Commit final H5 + H6 code to repository
3. Transfer H5/H6 sections into course paper (`paper/`)
4. Optional: PubMedBERT embedding similarity for H6 report quality

---

## 10. Repository map

| Path | Content |
|------|---------|
| `code/pipeline_h5.py`, `pipeline_h6.py` | End-to-end pipelines |
| `code/lib/polarity.py` | H5 extract-then-decide rule engine |
| `results/h5/20260610T122238Z/` | Official H5 predictions (local) |
| `checkpoints/h6/20260610T125125Z/` | QLoRA checkpoints (local) |
| `JOURNAL.md` | Week-by-week decisions and GPU job log |
| `report/h6_plan.md` | Detailed H6 experiment design |

---

## Appendix — Reproducing H5 official run

```bash
condor_submit scripts/run_h5.sub -a 'environment = "MAX_CASES=200 MAX_ROWS=2744"'
```

Re-score existing CoT JSONL with latest rules (no GPU):

```bash
python3 -m code.rescore_h5_cot results/h5/<run_id>/predictions_cot.jsonl \
  --predictions-direct results/h5/<run_id>/predictions_direct.jsonl
```
