# ds2026-H5H6-ID9-team_9

**H5 + H6: Chain-of-Thought reasoning for knee MRI (KneeCoT)**

| | |
|---|---|
| **Course** | DS2026 — Exam Track 1.0 |
| **Group** | Team 9 |
| **Dataset** | [KneeCoT](https://huggingface.co/datasets/) (JSON annotations; no MRI volumes for H5/H6) |
| **H5 / H6 model** | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) (4-bit inference) |
| **H6 few-shot baseline** | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) (same base, no adapter) |

**Team:** Anupam Varshney · Samuel Wächtersbach · Mah Nesaei Sabina · David Boehler · Hou Yiqing

## Goal

**Three CoT methods** for KneeCoT yes/no VQA (all on Qwen2.5-7B-Instruct):

1. **Bucketing** — question-type prompts + extract-then-decide (H5) — *not few-shot*
2. **QLoRA fine-tuning** on expert CoT annotations (H6-FT)
3. **Few-shot in-context CoT** — 2 demos in prompt (H6-FS, job 49658)

Direct prompting is the non-CoT baseline. Same 2,744-row test benchmark.

Full write-up: [`report/REPORT.md`](report/REPORT.md) · Methodology log: [`JOURNAL.md`](JOURNAL.md)

## Status (June 2026)

| Experiment | Status | Key result |
|------------|--------|------------|
| **H5** | Complete | Bucketing CoT **93.8%** vs direct **92.1%** (*p* = 0.005) |
| **H6-FT** | Complete | **97.2%** AccCov |
| **H6-FS** | Running (49658) | Qwen 7B few-shot re-run (old 49323 used OpenBioLLM-8B — ignore) |

**Benchmark:** 200 KneeCoT test cases → **2,744 yes/no rows** (shared across H5 and H6 VQA eval).

## Repository layout

```
code/
  pipeline_h5.py          # H5 end-to-end: prepare → infer → evaluate
  pipeline_h6.py          # H6 end-to-end: prepare → train → infer → evaluate
  prepare_data.py         # KneeCoT JSON → flat VQA rows
  prepare_h6_data.py      # CoT annotations → SFT JSONL
  run_h5.py               # direct or CoT inference
  run_h6.py               # fine-tuned or few-shot inference
  train_h6.py             # QLoRA fine-tuning
  evaluate_h5.py          # AccCov, macro-F1, complexity subgroups
  evaluate_h6.py          # H6 VQA + report metrics
  rescore_h5_cot.py       # offline CoT re-score (no GPU)
  check_files.py          # verify expected pipeline files
  lib/                    # data loader, inference, polarity, metrics, h6_*
  prompts/                # direct.txt, cot_{pathology,negation,threshold}.txt, h6_*
  tests/                  # smoke tests (no GPU)
scripts/
  install_requirements.sub / .sh
  run_h5.sub / run_h5_condor.sh
  run_h6.sub / run_h6_condor.sh
  evaluate_h5.sub / evaluate_h5_condor.sh
  download_kneecot.sh
  hf_save_token.sh
data/                     # local KneeCoT JSON (not committed)
results/h5/               # H5 predictions & evaluation (not committed)
results/h6/               # H6 predictions & evaluation (not committed)
checkpoints/h6/           # QLoRA adapters (not committed)
logs/                     # Condor job logs (not committed)
report/                   # REPORT.md (main) + h6_plan.md
notes/                    # internal dev notes (not for submission)
paper/                    # final paper
JOURNAL.md                # week-by-week methodology log
```

## Quick start (local / login node)

```bash
cd ds2026-H5H6-ID9-team_9
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional: Hugging Face token for model download
cp .env.example .env   # set HF_TOKEN=

python3 -m code.check_files
python3 code/tests/test_smoke.py
```

Download KneeCoT (see `data/README.md`), then run a small dev slice:

```bash
python3 -m code.pipeline_h5 --max-cases 5 --max-rows 30
python3 -m code.prepare_h6_data   # build SFT JSONL only (no GPU)
```


## HTCondor (Saarland HPC)

**Do not** `pip install torch` on conduit/conduit2 login nodes — submit worker jobs instead.

```bash
ssh 
cd ~/ds2026-H5H6-ID9-team_9
mkdir -p logs

# 1) Install dependencies on a compute worker
condor_submit scripts/install_requirements.sub
condor_q

# 2) Download data (login node, uses project .venv)
bash scripts/download_kneecot.sh

# 3) H5 — full benchmark (200 cases, 2744 rows)
condor_submit scripts/run_h5.sub -a 'environment = "MAX_CASES=200 MAX_ROWS=2744"'

# H5 smoke test
# condor_submit scripts/run_h5.sub -a 'environment = "MAX_CASES=5 MAX_ROWS=30"'

# 4) H6 — QLoRA train + inference + eval
condor_submit scripts/run_h6.sub

# H6 smoke test
# condor_submit scripts/run_h6.sub -a 'environment = "MAX_REPORT_CASES=20 MAX_VQA_EXAMPLES=30 MAX_ROWS=30 MAX_REPORT_EVAL_CASES=10"'

# 5) Re-evaluate existing H5 predictions only (CPU, no GPU)
# condor_submit scripts/evaluate_h5.sub -a 'environment = "RUN_ID=20260610T122238Z"'
```

**Outputs:** `results/h5/<run_id>/`, `results/h6/<run_id>/`, `checkpoints/h6/<run_id>/` · Logs: `logs/h5_pipeline.*`, `logs/h6_pipeline.*`

### Offline H5 CoT re-score (no GPU)

After updating `polarity.py` or CoT prompts, re-score an existing run without re-inference:

```bash
python3 -m code.rescore_h5_cot results/h5/<run_id>/predictions_cot.jsonl \
  --predictions-direct results/h5/<run_id>/predictions_direct.jsonl
```

## H5 pipeline (summary)

| Arm | Approach |
|-----|----------|
| **Direct** | Single-shot Yes/No + negation reframe / label invert |
| **CoT** | Model extracts structured fields → Python decides Yes/No via `finalize_cot_prediction()` |

Three CoT prompt variants route by question type: `cot_pathology`, `cot_negation`, `cot_threshold`.

**Official result** (`20260610T122238Z`, job 49161, Qwen2.5-7B-Instruct):

| Arm | AccCov | Macro-F1 | No F1 |
|-----|--------|----------|-------|
| Direct | 92.1% | 0.908 | 0.874 |
| CoT | **93.8%** | **0.925** | **0.893** |

## H6 pipeline (summary)

| Arm | Description |
|-----|-------------|
| **H6-FT** | Qwen2.5-7B + QLoRA (rank 16, ~5k SFT examples) |
| **H6-FS** | Qwen2.5-7B + 2 in-prompt VQA CoT demos (no adapter) |

SFT mix: 3k `vqa_cot` + ~2k `report_cot` → `data/processed/h6/h6_train_sft.jsonl`. Details: [`report/h6_plan.md`](report/h6_plan.md).

## What is not committed

| Path | Reason |
|------|--------|
| `data/kneecot/` | ~20k JSON cases — download locally |
| `data/processed/` | generated JSONL / SFT files |
| `results/h5/*/` | model predictions & metrics |
| `results/h6/*/` | H6 predictions & metrics |
| `checkpoints/h6/*/` | QLoRA adapter weights |
| `logs/` | Condor stdout/stderr |
| `.venv/`, `.env` | environment & secrets |
