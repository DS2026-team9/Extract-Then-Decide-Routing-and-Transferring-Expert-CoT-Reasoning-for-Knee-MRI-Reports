# ds2026-H5H6-ID9-team_9

**H5 + H6: Chain-of-Thought reasoning for knee MRI (KneeCoT)**

| | |
|---|---|
| **Course** | DS2026 — Exam Track 1.0 |
| **Group** | Team 9 |
| **Dataset** | [KneeCoT](https://huggingface.co/datasets/) (JSON annotations; no MRI volumes for H5/H6) |
| **Model** | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) (primary); OpenBioLLM-8B optional baseline |

**Team:** Anupam Varshney · Samuel Wächtersbach · Mah Nesaei Sabina · David Boehler · Hou Yiqing

## Goal

Compare **direct prompting** vs **Chain-of-Thought (CoT) prompting** on KneeCoT yes/no VQA (H5), then few-shot vs fine-tuning (H6).

## Repository layout

```
code/
  pipeline_h5.py      # end-to-end: prepare → infer → evaluate
  prepare_data.py     # KneeCoT JSON → flat VQA rows
  run_h5.py           # direct or CoT inference
  evaluate_h5.py      # accuracy, macro-F1, complexity/ambiguity subgroups
  check_files.py      # verify expected pipeline files
  lib/                # data loader, inference, parsing, metrics
  prompts/            # direct.txt, cot.txt, cot_system.txt
  tests/              # smoke tests (no GPU)
scripts/
  install_requirements.sub / .sh   # HTCondor: pip install on worker
  run_h5.sub / run_h5_condor.sh    # HTCondor: full H5 GPU job
  download_kneecot.sh              # fetch dataset via Hugging Face
  hf_save_token.sh                 # save HF token for gated models
data/                 # local KneeCoT JSON (not committed)
results/h5/           # predictions & evaluation (not committed)
logs/                 # Condor job logs (not committed)
report/               # project report
paper/                # final paper
JOURNAL.md            # methodology log
h5_CoT_template.md    # original CoT prompt reference
```

## Quick start (local / login node)

```bash
git clone <your-repo-url>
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
```

Always run from the **repository root** (`python3 -m code.…`), not from inside `code/`.

## HTCondor (Saarland HPC)

**Do not** `pip install torch` on conduit/conduit2 login nodes — submit worker jobs instead.

```bash
ssh YOUR_USER@conduit2.hpc.uni-saarland.de
cd ~/ds2026-H5H6-ID9-team_9
mkdir -p logs

# 1) Install dependencies on a compute worker
condor_submit scripts/install_requirements.sub
condor_q

# 2) Download data (login node, uses project .venv)
bash scripts/download_kneecot.sh

# 3) Run H5 on GPU worker
condor_submit scripts/run_h5.sub
# Smoke test override:
# condor_submit scripts/run_h5.sub -a 'environment = "MAX_CASES=5 MAX_ROWS=30"'
# Medium run:
# condor_submit scripts/run_h5.sub -a 'environment = "MAX_CASES=200 MAX_ROWS=2744"'

# 4) Re-evaluate existing predictions only (CPU, no GPU — e.g. after metric updates)
# condor_submit scripts/evaluate_h5.sub -a 'environment = "RUN_ID=20260529T003512Z"'
# Or skip inference and re-evaluate via pipeline:
# condor_submit scripts/run_h5.sub -a 'environment = "SKIP_PREPARE=1 SKIP_INFERENCE=1 RUN_ID=20260529T003512Z"'
```

Results land under `results/h5/<run_id>/`. Logs under `logs/h5_pipeline.*`.

## What is not committed

| Path | Reason |
|------|--------|
| `data/kneecot/` | ~20k JSON cases — download locally |
| `data/processed/` | generated JSONL rows |
| `results/h5/*/` | model predictions & metrics |
| `logs/` | Condor stdout/stderr |
| `.venv/`, `.env` | environment & secrets |
