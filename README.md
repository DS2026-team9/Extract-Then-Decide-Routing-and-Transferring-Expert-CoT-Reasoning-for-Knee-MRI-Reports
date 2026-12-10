# Extract, Then Decide: Routing and Transferring
Expert CoT Reasoning for Knee MRI Reports

**H5 + H6: Chain-of-Thought reasoning for knee MRI (KneeCoT)**

| | |
|---|---|
| **Course** | DS2026 — Exam Track 1.0 |
| **Group** | Team 9 |
| **Dataset** | KneeCoT (JSON annotations; no MRI volumes for H5/H6) |
| **Model** | Qwen2.5-7B-Instruct |

**Team:** Anupam Varshney · Samuel Wächtersbach · Mah Nesaei Sabina

## Goal

Compare **direct prompting** vs **Chain-of-Thought (CoT) prompting** on KneeCoT yes/no VQA (H5), then few-shot vs fine-tuning (H6).

## Key Results

- **H5 (CoT vs Direct):** CoT improves accuracy by **+1.68pp** over direct prompting (McNemar p=0.005, significant)
- Effect driven by the **complex subgroup**: +2.4pp (p=0.003, survives Bonferroni correction)
- Simple/moderate subgroups: no significant difference

Full results and analysis are in `report/` and `paper/`.

## Repository layout
code/            # pipeline, inference, evaluation, reasoning-quality scoring
demo/            # Streamlit demo app
scripts/         # HTCondor job submission scripts
data/            # local KneeCoT JSON (not committed)
results/h5/      # predictions & evaluation (not committed)
report/          # project report
paper/           # final paper
JOURNAL.md       # methodology log

## Reproduce Results

```bash
git clone https://github.com/DS2026-team9/ds2026-H5H6-ID9-team_9.git
cd ds2026-H5H6-ID9-team_9
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download KneeCoT (see `data/README.md`), then on Saarland HPC:

```bash
ssh YOUR_USER@conduit.hpc.uni-saarland.de
cd ~/ds2026-H5H6-ID9-team_9
mkdir -p logs

# 1) Install dependencies on a compute worker
condor_submit scripts/install_requirements.sub

# 2) Download data (login node)
bash scripts/download_kneecot.sh

# 3) Run H5 on GPU worker
condor_submit scripts/run_h5.sub
```

Results land under `results/h5/<run_id>/`; logs under `logs/`.

## Run the Demo App

The demo runs on Saarland HPC (`conduit`) and is viewed locally via SSH port forwarding.

**1. SSH in with a local port forward:**
```bash
ssh -L 8501:localhost:8501 YOUR_USER@conduit.hpc.uni-saarland.de
```

**2. Start the app:**
```bash
cd ds2026-H5H6-ID9-team_9
demo/.venv/bin/streamlit run demo/app.py --server.headless true --server.port 8501
```

**3. Open in your browser:**
http://localhost:8501

If the tunnel doesn't work, use the printed **External URL** instead (requires university VPN).

## What is not committed

| Path | Reason |
|---|---|
| `data/kneecot/` | ~20k JSON cases — download locally |
| `data/processed/` | generated JSONL rows |
| `results/h5/*/` | model predictions & metrics |
| `logs/` | Condor stdout/stderr |
| `checkpoints/` | model checkpoints |
| `.venv/`, `.env` | environment & secrets |
| `video/` | demo recording — shared separately |
