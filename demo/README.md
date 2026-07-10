# KneeCoT Demo

A clean Streamlit interface for the structured Chain-of-Thought knee-MRI pipeline.

- **Case Explorer** — browse real test cases, compare all four pipelines
  (Direct, Structured CoT, Few-shot, QLoRA) side-by-side, and inspect the
  **extract-then-decide audit trail** that makes every structured-CoT prediction
  traceable to specific evidence fields.
- **Live Inference** — run the structured-CoT pipeline on your own findings +
  question (needs the model backend).

## 1. Prepare data (run once, on the cluster where `results/` lives)

```bash
python demo/prepare_data.py        # writes demo/data/cases.jsonl (2,744 cases)
```

## 2. Run the app

```bash
pip install streamlit
streamlit run demo/app.py          # opens http://localhost:8501
```

The **Case Explorer** works anywhere with just `demo/data/cases.jsonl` — copy the
`demo/` folder to your laptop and run it offline for the screen recording.

The **Live Inference** tab additionally needs this repo importable plus the model
backend (torch + Qwen2.5-7B, ideally a GPU). If the backend is missing it shows a
clear message; the Case Explorer still works.

## Recording tip

Record the Case Explorer first (instant, reliable): pick a complex/ambiguous
case, show the four predictions, then walk through the audit trail
(routing → extracted evidence → deterministic rule → label). Use the
"Only cases where pipelines disagree" filter to find illustrative examples.
Run the Live tab on a GPU machine (cluster via SSH tunnel, or a GPU laptop).
