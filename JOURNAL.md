## KW17 - [30.04.2026]

### Decision: Project setup and dataset access
We created the repository and structured it according to the course guidelines. 


## KW19 - [08.05.2026]

### Decision: Group Organization
We had a first meeting, discussing the further procedure of our group collaboration. Decided to do some basic literature review to grasp an understanding for the state of the art. Further work was postponed until Paper Session 1.


## KW20 - [15.05.2026]

### Decision: Group Organization II 
Decided to organize and assign parts of the project to individual group members and some deliverables until next KW:

1.⁠ Identifying, reading and understanding research papers related to our topic to understand the topic and domain-context completely.
2.⁠ Introduction, motivation and state of the art section drafted until tuesday and finished for submission until end of KW21.
3.⁠ ⁠⁠Dataset analysed, understood and initial eval plan ready until mid of KW21.

### Decision: First Model Discussion
We had some first discussions about model selection. Llama3-OpenBioLLM-8B (https://huggingface.co/aaditya/Llama3-OpenBioLLM-8B) and PubMedBERT Embeddings (https://huggingface.co/NeuML/pubmedbert-base-embeddings) were identified as foundational basis to build our pipeline upon. 

The pre-training on biomedical and life science data of Llama3-OpenBioLLM-8B appears promising for further consideration. It combines the strong reasoning and instruction-following capabilities of Llama 3 with domain-specific knowledge essential for medical VQA, Chain-of-Thought (CoT) reasoning, and radiology report generation. Its 8B parameter size also makes it practical for LoRA/QLoRA fine-tuning on university HPC infrastructure while still being powerful enough to evaluate both prompting-based and supervised reasoning approaches for H5 and H6.

PubMedBERT appears promising for the H6 evaluation because its domain-specific pre-training allows it to capture medical semantics, enabling us to better assess report quality based on clinical accuracy rather than exact wording.


## KW21 - [21.05.2026]

### Decision: Base Model Discussion II 
We evaluated some more candidate models for H5 and H6. 

**Llama3-OpenBioLLM-8B** still remains as the most promising baseline model. The model is fine-tuned on Llama-3 using DPO on curated medical instruction data, achieving 72.5% average accuracy across standard biomedical benchmarks (MedQA, MedMCQA, MMLU-Medical). It represents the strongest openly available medical-domain LLM at the 8B parameter scale, fitting our compute budget 

We decided to additionally include **Qwen2.5-7B-Instruct** as a general-purpose baseline. Including a model without medical pre-training allows us to isolate the effect of domain-specific pre-training from the effect of CoT prompting - strengthening the experimental design.

### Decision: Feasability of using VLMs
During the research phase several VLMs with medical pre-training were identified (LLaVA-Med, Med-Flamingo, BioMedGPT). However we decided against incorporating 3D MRI image data for the following reasons: (1) Full KneeCoT MRI Volumes are in total ~1TB of data, which would lead to serious computational and storage issues; (2) The project description explicitly states that JSON annotations are sufficient for H5 & H6; (3) Preprocessing 3D images into model-compatible 2D representations would be interesting but appears out-of-scope for the project, the idea might be picked up in the outlook/conclusion/limitation section of the paper.

### Decision: Defining Case Complexity for H5
H5 requires an operational definition of what "complex" or "ambiguous" cases mean. A first candidate is the total injury count derived from the structured JSON labels — cases with more documented pathological findings across anatomical structures are treated as more complex. Alternative ideas need to be evaluated further.

### Decision: Evaluate CoT Prompt Variation Strategy for H5
Research was identified indicating that individual prompts can vary significantly in quality due to prompt sensitivity (arXiv:2402.10891, arXiv:2407.03181) potentially leading to arbitrarily high or low performance. To be able to reliably assess if CoT prompting shows the expected results, it might prove useful to evaluate multiple semantically equivalent prompt templates, varying surface formulation while preserving the underlying reasoning structure. This (1) ensures that observed performance differences between CoT and direct-answer prompting are not artefacts of a single prompt formulation, making the prompt evaluation more robust; and (2) it might enable a self-consistency evaluation (arXiv:2203.11171) down the line which has been shown to improve CoT performance. No final decision yet.

### AI Interaction - Refining project scope and evaluation plan

*Task:* Check and refine our initial plan for the KneeCoT H5/H6 project.

*Tool:* ChatGPT

*Prompt summary:* We asked targeted questions about whether our project should use a VLM or a text-based LLM, how to use the KneeCoT JSON schema, and how our planned pipeline compares to related work such as X-Ray-CoT and M3CoTBench.

*Output summary:* ChatGPT helped us compare our planned JSON-based diagnostic reasoning setup with related literature. In particular, it helped clarify that M3CoTBench evaluates not only final-answer correctness but also reasoning quality, consistency, and subgroup performance. Based on this comparison, we decided to include metrics such as accuracy, macro F1, exact match, anatomical relevance, reason-answer consistency, contradiction rate, and complexity subgroup analysis.

*Accepted / rejected / modified:* We accepted the idea of starting with JSON annotations and using a text-based LLM for the first version. We modified the framing to clearly state that the model reasons over radiology-derived text, not directly over MRI images. VLM experiments remain only an optional extension.

*Reasoning:* This setup is feasible within the semester timeline and avoids the extra complexity of 3D MRI preprocessing. The evaluation metrics were chosen after comparing our project goals with the evaluation approach of related CoT reasoning benchmarks such as M3CoTBench.

*Paper implication:* The methodology section will describe a JSON-based diagnostic reasoning pipeline. H5 will compare direct prompting with CoT prompting, and H6 will compare few-shot prompting with LoRA/QLoRA fine-tuning on KneeCoT CoT annotations. The evaluation section will justify the reasoning-quality metrics using related work such as M3CoTBench.

### AI Interaction - Designing and Structuring the CoT Prompt Template

*Task:* Design and structure an advanced Chain-of-Thought (CoT) prompt template for the H5 prompting experiments.

*Tool:* Gemini

*Prompt summary:* I requested a structured, clinically grounded CoT prompt template tailored to the KneeCoT JSON dataset structure. I specified that the prompt must enforce a multi-step clinical reasoning workflow mimicking a human radiologist and incorporate explicit formatting constraints (XML tags) for automated evaluation.

*Output summary:* The AI provided an advanced English prompt template that structures a radiologist's cognitive process into four distinct stages: Systematic Anatomical 
Observation, Causal Pathophysiological Synthesis, Differential Diagnosis & Exclusion, and Final Diagnostic Impression. It wrapped the output sections inside ⁠<REASONING_CHAIN>⁠ and ⁠<FINAL_DIAGNOSIS>⁠ XML tags to enable automated downstream extraction.

*Accepted / rejected / modified:* We accepted the four-stage clinical reasoning framework as it directly mirrors the domain-specific workflows described in MedCoT-RAG and X-Ray-CoT. We modified the template to map directly to our specific dataset variables (⁠{Serial Number}⁠, ⁠{MR Findings}⁠, and ⁠{Q&A Data.QA Pairs}⁠) to ensure a seamless fit for our automated data loading pipeline.

*Reasoning:* Using a structured, four-step medical workflow prevents the language model from jumping to superficial conclusions and minimizes clinical hallucinations. The inclusion of XML tags solves a major technical bottleneck for our group, allowing us to use a simple Python RegEx script to isolate and parse the final diagnostic labels without manual text screening.

*Paper implication:* The Methodology section will detail the precise architecture of our H5 prompt template, explicitly citing how the MedCoT-RAG and X-Ray-CoT frameworks inspired our four-stage reasoning chain. The Evaluation section will describe the automated extraction pipeline utilizing RegEx parsing on the XML tags to calculate the baseline vs. CoT accuracy against the ground truth ⁠Task Label⁠ schema.


## KW22 - [29.05.2026]

### Decision: H5 end-to-end pipeline on HTCondor
We implemented and deployed the full H5 pipeline on Saarland HPC (HTCondor + Docker PyTorch worker). The pipeline covers data preparation (`prepare_data.py`), direct and CoT inference (`run_h5.py`, `pipeline_h5.py`), and evaluation (`evaluate_h5.py`). KneeCoT JSON is loaded via a bilingual schema-aware data loader (Chinese keys such as `MR表现`, `问答数据`, `qa_pairs`). Smoke tests run on 5 cases / 30 yes-no rows (`MAX_CASES=5`, `MAX_ROWS=30`).

Infrastructure fixes required along the way:
- Pinned `transformers>=4.40,<5.0` (5.x broke `.bin` weight loading with torch 2.5 on the worker).
- Fixed Condor install script to use the project venv explicitly (avoid permission errors on system Python).
- Added a Llama-3 chat-template fallback because OpenBioLLM ships without `tokenizer.chat_template`.

### Decision: First H5 smoke run with Llama3-OpenBioLLM-8B (job 48170)
We ran the first end-to-end GPU job with **Llama3-OpenBioLLM-8B** (4-bit, greedy decoding) on 30 test rows. Results (`run_id: 20260529T000738Z`):

| Prompt | Parse rate | Acc (parsed) | AccCov (coverage-penalized) |
|--------|------------|--------------|-----------------------------|
| direct | 86.7% (26/30) | 88.5% | 76.7% |
| CoT    | 63.3% (19/30) | 68.4% | 43.3% |

**Interpretation:** Parsed-only accuracy is misleading when parse rates differ. CoT looked worse mainly because 11/30 outputs never closed `<FINAL_DIAGNOSIS>`. Direct prompting showed strong Yes-bias (all 26 parsed predictions were Yes; No recall 0% at n=4). CoT produced more case-specific reasoning when it parsed, but formatting reliability was the bottleneck.

We therefore adopted **coverage-penalized accuracy (AccCov)** as the primary metric: unparsed rows count as incorrect over all gold-labeled rows. Head-to-head accuracy on rows where both prompts parse will be reported separately in the write-up.

### Decision: CoT prompt redesign — slot-filling instead of free generation
Iterative debugging revealed three failure modes with the original four-stage numbered CoT template:
1. **Prompt echo** — model regurgitated system persona or case metadata before XML.
2. **Truncation** — assistant prefill into a numbered list consumed `max_new_tokens=768` before `</REASONING_CHAIN>` / `<FINAL_DIAGNOSIS>`.
3. **Clinical rambling** — outputs drifted into "Treatment Plan / References" sections.

**Changes made:**
- Replaced the four-step numbered list with a **flat 3-line schema** inside the user turn: `OBSERVATION / RELEVANCE / CONCLUSION` within `<REASONING_CHAIN>`.
- **Removed assistant prefill** (no injected `<REASONING_CHAIN>\n1. Anatomical Observations:` prefix).
- Shortened generation budget: `max_new_tokens=300` for CoT (down from 768), `repetition_penalty=1.15`, and stop strings on `</FINAL_DIAGNOSIS>`, "Treatment", "References", "Note:".
- Split system vs. user messages; system prompt now forbids treatment advice and mandates exact `Yes`/`No` inside `<FINAL_DIAGNOSIS>`.

**Reasoning:** An 8B model at 4-bit cannot reliably do medical reasoning, self-termination, and open-ended XML formatting at once. Slot-filling constrains output to ~150–200 tokens and makes parse success much more likely without sacrificing the reasoning structure needed for H5.

### Decision: Yes/No label anchoring for negated Chinese questions
KneeCoT questions use negated Chinese phrasing (e.g. `是否未见明显异常？`), where "Yes" means *normal / no abnormality seen* — a double-negation trap for primarily English-trained models.

**Changes made:**
- Added explicit label definitions to both `cot_system.txt` and `direct.txt`: Yes = condition in question IS true; No = NOT true.
- Added a schematic negation example (no copyable clinical case): `是否未见明显异常？ → Yes if normal, No if abnormality present`.
- Extended `CONCLUSION` line to force the model to restate what the question asks before committing to Yes/No.

**Reasoning:** This is the cheapest anti-bias intervention at 8B scale and directly addresses the Yes-default we observed in direct prompting.

### Decision: Two-stage CoT fallback for incomplete XML
To recover parse rate without changing reasoning quality, we implemented a **two-stage CoT generator** in `inference.py`:
- **Stage 1:** normal CoT generation (up to 300 tokens).
- **Stage 2:** if Stage 1 yields no parseable Yes/No, append `</REASONING_CHAIN>\n<FINAL_DIAGNOSIS>` and generate ~8 tokens (just "Yes"/"No" + tag close).

Each prediction records `cot_generation_mode` (`single_pass` or `two_stage`) for transparency in the results table and report.

**Reasoning:** Stage 2 costs negligible extra compute on P100 but should raise CoT parse rate from ~63% toward 90%+ while preserving the reasoning chain for regex extraction and qualitative review.

### Decision: Switch primary H5 model to Qwen2.5-7B-Instruct
Based on smoke-run analysis and external review, we switched the default model from **Llama3-OpenBioLLM-8B** to **Qwen/Qwen2.5-7B-Instruct** (OpenBioLLM retained as optional baseline in config).

**Why:**
1. **Native Chinese + English** — better handling of negated Chinese VQA questions without double-negation confusion.
2. **Stronger structured/XML output** at similar parameter count; ships with a proper `chat_template` (removes Llama-3 manual fallback as a failure source).
3. **Aligns with KW21 plan** — Qwen was already chosen as a general-purpose baseline to separate domain pre-training effects from CoT prompting effects.

### Results: Qwen2.5-7B-Instruct smoke run (job 48172)
We re-ran the smoke test with **Qwen/Qwen2.5-7B-Instruct** (4-bit, greedy) and the revised prompts (`run_id: 20260529T003512Z`, 5 cases / 30 yes-no rows):

| Prompt | Parse rate | Acc (parsed) | AccCov | Macro-F1 | Yes F1 | No F1 |
|--------|------------|--------------|--------|----------|--------|-------|
| direct | 100% (30/30) | 80.0% | 80.0% | 0.720 | 0.870 | 0.571 |
| CoT    | 100% (30/30) | **93.3%** | **93.3%** | **0.880** | **0.960** | **0.800** |

**Comparison to OpenBioLLM (48170):** Parse rate rose from 86.7%/63.3% (direct/CoT) to 100%/100%. AccCov improved from 76.7%/43.3% to 80.0%/93.3%. The earlier CoT collapse (truncation, incomplete XML) is resolved; direct prompting no longer shows pure Yes-bias (20 Yes / 10 No predictions vs. 26 Yes / 0 No before).

**Head-to-head (same 30 rows):** 24 both correct, 4 CoT-only correct, 2 both wrong, 0 direct-only correct. CoT fixes four cases direct misses without introducing new direct-only wins on this slice.

**CoT generation modes:** `single_pass` 6/30 (20%), `two_stage` 24/30 (80%). Stage 2 is essential for format reliability — Stage 1 alone rarely yields a parseable `<FINAL_DIAGNOSIS>`, but the fallback achieves 100% parse rate at negligible extra cost.

**Remaining failure mode — negated Chinese questions:** All errors are false negatives (gold=Yes, pred=No). On questions containing `未见` (7 rows): direct 2/7 correct, CoT 5/7 correct. Label anchoring helps but does not fully solve double-negation. In at least one ACL case, reasoning correctly states the ligament is normal (`未见明确异常`) but the model still outputs `No` — a polarity flip, not a parsing failure.

**Complexity subgroups (small n):** On 27 complex rows, CoT AccCov 96.3% vs direct 81.5%. Moderate subgroup (n=3) tied at 66.7%. All 30 rows in this slice were flagged ambiguous; no non-ambiguous subgroup to compare.

**Interpretation:** With fair parse rates, CoT outperforms direct prompting on AccCov (+13.3 pp) and supports the H5 hypothesis directionally. Caveats: n=30, class imbalance (26 Yes / 4 No), and No-class metrics are not statistically reliable at n=4. Full-scale run (`MAX_CASES=50`, `MAX_ROWS=200`) and balanced Yes/No sampling are next.

### AI Interaction - CoT debugging suggestions (external review)

*Task:* After our first OpenBioLLM smoke run (48170), we reviewed failing CoT outputs manually and collected external feedback on parse-rate collapse and Yes-bias on negated Chinese questions.

*Tool:* Cursor (occasionally used to apply agreed code changes faster); external written review of failure logs

*Prompt summary:* We did not outsource experiment design. We brought concrete failure modes from our own Condor logs (truncation before `<FINAL_DIAGNOSIS>`, prompt echo, negation errors on `是否未见…` questions) and asked whether specific mitigations — shorter slot-filling CoT format, two-stage XML closure, label anchoring — were worth trying before scaling up.

*Output summary:* The review largely confirmed what we had already observed in 48170: open-ended numbered CoT at 768 tokens was unreliable on 4-bit 8B models, and parsed-only accuracy was misleading when CoT parse rate was 63%. It suggested concrete parameter and prompt changes we had not yet tested (flat OBSERVATION/RELEVANCE/CONCLUSION schema, `max_new_tokens=300`, two-stage fallback, stronger negation examples).

*Accepted / rejected / modified:* **We** decided to adopt slot-filling CoT, coverage-penalized accuracy, two-stage fallback, and Qwen as primary model — Qwen was already planned in KW21; 48170 gave us empirical reason to prioritize it over OpenBioLLM for this dataset. **We** rejected one-shot clinical exemplars in prompts after our own earlier run showed verbatim copying. **We** simplified the original Gemini four-stage template ourselves based on log inspection, not by accepting the review wholesale.

*Reasoning:* AI tooling mainly speeded up implementing changes we had already decided to try after reading job outputs. Final validation came from our Qwen re-run (48172), which we interpreted ourselves.

*Paper implication:* We document prompt iterations as team design decisions validated on KneeCoT smoke tests, with OpenBioLLM and Qwen compared empirically. AI assistance is noted only where it helped draft or refactor code after decisions were made.
