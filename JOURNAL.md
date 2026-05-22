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