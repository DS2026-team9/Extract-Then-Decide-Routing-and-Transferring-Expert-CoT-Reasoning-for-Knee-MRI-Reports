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