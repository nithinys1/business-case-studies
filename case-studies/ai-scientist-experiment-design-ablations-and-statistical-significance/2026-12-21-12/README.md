# AI-Generated Daily Case Study: AI Scientist: experiment design, ablations, and statistical significance

**Practice date:** 2026-12-21  
**Run slot:** 12:00 India Standard Time  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Role focus and learning goals

This guide prepares candidates targeting **AI Scientist** and advanced **LLM/ML Engineer** roles for system design and methodology interviews focused on **experiment design, rigorous ablations, and statistical significance**. 

In senior AI roles, technical competence extends beyond training a model or prompting an LLM; it requires treating model development as a disciplined scientific endeavor. Interviewers evaluate whether you can:
1. Formulate falsifiable hypotheses for model modifications (e.g., architectural changes, retrieval strategies, alignment fine-tuning).
2. Isolate variables through systematic ablation studies to prove causal attribution of performance gains.
3. Apply appropriate statistical testing (e.g., bootstrapping, paired permutation tests, Benjamini-Hochberg corrections) to distinguish signal from noise in stochastic generation tasks.
4. Design resource-efficient experiment pipelines that account for multi-run variance, compute budgets, and data contamination.

---

## Interview scenario

### Business context
*Fictional Scenario:* You are an AI Scientist at *AetherHealth*, a company building clinical decision-support tooling for enterprise healthcare providers. Your team has developed a Retrieval-Augmented Generation (RAG) system that synthesizes multi-page patient electronic health records (EHRs) and clinical trial guidelines to answer complex oncological treatment queries posed by physicians.

### User and symptom
The primary users are oncology fellows and attending physicians. Recently, the team introduced three changes simultaneously to improve reasoning quality: an upgraded proprietary backbone LLM, a hierarchical chunking strategy with late interaction cross-encoders, and a synthetic chain-of-thought (CoT) system prompt. While aggregate validation scores rose, physicians report sporadic, subtle hallucinations where incorrect historical drug contraindications are inferred from distantly related patient chart paragraphs.

### Impact
Physician trust is eroding. A false inference regarding contraindications introduces severe clinical risk, regulatory liability, and potential patient harm. 

### Precise problem to solve
You must design a rigorous experiment and ablation framework to isolate which of the three recent changes (or their interactions) caused the regression in factual fidelity, prove statistical significance of your findings, and establish a repeatable validation methodology to prevent future regressions.

---

## Problem diagnosis and root cause

When multiple components change simultaneously in an LLM pipeline, attribution becomes obscured. 

### Root-cause hypotheses
1. **Hypothesis A (Prompt CoT Drift):** The new chain-of-thought prompt encourages over-reasoning, causing the LLM to hallucinate synthetic connections between unrelated EHR sections when direct clinical evidence is weak.
2. **Hypothesis B (Retrieval Noise Amplification):** The hierarchical chunking and late-interaction reranker retrieve a higher volume of context tokens, exceeding the model's effective attention sweet spot or introducing distractor paragraphs that dilute critical contraindication warnings.
3. **Hypothesis C (Backbone Alignment Divergence):** The upgraded backbone model possesses higher parametric knowledge retrieval capabilities but exhibits lower instruction-following fidelity for strict negative constraints (e.g., "Do not infer contraindications absent explicit text").

### Evidence required to confirm or reject
*   **Isolation via Ablation:** Running orthogonal combinations of the previous and current versions of each component.
*   **Attention / Attribution Tracing:** Analyzing token-level attention maps or Integrated Gradients over retrieved context chunks to see if the model attends to the distractor chunks rather than the primary contraindication sentence.
*   **Error Taxonomy Tagging:** Classifying failures into *Extractive Omission* (missing facts), *Intra-context Hallucination* (misinterpreting retrieved text), and *Parametric Hallucination* (injecting unretrieved external training priors).

---

## Requirements, constraints, and assumptions

*   **Performance Constraint:** Clinical latency must remain under 3,500 milliseconds for a 4,000-token input window.
*   **Statistical Power:** Due to high variance in stochastic LLM generation, experiments require sufficient sample sizes ($N \ge 300$ diverse gold-standard clinical queries) to detect a 2% absolute change in factual accuracy with a statistical power ($\beta$) of 0.80 and significance level ($\alpha$) of 0.05.
*   **Compute Budget:** Ablation sweeps are constrained by inference cost and GPU hours; full combinatorial sweeps across all variants must be optimized via fractional factorial designs where possible.
*   **Data Constraints:** Patient EHR data is strictly protected under HIPAA; all experiments must run within an isolated Virtual Private Cloud (VPC) using de-identified synthetic or IRB-approved retrospective datasets.

---

## Assumptions, limits, and facts to verify

*   *Hypothetical Assumption:* The baseline evaluation harness uses GPT-4 as an LLM-as-a-Judge, which has been calibrated against human physician annotations with a Cohen's kappa of $\kappa = 0.78$.
*   *Verification Required:* Candidates must verify whether the chosen backbone LLM provider supports deterministic decoding (temperature $= 0.0$), reproducible seed settings, and logit bias controls to reduce generation variance during ablation testing.
*   *Compliance Verification:* Confirm HIPAA business associate agreements (BAEs) cover any third-party APIs used during experimentation. *(Note: Verify all current product capabilities, pricing models, and data privacy policies directly with primary vendor documentation before deployment).*

---

## Clarifying questions to ask

1.  *“What is the exact distribution of queries in our golden evaluation set—are they evenly split across factual extraction, multi-hop reasoning, and explicit contraindication checks?”*
2.  *“Can we run our ablation suite using deterministic decoding (temperature $= 0$), or do we need to measure variance across multiple temperature settings ($\tau \in \{0.0, 0.3, 0.7\}$) to assess robustness?”*
3.  *“Are we optimizing solely for factual faithfulness, or is there an acceptable trade-off threshold for conversational fluency and conciseness?”*
4.  *“What is our exact budget for offline evaluation API calls and GPU inference hours for running factorial ablation matrices?”*

---

## Problem framing: ML, GenAI, or hybrid?

*   **Conventional ML View:** Treats the pipeline as a cascading sequence of classification and ranking tasks (retrieval relevance scoring, binary contraindication classification). While easy to evaluate with standard F1 and ROC-AUC metrics, it fails to capture generative nuance and semantic synthesis required for clinical summaries.
*   **GenAI/LLM View:** Treats the system as an end-to-end prompt-and-generation task. While flexible, it suffers from extreme stochasticity, making standard gradient-based attribution impossible and requiring costly human-in-the-loop or LLM-as-a-Judge validation.
*   **Hybrid AI/ML View (Recommended):** Combines deterministic information retrieval (sparse lexical BM25 + dense neural embedding search + cross-encoder reranking) with a controlled generative LLM frontend. Optimization relies on rigorous experimental design, factorial ablations of pipeline stages, and statistical validation of generative outputs using a hybrid of programmatic semantic checks and blinded physician review.

---

## Recommended solution and architecture

To isolate variables and fix the hallucination bug, we implement a **Modular Factorial Experimentation Architecture**. This architecture decouples retrieval, reranking, prompting, and generation, allowing us to swap modules independently and measure their downstream statistical impact.

### Text architecture and data-flow diagram

```
[Clinical Query] 
       │
       ▼
┌──────────────┐      ┌─────────────────────────┐
│ Vector Index │ ───> │ Hierarchical Retriever  │ (Ablation Var: Chunk Size)
└──────────────┘      └─────────────────────────┘
       │                           │
       ▼                           ▼
┌──────────────┐      ┌─────────────────────────┐
│ BM25 Lexical │ ───> │ Cross-Encoder Reranker  │ (Ablation Var: Rerank Model)
└──────────────┘      └─────────────────────────┘
                                   │
                                   ▼
                      ┌─────────────────────────┐
                      │ Context Window Assembly │ (Ablation Var: Max Tokens)
                      └─────────────────────────┘
                                   │
                                   ▼
                      ┌─────────────────────────┐
                      │    LLM Generation       │ (Ablation Var: Prompt CoT vs. Direct)
                      └─────────────────────────┘
                                   │
                                   ▼
                      ┌─────────────────────────┐
                      │ Automated Evaluation &  │
                      │ Statistical Significance│ (Bootstrap / Permutation Test)
                      └─────────────────────────┘
```

### End-to-end request trace
1. **Input:** A physician queries: *"Does patient record #8492 permit the use of Pembrolizumab given their history of autoimmune pneumonitis?"*
2. **Retrieval Stage:** The query hits both BM25 and the dense vector index. Retrieved chunks are passed to the reranker. 
3. **Ablation Point 1:** We test whether standard chunking (500 tokens) outperforms hierarchical chunking (150-token paragraphs with parent-document expansion).
4. **Reranking & Assembly:** The top 5 chunks are assembled into the context window.
5. **Ablation Point 2:** The prompt engine injects either the new Chain-of-Thought (CoT) prompt or the legacy direct-extraction prompt.
6. **Generation Stage:** The backbone LLM generates the response.
7. **Evaluation Stage:** The output is scored against the gold-standard ground truth using factual consistency metrics.

---

## Why these tools and techniques?

*   **Factorial Experiment Design ($2^k$ Design):** Allows testing of $k$ independent variables (chunking, reranking, prompt, backbone) with $2^k$ experimental configurations, enabling the measurement of both main effects and interaction effects.
*   **Bootstrapping and Permutation Testing:** Non-parametric statistical tests that make no assumptions about the underlying distribution of LLM evaluation scores, critical for handling skewed accuracy metrics.
*   *Specialist Term Definition:* **Benjamini-Hochberg Procedure:** A statistical method used to control the False Discovery Rate (FDR) when performing multiple hypothesis tests simultaneously across various ablation configurations.
*   **Cross-Encoder Rerankers:** Neural models that process query and document pairs jointly via full self-attention, providing superior relevance scoring compared to bi-encoder vector similarity at the cost of higher latency.

---

## Step-by-step implementation

1. **Dataset Freeze:** Lock a validation benchmark of 300 expert-annotated clinical queries paired with ground-truth EHR snippets.
2. **Baseline Establishment:** Run the complete current system (New Retriever + New Reranker + New CoT Prompt + New Backbone) and record baseline metrics.
3. **Factorial Ablation Matrix Construction:** Define the test matrix:
   * Factor A: Prompt (Legacy vs. CoT)
   * Factor B: Retriever (Flat vs. Hierarchical)
   * Factor C: Backbone (Base-v1 vs. Base-v2)
4. **Execution & Logging:** Execute inference across all $2^3 = 8$ configurations with 3 random seeds per configuration to measure generation variance.
5. **Automated Evaluation:** Execute LLM-as-a-Judge and deterministic semantic overlap scoring (e.g., BERTScore, ROUGE-1 recall for contraindication terms).
6. **Statistical Analysis:** Compute mean performance differences, confidence intervals via bootstrapping, and p-values using paired permutation tests.

---

## Worked example

### Hypothetical Experiment Matrix and Results

Let us evaluate the Mean Factual Accuracy (MFA) on a 0-to-1 scale across 300 test queries for a 2-factor ablation (Prompt Style vs. Chunking Strategy), holding the backbone constant:

| Config ID | Prompt Style | Chunking Strategy | Mean Factual Accuracy (MFA) | Standard Error ($\sigma / \sqrt{N}$) |
| :--- | :--- | :--- | :--- | :--- |
| **Cfg 0 (Baseline)** | Chain-of-Thought | Hierarchical | 0.842 | 0.012 |
| **Cfg 1** | Direct Extraction | Hierarchical | 0.891 | 0.010 |
| **Cfg 2** | Chain-of-Thought | Flat (500 tokens) | 0.855 | 0.011 |
| **Cfg 3 (Control)** | Direct Extraction | Flat (500 tokens) | 0.910 | 0.009 |

### Statistical calculation
To test whether switching from Chain-of-Thought (Cfg 0) to Direct Extraction (Cfg 1) yields a statistically significant improvement:
1. **Null Hypothesis ($H_0$):** $\mu_{\text{CoT}} - \mu_{\text{Direct}} \ge 0$ (CoT is equal or better).
2. **Alternative Hypothesis ($H_a$):** $\mu_{\text{CoT}} - \mu_{\text{Direct}} < 0$ (Direct extraction is superior).
3. **Paired Permutation Test:** Resample the score differences 10,000 times by randomly flipping signs. The resulting p-value is $p = 0.003$.
4. **Conclusion:** Since $p < 0.01$, we reject $H_0$. The Chain-of-Thought prompt is statistically proven to degrade factual accuracy, confirming **Hypothesis A** as the primary driver of the regression.

---

## Evaluation plan and success metrics

### Offline metrics
*   **Factual Faithfulness Score (FFS):** Percentage of generated factual claims directly supported by the retrieved context (measured via an audited LLM-as-a-Judge pipeline).
*   **Contraindication Omission Rate (COR):** The proportion of test queries where a documented contraindication was missed in the output.
*   **Benjamini-Hochberg Adjusted p-values:** Applied to all pairwise ablation comparisons to maintain an overall False Discovery Rate $\le 0.05$.

### Online metrics
*   **Physician Acceptance Rate:** Percentage of generated summaries accepted without manual edits in the clinical UI.
*   **Latency p95:** Time-to-first-token and total generation time under production load.

---

## Deployment, monitoring, and safety

*   **Safety Guardrails:** Implement a deterministic regex-based guardrail layer that scans output text for known contraindicated drug pairings before rendering the response to the physician.
*   **Observability:** Log all prompt payloads, retrieved chunks, model outputs, and seed configurations to an immutable audit store for clinical traceability.
*   **Human Escalation:** If the self-assessed confidence score of the generation falls below 0.85, automatically trigger a UI banner advising the physician to review the raw EHR source documents directly.

---

## Trade-offs and failure modes

*   **Trade-off (Accuracy vs. Interpretability):** Chain-of-Thought prompts improve perceived reasoning transparency for physicians but increase hallucination rates by encouraging speculative extrapolation when context is sparse.
*   **Failure Mode (Data Contamination):** If evaluation queries overlap with the backbone LLM's pre-training corpus, benchmark scores will be artificially inflated, failing to reflect true generalization on novel patient cases.

---

## 90-second interview answer

> "To diagnose and resolve the hallucination regression in our clinical RAG system, I would treat this as a controlled scientific experiment rather than relying on trial-and-error prompt tuning. 
> 
> First, I’d formulate competing hypotheses—specifically testing whether our new Chain-of-Thought prompt, our hierarchical chunking, or our backbone upgrade caused the regression. 
> 
> I would establish a frozen golden benchmark of 300 expert-annotated clinical queries and execute a $2^k$ factorial ablation study across these components, running multiple random seeds to account for generation variance. 
> 
> Using paired permutation tests with Benjamini-Hochberg corrections for multiple comparisons, I’d isolate the causal driver. For instance, if our ablation proves the CoT prompt increases intra-context hallucination by prompting speculative reasoning over weak evidence, we would revert to a strict direct-extraction prompt format while retaining the improved retrieval backend. 
> 
> Finally, I’d institute automated offline regression testing into our CI/CD pipeline to ensure future component upgrades maintain both latency and strict clinical safety thresholds."

---

## Likely follow-up questions and answer outlines

1.  **Interviewer:** *"What do you do if your offline LLM-as-a-Judge metric disagrees with human physician evaluations?"*
    *   *Answer Outline:* Acknowledge that LLM judges have known biases (verbosity bias, position bias). Calculate the concordance (Cohen's kappa) between the LLM judge and human annotations. If divergence is high, recalibrate the judge prompt using few-shot examples derived from physician error corrections, or fall back to human-in-the-loop sampling for critical threshold evaluations.
2.  **Interviewer:** *"How do you handle the high computational cost of running full factorial ablations across large LLM backbones?"*
    *   *Answer Outline:* Use fractional factorial designs ($2^{k-p}$ resolution matrices) to test main effects without executing every interaction combination. Additionally, run initial screenings using smaller, cheaper proxy models or smaller validation subsets before committing the full evaluation suite to the production backbone.
3.  **Interviewer:** *"How do you ensure reproducibility when LLM generation APIs are non-deterministic?"*
    *   *Answer Outline:* Set temperature to 0.0 where supported, pin API model version snapshots, log exact decoding parameters, and run multiple trials (e.g., $N=5$ runs per configuration) when evaluating stochastic outputs to quantify variance through confidence intervals.

---

## Study checklist

- [ ] Can you design a $2^k$ factorial ablation matrix for a multi-component ML system?
- [ ] Do you know when to apply parametric vs. non-parametric statistical tests (e.g., bootstrapping, permutation tests)?
- [ ] Can you explain the Benjamini-Hochberg procedure for controlling False Discovery Rates during multiple hypothesis testing?
- [ ] Do you understand how to isolate retrieval errors from generation/prompt errors in RAG pipelines?
- [ ] Can you articulate strategies for mitigating generation variance and LLM-as-a-Judge bias?

---
*Note: The case study, fictional business scenario, data, and illustrative results presented above are entirely fictional and designed solely for interview preparation practice. They do not reflect verified business outcomes, real product capabilities, or proprietary metrics from any actual company.*
