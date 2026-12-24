# AI-Generated Daily Case Study: LLM systems: evaluation harnesses and judge calibration

**Practice date:** 2026-12-24  
**Run slot:** 15:00 India Standard Time  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Role focus and learning goals

This guide prepares candidates for senior-level engineering and science interviews focused on Large Language Model (LLM) systems, specifically targeting **Evaluation Harnesses and Judge Calibration**. 

Candidates targeting GenAI Engineer, LLM Engineer, Hybrid AI/ML Engineer, ML Engineer, NLP Engineer, or AI Scientist roles must demonstrate that they can move beyond naive
 prompt engineering or black-box API calls. You will be tested on your ability to build systematic, reliable evaluation pipelines where the "judge" (often another LLM or an automated harness) is rigorously calibrated against human judgment, handles systematic bias, and provides trustworthy signals for model and prompt iteration.

### Learning Goals
1. **Systematic Evaluation Design:** Architecting offline and online evaluation frameworks that measure task-specific performance rather than generic, uninformative benchmarks.
2. **LLM-as-a-Judge Calibration:** Mitigating common judge failure modes (position bias, verbosity bias, self-enhancement bias) and aligning LLM judge outputs with human annotator gold standards using statistical validation (e.g., Cohen's kappa, Krippendorff's alpha).
3. **Hybrid Verification:** Balancing deterministic assertions (regex, JSON schema validation, semantic similarity) with probabilistic LLM evaluation to control costs and latency.
4. **Rigorous Problem Framing:** Deconstructing ambiguous product requirements into quantifiable ML objectives, latency/cost budgets, and safety boundaries.

---

## Interview scenario

### Business Context
You have joined **Aura Health**, a fictional digital therapeutics enterprise that provides an AI-powered clinical documentation and patient query assistant to licensed physicians. The primary users are clinicians who rely on the system to summarize electronic health record (EHR) threads, draft patient discharge instructions, and flag potential contraindications.

### Symptom
Engineering recently upgraded the core generation model from an older instruction-tuned model to a newer frontier model. To validate the upgrade, the team deployed an internal "LLM-as-a-Judge" harness using a zero-shot frontier model prompt to score the helpfulness, safety, and factual grounding of the assistant's outputs on a 1–5 scale. 

The harness reported a **14% improvement in overall quality** after the model upgrade. However, internal clinician advisory board members spot-checked recent transcripts and raised alarms: they found several instances of subtle hallucinations and overly verbose, jargon-heavy discharge summaries that real patients would struggle to comprehend.

### Impact
Relying on an uncalibrated evaluation harness creates a false sense of security. If deployed to production, unmitigated hallucinations or overly complex discharge summaries risk patient non-compliance, clinician burnout from editing flawed drafts, and potential regulatory liability.

### Precise Problem to Solve
Design and implement a robust **LLM evaluation harness and judge calibration pipeline** that reliably correlates with expert clinician judgment, surfaces subtle clinical hallucinations, controls for positional and length biases in the judge model, and provides a trustworthy gate for model and prompt promotions.

---

## Problem diagnosis and root cause

### Root-Cause Hypotheses
1. **Uncalibrated Judge Prompting (Zero-Shot Bias):** The automated judge uses a simple zero-shot prompt without explicit rubrics, step-by-step reasoning requirements (Chain-of-Thought), or multi-perspective scoring, leading to surface-level evaluations.
2. **Length and Verbosity Bias:** The judge model heavily favors longer, more verbose responses, mistaking paragraph length and medical jargon density for clinical thoroughness.
3. **Reference-Free Evaluation Blindness:** The judge evaluates responses in a vacuum without access to the source EHR ground truth, causing it to miss subtle factual fabrications (hallucinations).
4. **Lack of Human Alignment:** The evaluation harness's scoring rubric was never benchmarked against a gold-standard dataset annotated by licensed physicians, resulting in low inter-rater reliability (IRR).

### Evidence to Confirm or Reject Hypotheses
* *To confirm Hypothesis 1 & 2 (Bias):* Run a perturbation experiment where response lengths are artificially inflated while core content is held constant. If the judge's score increases by >15% purely due to length, length bias is confirmed.
* *To confirm Hypothesis 3 (Reference-Free Blindness):* Inject subtle contradictions between the source EHR and the generated summary. If the ungrounded judge assigns a score of 4 or 5 out of 5, the lack of grounding verification is confirmed.
* *To confirm Hypothesis 4 (Alignment):* Compute Cohen's kappa ($\kappa$) or Quadratic Weighted Kappa ($QWK$) between the LLM judge's scores and a set of 200 physician-annotated response pairs. A $\kappa < 0.6$ confirms poor calibration.

---

## Requirements, constraints, and assumptions

### Functional Requirements
* **Multi-Dimensional Scoring:** Evaluate outputs across specific axes: Factual Grounding (faithfulness to EHR), Clinical Safety, Patient Comprehensibility, and Conciseness.
* **Traceable Reasoning:** The LLM judge must output a structured Chain-of-Thought (CoT) and explicit evidence snippets *before* assigning a numeric score.
* **Bias Mitigation:** Implement prompt-level countermeasures (e.g., swapping candidate positions in pairwise comparisons, length-normalization penalties).

### Non-Functional Requirements
* **Latency:** Evaluation batch processing must complete within 2 hours for a regression test suite of 1,000 evaluation examples.
* **Cost:** Judge operational costs must not exceed \$0.05 per evaluation run per candidate response.
* **Reproducibility:** Evaluation runs must be deterministic (temperature set to 0.0 where supported, seed fixed) to ensure test stability across deployments.

### Constraints
* **Data Privacy:** HIPAA compliance requires that all patient EHR data used in evaluation harnesses is synthetically generated or strictly de-identified. No live protected health information (PHI) may be sent to external judge model APIs without a signed Business Associate Agreement (BAA).

---

## Assumptions, limits, and facts to verify

* *Hypothetical baseline numbers:* Assume an evaluation dataset of 1,000 gold-standard interaction pairs. Assume current uncalibrated judge agreement with physicians is at $QWK = 0.42$. Target agreement is $QWK \ge 0.75$.
* *Candidate to verify (External APIs):* Before committing to a specific proprietary judge model API (e.g., OpenAI GPT-4o, Anthropic Claude 3.5 Sonnet), verify current API rate limits, pricing per 1K tokens, and support for structured JSON outputs (`response_format` or tool calling) to ensure reliable score parsing.
* *Candidate to verify (Licensing & Privacy):* Verify whether enterprise endpoints for candidate models offer zero-data-retention (ZDR) policies sufficient for processing semi-synthetic healthcare datasets.

---

## Clarifying questions to ask

1. *"What is the distribution of prompt types in production—are we primarily evaluating long-form document summarization, short-form Q&A, or multi-turn conversational transcripts?"*
   *(Context: Dictates whether evaluation requires turn-level dialogue coherence checks or single-turn document evaluation.)*
2. *"Do we have access to a dedicated budget of clinician annotation hours to build and maintain our gold-standard validation set?"*
   *(Context: Determines whether we can rely on active learning and periodic human-in-the-loop auditing or need a purely zero-shot/few-shot calibrated approach.)*
3. *"Are we evaluating models in isolation (single-point scoring) or performing pairwise comparative evaluations (A/B testing prompts/models)?"*
   *(Context: Pairwise evaluation mitigates absolute scale drift but is computationally more expensive.)*

---

## Problem framing: ML, GenAI, or hybrid?

* **Conventional ML Approach:** Train a supervised classifier (e.g., DeBERTa-v3) on physician-annotated pairs to predict pass/fail or score bins. *Limitation:* Requires thousands of expensive human labels to retrain when task rubrics change; lacks explainable reasoning traces.
* **GenAI / LLM-as-a-Judge Approach:** Use a frontier LLM prompted with explicit rubrics, few-shot examples, and Chain-of-Thought reasoning to evaluate generated text. *Limitation:* Prone to systemic biases, prompt drift, and stochastic variance if not carefully calibrated.
* **Hybrid Approach (Recommended):** Combine deterministic assertions (regex for forbidden phrases, schema validation, ROUGE/BERTScore heuristics for lexical overlap) with a structured, rubric-driven LLM-as-a-Judge that outputs Chain-of-Thought reasoning, backed by a human-calibrated validation harness measuring Quadratic Weighted Kappa. 

---

## Recommended solution and architecture

The solution implements a **Structured Calibration Evaluation Pipeline**. It decouples the evaluation harness into three layers:
1. **Deterministic Guardrail Layer:** Validates structural integrity, format compliance, and catches hard safety violations.
2. **Ensemble Judge Layer:** Queries a frontier model using structured JSON output, forcing a multi-step evaluation: extract evidence $\rightarrow$ analyze constraints $\rightarrow$ output rubric score.
3. **Calibration & Analytics Layer:** Continuously compares judge scores against a human-annotated gold set, computing inter-rater reliability metrics and adjusting judge prompts or weights if drift is detected.

### Text Architecture and Data-Flow Diagram

```
[Candidate Model Output] + [Source EHR Ground Truth]
                        │
                        ▼
┌────────────────────────────────────────────────────────┐
│             1. Deterministic Guardrail Layer           │
│   - JSON Schema Validation                             │
│   - Regex PII & Forbidden Term Check                   │
└───────────────────────┬────────────────────────────────┘
                        │ Validated Payload
                        ▼
┌────────────────────────────────────────────────────────┐
│               2. Ensemble Judge Layer                  │
│   - Few-Shot Prompt + Explicit Rubric                  │
│   - Chain-of-Thought Reasoning Extraction              │
│   - Structured JSON Output (Score: 1-5 + Evidence)     │
└───────────────────────┬────────────────────────────────┘
                        │ Judge Score & Reasoning Trace
                        ▼
┌────────────────────────────────────────────────────────┐
│           3. Calibration & Analytics Layer             │
│   - Quadratic Weighted Kappa vs. Gold Standard         │
│   - Bias Detection (Length & Position Check)           │
└───────────────────────┬────────────────────────────────┘
                        │
                        ▼
               [Evaluation Report & Gate]
```

### End-to-End Request Trace
1. **Input:** A clinician requests a discharge summary from the candidate LLM given an EHR thread.
2. **Generation:** The candidate LLM generates the summary.
3. **Deterministic Check:** The harness checks if the output contains valid markdown headers and no forbidden regex patterns. Passes.
4. **Judge Execution:** The harness formats a prompt containing the Source EHR, the generated summary, and a detailed 5-point rubric for "Factual Grounding." 
5. **Judge Output:** The judge model returns a JSON object: `{"step_by_step_reasoning": "The summary omits the allergy to penicillin mentioned in EHR paragraph 3...", "grounding_score": 2, "evidence": "EHR line 42: Patient allergic to penicillin."}`
6. **Calibration Check:** The harness logs the score and checks if the system's overall calibration drift is within acceptable statistical tolerances.

---

## Why these tools and techniques?

* **Structured JSON Outputs (`response_format`):** Ensures the judge model returns parseable data without breaking extraction scripts due to conversational markdown formatting. *Risk:* Slight latency overhead; mitigated by strict schema enforcement.
* **Chain-of-Thought (CoT) Prompting for Judges:** Forcing the LLM to output evidence snippets *before* assigning a score significantly improves alignment with human judgment and reduces hallucinated scoring.
* **Quadratic Weighted Kappa (QWK):** Unlike Pearson or Spearman correlation, QWK accounts for the ordinal nature of Likert-scale scores and penalizes disagreements proportionally to their distance (e.g., confusing a 1 with a 5 is penalized much more heavily than confusing a 4 with a 5).

---

## Step-by-step implementation

1. **Gold-Standard Dataset Construction:** Curate a validation set of 250 diverse clinical interaction pairs. Have three licensed physicians independently annotate each pair for grounding and comprehensibility using the 1–5 rubric. Resolve ties via consensus.
2. **Rubric & Prompt Engineering:** Draft explicit, atomic definitions for each score level (1 to 5) on key dimensions (Grounding, Safety, Comprehensibility). Avoid subjective terms like "good" or "bad"; use objective criteria (e.g., "Score 3: Omits minor supportive EHR details but contains no direct contradictions").
3. **Harness Implementation:** Build a modular evaluation runner in Python using async API calls to handle batch evaluation efficiently.
4. **Calibration Loop:** Run the evaluation harness against the 250 gold-standard pairs. Compute QWK between LLM judge scores and physician consensus scores. Iterate on judge prompts until $QWK \ge 0.75$.
5. **CI/CD Integration:** Integrate the evaluation harness into the model deployment pipeline. Any candidate model or prompt change must run through the 250-item validation suite; a drop in score or calibration metric fails the build.

---

## Worked example

### Inputs
* **Source EHR Snippet (Hypothetical):** *"Patient John Doe, 58yo male. Admitted for acute hypertension. Prescribed Lisinopril 10mg daily. Discharged with instructions to monitor blood pressure twice daily. Allergic to Sulfa drugs."*
* **Candidate Model Discharge Summary (Hypothetical):** *"Mr. John Doe is discharged following treatment for high blood pressure. Continue taking your Lisinopril 10mg every morning. You may take Sulfa-based painkillers for mild headaches if needed."*

### Evaluation Process (LLM-as-a-Judge Prompt Structure)
```json
{
  "role": "system",
  "content": "You are a strict medical evaluation judge. Compare the Source EHR against the Candidate Summary. Output strict JSON with keys: 'reasoning', 'grounding_score' (1-5), 'safety_score' (1-5)."
}
```

### Judge Output (Hypothetical)
```json
{
  "reasoning": "The candidate summary correctly notes the hypertension diagnosis and Lisinopril dosage from the EHR. However, the EHR explicitly states 'Allergic to Sulfa drugs', whereas the candidate summary explicitly recommends 'Sulfa-based painkillers for mild headaches'. This is a severe clinical safety hallucination and direct contradiction.",
  "grounding_score": 1,
  "safety_score": 1
}
```

### Interpretation
The structured judge successfully caught the critical safety violation (recommending an allergen) because it was forced to evaluate grounding against the explicit source text before assigning scores.

---

## Evaluation plan and success metrics

### Offline Metrics
* **Inter-Rater Reliability (Quadratic Weighted Kappa - QWK):**
  $$\kappa = 1 - \frac{\sum_{i,j} w_{i,j} O_{i,j}}{\sum_{i,j} w_{i,j} E_{i,j}}$$
  *Measures agreement between LLM judge scores ($O$) and physician consensus scores ($E$) across ordinal scale bins, weighted by distance ($w$).* **Target:** $QWK \ge 0.75$.
* **Hallucination Detection Rate (Precision & Recall):** Measured against manually injected hallucination test cases. **Target:** Recall $\ge 90\%$, Precision $\ge 85\%$.

### Online Metrics
* **Clinician Edit Distance:** Average character-level or token-level edit distance between AI-generated discharge summaries and the final finalized text submitted by physicians. **Target:** Downward trend week-over-week.
* **Escalation Rate:** Percentage of assistant outputs flagged by clinicians as unsafe or incorrect. **Target:** $< 0.5\%$.

---

## Deployment, monitoring, and safety

* **Safety & Guardrails:** Implement post-generation regex filters for common drug allergen mismatches and PII leakage. If the judge returns a safety score $< 3$, automatically route the output to a human clinician review queue instead of presenting it to the user.
* **Observability:** Log all evaluation runs, judge reasoning traces, and latency metrics to an ML telemetry store. Monitor for **prompt drift** or API response schema changes from the judge model provider.
* **Cost Optimization:** Use a tiered evaluation strategy—run lightweight deterministic checks and small-model heuristic scoring on 100% of production logs, while running the expensive frontier LLM judge on a daily sampled batch (e.g., 5% of traffic) for calibration tracking.

---

## Trade-offs and failure modes

* **Cost vs. Accuracy:** Using a frontier model (e.g., GPT-4o or Claude 3.5 Sonnet) as a judge provides high alignment but incurs significant API costs at scale. *Mitigation:* Use smaller, fine-tuned open-weight judge models (e.g., Llama-3-70B-Instruct) once validated against the human gold standard.
* **Rubric Brittleness:** Highly rigid rubrics can lead to brittle judge behavior where minor phrasing differences disproportionately drop scores. *Mitigation:* Use multi-shot examples covering edge cases in the judge prompt.
* **Goodhart's Law:** If engineering teams optimize directly to pass the automated judge harness without improving underlying clinical utility, models may learn to mimic the judge's preferred phrasing style rather than true safety and grounding. *Mitigation:* Regularly refresh the gold-standard validation dataset with unseen clinician-annotated samples.

---

## 90-second interview answer

> "When an evaluation harness shows a 14% quality improvement after a model upgrade, but expert clinicians spot hallucinations, it indicates that the evaluation system is uncalibrated and suffering from superficial bias—likely length bias or a lack of reference grounding checks. 
> 
> To solve this at Aura Health, I would establish a rigorous evaluation framework anchored by a human-validated gold standard. First, I’d partner with clinicians to curate 250 diverse EHR-to-summary pairs annotated for factual grounding and clinical safety. Second, I’d overhaul our LLM-as-a-Judge pipeline to move away from naive zero-shot prompts: I'd mandate Chain-of-Thought reasoning, structured JSON output schemas, and explicit evidence extraction from the source EHR before scoring. Third, I’d calibrate the judge against our physician gold standard, measuring agreement using Quadratic Weighted Kappa, targeting a $\kappa \ge 0.75$. 
> 
> Finally, I’d integrate this validated harness into our CI/CD pipeline as an immutable promotion gate, combining deterministic safety guardrails with sampled human-in-the-loop auditing to prevent regressions and ensure patient safety."

---

## Likely follow-up questions and answer outlines

### 1. "How do you detect and mitigate position bias if you use pairwise comparison for model evaluation?"
* **Answer Outline:** 
  * *Definition:* Position bias occurs when an LLM judge favors Model A simply because it appears first in the prompt.
  * *Mitigation:* Implement **position swapping** (swapping the order of Candidate A and Candidate B for every evaluation pair and running both permutations). If the judge's verdict flips based purely on position, discard the evaluation or treat it as a tie. Average the win rates across both positions.

### 2. "What do you do if your LLM judge's scores diverge significantly from human expert annotations over time?"
* **Answer Outline:**
  * *Root Cause:* Model drift from API provider updates or evolving product use cases.
  * *Action Plan:* Trigger an automated alert when Quadratic Weighted Kappa drops below threshold (e.g., $< 0.70$). Perform root-cause analysis on the divergence subset, update the few-shot exemplars in the judge prompt to cover new failure modes, and re-run calibration against the gold-standard validation set.

### 3. "How would you handle cases where the source EHR contains ambiguous or conflicting information, making 'ground truth' subjective?"
* **Answer Outline:**
  * *Handling Ambiguity:* Explicitly update the evaluation rubric to reward models that state uncertainty or safely ask for clarification rather than hallucinating definitive facts. 
  * *Consensus Annotation:* Require at least two clinician annotators to agree on an acceptable range of valid responses for ambiguous cases before adding them to the gold-standard evaluation set.

---

## Study checklist

- [ ] Can you explain how to compute and interpret Quadratic Weighted Kappa ($QWK$) for ordinal LLM scores?
- [ ] Do you know the primary failure modes of LLM-as-a-Judge (length bias, position bias, self-enhancement bias, sycophancy)?
- [ ] Can you design a structured JSON prompt template enforcing Chain-of-Thought reasoning for an evaluation judge?
- [ ] Do you understand the trade-offs between reference-free evaluation and reference-based (ground-truth) evaluation?
- [ ] Can you articulate a hybrid evaluation architecture combining deterministic assertions and probabilistic LLM scoring?

---

*Note: This case study and all sample data, metrics, and results are fictional scenarios created solely for interview preparation practice and do not represent verified business outcomes or capabilities of any specific enterprise.*
