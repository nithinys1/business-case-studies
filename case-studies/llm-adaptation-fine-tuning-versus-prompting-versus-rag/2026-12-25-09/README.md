# AI-Generated Daily Case Study: LLM adaptation: fine-tuning versus prompting versus RAG

**Practice date:** 2026-12-25  
**Run slot:** 09:00 India Standard Time  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Role focus and learning goals

This guide is designed for candidates targeting **GenAI Engineer, LLM Engineer, Hybrid AI/ML Engineer, ML Engineer, NLP Engineer, or AI Scientist** roles. 

The core learning goal is to master the architectural decision-making process between **prompt engineering, Retrieval-Augmented Generation (RAG), and model fine-tuning (parameter-efficient or full)**. In an advanced technical interview, you are rarely asked to define these terms; instead, you are expected to diagnose a complex, ambiguous business symptom, weigh trade-offs across latency, cost, domain accuracy, data security, and maintenance overhead, and synthesize a production-grade hybrid or targeted solution.

By the end of this guide, you will learn how to:
- Methodically unpack a production failure mode in LLM applications.
- Choose the correct adaptation paradigm based on the nature of the missing knowledge (e.g., dynamic factual data vs. stylistic formatting vs. proprietary reasoning patterns).
- Design robust evaluation pipelines that measure both retrieval fidelity and generation quality without falling into the trap of subjective human evaluation alone.

---

## Interview scenario

### Business Context
You have joined **AetherMed**, a fictional digital health platform that provides virtual clinical workflow automation and medical documentation assistance for physicians. 

### User
Hospitalist physicians and clinical documentation specialists who dictate or write rough post-operative patient encounter notes.

### Symptom
Physicians are reporting that AetherMed’s current AI note-generation tool frequently outputs generic, boilerplate phrasing, hallucinates specific post-operative care instructions (e.g., mixing up standardized physical therapy weight-bearing restrictions for knee vs. hip replacements), and occasionally fails to structure the output according to the hospital's strict, custom electronic health record (EHR) export templates.

### Impact
Physicians spend excessive time manually editing the generated notes, eroding trust in the AI assistant. Furthermore, hallucinations regarding post-operative restrictions introduce severe clinical safety and compliance risks.

### Precise Problem to Solve
Design an architectural and engineering strategy to transform raw physician dictation and patient chart snippets into compliant, accurate, and structurally rigorous post-operative encounter notes, ensuring zero factual hallucinations regarding clinical restrictions and absolute adherence to custom hospital EHR export schemas, while operating within strict latency and data-privacy constraints.

---

## Problem diagnosis and root cause

To diagnose why the current LLM implementation is failing, we must analyze the symptoms against the core limitations of foundation models:
1. **Generic Phrasing & Formatting Failures:** The base model lacks deep exposure to institutional formatting conventions and the nuanced, concise writing style preferred by specialized surgical departments.
2. **Clinical Hallucinations (Weight-Bearing Restrictions):** The model is relying on its parametric memory (internal weights trained on generalized internet data) rather than verified institutional guidelines or specific patient chart inputs, causing cross-contamination between different orthopedic procedures.

### Root-Cause Hypotheses and Evidence
- **Hypothesis A (Prompt Under-specification):** The system prompt lacks explicit structural schemas and few-shot examples for edge cases. 
  - *Evidence to confirm:* Injecting strict JSON output schemas and 3 distinct few-shot examples improves structural compliance but fails to resolve factual mix-ups of surgical guidelines.
- **Hypothesis B (Knowledge Gap in Parametric Memory):** The base model’s pre-training data did not contain the hospital’s specific, rapidly updated post-operative care pathways.
  - *Evidence to confirm:* Prompting the model with the exact internal PDF guideline document resolves the hallucination, confirming that the base model lacks the required contextual data.
- **Hypothesis C (Tone and Style Misalignment):** The model's default conversational persona conflicts with the clinical brevity required for EHR ingestion.
  - *Evidence to confirm:* Retrieval fixes accuracy, but physicians still spend time reformatting headers and shortening paragraphs.

---

## Requirements, constraints, and assumptions

### Requirements
- **Clinical Accuracy:** 0% hallucination rate on numerical or categorical post-operative restrictions (e.g., weight-bearing limits, medication contraindications).
- **Format Compliance:** 100% adherence to target EHR JSON schemas to allow programmatic ingestion.
- **Latency:** End-to-end generation time must remain under 3.5 seconds to support real-time clinical review workflows.

### Constraints (Hypothetical)
- **Data Privacy & Compliance:** Zero data retention agreements with foundation model providers; patient Protected Health Information (PHI) cannot be used to continuously train commercial foundational weights without local anonymization and enterprise-tier business associate agreements (BAAs).
- **Compute Budget:** Limited GPU cluster availability for self-hosted training; preference for API-based models or parameter-efficient fine-tuning (PEFT) on mid-tier managed instances if fine-tuning is required.

### Assumptions (Hypothetical)
- The hospital system maintains an up-to-date document repository of clinical care pathways in Markdown or PDF formats.
- Physicians review every generated note before final EHR sign-off (Human-in-the-Loop).

---

## Assumptions, limits, and facts to verify

*Note: Before citing specific tools, model versions, pricing tiers, or context window limits in a live interview or production deployment, a candidate must verify the following primary documentation:*

- **Model Context Windows and Token Costs:** Verify whether the target proprietary or open-weight models support sufficient context lengths (e.g., 128k+ tokens) to ingest entire patient charts alongside reference guidelines without truncation.
- **Fine-Tuning API Availability:** Confirm whether hosted model providers support direct supervised fine-tuning (SFT) or DPO (Direct Preference Optimization) APIs, and whether those endpoints comply with healthcare data security frameworks (e.g., HIPAA-eligible tiers).
- **Embedding Model Latency and Dimensionality:** Verify the retrieval latency and vector storage limits of chosen vector databases when scaling to millions of institutional clinical documents.
- **Licensing and Open-Source Restrictions:** Confirm that open-weight models (e.g., Llama/Mistral variants) are cleared for commercial healthcare deployment under their respective community or enterprise licenses.

---

## Clarifying questions to ask

1. *"What is the current architecture? Is it a zero-shot prompt hitting a closed-source frontier model, or is there an existing retrieval or caching layer?"*
2. *"How frequently do the hospital’s post-operative care guidelines change? Are we dealing with static medical literature or highly dynamic, weekly protocol updates?"*
3. *"Do we have a labeled dataset of historical physician edits (corrections made to AI-generated notes) that we can leverage for training or evaluation?"*
4. *"What are our hard latency boundaries for the user-facing application? Is streaming generation acceptable?"*

---

## Problem framing: ML, GenAI, or hybrid?

- **Conventional ML Approach:** Classification models or sequence-to-sequence extraction pipelines (e.g., BERT-based Named Entity Recognition). *Why it fails:* Inflexible to unstructured dictations, unable to synthesize narrative clinical summaries, and brittle when hospital export schemas change.
- **Pure GenAI (Prompting/Fine-Tuning Only):** Relying entirely on a base model or a fine-tuned model without external retrieval. *Why it fails:* Prone to parametric memory staleness and hallucinations when medical guidelines are updated; fine-tuning alone does not dynamically ingest specific patient chart histories.
- **Hybrid Approach (Recommended):** A robust **RAG + Prompt Engineering + Targeted PEFT (or Instruction Tuning)** architecture. 
  - *Why it fits:* RAG handles dynamic factual grounding (retrieving the exact post-operative care protocol for a specific procedure). Prompt engineering and structured decoding (e.g., constrained generation via JSON grammars) enforce EHR schema compliance. Parameter-efficient fine-tuning (if needed) aligns tone and formatting style without risking factual corruption.

---

## Recommended solution and architecture

We recommend a **Hybrid Retrieval-Augmented Generation (RAG) pipeline with Structured JSON Decoding and Style Fine-Tuning**.

### Text Architecture and Data-Flow Diagram

```
[ Physician Dictation ] + [ Patient EHR Chart Snippet ]
                           │
                           ▼
             ┌───────────────────────────┐
             │  Query Rewriting & Intent │
             │        Classifier         │
             └─────────────┬─────────────┘
                           │
             ┌─────────────┴─────────────┐
             ▼                           ▼
     [ Dense/Sparse Hybrid ]    [ Patient Chart Context ]
     [ Vector Search (RAG) ]             │
             │                           │
             ▼                           │
   [ Retrieved Hospital Guidelines ]     │
             │                           │
             └─────────────┬─────────────┘
                           │
                           ▼
         ┌───────────────────────────────────┐
         │ Orchestrator / Prompt Assembler   │
         │ (System Prompt + Few-Shot + RAG)  │
         └─────────────────┬─────────────────┘
                           │
                           ▼
         ┌───────────────────────────────────┐
         │ LLM (Fine-Tuned for Style/Schema) │
         │ with Constrained Decoding (JSON)  │
         └─────────────────┬─────────────────┘
                           │
                           ▼
         ┌───────────────────────────────────┐
         │ Automated Clinical Safety &       │
         │ Constraint Validation Guardrails  │
         └─────────────────┬─────────────────┘
                           │
                           ▼
        [ Validated Post-Op Note (JSON/UI) ]
```

### End-to-End Request Trace
1. **Input:** A physician uploads a raw audio transcript (converted via ASR) of a post-op knee arthroplasty, alongside the patient’s structured vitals.
2. **Retrieval:** The query engine extracts keywords ("knee arthroplasty", "weight-bearing") and performs a hybrid vector search over the hospital's clinical repository, returning the exact institutional protocol PDF chunks.
3. **Prompt Assembly:** The system constructs a prompt combining the system instructions, the retrieved hospital guidelines, the patient chart, and structural formatting rules.
4. **Generation:** An instruction-tuned LLM, operating with constrained decoding (JSON schema enforcement), generates the structured post-operative note.
5. **Guardrails:** A post-processor validates that the numerical weight-bearing restriction in the output matches the retrieved document exactly.

---

## Why these tools and techniques?

- **Hybrid Search (Dense Vector + BM25):** 
  - *What it does:* Combines semantic vector embeddings with keyword matching.
  - *Why it fits:* Medical codes and specific terminology (e.g., "ICD-10 Z96.651") require exact keyword precision alongside conceptual matching.
  - *Cost/Risk:* Higher index maintenance overhead; risk of keyword mismatch if not properly tuned.
  - *Simpler Alternative:* Pure vector search (fails on exact alphanumeric medical codes).
- **Constrained Decoding (Grammar/JSON Schema Enforcers):**
  - *What it does:* Restricts token sampling logits to ensure output strictly matches a predefined JSON schema or regex.
  - *Why it fits:* Guarantees 100% downstream parsing success for EHR ingestion.
  - *Cost/Risk:* Slight increase in time-to-first-token latency.
  - *Simpler Alternative:* Post-hoc JSON parsing with retry loops (expensive and prone to infinite loops).
- **Parameter-Efficient Fine-Tuning (PEFT / LoRA):**
  - *What it does:* Updates a tiny fraction of model weights (Low-Rank Adaptation).
  - *Why it fits:* Teaches the model institutional stylistic preferences and structural phrasing without high compute costs.
  - *Cost/Risk:* Requires curated training datasets of clean, reviewed clinical notes.
  - *Simpler Alternative:* Few-shot prompting (cheaper, but consumes context window and less reliable for complex formatting).

---

## Step-by-step implementation

1. **Data Ingestion & Chunking Pipeline:** Ingest clinical protocol PDFs, chunk them by section headers (e.g., "Post-Op Restrictions"), and generate embeddings using a domain-adapted embedding model.
2. **Baseline Establishment:** Deploy a zero-shot frontier model with a baseline prompt and measure baseline accuracy against a golden test set of 100 annotated physician notes.
3. **RAG Integration:** Implement hybrid retrieval to inject the top 3 relevant guideline chunks into the context window. Measure reduction in factual hallucinations.
4. **Style Alignment & Formatting:** If formatting errors persist, fine-tune an open-weight base model using LoRA on a de-identified dataset of physician-approved clinical notes.
5. **Guardrail Implementation:** Build a deterministic assertion layer to verify numerical restrictions in the generated text against the retrieved source context.
6. **Rollout:** Deploy via a canary release to a single surgical department, monitoring physician edit distance and generation latency.

---

## Worked example

### Inputs
- **Physician Dictation (Hypothetical):** *"Did total left knee replacement on 62-year-old female. Patient is cleared for weight bearing as tolerated on the left lower extremity. Pain well controlled. Follow-up in 2 weeks."*
- **Retrieved Institutional Guideline Snippet (Hypothetical):** *"Protocol OA-402: Primary Total Knee Arthroplasty. Weight-bearing status: Weight Bearing As Tolerated (WBAT) permitted immediately post-op unless cemented with specific restrictions. Range of motion: 0 to 90 degrees braced."*

### System Prompt Construction (Abbreviated)
```text
[System] You are an expert clinical documentation assistant. Use ONLY the provided institutional guidelines to populate post-operative restrictions. Adhere strictly to the JSON schema provided.

[Context - Guidelines]
Protocol OA-402: Primary Total Knee Arthroplasty. Weight-bearing status: Weight Bearing As Tolerated (WBAT)...

[Context - Dictation]
Did total left knee replacement on 62-year-old female. Patient is cleared for weight bearing as tolerated...

[Output JSON Schema]
{
  "procedure": "string",
  "weight_bearing_restriction": "string",
  "range_of_motion_limit": "string",
  "follow_up_timeline": "string"
}
```

### Output (Hypothetical)
```json
{
  "procedure": "Primary Total Left Knee Arthroplasty",
  "weight_bearing_restriction": "Weight Bearing As Tolerated (WBAT)",
  "range_of_motion_limit": "0 to 90 degrees braced",
  "follow_up_timeline": "2 weeks"
}
```

---

## Evaluation plan and success metrics

### Offline Evaluation
- **Retrieval Metrics:** Mean Reciprocal Rank (MRR) and Hit Rate@K for retrieving the correct institutional protocol chunk.
- **Generation Quality Metrics (LLM-as-a-Judge & ROUGE/BERTScore):** Measure semantic similarity against human-edited golden notes.
- **Faithfulness Score (RAG Triad - Groundedness):** Verify that every generated clinical claim is directly supported by the retrieved context (measured via an automated entailment model).

### Online Evaluation
- **Physician Edit Distance:** Average character/token edit distance between the AI-generated note and the final signed note in the EHR. (Lower edit distance = higher physician trust).
- **Schema Validation Success Rate:** Percentage of generated outputs that successfully parse into the target EHR JSON schema without fallback error handling.
- **Latency (P95):** End-to-end generation time kept under 3.5 seconds.

---

## Deployment, monitoring, and safety

- **Privacy & Security:** All patient chart snippets are processed in ephemeral memory. No PHI is logged or used for model training without explicit HIPAA-compliant enterprise data scrubbing and local encryption at rest (AES-256).
- **Observability:** Track token consumption, retrieval relevance scores, and fallback invocation rates via operational tracing tools.
- **Safety & Human Escalation:** If the retrieval score falls below a confidence threshold (e.g., protocol not found), or if conflicting instructions appear in the dictation, the system flags the note with a prominent warning banner requiring mandatory manual review and physician override.

---

## Trade-offs and failure modes

- **Failure Mode 1: Retrieval Drift (Stale Guidelines).** If hospital policies update and vector embeddings are not re-indexed, the model retrieves outdated post-op care instructions.
  - *Mitigation:* Implement automated webhook triggers from the document management system to re-index changed protocols daily.
- **Failure Mode 2: Over-reliance on RAG Context.** If a physician mentions a non-standard, custom instruction in dictation that contradicts the general guideline, strict RAG grounding might suppress it.
  - *Mitigation:* Design prompt logic to prioritize explicit physician overrides while flagging divergences for clinical review.
- **Failure Mode 3: Latency Inflation.** Combining heavy retrieval, re-ranking, and constrained decoding increases P95 latency.
  - *Mitigation:* Cache frequent protocol retrievals and use optimized inference runtimes.

---

## 90-second interview answer

*"To solve AetherMed's problem of clinical hallucinations and formatting inconsistencies, a pure prompting approach is insufficient because static base models lack real-time access to evolving hospital care protocols and institutional styles. My recommended solution is a hybrid RAG and structured-decoding architecture. First, we implement a hybrid dense-sparse vector search over the hospital's clinical guidelines repository to ensure factual grounding for every procedure. Second, we couple this retrieved context with constrained JSON decoding to guarantee 100% schema compliance for EHR ingestion. If stylistic friction persists, we apply Parameter-Efficient Fine-Tuning (LoRA) on de-identified historical notes to align tone. We evaluate offline using retrieval MRR and LLM-as-a-judge faithfulness scores, and online by tracking physician edit distance and P95 latency. This ensures zero hallucinated restrictions, strict regulatory compliance, and high clinical adoption."*

---

## Likely follow-up questions and answer outlines

- **Interviewer:** *"What if the hospital’s guideline documents contain conflicting information across different versions?"*
  - **Answer Outline:** Implement metadata filtering in the vector database to filter strictly by document version and effective date. Add a re-ranking step that prioritizes the most recent, department-approved clinical pathways.
- **Interviewer:** *"How do you handle zero-shot edge cases where no matching retrieval document exists?"*
  - **Answer Outline:** Establish a confidence threshold on the retrieval similarity score. If the score drops below the threshold, bypass strict RAG constraints, flag the output with a prominent warning banner in the UI, and route the note to a mandatory human-review queue.
- **Interviewer:** *"Why not just fine-tune a model on all hospital guidelines instead of using RAG?"*
  - **Answer Outline:** Fine-tuning bakes static knowledge into model weights, making it prone to hallucinations and expensive to update when hospital guidelines change weekly. RAG allows dynamic, auditable updates by pointing directly to source documents, which is critical for clinical traceability and compliance.

---

## Study checklist

- [ ] Master the theoretical and practical differences between Prompt Engineering, RAG, and Fine-Tuning.
- [ ] Understand hybrid search mechanics (Dense embeddings + BM25 sparse retrieval).
- [ ] Learn how constrained decoding (JSON grammars, logits processors) enforces output schemas.
- [ ] Review PEFT/LoRA mechanics for style and tone alignment without altering core parametric safety.
- [ ] Study evaluation frameworks for GenAI (RAG triad: relevance, groundedness, answer relevance).

---

*Note: The business scenario, company name (AetherMed), clinical protocols, and all sample data, metrics, and results presented in this guide are entirely fictional and created exclusively for interview preparation and educational practice.*
