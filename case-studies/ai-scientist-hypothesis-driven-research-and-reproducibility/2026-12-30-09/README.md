# AI-Generated Daily Case Study: AI Scientist: hypothesis-driven research and reproducibility

**Practice date:** 2026-12-30  
**Run slot:** 09:00 India Standard Time  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Role focus and learning goals

This guide prepares candidates targeting **AI Scientist, GenAI/LLM Engineer, and Hybrid ML Engineer** roles for rigorous technical interviews focusing on **hypothesis-driven research, experimental design, and empirical reproducibility**. 

As an AI Scientist, your job is not merely to wire together existing APIs, but to treat machine learning and generative AI systems as scientific objects of study. You must formulate falsifiable hypotheses, design rigorous ablations, control for confounding variables, and guarantee that experiments can be independently reproduced by other researchers and engineers.

Key learning goals for this guide:
1. **Hypothesis-Driven Problem Solving:** Moving from vague symptoms to structured, testable scientific hypotheses.
2. **Experimental Rigor:** Designing controlled comparisons, isolating variables (ceteris paribus), and conducting rigorous ablations.
3. **Reproducibility Engineering:** Managing stochasticity in generative models, fixing random seeds, versioning data pipelines, and artifact tracking.
4. **Hybrid System Architecture:** Balancing statistical ML (for cost and deterministic baseline performance) with generative LLMs (for complex semantic reasoning and synthesis).

---

## Interview scenario

### Business Context
*Fictional Scenario:* **NexusBio** is a mid-sized computational drug discovery and genomics platform. They maintain an internal knowledge repository of millions of biomedical research abstracts, clinical trial reports, and proprietary assay results.

### User
Computational biologists, medicinal chemists, and translational research scientists who need to synthesize cross-disciplinary evidence to generate novel therapeutic hypotheses.

### Symptom
NexusBio recently deployed an off-the-shelf Retrieval-Augmented Generation (RAG) assistant to answer complex multi-document queries (e.g., *"Synthesize the known mechanisms of kinase inhibition resistance across EGFR and ALK mutations based on last year's clinical literature"*). While users praise the conversational interface, senior scientists report a severe lack of scientific rigor: the system frequently hallucinates biochemical pathways, fails to reconcile contradictory findings across papers, and—most critically—**internal research teams cannot reproduce the exact synthetic answers or citations** when attempting to verify them for experimental design.

### Impact
Research teams waste hundreds of hours manually cross-referencing citations that point to non-existent or misattributed passages. Trust in the internal AI tool has plummeted, and two high-profile research leads have vetoed its use in active grant-writing pipelines.

### Precise Problem to Solve
Design a hypothesis-driven, reproducible research AI architecture and experimentation pipeline that guarantees source attribution, resolves scientific contradictions explicitly rather than smoothing them over via LLM averaging, and achieves complete reproducibility of generations under stochastic model updates.

---

## Problem diagnosis and root cause

To diagnose why the current system fails reproducibility and scientific accuracy checks, we examine three core root-cause hypotheses.

### Root-Cause Hypotheses & Evidence Required

1. **Hypothesis A: Stochastic Hallucination & Citation Drift**
   * *Mechanism:* The underlying LLM prioritizes token fluency and narrative coherence over factual grounding, leading to plausible-sounding biological pathways that conflate distinct molecular targets.
   * *Evidence to Confirm:* Run an automated fact-extraction test comparing generated claims against cited source text using an independent Natural Language Inference (NLI) entailment model. If >30% of generated biological assertions lack direct entailment in the retrieved context, this hypothesis is confirmed.
   * *Evidence to Reject:* If entailment is >90% and errors stem from downstream reasoning rather than direct fabrication.

2. **Hypothesis B: Undeterministic Generation & Pipeline Drift (Reproducibility Failure)**
   * *Mechanism:* The system lacks rigid version control of prompts, temperature settings ($T > 0$), retriever indices, and model weights. Because downstream APIs silently update or use non-deterministic GPU kernels, identical queries yield divergent synthetic outputs.
   * *Evidence to Confirm:* Execute 50 identical queries across a 72-hour window. If lexical variance (measured via ROUGE-L or semantic embedding distance) exceeds an empirical threshold while retrieval inputs remain identical, stochasticity and unpinned dependencies are confirmed.

3. **Hypothesis C: Semantic Smoothing of Contradictory Evidence**
   * *Mechanism:* Standard vector retrieval pools chunks from disparate papers, and the LLM's attention mechanism averages or merges conflicting clinical trial outcomes (e.g., drug A inhibits target X vs. drug A fails against target X) into a single, averaged, falsehood.
   * *Evidence to Confirm:* Present the model with a benchmark set of 20 query topics known to contain direct literature contradictions. Inspect whether the generated text explicitly contrasts the findings or synthesizes a false consensus.

---

## Requirements, constraints, and assumptions

*Fictional scenario inputs and target metrics:*

### Requirements
* **Verifiable Provenance:** Every biological assertion must map to an exact sentence-level span in a verified source document.
* **Epistemic Transparency:** When literature conflicts, the model must surface the contradiction explicitly rather than generating a smoothed synthesis.
* **Full Reproducibility:** Given a fixed database state, query, seed, and model checkpoint, the system must reproduce identical outputs down to the token or provide a verifiable audit trail of probabilistic divergence.

### Constraints
* **Latency:** Interactive synthesis must complete within 15 seconds for complex multi-document queries.
* **Compliance:** Zero leakage of proprietary assay data to external third-party model providers; all processing must comply with internal security perimeters.
* **Compute Budget:** Fine-tuning or heavy training runs must be constrained to a local cluster of 8× NVIDIA H100 GPUs.

---

## Assumptions, limits, and facts to verify

*Candidate note: In a real interview, you must verify these platform claims directly from primary vendor documentation before making architectural commitments.*

* **Model Checkpoint Immutability:** *Assumption:* Self-hosted open-weights models (e.g., Llama-3-70B-Instruct) can be pinned via exact SHA-256 weight hashes and containerized inference runtimes (e.g., vLLM with deterministic CUDA settings). *Fact to verify:* Confirm whether the chosen inference engine supports deterministic sampling modes (e.g., greedy decoding or fixed seeds) across multi-GPU tensor-parallel setups.
* **Retriever Index Versioning:** *Assumption:* Vector databases (e.g., Qdrant or Milvus) support point-in-time snapshots and immutable ID mapping so that retrieval sets remain static across experimental runs.
* **Token-Level Attribution Accuracy:** *Assumption:* Cross-encoder rerankers and attention-weight extraction can reliably flag which source tokens influenced specific generation tokens.

---

## Clarifying questions to ask

1. *"Are we permitted to fine-tune open-weights models, or are we strictly restricted to prompting proprietary models via secure enterprise APIs?"*
   *(Reasoning: Determines whether we can modify model attention behavior directly or must rely entirely on in-context learning and retrieval engineering.)*
2. *"What is the acceptable latency trade-off for exhaustive contradiction detection versus fast conversational retrieval?"*
   *(Reasoning: Multi-step reasoning loops, such as Tree-of-Thought or iterative critique, increase latency significantly.)*
3. *"How are document updates handled in the underlying corpus—do we need real-time incremental indexing, or batch versioned releases?"*
   *(Reasoning: Crucial for defining the reproducibility boundary; batch releases make snapshotting trivial.)*

---

## Problem framing: ML, GenAI, or hybrid?

* **Conventional ML Approach:** Train a sequence labeling model (e.g., BioBERT) for relation extraction and Named Entity Recognition (NER) to construct a strict Knowledge Graph (KG). *Limitation:* Rigid; cannot synthesize novel cross-disciplinary hypotheses or explain complex nuances outside pre-defined relation schemas.
* **Pure GenAI (Off-the-Shelf RAG):** Embed documents, retrieve top-$k$ chunks, pass to a large language model. *Limitation:* Fails scientific rigor, lacks reproducibility, smooths contradictions, and hallucinates citations.
* **Recommended Hybrid AI/ML Approach:** A **Hypothesis-Driven Hybrid Architecture** combining deterministic symbolic pipelines (Knowledge Graph traversal and strict NLI entailment verification) with a controlled, pinned generative model for creative synthesis. This marries statistical reliability with generative flexibility.

---

## Recommended solution and architecture

### Architecture Overview
1. **Deterministic Ingestion & Versioning Pipeline:** Parses PDFs/XMLs, chunks text with semantic boundary preservation, and commits document versions to an immutable object store alongside vector embeddings.
2. **Hybrid Retrieval Engine:** Combines sparse lexical search (BM25) with dense vector retrieval (Bi-Encoder), followed by a cross-encoder reranker.
3. **Contradiction-Aware Synthesizer:** Groups retrieved passages into agreement/disagreement clusters before passing them to a pinned, open-weights instruction-tuned LLM.
4. **Automated Entailment Verifier:** An independent NLI model that validates every generated claim against source spans, rejecting or flagging unsupported sentences.
5. **Experiment Tracking & Reproducibility Ledger:** Logs every query, prompt template, retrieval snapshot, model seed, and generation output to an ML metadata store (e.g., MLflow).

### Text Architecture and Data-Flow Diagram

```
[User Query] 
     │
     ▼
[Experiment Ledger / Metadata Store (MLflow)] ──(Pin Seed, Prompt, Model Hash)
     │
     ▼
[Hybrid Retrieval Engine] ──(BM25 + Dense Vector + Versioned Index Snapshot)
     │
     ▼
[Contradiction Clustering Module] ──(Groups supporting vs. opposing evidence)
     │
     ▼
[Pinned LLM Generator (vLLM, T=0 or Seed-Pinned)]
     │
     ▼
[Entailment Verifier (NLI Model)] ──(Sentence-level source attribution check)
     │
     ├──► [Pass] ──► [Final Verified Output + Provenance Audit Trail]
     └──► [Fail] ──► [Regenerate with Negative Constraint / Human Flag]
```

### End-to-End Request Trace
1. **Ingestion:** User submits query: *"What are the resistance mechanisms for EGFR inhibitors?"*
2. **Metadata Pinning:** The system records `session_id`, `model_hash:sha256:abc123`, `retriever_index_snapshot_v4`, and `random_seed:42`.
3. **Retrieval:** Hybrid search retrieves 20 candidate chunks. BM25 catches exact gene symbols (`EGFR T790M`), while dense retrieval catches semantic concepts (`acquired drug tolerance`).
4. **Clustering:** The contradiction module identifies that 12 chunks describe secondary mutations as the primary resistance driver, while 4 chunks argue for bypass signaling pathways (MET amplification).
5. **Generation:** The prompt instructs the LLM: *"Synthesize these findings. Explicitly contrast the primary mutation hypothesis with the bypass signaling hypothesis."* The pinned LLM generates the structured summary.
6. **Verification:** The NLI entailment checker evaluates every sentence. Sentence 3 claims *"MET amplification occurs in 20% of cases"*. The verifier checks Source Chunk #7, confirms entailment ($\ge 0.85$ confidence), and appends the precise citation tag `[Doc 7, p. 3]`.

---

## Why these tools and techniques?

* **Pinned Open-Weights LLMs (e.g., Llama-3-70B-Instruct):** 
  * *What it does:* Generates natural language synthesis under locally controllable parameters.
  * *Why it fits:* Allows complete weight-level immutability and air-gapped data security, essential for enterprise biomedical research.
  * *Cost/Risk:* High compute overhead; requires fine-tuning and hosting expertise.
  * *Simpler Alternative:* Proprietary cloud APIs (e.g., GPT-4o). Rejected due to data privacy constraints and silent backend updates that break reproducibility.
* **Cross-Encoder Rerankers:**
  * *What it does:* Evaluates query-document pairs jointly to score relevance with high precision.
  * *Why it fits:* Bi-encoders alone miss subtle lexical nuances in biomedical terminology; rerankers dramatically improve precision at the top-$k$ boundary.
  * *Cost/Risk:* Adds 100–300ms of latency per query.
  * *Simpler Alternative:* Relying solely on vector distance. Rejected due to high rates of irrelevant retrieval in dense technical corpora.
* **NLI Entailment Verification Models:**
  * *What it does:* Predicts whether a premise (source text) entails a hypothesis (generated sentence).
  * *Why it fits:* Automates factual grounding checks without human-in-the-loop bottlenecks.
  * *Cost/Risk:* Domain adaptation required (general NLI models struggle with complex biomedical jargon).
  * *Simpler Alternative:* Keyword overlap heuristics. Rejected because synonyms and paraphrases easily fool keyword matching.

---

## Step-by-step implementation

1. **Phase 1: Data Prep & Versioning**
   * Establish immutable document snapshots in object storage.
   * Build a deterministic chunking pipeline (fixed token windows with sentence boundary preservation).
   * Generate dense embeddings using a domain-specific model (e.g., BioLORD or SPECTER2) and index them in a version-controlled vector store.

2. **Phase 2: Baseline Construction**
   * Implement a standard vanilla RAG pipeline (Vector similarity retrieval + unconstrained LLM generation).
   * Establish baseline performance using automated metrics (Faithfulness, Answer Relevance).

3. **Phase 3: Hypothesis-Driven Enhancements**
   * Integrate sparse BM25 search alongside dense retrieval, combined via Reciprocal Rank Fusion (RRF).
   * Insert the contradiction clustering step to structure retrieved context explicitly.
   * Deploy the NLI entailment verifier as a guardrail loop.

4. **Phase 4: Reproducibility Harness**
   * Wrap the inference pipeline in an MLflow experiment tracking logger that captures every dependency, prompt template, and generation seed.

5. **Phase 5: Rollout & Validation**
   * Run a shadow deployment comparing baseline RAG vs. the Reproducible Hybrid Architecture on a curated benchmark of 100 expert-formulated biomedical queries.

---

## Worked example

*Fictional scenario inputs and sample data:*

### Input Query
> *"Evaluate the efficacy of combination therapy versus monotherapy in refractory melanoma."*

### Step 1: Retrieved Evidence (Abbreviated)
* **Doc A (Trial X):** "Combination of anti-CTLA-4 and anti-PD-1 showed a progression-free survival (PFS) of 11.5 months vs 2.9 months for monotherapy."
* **Doc B (Trial Y):** "Subgroup analysis in elderly patients (>75 years) revealed no statistically significant PFS benefit for combination therapy over anti-PD-1 monotherapy due to prohibitive toxicity."

### Step 2: Contradiction Clustering Output
* **Cluster 1 (General Population Efficacy):** Supported by Doc A.
* **Cluster 2 (Demographic Boundary / Toxicity Limitation):** Supported by Doc B.

### Step 3: Pinned Generation (Hypothetical Output)
> "In the general refractory melanoma population, combination immune checkpoint inhibition significantly improves progression-free survival compared to monotherapy (11.5 vs. 2.9 months) [Doc A, p. 4]. However, this effect is modulated by patient demographics; subgroup analyses indicate that in patients over 75 years, the PFS benefit is offset by increased toxicity, resulting in no significant net advantage over monotherapy [Doc B, p. 12]."

### Step 4: Entailment Verification
* *Sentence 1 Entailment Score:* 0.94 (Pass → cites Doc A).
* *Sentence 2 Entailment Score:* 0.91 (Pass → cites Doc B).
* *Final Audit Record Logged to MLflow:* `run_id: 8f9a2b`, `seed: 1337`, `model_hash: sha256:7c9e...`, `status: VERIFIED`.

---

## Evaluation plan and success metrics

To maintain scientific rigor, evaluation is split into offline benchmark suites and online monitoring.

### Offline Metrics
1. **Faithfulness / Groundedness Score ($F_g$):**
   $$\text{Faithfulness} = \frac{\sum_{i=1}^{N} \mathbb{I}(\text{NLI\_Entails}(S_i, C))}{N}$$
   *(Where $S_i$ is generated sentence $i$, $C$ is retrieved context, and $\mathbb{I}$ is the indicator function).* **Target:** $\ge 0.95$.
2. **Reproducibility Variance ($\sigma^2_{\text{lex}}$):**
   Measured via BLEU/ROUGE or semantic embedding distance across 50 repeated runs with identical seeds. **Target:** $\sigma^2 = 0.0$ (exact token match under greedy decoding / pinned seed).
3. **Contradiction Recall ($C_{\text{rec}}$):**
   Percentage of known literature contradictions correctly surfaced in the synthetic output on
 our curated test set of 20 conflicting topics. **Target:** $\ge 90\%$.

### Online Metrics
* **Citation Verification Rate (CVR):** Percentage of generated citations successfully verified by user click-throughs to source passages. **Target:** $>85\%$.
* **User Trust Score:** Quarterly internal survey of research scientists rating epistemic transparency on a 1–5 Likert scale.

---

## Deployment, monitoring, and safety

* **Security & Privacy:** Air-gapped deployment of open-weights models within a Virtual Private Cloud (VPC). Zero external API calls for proprietary document processing.
* **Observability:** OpenTelemetry tracing across ingestion, retrieval, reranking, generation, and verification stages. Latency breakdown dashboards in Prometheus/Grafana.
* **Safety & Guardrails:** Automated toxicity and PII scrubbers on ingestion; strict system prompt boundaries preventing unauthorized extrapolation beyond retrieved context.
* **Human Escalation:** If the entailment verification model flags < 2 consecutive regeneration attempts, the query is automatically routed to a human expert research curator with a pre-populated candidate citation list.

---

## Trade-offs and failure modes

* **Latency vs. Rigor:** Adding cross-encoder reranking, contradiction clustering, and NLI entailment verification increases end-to-end query latency from ~2 seconds (vanilla RAG) to ~8–12 seconds. *Mitigation:* Asynchronous streaming of generation while verification runs in parallel, with visual badges updating dynamically as sentences pass verification.
* **Over-Conservative Refusal:** Strict NLI entailment thresholds can cause the model to refuse valid syntheses if phrasing diverges too much from the source text. *Mitigation:* Tune the NLI entailment probability threshold using a validation set of expert-approved paraphrases.
* **Index Drift:** Changes in embedding model versions invalidate existing vector indexes. *Mitigation:* Enforce strict schema versioning coupling embedding model hashes with vector index snapshots.

---

## 90-second interview answer

> "When building AI systems for hypothesis-driven research, standard RAG fails because it prioritizes fluency over factual grounding, smooths over critical scientific contradictions, and lacks reproducibility. To solve this for NexusBio, I propose a **Reproducible Hybrid Architecture**. 
>
> First, we ensure determinism by pinning model weights via containerized runtimes, logging all prompts, retriever index snapshots, and seeds to an MLflow metadata ledger. Second, we replace naive vector search with a hybrid BM25 and dense retrieval engine followed by a cross-encoder reranker. Crucially, before generation, we pass retrieved chunks through an explicit contradiction-clustering module so the LLM must contrast conflicting findings rather than averaging them into falsehoods. Finally, every generated sentence passes through an independent NLI entailment verifier. If a claim lacks source attribution, it is flagged or regenerated. 
> 
> This approach trades off a few seconds of latency for absolute epistemic transparency, turning an opaque chat assistant into a rigorous, verifiable scientific partner."

---

## Likely follow-up questions and answer outlines

1. **Interviewer:** *"How do you handle non-deterministic GPU operations when ensuring reproducibility across different hardware nodes?"*
   * **Answer Outline:** 
     * Acknowledge that floating-point atomic operations (like CUDA reduction kernels) can introduce non-determinism.
     * Explain the use of deterministic CUDA flags (`CUBLAS_WORKSPACE_CONFIG=:40:8` or deterministic algorithms in PyTorch).
     * State that for absolute reproducibility, inference should be pinned to a specific hardware architecture (e.g., identical H100 node configurations) rather than mixing consumer and enterprise GPUs.

2. **Interviewer:** *"What happens when the NLI entailment model itself hallucinates or makes a false negative classification?"*
   * **Answer Outline:**
     * Acknowledge that auxiliary models are imperfect and introduce compound error risks.
     * Propose using an ensemble of lightweight NLI models or setting a calibrated confidence threshold (e.g., $\ge 0.85$).
     * Provide a fallback mechanism: when borderline classifications occur, highlight the passage for human expert review rather than hard-blocking the user.

3. **Interviewer:** *"How would you evaluate whether your contradiction clustering module is actually working?"*
   * **Answer Outline:**
     * Construct a golden evaluation dataset of 50 query topics paired with known contrasting paper pairs from literature.
     * Measure clustering purity and adjusted Rand index against human-labeled contradiction groupings.
     * Track downstream generation quality to verify whether the LLM explicitly addresses both sides of the cluster in its output.

---

## Study checklist

- [ ] Practice explaining how to isolate experimental variables (ceteris paribus) in generative systems.
- [ ] Review methods for deterministic seeding and weight hash pinning in open-source inference frameworks (e.g., vLLM, TGI).
- [ ] Understand the mechanics of cross-encoder rerankers versus bi-encoder vector retrieval.
- [ ] Study Natural Language Inference (NLI) entailment architectures and how to apply them as factual guardrails.
- [ ] Master ML metadata tracking tools (e.g., MLflow, W&B) for end-to-end experiment reproducibility.
- [ ] Prepare trade-off arguments balancing latency, compute cost, and strict epistemic verification.

***

*Note: The fictional business scenario, company name (NexusBio), dataset descriptions, metrics, and experimental results contained in this guide are entirely illustrative interview practice material and do not represent verified business outcomes or capabilities of any real organization.*
