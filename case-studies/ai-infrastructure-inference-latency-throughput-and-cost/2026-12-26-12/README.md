# AI-Generated Daily Case Study: AI infrastructure: inference latency, throughput, and cost

**Practice date:** 2026-12-26  
**Run slot:** 12:00 India Standard Time  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Role focus and learning goals

This guide is designed for candidates interviewing for GenAI Engineer, LLM Engineer, Hybrid AI/ML Engineer, ML Engineer, NLP Engineer, or AI Scientist roles. The core focus is **AI Infrastructure: Inference Latency, Throughput, and Cost**. 

To pass senior-level systems design and problem-solving rounds, you must demonstrate the ability to:
- Balance the competing engineering pressures of Time-to-First-Token (TTFT), inter-token generation latency (throughput), compute utilization, and infrastructure cost.
- Diagnose bottlenecks in serving pipelines, spanning CPU-bound tokenization, memory bandwidth-bound autoregressive decoding, and GPU scheduling overhead.
- Design resilient serving architectures incorporating batching strategies, KV-cache memory management, quantization, and load shedding.
- Transition seamlessly between theoretical ML concepts (e.g., attention mechanics, KV-cache memory footprints) and systems-level realities (e.g., CUDA memory fragmentation, network inter-node communication latency).

---

## Interview scenario

### Business context
You have joined **AetherMed**, a fictional enterprise health-tech platform providing automated clinical documentation and patient intake triage summaries for primary care physicians. 

### User
Clinicians (physicians and nurse practitioners) who rely on real-time summaries of complex, multi-modal patient histories during fast-paced consultations.

### Symptom
During peak clinic hours (09:00 to 11:00 local time), the clinical documentation assistant exhibits severe latency spikes. Physicians report waiting upwards of 12 seconds for the initial response, and generation crawls at less than 10 tokens per second, causing user frustration and workflow bottlenecks.

### Impact
Clinicians are abandoning the digital assistant during consultations, reverting to manual dictation and note-taking. Furthermore, server-side infrastructure costs have tripled over the past month due to highly inefficient GPU memory allocation and unbatched request handling.

### Precise problem to solve
Redesign the LLM inference serving infrastructure to achieve a Time-to-First-Token (TTFT) under 1.5 seconds, a sustained generation throughput of at least 35 tokens per second per stream, and a 60% reduction in per-token inference cost, all while maintaining strict compliance with data privacy mandates.

---

## Problem diagnosis and root cause

### Root-cause hypotheses and validation evidence

1. **Hypothesis 1: Memory bandwidth saturation due to unoptimized KV-Cache allocation.**
   * *Mechanism:* The serving framework allocates static, contiguous memory blocks for the Key-Value (KV) cache based on the maximum sequence length, leading to severe internal memory fragmentation. When concurrency spikes, out-of-memory (OOM) errors or excessive paging degrade throughput.
   * *Validation Evidence:* Monitor GPU memory utilization metrics (e.g., via specialized GPU telemetry tools). If allocated memory is high while active cache utilization is low (<30%), static allocation is the culprit.

2. **Hypothesis 2: Lack of continuous batching causing request queuing bottlenecks.**
   * *Mechanism:* The service uses naive static batching (waiting for a batch to fill or timeout before processing). Short requests stall behind long-context synthesis requests, starving compute resources.
   * *Validation Evidence:* Inspect request queue wait times and GPU kernel execution times. High queue latency coupled with low GPU compute utilization ($<40\%$ floating-point operation efficiency) confirms request scheduling inefficiencies.

3. **Hypothesis 3: Precision overhead (FP16/BF16) straining memory bandwidth during the autoregressive decode phase.**
   * *Mechanism:* Large Language Model (LLM) decoding is fundamentally a memory-bandwidth-bound operation; every generated token requires streaming the entire model weights from High Bandwidth Memory (HBM) to SRAM. Unquantized weights double the data transfer volume compared to quantized alternatives.
   * *Validation Evidence:* Check HBM bandwidth saturation metrics via hardware performance counters. If bandwidth saturation hits 95%+ while compute cores sit idle, weight quantization is required.

---

## Requirements, constraints, and assumptions

* **Scenario Inputs (Fictional):**
  * Target Average TTFT: $< 1.5$ seconds.
  * Target Generation Throughput: $\ge 35$ tokens/sec/stream.
  * Peak Concurrency: 120 concurrent clinician sessions.
  * Target Cost Reduction: 60% reduction in infra cost per 1M tokens.
* **Functional Requirements:**
  * Support streaming responses via Server-Sent Events (SSE) to update the clinician UI progressively.
  * Maintain deterministic output structures (JSON-mode schema enforcement) for downstream electronic health record (EHR) ingestion.
* **Constraints:**
  * Strict data privacy: Patient Health Information (PHI) must be processed within a secure, isolated VPC; zero data retention policies apply.
  * Model capability: Must use a base model class of at least 70B parameters (or an optimized dense/MoE equivalent) to maintain clinical reasoning performance.

---

## Assumptions, limits, and facts to verify

*Note: The following categories represent items that a candidate must verify against primary, current vendor and open-source documentation before citing them in a production deployment.*

* **Product and Model Capabilities:** Verify whether the chosen open-weight or proprietary model natively supports advanced attention mechanisms (e.g., FlashAttention-3 or grouped-query attention) to optimize memory footprints.
* **Licensing and Compliance:** Confirm whether model licenses permit commercial medical hosting, and verify that enterprise cloud providers offer HIPAA-compliant, isolated hardware enclaves (e.g., confidential computing VMs with hardware-encrypted memory).
* **Quantization Frameworks:** Verify compatibility between the target model architecture and high-performance quantization backends (e.g., AWQ, GPTQ, or FP8 execution paths) to ensure minimal degradation on clinical benchmarking datasets (e.g., MedQA).
* **Pricing and Quota Limits:** *Hypothetical baseline:* Running unquantized 70B models on dedicated enterprise accelerators costs approximately $X per GPU-hour. Candidate must verify current cloud GPU spot/on-demand pricing and egress fees.

---

## Clarifying questions to ask

1. *"What is the acceptable tolerance for latency degradation during peak traffic surges, and can we implement graceful degradation (e.g., shorter max-generation limits) under extreme load?"*
2. *"Are we restricted to open-weight models hosted on our own infrastructure, or is a hybrid architecture utilizing secure enterprise APIs permissible for non-latency-critical background summarization tasks?"*
3. *"What is the average input context length versus output generation length for these clinical summaries?"* (Crucial for balancing prefill versus decode memory allocation).
4. *"Do we have existing logging pipelines that capture token-level latency metrics, or do we need to instrument observability from scratch?"*

---

## Problem framing: ML, GenAI, or hybrid?

### Conventional ML approach
Using extractive summarization pipelines (e.g., TF-IDF scoring combined with fine-tuned encoder models like BERT) or classification heads. 
* *Pros:* Extremely fast inference latency ($< 100\text{ms}$), low compute footprint, highly predictable costs.
* *Cons:* Fails at abstractive clinical synthesis, struggles with complex multi-step reasoning, and cannot adapt to unstructured conversational transcripts without brittle custom pipelines.

### LLM / GenAI approach
Deploying a single, massive autoregressive generative model (e.g., 70B+ parameter model) for end-to-end transcription summarization and EHR extraction.
* *Pros:* Exceptional clinical reasoning, zero-shot adaptability, fluent natural language generation.
* *Cons:* High computational overhead, massive memory footprint, high inference latency without advanced serving optimizations.

### Hybrid approach (Recommended)
A cascaded architecture combining a lightweight, domain-adapted encoder/classifier for initial medical entity extraction and safety filtering, paired with an optimized, high-throughput autoregressive LLM for abstractive synthesis and JSON extraction. Furthermore, use semantic caching to serve recurring clinical query patterns instantly without hitting the LLM.
* *Why it fits:* It directly addresses the business problem by offloading deterministic tasks from expensive generative models while preserving the creative and clinical synthesis power of the large model where it truly matters.

---

## Recommended solution and architecture

### Text architecture / data-flow diagram

```
[ Clinician Browser / UI ]
         │ (HTTPS / SSE Streaming)
         ▼
[ API Gateway & Auth / PHI Scrubber ]
         │
         ├──► [ Semantic Cache (Redis / Vector DB) ] ──(Hit)──► [ Return Cached Summary ]
         │     (Miss)
         ▼
[ Load Balancer / Request Router ]
         │
         ▼
[ LLM Inference Serving Engine (vLLM / TensorRT-LLM) ]
  ├─► Continuous Batching Scheduler
  ├─► PagedAttention KV-Cache Manager
  └─► Quantized Model Weights (FP8 / AWQ on A100/H100 GPUs)
         │
         ▼
[ Structured Output Validator (JSON Schema Enforcement) ]
         │
         ▼
[ Return Stream to Clinician UI ]
```

### End-to-end request trace
1. **Ingestion:** A clinician submits a consultation transcript via the UI. The request hits the API Gateway, where a lightweight regex/NER scrubber flags and tokenizes any explicit PHI policy tags.
2. **Cache Lookup:** The system generates a cryptographic embedding of the prompt and queries the Semantic Cache. If a similar clinical case summary exists within a high cosine similarity threshold ($>0.95$), the cached response is streamed immediately, bypassing the LLM entirely (TTFT $< 50\text{ms}$).
3. **Routing & Scheduling:** On a cache miss, the request is routed to the LLM Inference Serving Engine. The continuous batching scheduler intercepts the request and inserts it into the active execution queue without waiting for the current batch generation cycle to finish.
4. **Execution:** The inference engine uses **PagedAttention** to allocate non-contiguous GPU memory blocks for the KV-cache, eliminating memory fragmentation. Weights stored in FP8 quantization are streamed from HBM to compute cores with accelerated memory bandwidth.
5. **Validation & Return:** As tokens are generated autoregressively, a constrained decoding module forces output adherence to the clinical JSON schema. Tokens are streamed back via Server-Sent Events to the UI.

---

## Why these tools and techniques?

* **Continuous Batching:** 
  * *What it does:* Dynamically inserts new requests into running batch iterations at the token level rather than waiting for entire sequences to complete.
  * *Why it fits:* Eliminates queue starvation and maximizes GPU compute utilization.
  * *Costs/Risks:* Increases scheduling complexity and requires sophisticated memory management.
  * *Simpler Alternative:* Static batching (worse throughput, high tail latency).
* **PagedAttention / Paged KV-Cache:**
  * *What it does:* Virtualizes GPU memory for the KV-cache using paging mechanisms analogous to operating system virtual memory.
  * *Why it fits:* Reduces GPU memory waste from static pre-allocation from $>60\%$ down to under $4\%$, allowing much larger batch sizes and higher concurrency.
  * *Costs/Risks:* Slight kernel overhead for page table lookups.
  * *Simpler Alternative:* Contiguous static allocation (leads to severe OOM errors under concurrency spikes).
* **Weight Quantization (FP8 / AWQ):**
  * *What it does:* Compresses model weights from 16-bit floating point down to 8-bit precision.
  * *Why it fits:* Cuts memory bandwidth requirements in half, directly accelerating generation throughput during memory-bound decoding.
  * *Costs/Risks:* Potential minor degradation in model perplexity if quantization calibration is flawed.
  * *Simpler Alternative:* FP16 native serving (prohibitively expensive and slow).
* **Semantic Caching:**
  * *What it does:* Caches LLM outputs mapped to semantic vector embeddings of input prompts.
  * *Why it fits:* Instantly serves repeating clinical inquiry patterns, driving down average latency and compute costs.
  * *Costs/Risks:* Risk of returning stale or contextually inappropriate summaries if similarity thresholds are set too loose.
  * *Simpler Alternative:* Exact-string matching cache (useless for natural language variations).

---

## Step-by-step implementation

1. **Data Preparation & Baseline Establishment:**
   * Collect an anonymized evaluation dataset of 1,000 historical clinical consultation transcripts.
   * Establish baseline performance metrics (TTFT, throughput, cost per 1M tokens) using a naive unoptimized serving setup.
2. **Model & Quantization Pipeline:**
   * Select a robust open-weight foundation model (e.g., 70B parameter instruction-tuned model).
   * Apply post-training quantization (AWQ or FP8) using a representative calibration dataset of medical text. Validate output quality against the unquantized baseline.
3. **Inference Engine Configuration:**
   * Deploy the model using a production-grade inference server framework featuring PagedAttention and continuous batching.
   * Configure GPU memory utilization limits (e.g., `gpu_memory_utilization=0.90`) and maximum block sizes.
4. **Caching & Guardrails Integration:**
   * Implement a Redis-backed semantic cache layer with an embedding model to intercept redundant requests.
   * Integrate constrained decoding libraries to enforce strict JSON schemas for EHR integration.
5. **Rollout & Canary Deployment:**
   * Deploy the optimized inference cluster behind an API gateway using a canary strategy (routing 10% of production traffic).
   * Monitor error rates, TTFT percentiles (P95, P99), and GPU thermal/power metrics before scaling to 100%.

---

## Worked example

* **Hypothetical Input:**
  * Consultation Transcript: *"Patient presents with mild hypertension, BP 140/90, reporting occasional headaches. Prescribed lisinopril 10mg daily. Follow-up in 4 weeks."*
  * Prompt Template: *"Summarize the following clinical encounter into JSON format with keys: diagnosis, vitals, medication, follow_up."*
* **Inference Execution Flow:**
  * **Prefill Phase:** The inference engine processes the 45 input tokens in a single parallelized matrix multiplication step. (Prefill latency: $120\text{ms}$).
  * **Decode Phase:** The model generates output tokens autoregressively.
    * Token 1: `{"`
    * Token 2: `diagnosis`
    * ...
    * Token 65: `}`
  * Generation rate achieved: 42 tokens/sec (exceeding target threshold of 35).
* **Hypothetical Output:**
  ```json
  {
    "diagnosis": "Mild hypertension",
    "vitals": {"blood_pressure": "140/90"},
    "medication": "Lisinopril 10mg daily",
    "follow_up": "4 weeks"
  }
  ```
* **Performance Delta vs. Baseline:**
  * Baseline TTFT: 4.2 seconds $\rightarrow$ **Optimized TTFT: 0.8 seconds** (80% reduction).
  * Baseline Throughput: 12 tokens/sec $\rightarrow$ **Optimized Throughput: 42 tokens/sec** (250% increase).
  * Baseline Cost per 1M tokens: $Y \rightarrow$ **Optimized Cost: $0.38 \times Y** (62% reduction via batching and quantization).

---

## Evaluation plan and success metrics

### Offline evaluation
* **Latency & Throughput Benchmarks:** Use load testing tools (e.g., `locust` or specialized LLM load testers) simulating concurrent virtual clinicians to measure P50, P95, and P99 TTFT and inter-token latency across varying context lengths.
* **Accuracy & Quality:** Measure ROUGE, BERTScore, and clinical entity extraction F1-score against gold-standard human-annotated summaries to ensure quantization and caching did not degrade clinical reasoning.

### Online evaluation
* **Real-time Telemetry:** Monitor live GPU metrics (HBM bandwidth, compute utilization, thermal throttle flags) and API gateway latency distributions.
* **User Feedback Loop:** Track clinician edit distance (how much the physician modifies the generated summary before saving to the EHR) and explicit thumbs-up/down UI telemetry.

---

## Deployment, monitoring, and safety

* **Privacy & Security:** All PHI is stripped or masked prior to entering external logging stores. Inference containers operate within air-gapped Virtual Private Clouds (VPCs) with encrypted ephemeral storage.
* **Safety & Guardrails:** Implement output validation layers to catch hallucinated medical terminology or drug dosages outside established clinical bounds.
* **Observability:** Instrument OpenTelemetry spans across the API gateway, semantic cache, inference engine, and validation layers to trace request lifecycles and isolate latency bottlenecks.
* **Human Escalation:** If the model confidence score falls below a defined threshold or if constrained decoding fails, the system automatically flags the record for manual clinician review and bypasses automated EHR population.

---

## Trade-offs and failure modes

* **Trade-off 1: Quantization vs. Perplexity.**
  * *Risk:* Aggressive 4-bit quantization (e.g., GPTQ/AWQ) reduces memory overhead further but risks subtle degradation in rare medical terminology recognition.
  * *Mitigation:* Stick to FP8 or well-calibrated 8-bit quantization; run rigorous offline clinical evaluation benchmarks before deployment.
* **Trade-off 2: Semantic Cache Hit Rate vs. Staleness.**
  * *Risk:* Setting the vector similarity threshold too loose causes the system to return summaries for a different patient profile, posing severe clinical safety risks.
  * *Mitigation:* Restrict semantic caching strictly to generalized informational queries or exact clinical template structures; never cache patient-specific diagnostic summaries unless parameters match identically.
* **Failure Mode: GPU Out-Of-Memory (OOM) under unexpected concurrency spikes.**
  * *Mitigation:* Implement request queue limits with graceful degradation (HTTP 503 retry-after headers or fallback to a smaller, faster model tier) rather than crashing the inference server.

---

## 90-second interview answer

> "To solve AetherMed's latency and cost crisis during peak clinical hours, we need to transition from an unoptimized, unbatched serving setup to a high-throughput, memory-efficient inference architecture. 
> 
> First, I would deploy a production inference serving engine utilizing **continuous batching** and **PagedAttention** to eliminate KV-cache memory fragmentation and queue starvation, immediately boosting concurrency and driving down wait times. 
> 
> Second, I would apply **FP8 weight quantization** to reduce memory bandwidth bottlenecks during the autoregressive decode phase, targeting our throughput goal of over 35 tokens per second. 
> 
> Third, to cut infrastructure costs by 60%, I would introduce a **semantic caching layer** in Redis for recurring clinical inquiry patterns, bypassing LLM compute entirely for common queries. 
> 
> Finally, I'd wrap the outputs in a **constrained decoding schema validator** to ensure strict JSON formatting for EHR ingestion, backed by rigorous telemetry tracking P95 TTFT under 1.5 seconds. This hybrid infrastructure strategy balances latency, cost, and strict clinical safety mandates without sacrificing model reasoning capability."

---

## Likely follow-up questions and answer outlines

1. **Interviewer:** *"What happens if a request exceeds the maximum context length during continuous batching?"*
   * **Answer Outline:** Discuss pre-flight request token counting at the API gateway, returning immediate 400 Bad Request errors for oversized inputs, or employing dynamic context truncation strategies with user notification.
2. **Interviewer:** *"How do you handle GPU auto-scaling in Kubernetes when traffic surges unpredictably?"*
   * **Answer Outline:** Explain the limitations of cold-start times for large model weights in container images. Propose maintaining a warm pool of standby GPU nodes with pre-loaded model weights in shared volumes (or utilizing fast network block storage) combined with metric-based Horizontal Pod Autoscaling (HPA) driven by request queue depth rather than raw CPU/GPU utilization.
3. **Interviewer:** *"How do you validate that quantization hasn't introduced harmful hallucinations in clinical summaries?"*
   * **Answer Outline:** Detail an offline evaluation pipeline using a curated test set of complex medical charts, measuring perplexity shifts and running automated LLM-as-a-judge consistency checks comparing unquantized versus quantized model outputs.

---

## Study checklist

- [ ] Master the mechanics of autoregressive decoding and why it is memory-bandwidth bound.
- [ ] Understand how PagedAttention solves KV-cache fragmentation.
- [ ] Explain the difference between static batching and continuous (iteration-level) batching.
- [ ] Compare quantization formats (FP8, INT8, AWQ, GPTQ) and their trade-offs.
- [ ] Design an end-to-end telemetry and observability pipeline for LLM serving infrastructure.
- [ ] Practice calculating GPU memory footprints given model parameter counts, precision, and max sequence lengths.

---

*Note: The business scenario, company name (AetherMed), and all sample data, metrics, and results presented in this guide are entirely fictional and created solely for illustrative interview practice. They do not represent verified business outcomes or guaranteed product capabilities.*
