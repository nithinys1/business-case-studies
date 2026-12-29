# AI-Generated Daily Case Study: LLM adaptation: fine-tuning versus prompting versus RAG

**Practice date:** 2026-12-29  
**Run slot:** 12:00 India Standard Time  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Role focus and learning goals

This guide prepares candidates for technical interviews targeting GenAI Engineer, LLM Engineer, Hybrid AI/ML Engineer, ML Engineer, NLP Engineer, or AI Scientist positions. The core
 technical focus is **LLM adaptation: choosing, combining, and evaluating prompting, retrieval-augmented generation (RAG), and fine-tuning** to solve complex enterprise production problems.

By working through this guide, you will learn to:
1. Systematically diagnose whether a workflow failure stems from insufficient contextual knowledge, poor instruction-following, or missing domain-specific behavioral patterns.
2. Evaluate the economic, latency, and maintenance trade-offs between static fine-tuning, dynamic context injection (RAG), and sophisticated prompting frameworks.
3. Design hybrid architectures that combine deterministic rules, high-speed classifiers, and large generative models.
4. Establish rigorous evaluation pipelines using offline benchmark datasets and online telemetry to detect regressions, hallucinations, and data drift.
5. Communicate architectural decisions crisply under time constraints, anticipating deep follow-up questions from engineering directors and principal scientists.

---

## Interview scenario

### Business context
You are an LLM Engineer at **AuraHealth Digital**, a fictional digital health platform that provides personalized wellness plans, dietary guidance, and chronic symptom management tools to hundreds of thousands of active subscribers. 

### User and symptom
Subscribers interact with an AI health companion named "Aura Coach" via a mobile chat interface. Users submit complex, multi-part queries regarding their daily meal logs, biomarker lab results (e.g., lipid panels, continuous glucose monitor exports), and personalized lifestyle programs. 

The primary symptom reported by users and clinical safety auditors is **hallucinatory dietary advice** and **contradictory guideline citations**. Specifically, when users ask whether a specific high-fat, high-sodium recipe aligns with their diagnosed metabolic syndrome guidelines, the model occasionally invents nutritional values, misquotes internal clinical safety protocols, or provides generic advice that directly contradicts the user's specific doctor-approved meal plan stored in AuraHealth's database.

### Impact
Clinical risk is unacceptably high. While AuraHealth explicitly disclaims medical diagnoses, unsafe nutritional guidance can harm users with metabolic conditions. Furthermore, customer support tickets regarding "confusing or dangerous AI advice" have spiked by 34% month-over-month, threatening subscriber retention and exposing the company to brand liability.

### Precise problem to solve
Design and implement an LLM adaptation strategy that ensures Aura Coach delivers factually grounded, contextually aware, and clinically safe responses based *strictly* on verified user profile data, internal clinical guidelines, and approved nutritional databases—while keeping inference latency below 2 seconds and staying within a tight token-cost budget.

---

## Problem diagnosis and root cause

To solve the issue, we must first diagnose why the current system fails. 

### Root-cause hypotheses
1. **Hypothesis A: Context Starvation (Missing Knowledge).** The base LLM lacks real-time access to the user's private lab results, medical history, and customized care plans because this data is not passed into the prompt context window.
2. **Hypothesis B: Insufficient Instruction-Following (Poor Prompting).** The model receives the relevant user data but ignores constraints, failing to synthesize structured lifestyle plans without straying into creative, unverified medical advice.
3. **Hypothesis C: Out-of-Distribution Behavior (Lack of Behavioral Alignment).** The base model has not been exposed to the precise conversational style, medical disclaimers, and structured reasoning steps required for clinical coaching, leading to unaligned, conversational drift.

### Evidence required to confirm or reject
- **Log Audit:** Inspect the prompt payloads sent to the LLM during hallucination incidents. If the user's lab results and care plans were *absent* from the payload, **Hypothesis A** is confirmed.
- **Prompt Stress-Testing:** If the private data *was* present in the context, but the model hallucinated anyway when given ambiguous inputs, **Hypothesis B** is confirmed.
- **Tone & Formatting Analysis:** If the model successfully cites facts when explicitly told to do so, but fails to adopt the empathetic, non-diagnostic tone required by clinical guidelines, **Hypothesis C** (requiring fine-tuning) is partially implicated.

---

## Requirements, constraints, and assumptions

### Requirements
- **Factual Grounding:** Zero tolerance for fabricated nutritional values or invented clinical guidelines. Responses must trace back to retrieved enterprise documents or structured user records.
- **Latency:** End-to-end response time ($P_{95}$) under 2,000 milliseconds (2.0s) for chat interactions.
- **Safety Guardrails:** Automatic detection and interception of queries requesting clinical diagnoses or medication adjustments.

### Constraints
- **Data Privacy:** HIPAA compliance requirements dictate that user health PHI (Protected Health Information) cannot be used to train or fine-tune third-party commercial foundational models without strict enterprise agreements or local deployment.
- **Cost Budget:** Maximum average inference cost of \$0.015 per user turn.
- **Data Volatility:** User dietary logs and lab biomarkers update daily, requiring dynamic information integration without retraining base weights.

### Assumptions (Hypothetical)
- The enterprise has access to a secure document store containing 5,000 pages of clinical guidelines and nutritional protocols.
- Average user context payload size is approximately 1,500 tokens.

---

## Assumptions, limits, and facts to verify

*Note: In a live technical interview, you must explicitly state that product capabilities, model pricing, token context limits, and regulatory interpretations are subject to change and require direct verification against current primary documentation.*

- **Model Context Windows:** Verify whether the target foundation model supports sufficient context length to ingest raw user histories alongside retrieved enterprise documents without suffering from "lost-in-the-middle" attention degradation.
- **API Data Residency:** Verify whether third-party LLM providers offer zero-data-retention (ZDR) policies and HIPAA Business Associate Agreements (BAAs) for enterprise endpoints.
- **Embedding Model Dimensions & Limits:** Verify the maximum token input length and vector dimensionality of the chosen text embedding models to ensure compatibility with vector database chunking strategies.
- **Open-Source Licensing:** If considering self-hosted open-weights models (e.g., Llama/Mistral variants), verify license terms regarding commercial deployment and medical wellness applications.

---

## Clarifying questions to ask

Before proposing an architecture, a strong candidate asks targeted questions to narrow the problem space:

1. *“How frequently do user biomarkers and clinical guidelines update?”* (Determines whether static fine-tuning or dynamic retrieval is mandatory).
2. *“What is our current P95 latency threshold for chat interactions?”* (Informs model size, quantization choices, and retrieval overhead).
3. *“Are we legally permitted to send user Protected Health Information (PHI) to third-party commercial LLM APIs under our current compliance framework, or must we keep data on-premises/in a virtual private cloud (VPC)?”* (Governs model hosting and deployment strategy).
4. *“What volume of historical conversational data do we have for fine-tuning?”* (Determines feasibility of supervised fine-tuning for style/tone).

---

## Problem framing: ML, GenAI, or hybrid?

### Approach 1: Conventional Machine Learning (Classification/Extraction)
- **Mechanism:** Train a named entity recognition (NER) model to extract nutritional items from user text, coupled with a rigid decision-tree classification engine to match items against static dietary rules.
- **Why it fails here:** Lacks conversational flexibility. Users ask highly nuanced, multi-part, open-ended questions ("Can I eat sourdough bread if my morning glucose was 110 mg/dL and I ran 5 miles?"), which rigid rules and classification models cannot gracefully address.

### Approach 2: Pure Fine-Tuning (LLM Adaptation)
- **Mechanism:** Take a base open-weights LLM and fine-tune it exclusively on historical chat logs and clinical guidelines using Supervised Fine-Tuning (SFT).
- **Why it fails here:** Static model weights cannot memorize daily-updating user lab results, nor can they dynamically ingest a user's real-time meal log. Fine-tuning teaches *style* and *reasoning patterns*, not real-time facts. Furthermore, retraining daily is cost-prohibitive.

### Approach 3: Pure Prompt Engineering
- **Mechanism:** Stuff raw user histories and the entire 5,000-page clinical guideline corpus into an expansive prompt context window.
- **Why it fails here:** Exceeds cost budgets, increases latency due to massive input token processing, and causes attention degradation where the model ignores critical clinical constraints buried in the prompt.

### Recommended Formulation: Hybrid Architecture (RAG + Guardrails + Optional SFT)
Combine **Retrieval-Augmented Generation (RAG)** for dynamic, verifiable fact retrieval with **structured prompt engineering** for behavioral constraints, backed by a **lightweight safety classifier** and an optional **small fine-tuned model for tone alignment**. This leverages the strengths of each paradigm: dynamic data retrieval for facts, prompting for task instruction, and fine-tuning (if needed) for specialized tone.

---

## Recommended solution and architecture

We recommend a **Modular Hybrid RAG Architecture** with three core defensive layers:
1. **Input Guardrail & Classification Layer:** A fast, small encoder model or deterministic router that categorizes incoming user queries, strips out PII if routing to external APIs, and blocks unverified medical diagnostic queries.
2. **Hybrid Retrieval Layer:** A vector database combined with keyword search (BM25) to retrieve relevant clinical guidelines, coupled with a secure user-state retriever pulling the authenticated user's latest biomarkers and meal logs.
3. **Grounded Generation & Output Verification Layer:** A managed LLM instructed via strict system prompts to answer *only* using retrieved context, followed by a deterministic validation filter checking for prohibited medical advice strings.

### Text architecture / data-flow diagram

```text
[ User Mobile App ] 
       │
       ▼
[ API Gateway / PII Masking ]
       │
       ├──► [ Input Safety Classifier ] (Blocks clinical diagnoses)
       │
       ▼
[ Hybrid Orchestrator ]
       ├──► [ User State Retriever ] ──► (Fetches User Labs & Meal Logs from SQL DB)
       └──► [ Enterprise Vector Store ] ──► (Fetches Clinical Guidelines via BM25 + Vector Search)
       │
       ▼
[ Context Assembler & Prompt Formatter ]
       │
       ▼
[ LLM Generation Endpoint ] (Strict Grounding System Prompt)
       │
       ▼
[ Output Guardrail / Post-Processor ] (Checks citations & safety filters)
       │
       ▼
[ User Mobile App (Response Rendered) ]
```

---

## Why these tools and techniques?

- **Vector Database + BM25 (Hybrid Search):** 
  - *What it does:* Combines semantic vector similarity with exact keyword matching (BM25).
  - *Why it fits:* Clinical guidelines contain specific medical terminology, drug names, and exact numerical thresholds where pure semantic vector search might drift, whereas keyword search ensures exact term matches.
  - *Cost/Risk:* Higher ingestion complexity and storage overhead; requires managing synchronization between vector stores and relational user databases.
  - *Simpler alternative:* Pure keyword search (Lucene/PostgreSQL Full-Text Search). Better only if the document corpus is small and terminology is strictly standardized.
- **Retrieval-Augmented Generation (RAG):**
  - *What it does:* Dynamically injects retrieved documents into the LLM context window at inference time.
  - *Why it fits:* Solves the dynamic data problem without retraining weights, allowing real-time ingestion of user lab results and updated clinical guidelines.
  - *Cost/Risk:* Latency overhead from retrieval steps; risk of retrieval failure (missing relevant context).
  - *Simpler alternative:* Static prompting without external retrieval. Inadequate for dynamic, private health data.
- **Supervised Fine-Tuning (SFT) (Optional for Tone):**
  - *What it does:* Updates model weights via gradient descent on domain-specific input-output pairs.
  - *Why it fits:* Best reserved for instilling a consistent empathetic tone and rigorous refusal patterns for unsafe queries, rather than factual recall.
  - *Cost/Risk:* High upfront labeling cost, training compute expense, and risk of catastrophic forgetting.
  - *Simpler alternative:* Few-shot prompt engineering. Preferred if base model instruction-following is already strong.

---

## Step-by-step implementation

1. **Data Preparation & Ingestion Pipeline:**
   - Chunk enterprise clinical guidelines into semantic sections (approx. 500 tokens per chunk) with 50-token overlaps.
   - Embed chunks using an approved text embedding model and store vectors alongside metadata tags in the vector database.
2. **Baseline Establishment:**
   - Establish a zero-shot prompting baseline using the base LLM with raw user queries and measure baseline hallucination rates on a golden test set of 200 clinical queries.
3. **Retrieval & Prompt Engineering Implementation:**
   - Implement hybrid search combining dense vector similarity with sparse BM25 keyword matching, returning top $k=4$ guideline chunks.
   - Construct a rigid system prompt template enforcing citation requirements (e.g., *"If the answer cannot be found in the provided clinical guidelines or user health record, state: 'I cannot answer this based on your current verified records.'"*).
4. **Failure Handling & Fallbacks:**
   - If retrieved context relevance scores fall below a predefined threshold ($\tau < 0.75$), bypass generation and trigger a standard fallback message directing the user to a human clinical coach.
5. **Rollout & Canary Deployment:**
   - Deploy the RAG pipeline to 5% of active users via a canary traffic split, monitoring error rates, user feedback ratings, and latency metrics before full general availability.

---

## Worked example

### Inputs
- **User Query:** *"My morning fasting glucose was 125 mg/dL. Can I eat a bowl of honey-glazed granola for breakfast according to my plan?"*
- **Retrieved User Profile (SQL DB):** User diagnosed with pre-diabetes; active meal plan restricts added sugars; target fasting glucose < 100 mg/dL.
- **Retrieved Clinical Guideline (Vector DB):** *Protocol P-402: "For fasting glucose readings exceeding 110 mg/dL, patients must strictly avoid high-glycemic foods, including honey and commercial granolas with added sugars, to prevent glycemic spikes."*

### System Prompt & Context Assembly
```text
[System] You are Aura Coach, a clinical wellness assistant. Answer the user strictly using the provided Clinical Guidelines and User Health Profile. Do not extrapolate or invent medical advice. If information is missing, refuse to answer.

[User Health Profile] 
- Condition: Pre-diabetes
- Target Fasting Glucose: < 100 mg/dL
- Current Reading: 125 mg/dL

[Retrieved Clinical Guideline] 
- Protocol P-402: Fasting glucose > 110 mg/dL requires strict avoidance of high-glycemic foods, including honey and commercial granolas with added sugars.

[User Query] My morning fasting glucose was 125 mg/dL. Can I eat a bowl of honey-glazed granola for breakfast according to my plan?
```

### LLM Generated Output
> *"Based on your morning fasting glucose reading of 125 mg/dL (which is above your target of < 100 mg/dL) and Clinical Protocol P-402, you should avoid eating honey-glazed granola. Your guidelines specify strictly avoiding high-glycemic foods containing added sugars when glucose is elevated."*

---

## Evaluation plan and success metrics

### Offline Evaluation (Pre-deployment)
- **Golden Test Set:** Curate 300 diverse, expert-verified Q&A pairs covering edge cases, conflicting user data, and safety-boundary tests.
- **Metrics & Formulas:**
  - **Faithfulness / Groundedness Score:** Measured by evaluating whether every generated claim is directly supported by the retrieved context. Calculated via an automated LLM-as-a-judge rubric (scale 1-5) or semantic entailment classifiers:
    $$\text{Faithfulness} = \frac{\text{Number of Claims Supported by Context}}{\text{Total Claims Generated}}$$
  - **Answer Relevance:** Evaluates whether the response directly answers the user's question without unnecessary verbosity.

### Online Evaluation (Production)
- **User Feedback Ratio:** Thumbs-up / thumbs-down ratings on chat responses.
- **Clinical Escalation Rate:** Frequency of user requests forwarded to human clinical staff due to model refusal or safety triggers.
- **Latency Tracking:** Continuous monitoring of $P_{50}$, $P_{90}$, and $P_{99}$ request completion times.

---

## Deployment, monitoring, and safety

- **Privacy & Security:** All user PHI is scrubbed or encrypted in transit. Vector embeddings and queries are processed within a dedicated secure VPC, ensuring no patient identifiers are logged by external model providers.
- **Safety Guardrails:** Real-time regex and classification filters scan input and output tokens for prohibited strings (e.g., specific drug dosage recommendations, diagnostic claims).
- **Observability:** Trace every request using distributed tracing tools to log exact retrieval outputs, prompt payloads, token consumption, and generation latency.
- **Human Escalation:** When sentiment analysis detects user frustration or safety classifiers flag high-risk queries, the system instantly transitions the chat thread to a human care coordinator with full conversation context.

---

## Trade-offs and failure modes

- **Trade-off (Latency vs. Retrieval Depth):** Increasing top-$k$ retrieved chunks improves factual coverage but increases prompt size, raising input token latency and API costs.
- **Trade-off (Rigidity vs. Conversational Flow):** Overly strict system prompts reduce hallucinations but can result in robotic, repetitive refusal messages that frustrate users.
- **Failure Mode (Retrieval Drift):** If the embedding model fails to capture semantic nuance in medical phrasing, irrelevant guidelines are retrieved, causing the LLM to hallucinate valid-sounding but incorrect clinical advice. Mitigation: Implement a cross-encoder re-ranking step (e.g., BGE-Reranker) on retrieved chunks before passing them to the generator.

---

## 90-second interview answer

> *"To solve Aura Coach's dietary hallucination problem without violating patient privacy or inflating latency, I would implement a hybrid RAG architecture rather than relying on static fine-tuning or pure prompt engineering. 
> 
> First, I’d introduce a hybrid retrieval pipeline combining dense vector search and BM25 keyword matching over our secure enterprise clinical guideline database, alongside a secure retriever pulling real-time user biomarkers from our relational DB. 
> 
> Second, I’d structure rigorous system prompts enforcing strict grounding constraints so the model refuses to answer if supporting context is absent. 
> 
> Third, I’d place lightweight input and output guardrails to intercept clinical diagnostic queries and filter unsafe responses. 
> 
> This approach ensures factual accuracy, protects user PHI, keeps P95 latency under 2 seconds, and avoids the impossibility of training static model weights on daily-updating patient health records."*

---

## Likely follow-up questions and answer outlines

1. **Interviewer:** *"What if our vector search retrieves outdated clinical guidelines because a doctor updated a protocol 5 minutes ago?"*
   - **Answer Outline:** Discuss implementing cache-busting strategies, event-driven document ingestion pipelines (e.g., Kafka/Webhooks triggering vector DB updates upon document edits), and appending document version timestamps directly into chunk metadata so the prompt instructs the LLM to favor the most recent timestamp.

2. **Interviewer:** *"How do you handle latency spikes when combining hybrid search, re-ranking, and large model generation?"*
   - **Answer Outline:** Explain asynchronous retrieval parallelization (fetching user state and vector guidelines concurrently), utilizing speculative decoding or smaller, distilled models for generation (e.g., 8B-parameter open-weights models), and setting strict timeouts on retrieval calls with graceful degradation to cached general guidelines.

3. **Interviewer:** *"Why not just fine-tune an open-source model on all 5,000 pages of clinical guidelines?"*
   - **Answer Outline:** Clarify that parametric memory in fine-tuned models is prone to hallucination and cannot be easily audited or updated when clinical protocols change. RAG provides deterministic provenance and citation tracking, which is legally and clinically mandatory in healthcare applications.

---

## Study checklist

- [ ] Can you explain the exact operational differences between prompting, RAG, and fine-tuning?
- [ ] Do you know when to choose dense vector search versus hybrid BM25 + vector search?
- [ ] Can you design a data-flow pipeline including safety guardrails and PII masking?
- [ ] Do you understand how to compute evaluation metrics like faithfulness and context relevance?
- [ ] Can you articulate the cost, latency, and privacy trade-offs of commercial APIs versus self-hosted open-weights models?

***

*Note: This interview scenario, business context, data samples, and architectural results are entirely fictional, created for interview preparation and practice, and do not represent verified business outcomes or capabilities of any specific enterprise.*
