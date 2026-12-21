# Daily Case Study: RAG for enterprise knowledge

**Practice date:** 2026-12-21  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Scenario

You are interviewing as a Senior Applied AI Engineer at *AetherHealth*, a fictitious digital health enterprise providing clinical decision-support software to hospital networks. AetherHealth wants to deploy an internal Generative AI knowledge assistant called *ClinAssist-RAG*. 

The system ingests internal clinical guidelines, operational hospital policies, peer-reviewed medical journals, and device manuals. Clinicians and hospital administrators will query *ClinAssist-RAG* to answer complex procedural questions (e.g., "What is the post-op extubation protocol for pediatric patients with congenital heart defects at Saint Jude’s facility?"). 

During the interview, the hiring manager presents this scenario and asks you to design the end-to-end RAG architecture, address data privacy constraints, define an evaluation framework, and mitigate failure modes under strict latency and accuracy requirements.

## Business objective and constraints

*   **Primary Business Objective:** Reduce the time clinicians spend searching dense internal documentation by 40% while maintaining absolute factual grounding to avoid clinical errors or hallucinated treatment protocols.
*   **Scale and Traffic (Illustrative Assumptions):** 
    *   Corpus size: ~2.5 million documents (PDFs, clinical markdown, scanned legacy protocols).
    *   Daily Active Users (DAU): ~15,000 clinicians across multiple hospital networks.
    *   Query Volume: ~50,000 queries/day peak, with burst traffic during shift changes.
*   **Latency Constraints:** Time-to-First-Token (TTFT) < 1.5 seconds; complete response generation < 3.0 seconds. Clinicians will reject sluggish systems.
*   **Security & Compliance Constraints (Crucial):**
    *   Must comply with strict healthcare data privacy regulations (e.g., HIPAA/GDPR equivalents). Zero data leakage across tenant hospital networks.
    *   No retention or third-party training on user inputs or proprietary hospital manuals by foundation model providers.
*   **Accuracy Constraint:** Zero tolerance for hallucinations regarding medical dosages or step-by-step clinical procedures. Citation tracking is mandatory for every generated sentence.

## Clarifying questions

In a real interview, a strong candidate asks targeted questions to scope the system before proposing solutions:

1.  **"What is the distribution of document formats and modalities?"** 
    *   *Interviewer's answer:* 60% clean PDFs/Markdown, 30% complex multi-column PDFs with tables/charts (e.g., lab value grids, medication charts), and 10% scanned historical images requiring OCR.
2.  **"Do we require multi-tenant isolation, or is this a single shared corpus?"**
    *   *Interviewer's answer:* Multi-tenant. A hospital network should only access its own custom policy updates alongside base public medical guidelines.
3.  **"What is our deployment footprint—fully cloud, hybrid, or on-premise?"**
    *   *Interviewer's answer:* Hybrid. Sensitive customer-specific documents must reside in a secure VPC, while base LLMs can be consumed via secure enterprise APIs with zero-data retention agreements.

## Recommended approach

To satisfy the stringent accuracy and latency requirements, I recommend a **Hybrid Hierarchical RAG Architecture with ColBERT Late Interaction and Query Rewriting**.

```
[User Query] 
     │
     ▼
[Query Expansion & Intent Classifier]
     │
     ├──────────────────────────┐
     ▼                          ▼
[Dense Retriever (HNSW)]   [Sparse Retriever (BM25)]
     │                          │
     └─────────────┬────────────┘
                   ▼
     [ColBERT Late Interaction Re-ranker]
                   │
                   ▼
     [Hierarchical Context Assembler (Parent-Child Chunks)]
                   │
                   ▼
     [Cross-Encoder Guardrail & PII Filter]
                   │
                   ▼
     [LLM Generation with Citation Enforcement]
                   │
                   ▼
     [Post-Generation Grounding Validator] ──> [User Output]
```

### Key Components:
1.  **Ingestion & Parsing Pipeline:** Use specialized layout-aware parsers (e.g., Vision-Language Models for table extraction) rather than naive regex text splitting. Implement **Parent-Child Chunking**: retrieve small chunks (128 tokens) for high-precision semantic matching, but feed the parent context (512–1024 tokens) to the LLM to preserve clinical flow.
2.  **Retrieval Strategy:** Combine Sparse (BM25 for exact medical terminology, drug names, and alphanumeric codes) and Dense (HNSW index with a domain-adapted dense embedding model) retrieval. Pass candidates through a **ColBERT late-interaction re-ranker** to balance high recall with low latency.
3.  **Generation & Grounding:** Use a fine-tuned, instruction-following LLM deployed via secure enterprise endpoints. Enforce constrained decoding or structured outputs to ensure every claim includes a verified document ID citation.

## Data and modeling

*   **Embedding Model:** Instead of a generic open-source model, select a domain-adapted biomedical embedding model (e.g., PubMedBERT-derived or contemporary enterprise medical embeddings) fine-tuned on contrastive medical QA pairs to capture domain-specific semantic similarity.
*   **Vector Database:** Utilize a distributed vector database supporting metadata filtering (e.g., Milvus or Pinecone with namespace partitioning) to guarantee tenant isolation at the query level.
*   **Chunking Strategy:** 
    *   *Tables:* Convert markdown tables or HTML structures into flattened text representations or serialized JSON to prevent column-row mismatch during chunking.
    *   *Text:* Overlapping chunks of 256 tokens with a 64-token stride, linked to parent document nodes (entire subsections).

## Evaluation

Evaluating a clinical RAG system requires separating retrieval performance from generation quality. We use a dual evaluation framework.

### Offline Evaluation (CI/CD Pipeline)
*   Curate a golden test set of 1,000 expert-annotated clinical queries paired with ground-truth source documents and ideal answers.
*   **Retrieval Metrics:** 
    *   *Hit Rate@K* and *Mean Reciprocal Rank (MRR)* to ensure the correct protocol is in the top results.
*   **Generation Metrics:** 
    *   *Faithfulness / Groundedness:* Using an LLM-as-a-judge (GPT-4o or Claude 3.5 Sonnet) evaluated against the retrieved context to penalize unsupported statements.
    *   *Answer Relevance:* Cosine similarity of the generated response to the query intent.
    *   *Citation Precision:* Percentage of generated claims that accurately point to the retrieved chunk containing that fact.

### Online Evaluation (Production Monitoring)
*   **Implicit Feedback:** Click-through rate on citations, query abandonment rates, and downstream edit rates if the clinician copies the text into a clinical note.
*   **Explicit Feedback:** Thumbs-up/thumbs-down UI widget accompanied by optional categorical feedback ("Incorrect dosage," "Outdated protocol," "Hallucinated source").
*   **Safety Audits:** Periodic human-in-the-loop (HITL) review by clinical specialists of 1% of sampled production queries.

## Deployment, monitoring, and guardrails

*   **Guardrails & PII Filtering:** Implement an input guardrail (e.g., NeMo Guardrails or Llama Guard) to intercept prompt injections, malicious inputs, or accidental patient PHI submission *before* hitting the retriever. Implement an output guardrail to catch policy violations or ungrounded medical claims.
*   **Latency Optimization:** 
    *   Cache frequent queries using semantic caching (threshold: cosine similarity > 0.95 on the embedding).
    *   Use vLLM or TensorRT-LLM for continuous batching and PagedAttention to minimize TTFT.
*   **Security & Multi-Tenancy:** Enforce role-based access control (RBAC) metadata filters at the vector database query execution layer, ensuring hospital network ID `$TENANT_X` cannot be retrieved by queries originating from `$TENANT_Y`.

## Trade-offs and failure modes

1.  **Dense Retrieval vs. Exact Match:** Dense embeddings often fail on exact alphanumeric codes (e.g., specific ICD-10 or medication batch codes). *Mitigation:* Hybrid search combining BM25 and dense vectors ensures high lexical precision alongside semantic recall.
2.  **Context Length vs. Hallucination:** Stuffing too many chunks into the context window causes the LLM to lose focus ("lost in the middle" phenomenon) and increases latency. *Mitigation:* Enforce a strict top-$k$ limit ($k=4$ to $6$) combined with a re-ranker to pass only high-relevance tokens.
3.  **Cost vs. Model Capability:** Using frontier models for every query is economically unsustainable at 50k queries/day. *Mitigation:* Implement a router model—route simple operational queries to a smaller, fine-tuned open-weight model (e.g., 8B-parameter tier) and escalate complex multi-step clinical reasoning queries to a frontier model.

## Interview-ready answer

> "To design *ClinAssist-RAG* for AetherHealth, my primary focus is balancing strict clinical safety and zero-hallucination constraints with sub-3-second latencies and strict multi-tenant data privacy. 
> 
> I propose a Hybrid Hierarchical RAG architecture. During ingestion, we use layout-aware parsing and vision models to accurately capture complex medical tables and markdown files, applying Parent-Child chunking so we can retrieve precise 128-token segments while passing broader contextual windows to the LLM. For retrieval, we combine BM25 for precise medical terminology and alphanumeric codes with a domain-adapted biomedical dense embedding model, funneled through a ColBERT late-interaction re-ranker to maximize relevance. 
> 
> To guarantee safety, we deploy input and output guardrails to scrub accidental PHI and block prompt injections, while enforcing metadata-based tenant isolation at the vector database level. Finally, our evaluation pipeline combines offline golden datasets measuring retrieval MRR and LLM-as-a

## Follow-up questions

1. **How do we handle real-time policy updates or urgent clinical retractions (e.g., an immediate drug recall or sudden protocol change) without triggering a full multi-million document re-embedding pipeline?**
   * *Talking point:* Discuss incremental ingestion pipelines, real-time metadata flag updates (e.g., setting a `deprecated` or `revised` status flag that instantly filters out older chunks at the vector DB level), and priority queues for re-indexing critical safety advisories.

2. **Given that clinicians frequently type shorthand, acronyms, and colloquialisms (e.g., "MI protocol" or "tx for PE"), how does the query expansion component prevent hallucinating medical intent?**
   * *Talking point:* Address domain-specific query rewriting using a localized medical synonym map or a lightweight fine-tuned transformer that maps abbreviations to formal clinical terminology *before* hitting the hybrid retriever, ensuring high BM25 and dense retrieval overlap without introducing semantic drift.

3. **How do we scale the offline LLM-as-a-judge evaluation framework cost-effectively as our golden test set expands to thousands of complex clinical queries and multi-turn conversational evaluations?**
   * *Talking point:* Propose distilling evaluation tasks—using smaller open-source evaluation models (e.g., specialized judge models fine-tuned on human clinical feedback) for daily CI/CD regressions, and reserving expensive frontier models (like GPT-4o) for weekly or release-gated benchmark audits.
