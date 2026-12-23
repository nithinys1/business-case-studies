# AI-Generated Daily Case Study: LLM systems: tool-using agents versus deterministic workflows

**Practice date:** 2026-12-24  
**Run slot:** 18:00 India Standard Time  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Role focus and learning goals

This guide is designed for senior and mid-level engineers targeting roles such as GenAI Engineer, LLM Engineer, Hybrid AI/ML Engineer, ML Engineer, NLP Engineer, or AI Scientist. 

Modern production AI systems rarely rely on pure end-to-end prompt-and-pray generation or rigid, hard-coded software alone. The central architectural challenge of advanced LLM systems is navigating the spectrum between **tool-using agents** (autonomous loops where the LLM decides the execution path, calls APIs, and reasons iteratively) and **deterministic workflows** (hard-coded state machines, Directed Acyclic Graphs (DAGs), or pipelines where steps are fixed and code handles routing).

By the end of this guide, you will learn how to:
- Diagnose when an autonomous agent is over-engineered, fragile, or unsafe, and when a deterministic workflow is too brittle for unstructured user intents.
- Design hybrid architectures that leverage the semantic flexibility of LLMs for classification and entity extraction, coupled with deterministic validation, state management, and tool execution.
- Establish robust evaluation, safety guardrails, cost controls, and observability frameworks for complex execution pathways.

---

## Interview scenario

### Business Context
You have joined **AetherLogistics**, a fictional mid-sized global supply chain and freight forwarding enterprise. AetherLogistics operates a digital portal where enterprise clients manage complex, multi-modal freight shipments (ocean, air, rail, and truck).

### User
Freight Operations Coordinators and Customer Success Managers at enterprise shipper accounts who manage hundreds of active exception cases daily (e.g., customs holds, port congestion rerouting, carrier delays, and damaged cargo claims).

### Symptom
AetherLogistics recently deployed a fully autonomous agentic system built on a popular framework. The agent was tasked with resolving freight exception tickets end-to-end by querying inventory databases, calculating rerouting costs, drafting customer emails, and executing order updates via enterprise APIs. 

### Impact
The system has suffered catastrophic failures in production. During a routine port strike, the autonomous agent hallucinated invalid container numbers, entered an infinite tool-calling loop that exhausted API rate limits, and—in one severe incident—unauthorizedly canceled three high-value shipments because it misinterpreted a sarcastic customer message as a cancellation request. Operations teams have disabled the agent, and management is skeptical of any GenAI initiatives.

### Precise Problem to Solve
Design a production-ready, highly reliable automated exception-handling workflow that replaces the failed autonomous agent. This system must handle messy, unstructured user reports, perform necessary data lookups and calculations, execute business-critical actions safely, and maintain strict deterministic auditability while preserving the flexibility needed to interpret diverse customer queries.

---

## Problem diagnosis and root cause

### Root-Cause Hypotheses
1. **Unbounded Autonomy & Infinite Loops:** The agent framework allowed the LLM to choose its own tool-calling sequence without structural guards, leading to recursive execution when tools returned unexpected errors.
2. **Ambiguous Intent Interpretation & Lack of Human-in-the-Loop (HITL):** High-impact writes (e.g., canceling or modifying shipments) were executed directly by the LLM without a deterministic policy gate or mandatory human sign-off for destructive actions.
3. **Prompt Injection & Tone Misinterpretation:** The prompt design lacked robust system-level boundaries, causing the model to conflate user-simulated instructions or conversational sarcasm with system directives.

### Evidence Required to Confirm or Reject
- **Execution Traces:** Review production logs to determine if the infinite loop was caused by error messages being fed back into the context window without state tracking.
- **API Call Logs:** Audit the exact JSON payloads sent to the shipment modification API to confirm unauthorized cancellations stemmed from LLM parameter hallucination.
- **Token and Latency Telemetry:** Measure token consumption spikes during failure modes to verify runaway cost vectors.

---

## Requirements, constraints, and assumptions

### Functional Requirements
- Parse unstructured customer exception emails or chat messages.
- Match exceptions to active shipments via deterministic database lookups.
- Calculate deterministic rerouting alternatives using standard logistics optimization logic (not LLM math).
- Require explicit human-in-the-loop approval before executing any write/mutation operation on live shipments.

### Non-Functional Requirements
- **Latency:** Interactive UI response under 3 seconds for triage classification; background processing under 30 seconds for full plan generation.
- **Reliability:** Zero unauthorized writes/modifications to live operational databases.
- **Cost:** Bounded token usage per ticket (hypothetical target: $<\$0.05$ per processed exception).

### Constraints
- Must integrate with existing legacy enterprise resource planning (ERP) systems via REST APIs with strict rate limits (hypothetical: 50 requests per minute).
- Zero data retention policies with third-party model providers; all personally identifiable information (PII) must be masked or tokenized.

---

## Assumptions, limits, and facts to verify

### Hypothetical Assumptions for This Exercise
- Enterprise users submit exception requests in English, Spanish, and Mandarin.
- AetherLogistics' core ERP exposes a stable, documented REST API for read operations, but write operations require asynchronous queuing.

### Facts to Verify (Candidate Action Item)
*Before citing specific tools or features in an actual interview, verify current primary documentation regarding:*
- **Model Context Window & Structured Outputs:** Confirm whether the chosen foundation models natively support constrained decoding (e.g., JSON Schema enforcement) to eliminate syntax errors.
- **Enterprise API Rate Limits & Token Pricing:** Validate current cost structures and concurrency limits for targeted LLM providers.
- **Data Privacy Agreements:** Confirm enterprise tier data governance guarantees (e.g., zero training on customer data, residency requirements).

---

## Clarifying questions to ask

1. *What percentage of exception types are routine (e.g., standard port delay notifications) versus highly novel (e.g., geopolitical route blockages)?*
   - **Answer:** Approximately 80% follow one of five standard exception archetypes; 20% require custom human intervention.
2. *Are we permitted to use external workflow orchestration engines, or must this integrate into an existing internal scheduler?*
   - **Answer:** You can assume standard Python-based workflow orchestration tools are acceptable.
3. *What is the exact financial and operational cost of a false positive (executing an incorrect modification) versus a false negative (routing to human review unnecessarily)?*
   - **Answer:** False positives can cost tens of thousands of dollars in misrouted freight; false negatives merely add a few minutes of staff review time. Safety strictly trumps automation rate.

---

## Problem framing: ML, GenAI, or hybrid?

| Approach | Suitability | Why / Why Not |
| :--- | :--- | :--- |
| **Conventional ML** | Insufficient | Traditional text classifiers (e.g., fine-tuned BERT) can categorize exceptions, but cannot easily extract complex, multi-variable entities from messy, multilingual email threads or generate natural-language draft responses. |
| **Pure LLM Agent** | Inappropriate | As demonstrated by the failure incident, unconstrained agent loops lack deterministic guarantees, are vulnerable to prompt injection, and risk executing unintended destructive database mutations. |
| **Hybrid Workflow** | **Optimal** | Combines the semantic flexibility of LLMs (for intent classification, entity extraction, and response drafting) with deterministic software workflows (State machines, DAGs, API validation schemas, and explicit human-in-the-loop gates). |

---

## Recommended solution and architecture

We adopt a **Deterministic Workflow with LLM Cognitive Nodes** (often implemented via a state machine or orchestrated DAG). 

### Text Architecture / Data-Flow Diagram

```
[Customer Email / Portal Input]
             │
             ▼
┌─────────────────────────┐
│ PII Masking & Sanitizer │ (Deterministic Regex / Presidio)
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│ LLM Intent & Entity     │ (Structured Output / JSON Schema)
│ Extraction Node         │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│ Deterministic ERP Match │ (SQL / REST API Lookup: Verify Shipment ID)
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│ Rerouting Calculator    │ (Deterministic Python Optimization Engine)
└────────────┬────────────┘
             │
             ▼
   {Requires Write Action?}
      ├── YES ──► ┌─────────────────────────┐
      │           │ Human-in-the-Loop (HITL)│ (Dashboard Approval Gate)
      │           └────────────┬────────────┘
      │                        │ (Approved)
      │                        ▼
      └── NO ──► ┌─────────────────────────┐
                 │ ERP Mutation API        │ (Secure Write Execution)
                 └────────────┬────────────┘
                              │
                              ▼
                 ┌─────────────────────────┐
                 │ Audit Logger & Notifier │
                 └─────────────────────────┘
```

---

## Why these tools and techniques?

- **Structured Output / Constrained Decoding:** Forces the LLM to adhere strictly to a predefined JSON schema (using tool categories or native API parameters). *Risk:* Model may fail if the output is too complex; mitigate with fallback parsing and retry logic.
- **State Machine Orchestration (e.g., DAG frameworks):** Enforces explicit state transitions (e.g., `Received` $\rightarrow$ `Classified` $\rightarrow$ `Verified` $\rightarrow$ `Pending_Approval` $\rightarrow$ `Executed`). Prevents infinite loops because execution paths are statically defined.
- **Deterministic Optimization Modules:** Handles mathematical computations (e.g., shipping cost deltas, transit time comparisons) in standard Python rather than relying on LLM arithmetic, eliminating numerical hallucination.
- **Human-in-the-Loop (HITL) Gate:** Halts the workflow state machine at critical mutation boundaries, requiring human authorization via UI before proceeding.

---

## Step-by-step implementation

1. **Data Ingestion & Sanitization:** Ingest incoming messages, strip potential prompt injection markers, and apply PII masking (e.g., redacting credit cards, personal phone numbers).
2. **Intent Classification & Extraction:** Pass sanitized text to an LLM configured with structured output to extract `shipment_id`, `exception_type`, and `requested_action`.
3. **Deterministic Verification:** Query the AetherLogistics database to verify that `shipment_id` exists, belongs to the authenticated client, and is currently active.
4. **Action Planning:** Route the validated case through a deterministic calculation engine to determine viable alternative routes and associated costs.
5. **Policy Evaluation & Gate Check:** Evaluate whether the proposed action requires human approval. All writes require HITL; reads proceed automatically.
6. **Execution & Audit Logging:** Execute approved mutations via secure ERP endpoints, log the full cryptographic trace of the decision path, and notify stakeholders.

---

## Worked example

### Step-by-Step Trace

1. **Input (Hypothetical):**
   > *"URGENT: Container #ANX-9982 stuck at Port of Rotterdam due to customs delay. Can we divert it to Antwerp via rail? Need confirmation ASAP."*

2. **Sanitization:** PII checked; no unauthorized elements found. Cleaned text retained.

3. **LLM Extraction (Structured JSON Output):**
   ```json
   {
     "shipment_id": "ANX-9982",
     "exception_type": "customs_delay",
     "current_location": "Port of Rotterdam",
     "requested_action": "divert_to_antwerp_rail",
     "urgency": "high"
   }
   ```

4. **Deterministic Verification:**
   - Database lookup confirms `ANX-9982` is currently at the Port of Rotterdam and owned by the client.

5. **Rerouting Calculation (Python Engine):**
   - Calculates rail transit time (24 hours) and cost delta ($+\$1,200$). Generates structured proposal.

6. **Policy Gate:**
   - Because `divert_to_antwerp_rail` modifies the shipping route (write operation), the workflow pauses and transitions to `Pending_Approval`. A notification is sent to the Operations Coordinator's dashboard.

7. **Human Approval & Execution:**
   - Operator clicks "Approve Divert." The state machine resumes, executes the ERP update API, and logs the transaction.

---

## Evaluation plan and success metrics

### Offline Evaluation
- **Intent Classification Accuracy:** Evaluated against a golden test set of 1,000 historical exception tickets. Metric: F1-Score per exception category (target $>0.95$).
- **Entity Extraction Precision/Recall:** Measure exact-match accuracy for `shipment_id` and `requested_action` extraction.

### Online Evaluation
- **Automation Safety Rate:** Percentage of executed write actions without subsequent human rollback or error (target $100\%$).
- **Mean Time to Resolution (MTTR):** Average time from ticket receipt to resolution (target reduction of $40\%$ compared to manual baseline).
- **Human Override Rate:** Percentage of HITL prompts where operators reject or modify the system's proposed action (monitored to detect model drift).

---

## Deployment, monitoring, and safety

- **Privacy & Security:** Zero-retention enterprise API endpoints; automated PII redaction prior to model inference.
- **Observability:** Distributed tracing (e.g., OpenTelemetry) tracking every step from ingestion through state transitions, logging prompt tokens, latency, and tool outputs.
- **Safety Guardrails:** Hard coded deterministic rules that override LLM outputs if prohibited keywords or unauthorized schema modifications are detected.
- **Human Escalation:** Automatic routing to human tier-2 support if confidence scores fall below threshold or if two consecutive processing errors occur.

---

## Trade-offs and failure modes

- **Trade-off (Flexibility vs. Control):** Enforcing strict deterministic workflows reduces the system's ability to creatively handle highly novel, unstructured edge cases. We accept this trade-off to guarantee operational safety.
- **Failure Mode (LLM Entity Hallucination):** If the LLM hallucinates a non-existent shipment ID, the deterministic database verification step catches it, preventing downstream errors.
- **Failure Mode (Upstream API Outage):** If the ERP write API fails, the workflow enters a retry queue with exponential backoff and alerts on-call engineers rather than failing silently.

---

## 90-second interview answer

> "To solve AetherLogistics' freight exception challenge, we must move away from fragile, unconstrained autonomous agents that risk runaway loops and unauthorized database writes. Instead, I propose a hybrid architecture: a deterministic state machine workflow coupled with LLM cognitive nodes. 
> 
> The system begins by sanitizing incoming messages and using an LLM with strict structured-output constraints to classify intent and extract entities like shipment IDs. Crucially, all data lookups and mathematical routing calculations are handled by deterministic software, not the LLM. 
> 
> For read operations, the workflow executes automatically. However, for any write or mutation operations—such as rerouting or canceling a shipment—the state machine pauses at a mandatory human-in-the-loop gate, requiring explicit operator approval via a dashboard before hitting our ERP APIs. This ensures we harness the semantic flexibility of LLMs to interpret messy human text while maintaining absolute deterministic control, safety, and auditability."

---

## Likely follow-up questions and answer outlines

1. **Interviewer:** *"What happens if the customer's email contains a prompt injection attempting to force a free shipment upgrade?"*
   - **Answer Outline:** Discuss input sanitization layers, system prompt hardening separating user data from system instructions, and structural constraints that limit LLM outputs strictly to predefined JSON schemas, preventing raw command execution.
2. **Interviewer:** *"How do you handle latency if the workflow requires multiple sequential LLM calls and database lookups?"*
   - **Answer Outline:** Separate synchronous triage (fast classification for UI responsiveness) from asynchronous background processing (heavy rerouting calculations and ERP integrations), utilizing webhooks or polling for status updates.
3. **Interviewer:** *"How would you detect model drift over time as shipping terminology evolves?"*
   - **Answer Outline:** Implement continuous evaluation pipelines by sampling 5% of production exception tickets weekly, having human experts re-annotate them, and monitoring F1-score degradation against our golden test set.

---

## Study checklist

- [ ] Master the architectural differences between autonomous agent loops and state-machine-driven DAGs.
- [ ] Understand how constrained decoding / structured outputs (JSON schema enforcement) work in modern LLM APIs.
- [ ] Practice designing Human-in-the-Loop (HITL) authorization gates for high-risk write operations.
- [ ] Review strategies for PII masking and prompt injection defense in enterprise text pipelines.
- [ ] Be prepared to defend why deterministic code should handle calculations and database keys instead of LLM reasoning.

---
*Note: The business scenario, company name (AetherLogistics), metrics, and sample data used throughout this guide are entirely fictional, created solely for technical interview preparation.*
