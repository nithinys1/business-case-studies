# AI-Generated Daily Case Study: Classical ML: imbalanced fraud classification and threshold selection

**Practice date:** 2026-12-23  
**Run slot:** 09:00 India Standard Time  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Role focus and learning goals

This guide prepares candidates for senior technical interviews targeting **GenAI Engineer, LLM Engineer, Hybrid AI/ML Engineer, ML Engineer, NLP Engineer, or AI Scientist** roles. 

The primary learning goals are:
1. **Navigating Extreme Class Imbalance:** Transitioning from accuracy-paradox metrics (e.g., overall Accuracy) to business-aligned metrics (Precision, Recall, False Positive Rate, Cost-Sensitive Expected Value) in fraud detection.
2. **Optimal Decision Thresholding:** Moving beyond the default 0.5 probability threshold by optimizing decision boundaries using receiver operating characteristic (ROC) curves, precision-recall (PR) curves, and custom utility/cost matrices.
3. **Hybrid AI/ML Architecture:** Knowing when to deploy classical machine learning (ML) models (e.g., gradient-boosted decision trees) versus Large Language Models (LLMs) or hybrid pipelines that combine structured tabular behavior with unstructured text context.
4. **Rigorous System Design:** Designing for end-to-end latency, model drift, cost efficiency, and human-in-the-loop (HITL) review workflows without relying on unverified vendor claims.

---

## Interview scenario

- **Business context:** *Hypothetical* B2B SaaS spend-management platform ("AeroSpend") that issues virtual and physical corporate credit cards to mid-market companies.
- **User:** AeroSpend’s internal Fraud Operations team, who manually review flagged transactions and manage merchant allowlists/blocklists.
- **Symptom:** AeroSpend has experienced a sudden spike in synthetic identity fraud and account takeover (ATO) attempts. The current rule-based anomaly engine triggers alerts on 4.2% of all daily transactions, but 94.7% of those alerts are false positives.
- **Impact:** Fraud analysts are drowning in manual reviews, leading to a median review time of 4 hours per flagged transaction. Legitimate corporate users experience card declination rates of 3.8%, causing high churn and customer support escalation.
- **Precise problem to solve:** Build a scalable, low-latency classification pipeline that reduces false positives while maintaining a high capture rate for genuine fraud, and implement a data-driven threshold selection strategy that minimizes the combined cost of financial fraud losses and operational review overhead.

---

## Problem diagnosis and root cause

### Root-cause hypotheses
1. **Hypothesis 1 (Feature Drift & Sparsity):** The existing rule engine relies on static velocity checks (e.g., $>3$ transactions in 5 minutes) which fail against sophisticated, low-and-slow synthetic fraud patterns.
2. **Hypothesis 2 (Misconfigured Decision Threshold):** The legacy model or heuristic uses a hardcoded 0.5 probability threshold (or equivalent rule score) uncalibrated to the extreme class imbalance ($\approx 0.08\%$ base fraud rate).
3. **Hypothesis 3 (Unstructured Context Blindness):** The system ignores unstructured metadata—such as merchant receipt text, support chat logs, and shipping address changes—which contain strong semantic signals of fraud.

### Evidence to confirm or reject hypotheses
- **To confirm/reject Hypothesis 1:** Compute feature importance and SHapley Additive exPlanations (SHAP) values on a validation slice of historical transactions; inspect feature stability scores over rolling weekly windows.
- **To confirm/reject Hypothesis 2:** Plot the Precision-Recall curve and Cost-Benefit curve using validation set scores. If the curve shows high Area Under the Precision-Recall Curve (PR-AUC) but poor performance at the current operational threshold, Hypothesis 2 is confirmed.
- **To confirm/reject Hypothesis 3:** Train a baseline tabular model, then augment it with text embeddings of merchant descriptors and memo fields. If validation PR-AUC increases by a statistically significant margin (e.g., $>5\%$ relative gain), Hypothesis 3 is confirmed.

---

## Requirements, constraints, and assumptions

### Functional requirements
- Score incoming authorization requests within a strict latency SLA ($\le 85\text{ ms}$ p99).
- Output a continuous risk probability score along with deterministic audit trails (feature attributions).
- Route transactions dynamically into three bands: *Auto-Approve*, *Auto-Decline*, and *Manual Review*.

### Non-functional constraints
- **Throughput:** Handle up to 1,200 transactions per second (TPS) during peak business hours.
- **Compliance:** Adhere to data minimization principles (PCI-DSS scope limitation; no raw PAN storage in model logs).
- **Cost:** Compute infrastructure cost must remain below $\$0.0004$ per scored transaction.

### Working assumptions *(Hypothetical)*
- Historical dataset comprises $50\text{ million}$ transactions over the past 12 months.
- Positive class (fraud) prevalence is $0.08\%$.
- Average financial loss per fraudulent transaction is $\$1,200$; average operational cost of a manual review is $\$15$; average customer lifetime value lost due to a false positive (declined legitimate card) is estimated at $\$45$ in churn/support overhead.

---

## Assumptions, limits, and facts to verify

*Candidates must independently verify the following system and vendor facts from primary documentation before citing them in production environments:*
- **Cloud Feature Store Latency:** Verify whether low-latency online feature stores (e.g., AWS SageMaker Feature Store, Feast, Hopsworks) can consistently deliver sub-15ms retrieval times at 1,200 TPS under regional cross-AZ replication.
- **LLM Inference Latency and Cost:** Confirm whether hosted LLM endpoints (via managed APIs or private GPU clusters) can meet sub-50ms token-generation or classification latency at scale, and verify token pricing tiers.
- **Regulatory Privacy Boundaries:** Verify whether cross-border transmission of cardholder metadata to third-party LLM providers complies with regional data residency laws (e.g., GDPR, CCPA).
- **Model Quantization Limits:** Confirm accuracy degradation thresholds when applying Post-Training Quantization (PTQ) to gradient-boosted trees or embedding models.

---

## Clarifying questions to ask

1. *"What is the strict latency budget for synchronous authorization calls versus asynchronous batch scoring?"*
2. *"Can we use delayed labels (e.g., chargebacks reported 30–90 days post-transaction) to retrain models, and how do we handle label lag in validation splits?"*
3. *"What is the exact financial cost matrix—specifically, the ratio between false positive friction and false negative fraud loss?"*
4. *"Are there regulatory constraints regarding the explainability of automated declines (e.g., Adverse Action notices under FCRA)?"*

---

## Problem framing: ML, GenAI, or hybrid?

### Approach comparison
- **Conventional ML Approach:** Train a gradient-boosted decision tree (GBDT) ensemble (e.g., XGBoost, LightGBM) on tabular features (amounts, velocities, geolocation distances, categorical embeddings). 
  - *Pros:* Highly optimized for tabular data, sub-10ms inference latency, native handling of missing values, easy local feature attribution (SHAP).
  - *Cons:* Blind to rich unstructured text fields (e.g., memo lines, customer support chat history).
- **GenAI / LLM Approach:** Use a fine-tuned or prompt-engineered LLM to ingest raw transaction payloads, merchant histories, and user profiles to output a fraud score and reasoning.
  - *Pros:* Excellent at semantic reasoning across messy unstructured text.
  - *Cons:* High latency (hundreds of milliseconds), prohibitive inference cost at 1,200 TPS, prone to hallucination or unstable output formats.
- **Hybrid Approach (Recommended):** Use a GBDT model as the core high-throughput, low-latency scoring engine. Augment the feature set with dense text embeddings generated by a lightweight, domain-adapted encoder (or asynchronously updated LLM-derived risk profiles) for unstructured merchant and user context. Route high-uncertainty edge cases to an asynchronous LLM agent for deep forensic review.

---

## Recommended solution and architecture

The recommended architecture uses a **Hybrid Tabular-Semantic Pipeline with Cost-Sensitive Dynamic Thresholding**.

### Text architecture / Data-flow diagram
```
[Client App / POS] 
       │ (1. Authorization Request @ 1,200 TPS)
       ▼
[API Gateway / Load Balancer]
       │
       ├─────────────────────────────────────────┐
       ▼                                         ▼
[Online Feature Store]              [Lightweight Text Encoder]
 (Velocity, Aggregates)             (Merchant Memo Embeddings)
       │                                         │
       └───────────────────┬─────────────────────┘
                           ▼
             [Core GBDT Scoring Engine]
          (Outputs Continuous Risk Score p)
                           │
       ┌───────────────────┼─────────────────────┐
       ▼                   ▼                     ▼
  (p < Threshold_L)  (Threshold_L ≤ p ≤ Threshold_H) (p > Threshold_H)
       │                   │                     │
       ▼                   ▼                     ▼
[Auto-Approve]     [Async LLM Forensic Agent / HITL] [Auto-Decline]
```

### End-to-end request trace
1. **Ingestion:** An authorization request arrives at the API Gateway at 1,200 TPS.
2. **Feature Hydration:** The orchestrator queries the Online Feature Store for real-time velocity aggregates ($5$-minute, $1$-hour, $24$-hour transaction counts) and passes the merchant memo string to a cached lightweight text embedding model.
3. **Scoring:** The core GBDT model ingests the combined tabular and embedding features, computing a raw risk probability $p \in [0, 1]$ in $12\text{ ms}$.
4. **Decision & Routing:**
   - If $p < 0.12$ (Threshold Low): Request is **Auto-Approved**.
   - If $0.12 \le p \le 0.78$ (Uncertainty Band): Request is routed for **Manual Review / Async LLM Forensic Agent** evaluation while placing a soft hold.
   - If $p > 0.78$ (Threshold High): Request is **Auto-Declined**.

---

## Why these tools and techniques?

- **Gradient-Boosted Decision Trees (GBDT):** 
  - *What it is:* An ensemble machine learning algorithm that builds decision trees sequentially to minimize a loss function.
  - *Why it fits:* Industry standard for tabular data, handles non-linear interactions natively, and executes within milliseconds.
  - *Cost/Risk:* Prone to overfitting if hyperparameters are unconstrained; requires careful handling of categorical cardinality.
  - *Simpler Alternative:* Logistic Regression (simpler, but fails to capture complex feature interactions without extensive manual engineering).
- **Lightweight Text Embeddings:**
  - *What it is:* Dense vector representations (e.g., from a compact BERT or MiniLM encoder) capturing semantic meaning of text fields.
  - *Why it fits:* Adds unstructured context (merchant names, memo notes) without the latency penalty of generative LLM calls.
  - *Cost/Risk:* Adds preprocessing overhead; requires vector normalization and dimension management.
  - *Simpler Alternative:* TF-IDF / Bag-of-Words (simpler, but misses semantic synonyms and typos).
- **Cost-Sensitive Decision Thresholding:**
  - *What it is:* Selecting classification thresholds by minimizing an expected cost matrix rather than maximizing generic accuracy or defaulting to 0.5.
  - *Why it fits:* Directly maps model probabilities to business dollars (fraud loss vs. false positive friction).
  - *Cost/Risk:* Assumes stable cost parameters; requires recalibration if unit economics shift.
  - *Simpler Alternative:* Default 0.5 threshold (fails catastrophically under extreme class imbalance).

---

## Step-by-step implementation

1. **Data Preparation & Label Engineering:**
   - Extract historical transactions with a 90-day observation window to ensure mature chargeback and dispute labels.
   - Address class imbalance ($\approx 0.08\%$ fraud) via stratified splitting; apply temporal split (train on months $1\text{–}8$, validate on month $9$, test on months $10\text{–}12$) to prevent data leakage.
2. **Feature Engineering & Embedding Generation:**
   - Compute rolling window aggregations (e.g., sum, mean, distinct counts of merchant categories over rolling time windows).
   - Generate $128$-dimensional text embeddings for merchant descriptors using a frozen, fine-tuned transformer encoder.
3. **Baseline Model Training:**
   - Train an uncalibrated XGBoost model using binary cross-entropy (logloss) objective.
   - Evaluate baseline PR-AUC and ROC-AUC on the validation split.
4. **Hyperparameter Tuning & Calibration:**
   - Perform Bayesian optimization over tree depth, learning rate, subsample ratio, and regularization parameters.
   - Apply Isotonic Regression or Platt Scaling to convert raw tree outputs into well-calibrated probabilities.
5. **Cost-Sensitive Threshold Optimization:**
   - Construct a utility/cost function:
     $$\text{Expected Cost}(t) = C_{\text{fn}} \cdot \text{FN}(t) + C_{\text{fp}} \cdot \text{FP}(t) + C_{\text{review}} \cdot \text{Review}(t)$$
   - Sweep threshold $t$ across $[0, 1]$ to find $t^*$ that minimizes total expected cost on the validation set.
6. **Rollout & Shadow Mode:**
   - Deploy the model in "shadow mode" (logging predictions alongside the legacy rule engine without enforcing decisions) for 14 days to verify latency, throughput, and score distributions.

---

## Worked example

### Hypothetical input transaction payload
```json
{
  "transaction_id": "tx_99812401",
  "account_id": "acct_5521",
  "amount_usd": 2450.00,
  "merchant_name": "GLOBAL TECH VENDOR LLC",
  "merchant_category": "electronics",
  "user_velocity_1h": 4,
  "device_fingerprint_match": false,
  "memo": "urgent server hardware purchase expedite shipping"
}
```

### Step-by-step calculation trace
1. **Feature Extraction:** 
   - Tabular features: `amount_usd = 2450.00`, `user_velocity_1h = 4`, `device_fingerprint_match = 0`.
   - Text embedding of memo: 128-dim vector capturing urgency and hardware intent.
2. **Model Scoring:**
   - GBDT model evaluates splits and outputs calibrated raw probability: $p = 0.64$.
3. **Threshold Application:**
   - Given optimized thresholds $T_{\text{low}} = 0.12$ and $T_{\text{high}} = 0.78$:
   - Since $0.12 \le 0.64 \le 0.78$, the transaction falls into the **Uncertainty Band**.
4. **Action Outcome:**
   - The transaction is routed to the asynchronous LLM Forensic Agent for quick validation against user chat history, while a temporary authorization hold is placed.

---

## Evaluation plan and success metrics

### Offline evaluation metrics
- **PR-AUC (Area Under Precision-Recall Curve):** Primary metric for imbalanced classification; less misleading than ROC-AUC when negatives vastly outnumber positives.
- **Expected Cost Savings ($S$):**
  $$S = \sum (\text{Baseline Cost} - \text{Proposed Cost})$$
- **Calibration Error (Expected Calibration Error - ECE):** Measures alignment between predicted probabilities and empirical accuracy across probability bins.

### Online evaluation metrics
- **False Positive Rate (FPR):** $\frac{\text{FP}}{\text{FP} + \text{TN}}$, targeted to drop below $0.5\%$.
- **Fraud Capture Rate (Recall):** $\frac{\text{TP}}{\text{TP} + \text{FN}}$, targeted to remain $\ge 92\%$.
- **End-to-End Latency:** p99 authorization response time $\le 85\text{ ms}$.

### AI Scientist experimental rigor
- **Controls:** Maintain a holdout random sample ($2\%$ of traffic) scored exclusively by the legacy rule engine to measure true uplift without selection bias.
- **Ablation Studies:** Compare models with tabular features only vs. tabular + text embeddings to isolate the exact value contribution of unstructured metadata.

---

## Deployment, monitoring, and safety

- **Privacy & Security:** Encrypt all Personally Identifiable Information (PII) in transit (TLS 1.3) and at rest (AES-256). Strip unmasked card numbers before logging feature vectors.
- **Observability:** Monitor prediction distribution drift using Population Stability Index (PSI) and Wasserstein distance on daily scoring batches. Alert engineering if PSI $> 0.25$.
- **Safety & Fallback:** If the primary ML scoring service experiences a timeout ($> 50\text{ ms}$) or crash, gracefully fall back to a safe legacy rule set to prevent merchant downtime.
- **Human Escalation:** Maintain a continuous feedback loop where fraud analyst decisions update feature stores and label pipelines for weekly model retraining.

---

## Trade-offs and failure modes

- **Label Delay Failure Mode:** Chargebacks arrive 30–90 days later. Models trained on recent unconfirmed data suffer from delayed-label bias (false negatives masquerading as true negatives). *Mitigation:* Apply importance weighting or survival analysis weighting to account for unobserved future chargebacks.
- **Adversarial Drift:** Fraudsters rapidly mutate behavior once they detect scoring boundaries. *Mitigation:* Implement automated weekly retraining pipelines and monitor feature importance shifts.
- **Latency vs. Complexity Trade-off:** Adding complex embedding lookups and LLM calls increases scoring latency. *Mitigation:* Restrict complex models to asynchronous review paths; keep synchronous paths strictly to optimized GBDTs.

---

## 90-second interview answer

*"To solve the extreme class imbalance and high false-positive rate in AeroSpend's fraud detection system, I would deploy a hybrid ML architecture anchored by a gradient-boosted decision tree scoring tabular behaviors and lightweight text embeddings, paired with cost-sensitive threshold optimization.* 

*Instead of using an uncalibrated 0.5 threshold, I would formulate a cost matrix accounting for fraud losses, operational review costs, and customer churn from false declines, and sweep the threshold to minimize total expected business cost. For unstructured signals like merchant memos, I'd use a fast transformer encoder rather than a heavy LLM to preserve our sub-85ms latency SLA. Finally, I'd implement shadow-mode validation, monitor drift using Population Stability Index, and route ambiguous mid-tier risk scores to an asynchronous review queue with human-in-the-loop oversight. This balances robust fraud capture with a superior customer experience."*

---

## Likely follow-up questions and answer outlines

1. **Interviewer:** *"How do you handle the 30-to-90 day label lag when retraining your fraud model?"*
   - **Answer Outline:** Discuss right-censored data handling, assigning partial observation weights, or using semi-supervised learning techniques that treat unconfirmed recent transactions as unlabelled rather than definitive negatives.
2. **Interviewer:** *"What happens if your feature store goes down during peak traffic?"*
   - **Answer Outline:** Explain graceful degradation strategies, such as falling back to cached default user profiles, historical sliding averages, or a minimal rule-based circuit breaker to keep authorization processing functional.
3. **Interviewer:** *"Why not just use an LLM for every authorization decision to capture all contextual nuance?"*
   - **Answer Outline:** Address latency and cost constraints. At 1,200 TPS, generative LLMs introduce hundreds of milliseconds of latency and prohibitive inference costs, violating strict payment processing SLAs. Reserve LLMs for asynchronous forensic reviews.

---

## Study checklist

- [ ] Master math formulations for PR-AUC, ROC-AUC, and cost-benefit utility curves.
- [ ] Practice coding custom loss functions and cost-sensitive threshold sweeps in Python (Scikit-Learn / NumPy).
- [ ] Understand GBDT hyperparameter tuning trade-offs (depth, subsampling, regularization).
- [ ] Review strategies for handling delayed feedback loops and concept drift in streaming data.
- [ ] Study low-latency system design patterns (feature stores, caching, asynchronous worker queues).

***

*Note: The business scenario, company name ("AeroSpend"), and all sample data, metrics, and results presented in this guide are entirely fictional and designed solely for technical interview practice. They do not represent verified performance outcomes from any real-world enterprise.*
