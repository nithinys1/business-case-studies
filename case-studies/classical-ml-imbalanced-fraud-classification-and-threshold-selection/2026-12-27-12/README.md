# AI-Generated Daily Case Study: Classical ML: imbalanced fraud classification and threshold selection

**Practice date:** 2026-12-27  
**Run slot:** 12:00 India Standard Time  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Role focus and learning goals

This guide prepares candidates for **ML Engineer**, **AI Scientist**, and **NLP/Fraud Engineer** technical interviews focusing on tabular-text hybrid classification, severe class imbalance, and cost-sensitive threshold selection. 

By completing this guide, you will learn to:
1. Diagnose extreme class imbalance (e.g., $0.05\%$ positive cases) and high-cardinality categorical data drift.
2. Structure a hybrid AI architecture that combines structured transactional data with unstructured user behaviour logs via Large Language Models (LLMs) or compact neural encoders.
3. Formulate cost-sensitive classification thresholds using business utility matrices rather than arbitrary $0.5$ defaults.
4. Establish robust offline validation loops to prevent data leakage and online monitoring for concept drift.

---

## Interview scenario

* **Business context:** *Hypothetical* global peer-to-peer digital marketplace handling millions of daily transactions.
* **User:** Risk Operations Analysts who review flagged accounts and end-users attempting fraudulent escrow withdrawals.
* **Symptom:** The current risk scoring engine generates an unsustainable volume of false positives ($4.2\%$ false positive rate), exhausting manual review capacity, while letting sophisticated account-takeover (ATO) fraud slip through ($1.1\%$ false negative rate on high-value items).
* **Impact:** Operational losses from successful fraud total millions *hypothetically* per quarter, while legitimate users experience review friction, driving up cart abandonment.
* **Precise problem to solve:** Build a predictive fraud classifier and threshold selection framework that optimizes human-in-the-loop review capacity under a constrained operational budget, incorporating both tabular transactional metadata and unstructured conversational chat logs between buyers and sellers.

---

## Problem diagnosis and root cause

### Root-cause hypotheses
1. **Severe class imbalance and probability calibration decay:** Standard gradient boosted trees optimize cross-entropy loss, yielding distorted probability outputs under extreme class imbalance ($1:2000$ positive-to-negative ratio).
2. **Feature sparsity in unstructured text:** Important signals of coercion or social engineering reside in chat logs, but legacy models rely solely on sparse tabular rules, missing semantic intent.
3. **Misaligned decision thresholds:** Operating at a fixed probability threshold of $0.5$ or tuning blindly for Area Under the Precision-Recall Curve (PR-AUC) ignores the asymmetric cost of False Positives (analyst review time + user friction) versus False Negatives (financial loss + chargeback penalties).

### Evidence to confirm or reject hypotheses
* **Hypothesis 1:** Inspect reliability diagrams (calibration curves) of the current model. If the predicted probability of $0.8$ actually contains a $50\%$ true fraud rate, calibration has failed.
* **Hypothesis 2:** Perform an ablation study adding TF-IDF or transformer-based embeddings of chat transcripts to tabular features. If validation PR-AUC increases significantly, unstructured data contains unexploited signal.
* **Hypothesis 3:** Plot financial loss curves against threshold values using historical cost matrices. If minimum cost occurs at a threshold of $0.012$ rather than $0.5$, threshold misalignment is confirmed.

---

## Requirements, constraints, and assumptions

* **Latency constraints:** Scoring must complete within $150\text{ ms}$ p95 for real-time checkout gating.
* **Throughput:** Handle $5,000$ requests per second peak traffic.
* **Operational constraints:** Human review teams can process a maximum of $500$ cases per day globally.
* **Privacy/Regulatory constraints:** Chat transcripts contain Personally Identifiable Information (PII) and financial identifiers that must be masked before third-party API processing or persistent logging.
* **Hypothetical metrics targets:** Achieve a $30\%$ reduction in false positives at constant recall, or minimize total monetary loss (fraud losses + review operational costs).

---

## Assumptions, limits, and facts to verify

* *Candidate must verify the following items from primary internal engineering and legal documentation before production deployment:*
  * **Model Licensing & Compliance:** Confirm whether internal policies permit commercial LLM APIs for PII processing, or if self-hosted open-weights models are mandatory.
  * **API Rate Limits & SLAs:** Verify throughput guarantees and latency SLAs of embedding and LLM inference providers.
  * **Data Retention Policies:** Check regional compliance limits (e.g., GDPR, CCPA) regarding storage of chat logs and model inference logs containing transaction metadata.
  * **Cost Structures:** Validate infrastructure compute budgets (GPU instance pricing vs. API token costs) for real-time inference pipelines.

---

## Clarifying questions to ask

1. *"What is the exact cost breakdown for a False Positive (analyst review time + user drop-off cost) versus a False Negative (average fraud chargeback amount + penalty fees)?"*
2. *"Can we introduce an asynchronous processing tier for deeper chat analysis, or must all signals be computed synchronously within the $150\text{ ms}$ checkout window?"*
3. *"What is the current historical volume of labeled fraud data, and how do we handle concept drift caused by shifting fraud syndicates?"*
4. *"Are there regulatory requirements to provide explainable reasons (e.g., Adverse Action notices) for blocked transactions?"*

---

## Problem framing: ML, GenAI, or hybrid?

* **Conventional ML Approach:** Train a Gradient Boosted Decision Tree (GBDT) (e.g., XGBoost, LightGBM) on tabular metadata (transaction amount, device fingerprint, historical velocity). 
  * *Pros:* Extremely fast inference ($\text{< 10 ms}$), native handling of missing values, highly interpretable via SHAP (Shapley Additive exPlanations).
  * *Cons:* Ignores unstructured semantic text signals in user chats and support tickets.
* **GenAI / LLM Approach:** Use a large language model or instruction-tuned model to read the entire chat transcript and transaction history, outputting a fraud score and reasoning.
  * *Pros:* Captures complex social engineering patterns and nuances in human language.
  * *Cons:* High latency ($>500\text{ ms}$), expensive per-token inference costs, non-deterministic outputs, and vulnerability to prompt injection.
* **Hybrid Approach (Recommended):** Extract dense text embeddings or use a lightweight transformer encoder to convert chat transcripts into low-dimensional semantic vectors, then concatenate these vectors with tabular features as inputs to a gradient-boosted tree or a shallow neural network.
  * *Pros:* Balances semantic text understanding with fast tabular inference, maintains strict latency SLAs, and optimizes cost.

---

## Recommended solution and architecture

### Architecture overview
The system uses a two-stage hybrid pipeline:
1. **Synchronous Fast Path ($\text{< 100 ms}$):** Tabular features and precomputed user profiles are scored by a GBDT model. Unstructured chat logs are processed asynchronously or via a lightweight, distilled transformer encoder that generates fixed-size embedding vectors appended to the tabular feature store.
2. **Decision & Threshold Engine:** Computes expected utility based on a business cost matrix to assign transactions to three states: **Auto-Approve**, **Manual Review**, or **Auto-Decline**.

### Text architecture / data-flow diagram

```
[User Checkout / Chat Event] 
         │
         ├──> [Tabular Feature Store] ──────┐
         │                                  ▼
         └──> [Text PII Masking Service] ──> [Distilled Text Encoder] ──> [Concat Layer] ──> [GBDT Classifier] ──> [Cost-Sensitive Thresholding] ──> [Action: Approve / Review / Decline]
```

### Trace of one request end-to-end
1. **Ingestion:** A user initiates a high-value purchase and sends a chat message to the seller: *"Can you ship to this alternate address immediately via wire transfer?"*
2. **Preprocessing:** PII masking redacts names and phone numbers. The text encoder generates a 128-dimensional semantic embedding vector.
3. **Feature Assembly:** The 128-dimensional embedding is concatenated with 45 tabular features (device age, transaction velocity, geolocation match).
4. **Scoring:** The GBDT model outputs a raw fraud probability of $p = 0.74$.
5. **Threshold Application:** Using the cost matrix, the system determines that $0.74$ exceeds the high-risk threshold, routing the transaction to manual review with a highlighted chat snippet explaining the social engineering risk.

---

## Why these tools and techniques?

* **Gradient Boosted Decision Trees (GBDT):** 
  * *What it does:* Builds an ensemble of decision trees sequentially, correcting residual errors.
  * *Why it fits:* Superior performance on tabular data with mixed datatypes, fast inference times, robust to outliers.
  * *Costs/Risks:* Can overfit if unregularized; does not extrapolate well to unseen categorical values.
  * *Simpler alternative:* Logistic Regression (fails on non-linear interactions).
* **Distilled Transformer Encoders (e.g., MiniLM):**
  * *What it does:* Smaller neural networks trained via knowledge distillation to mimic larger models while reducing parameter counts.
  * *Why it fits:* Generates semantic text embeddings within strict latency budgets.
  * *Costs/Risks:* Requires GPU/CPU hosting infrastructure; lower capacity than frontier LLMs.
  * *Simpler alternative:* TF-IDF with CountVectorizer (loses semantic context like synonyms and phrasing).
* **Cost-Sensitive Thresholding:**
  * *What it does:* Optimizes decision thresholds using a utility or cost matrix rather than maximizing statistical metrics like F1-score.
  * *Why it fits:* Aligns machine learning outputs directly with business revenue and operational expenses.
  * *Costs/Risks:* Requires accurate historical estimates of fraud loss and review costs.
  * *Simpler alternative:* Fixed $0.5$ probability threshold (suboptimal for imbalanced data).

---

## Step-by-step implementation

1. **Data Preparation & Leakage Prevention:**
   * Split data strictly by time (chronological train/validation/test splits) to prevent look-ahead bias.
   * Handle extreme class imbalance using undersampling of the majority class combined with class weighting in the loss function, avoiding synthetic oversampling (SMOTE) leakage risks.
2. **Baseline Model:**
   * Train a baseline Logistic Regression model and a standard GBDT model using only tabular features. Measure PR-AUC and Brier score.
3. **Hybrid Feature Engineering:**
   * Pass masked chat transcripts through a distilled transformer to extract dense embeddings. Apply Principal Component Analysis (PCA) or dimensionality reduction if needed to prevent feature dominance.
4. **Model Training & Hyperparameter Tuning:**
   * Train the hybrid GBDT model. Optimize hyperparameters (learning rate, tree depth, subsample ratio) using Bayesian optimization targeting PR-AUC on the validation set.
5. **Threshold Optimization:**
   * Define the cost matrix: $C(\text{FP}) = \text{cost of analyst review} + \text{user friction loss}$; $C(\text{FN}) = \text{average chargeback amount}$.
   * Sweep decision thresholds from $0.0$ to $1.0$ on the validation set to find the threshold $\tau^*$ that minimizes expected total cost.
6. **Rollout & Shadow Mode:**
   * Deploy the model in shadow mode for two weeks to log predictions against human reviewer actions without blocking live transactions.

---

## Worked example

* *Hypothetical scenario inputs:*
  * Total daily transactions: $100,000$
  * True fraud rate: $0.1\%$ ($100$ fraudulent transactions per day)
  * Cost of a False Positive ($C_{\text{FP}}$): $\$10$ (analyst review time + user friction)
  * Cost of a False Negative ($C_{\text{FN}}$): $\$500$ (average fraud chargeback loss)
* *Model outputs for a single candidate threshold $\tau = 0.05$:*
  * True Positives (TP): $90$
  * False Negatives (FN): $10$
  * False Positives (FP): $900$ (out of $99,900$ legitimate transactions)
  * True Negatives (TN): $99,000$
* *Cost Calculation:*
  $$\text{Total Cost} = (\text{FP} \times C_{\text{FP}}) + (\text{FN} \times C_{\text{FN}})$$
  $$\text{Total Cost} = (900 \times \$10) + (10 \times \$500) = \$9,000 + \$5,000 = \$14,000$$
* *Comparison:* At a default threshold of $\tau = 0.5$, suppose TP = $40$, FN = $60$, FP = $10$, TN = $99,890$.
  $$\text{Total Cost} = (10 \times \$10) + (60 \times \$500) = \$100 + \$30,000 = \$30,100$$
* *Conclusion:* The cost-optimized threshold ($\tau = 0.05$) reduces total operational and loss expenses from $\$30,100$ to $\$14,000$ per day, despite a higher false positive volume, because the cost of missed fraud heavily outweighs review friction.

---

## Evaluation plan and success metrics

* **Offline Metrics:**
  * **PR-AUC (Precision-Recall Area Under Curve):** Primary metric for imbalanced classification. Unlike ROC-AUC, PR-AUC is sensitive to the positive class and does not inflate performance due to massive true negatives.
  * **Expected Cost Savings ($ECS$):** Evaluates models based on the financial utility matrix.
  * **Brier Score:** Measures probabilistic calibration; lower values indicate more reliable probability outputs.
* **Online Metrics:**
  * **Fraud Chargeback Rate:** Percentage of approved transactions resulting in fraudulent chargebacks over a 30-day window.
  * **Analyst Review Workload:** Daily volume of flagged transactions routed to human queues.
  * **False Positive Rate (FPR) on Legitimate Traffic:** Measured via post-review feedback loops.
* **Data Leakage Prevention:** Ensure all feature transformations (e.g., text vectorization, scaling) are fit strictly within cross-validation folds or training splits.

---

## Deployment, monitoring, and safety

* **Privacy & Security:** PII masking services execute in an isolated container prior to feature generation. Logs retain hashed user identifiers only.
* **Observability:** Monitor prediction distribution drift using Population Stability Index (PSI) on model output scores and feature drift on key tabular variables (e.g., transaction amounts).
* **Latency & Cost:** Enforce a timeout wrapper ($\text{100 ms}$) around the text embedding service; fall back to tabular-only scoring if the text service degrades.
* **Human Escalation:** Transactions scoring above an upper escalation threshold are automatically routed to senior risk analysts with explainability dashboards powered by feature attribution scores.

---

## Trade-offs and failure modes

* **Trade-off:** Lowering the decision threshold to catch more fraud increases manual review operational costs and creates user friction.
* **Failure Mode 1 (Concept Drift):** Fraud syndicates rapidly alter their chat phrasing and transaction patterns. 
  * *Mitigation:* Implement weekly model retraining pipelines and automated drift alerts on embedding distributions.
* **Failure Mode 2 (Adversarial Prompt/Text Evasion):** Fraudsters use obfuscated spelling, emojis, or coded language to bypass text classifiers.
  * *Mitigation:* Train robust encoders on augmented text datasets containing known fraud slang and typographical variations.

---

## 90-second interview answer

*"To tackle extreme fraud imbalance and incorporate unstructured chat signals while meeting strict latency constraints, I propose a hybrid architecture combining tabular metadata with distilled text embeddings routed into a gradient-boosted decision tree. Rather than relying on default statistical thresholds like $0.5$, I formulate decision thresholds using a business cost matrix that balances analyst review expenses against chargeback losses. Offline, I evaluate performance using PR-AUC and expected cost savings to prevent class-imbalance distortion, while enforcing strict time-based splits to avoid data leakage. In production, the system runs with a synchronous fast path under $100\text{ ms}$, backed by automated PSI monitoring for concept drift and a fallback mechanism to ensure high availability."*

---

## Likely follow-up questions and answer outlines

1. **Interviewer:** *"Why use GBDTs over a deep neural network for this hybrid setup?"*
   * **Answer Outline:** Tabular data with mixed scales and missing values is handled natively and efficiently by GBDTs. Neural networks require extensive normalization and tuning on tabular data and often underperform GBDTs unless tabular feature interactions are exceptionally complex. GBDTs also provide faster inference and easier interpretability.
2. **Interviewer:** *"How do you handle concept drift when fraud patterns change overnight?"*
   * **Answer Outline:** Monitor feature and prediction drift continuously using Population Stability Index (PSI). Establish automated retraining pipelines using rolling window data, and maintain a rules-based fallback engine for zero-day attack vectors until models catch up.
3. **Interviewer:** *"What happens if the text embedding microservice experiences a latency spike?"*
   * **Answer Outline:** Implement circuit breakers with a strict timeout ($\text{50 ms}$). If the text service fails or times out, the system gracefully degrades by falling back to the tabular-only GBDT model, ensuring the $150\text{ ms}$ checkout SLA is never breached.

---

## Study checklist

* [ ] Master the mathematical difference between ROC-AUC and PR-AUC under severe class imbalance ($< 0.1\%$ positive class).
* [ ] Practice deriving a cost-sensitive decision threshold from a custom utility/cost matrix.
* [ ] Understand how gradient boosting handles combined dense embeddings and sparse tabular features.
* [ ] Review time-based train/validation splitting strategies to eliminate data leakage.
* [ ] Study model calibration techniques (Platt scaling, isotonic regression) for reliable probability outputs.

---

*Note: The case study, business context, and all sample data, calculations, and results presented in this guide are strictly illustrative interview practice and do not represent verified business outcomes.*
