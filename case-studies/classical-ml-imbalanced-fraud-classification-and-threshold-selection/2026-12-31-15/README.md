# AI-Generated Daily Case Study: Classical ML: imbalanced fraud classification and threshold selection

**Practice date:** 2026-12-31  
**Run slot:** 15:00 India Standard Time  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Role focus and learning goals

This guide is designed for candidates interviewing for ML Engineer, NLP Engineer, AI Scientist, and Hybrid AI/ML roles. The central focus is mastering high-stakes tabular and transactional classification under extreme class imbalance, focusing on financial fraud detection. 

By working through this guide, you will learn to:
* Frame severe imbalance problems correctly using cost-sensitive learning and expected value optimization rather than default accuracy metrics.
* Move beyond default probability thresholds ($p = 0.5$) to mathematically optimal decision thresholds driven by business unit economics.
* Handle streaming data distributions, concept drift, and adversarial evasion without over-relying on synthetic data generation tricks.
* Defend architectural choices between classical gradient-boosted trees, deep tabular networks, and hybrid neuro-symbolic routing systems.
* Articulate trade-offs clearly under strict latency, explainability, and regulatory compliance constraints.

---

## Interview scenario

You are interviewing at **FinGuard Systems**, a fictional B2B payment gateway processing digital transactions for global e-commerce merchants. 

* **Business Context:** FinGuard processes millions of transactions daily. Merchants pay a fee per transaction, but FinGuard absorbs the liability for chargebacks resulting from fraudulent transactions.
* **User/Stakeholder:** The Risk Operations team investigates flagged transactions, while merchants demand low false-positive rates to avoid friction and cart abandonment.
* **Symptom:** Fraud patterns have shifted rapidly over the past quarter. Chargeback losses have increased by 35%, while the Risk Operations team is drowning in a backlog of manual reviews due to a high false-positive rate.
* **Precise Problem to Solve:** Build an automated fraud classification and dynamic threshold-selection pipeline that minimizes total financial loss (combining fraud chargebacks, investigation operational costs, and lost revenue from false rejections) under strict real-time latency budgets.

---

## Problem diagnosis and root cause

When fraud losses spike and manual review queues overflow, candidates must investigate several root-cause hypotheses systematically.

### Root-cause hypotheses and evidence
1. **Hypothesis: Concept Drift.** Fraud rings have altered their behaviors (e.g., changing ticket sizes, device fingerprint patterns, or geographic spoofing). 
   * *Evidence to Confirm:* Monitor the Population Stability Index (PSI) and Wasserstein distance on key features over rolling 7-day windows. A PSI $> 0.25$ confirms significant distribution shift.
2. **Hypothesis: Suboptimal Decision Threshold.** The system uses a static classification threshold ($p = 0.5$) set during initial deployment, which ignores changes in fraud prevalence (prior probability shift) and changing manual review operational costs.
   * *Evidence to Confirm:* Plot the Precision-Recall curve and Cost-Expectation curve. If the current threshold sits far from the point of minimum expected cost, threshold misalignment is the primary driver of financial loss.
3. **Hypothesis: Feature Degradation or Latency Mismatch.** Real-time features (e.g., velocity checks over the last 10 minutes) are failing silently or arriving late, causing the model to score transactions using stale metadata.
   * *Evidence to Confirm:* Audit logging showing missingness rates on streaming features and feature-store retrieval latency percentiles.

---

## Requirements, constraints, and assumptions

* **Latency Constraint:** The model inference and scoring pipeline must complete within $\le 50\text{ ms}$ p99 to avoid delaying checkout page rendering.
* **Throughput:** Peak load of 5,000 transactions per second (TPS).
* **Regulatory/Compliance:** Explanations must be available for any declined transaction to satisfy merchant dispute requirements (Fair Credit Reporting Act / regional equivalents principles).
* **Imbalance Ratio:** The positive class (fraud) represents approximately $0.1\%$ of total transaction volume.
* **Hypothetical Business Costs:**
  * Average fraud loss per missed fraudulent transaction ($C_{\text{FN}}$): $\$250$ (chargeback plus administrative penalties).
  * Cost of manual review per flagged transaction ($C_{\text{FP\_review}}$): $\$15$ (analyst time).
  * Average margin lost on a false positive rejection ($C_{\text{FP\_lost\_revenue}}$): $\$10$ (lost merchant fee).

---

## Assumptions, limits, and facts to verify

* **Product & Model Claims:** Standard Gradient Boosted Decision Trees (GBDTs) handle tabular sparse features efficiently, but candidates must verify whether distributed training frameworks (e.g., XGBoost, LightGBM) support GPU acceleration under production streaming constraints.
* **Privacy & Data Governance:** Transactions contain Personally Identifiable Information (PII) and payment card data governed by PCI-DSS. *Verify* whether feature engineering pipelines mask or tokenize cardholder data before logging features to disk.
* **Latency Limits:** Network hop latency between the API gateway and the feature store must be factored into the $50\text{ ms}$ budget. *Verify* local cache hit ratios for user-profile aggregations.

---

## Clarifying questions to ask

Before jumping into a solution, a strong candidate asks targeted questions:
1. *"What is our current true positive rate and false positive rate at the default threshold, and what are the exact hard costs associated with a false negative versus a false positive?"*
2. *"Are we permitted to use sequential features (e.g., transaction sequences over the last hour per user), or are we constrained to single-transaction tabular features?"*
3. *"Do we have access to unlabelled streaming data for semi-supervised learning or domain adaptation, or are we restricted to offline supervised batch training?"*
4. *"What is the acceptable SLA for updating our decision threshold as fraud patterns shift?"*

---

## Problem framing: ML, GenAI, or hybrid?

* **Conventional ML Approach:** Train a Gradient Boosted Decision Tree (e.g., LightGBM) on engineered tabular features, behavioral aggregates, and device metadata, coupled with a cost-sensitive decision threshold optimization layer.
* **GenAI / LLM Approach:** Using a large language model or text embedding model to evaluate raw unstructured JSON payloads or user chat histories during checkout. 
* **Hybrid Approach:** Use a conventional GBDT as the primary real-time binary classifier for sub-millisecond scoring, routing edge-case ambiguous transactions (or complex behavioral text logs) to a lightweight transformer or retrieval-augmented validator.

### Why the recommended formulation fits
**Conventional ML (GBDT) + Cost-Sensitive Thresholding** is the correct primary formulation. Fraud classification is tabular, structured, high-frequency, and subject to strict millisecond latency budgets. Large Language Models introduce prohibitive latency (hundreds of milliseconds) and cost at 5,000 TPS, while failing to outperform tuned GBDTs on structured transactional tables. A hybrid touch is useful only for parsing merchant-provided unstructured notes, but the core scoring engine must remain a fast probabilistic classifier.

---

## Recommended solution and architecture

The system uses an asynchronous feature store combined with a distributed GBDT serving engine and a dynamic threshold optimization service.

### Text architecture and data-flow diagram

```
[ Checkout Event ] 
       │
       ▼
[ API Gateway / Load Balancer ] (p99 < 50ms budget)
       │
       ├──► 1. Fetch Real-time Features (Redis Feature Store)
       │
       ├──► 2. Score Transaction (LightGBM C++ Inference Engine) 
       │         │
       │         ▼ (Returns raw probability p)
       │
       ├──► 3. Apply Dynamic Threshold Service (Lookup optimal threshold θ*)
       │         │
       │         ▼ 
       │    [ p ≥ θ* ? ] ──(Yes)──► [ Route to Manual Review Queue / Decline ]
       │         │
       │        (No)
       │         ▼
       └──► [ Approve Transaction ]
```

### End-to-end request trace
1. A user submits a credit card payment at a merchant checkout page.
2. The API gateway captures the payload and requests real-time features (e.g., number of failed attempts in the last 10 minutes) from a low-latency Redis feature store.
3. The feature vector is passed to the LightGBM scoring service, which outputs a fraud probability score $p \in [0, 1]$ in $4\text{ ms}$.
4. The Dynamic Threshold Service fetches the current operating threshold $\theta^*$ (recomputed hourly based on prevailing fraud rates and cost matrices) and compares $p \ge \theta^*$.
5. If true, the transaction is routed to a manual review queue or declined; if false, it is instantly approved. Asynchronous events are logged to a data lake for offline model retraining.

---

## Why these tools and techniques?

* **Gradient Boosted Decision Trees (LightGBM / XGBoost):** 
  * *What it does:* Builds an ensemble of decision trees sequentially, optimizing loss gradients.
  * *Why it fits:* State-of-the-art performance on tabular, heterogeneous data with missing values; highly optimized C++ inference meets the $< 50\text{ ms}$ SLA.
  * *Costs/Risks:* Prone to overfitting on noisy labels; requires careful regularization and handling of concept drift.
  * *Simpler Alternative:* Logistic Regression. (Too simple; fails to capture non-linear feature interactions like high amounts combined with specific device mismatches).
* **Cost-Sensitive Threshold Optimization:**
  * *What it does:* Replaces the default $0.5$ classification threshold with a threshold that minimizes expected financial loss.
  * *Why it fits:* Directly aligns model output with business utility rather than generic statistical metrics like accuracy.
  * *Costs/Risks:* Requires stable estimates of cost parameters and class priors; if costs shift unannounced, threshold becomes suboptimal.
* **Feature Store (Redis):**
  * *What it does:* Centralizes feature definitions and provides low-latency online serving alongside offline batch storage.
  * *Why it fits:* Ensures training-serving parity and meets online latency requirements.
  * *Costs/Risks:* Operational overhead and infrastructure cost.

---

## Step-by-step implementation

1. **Data Preparation & Validation:** Ingest historical transaction logs, join with chargeback labels (delayed by up to 90 days), and handle right-censored data (unresolved recent transactions).
2. **Feature Engineering:** Build rolling window aggregates (e.g., velocity of transactions per user ID, device fingerprint matches, IP geolocation distance deltas).
3. **Baseline Model:** Train a logistic regression model with L1 regularization using balanced class weights to establish a performance floor.
4. **Iterative Model Development:** Train a LightGBM classifier. Apply scale-pos-weight or focal loss to handle the $0.1\%$ positive imbalance ratio.
5. **Threshold Optimization Formulation:** Define the expected cost function per transaction:
   $$\mathbb{E}[\text{Cost}(\theta)] = P(\text{Fraud}) \cdot [ \cdot C_{\text{FN}} + (1 - \text{TPR}(\theta)) \cdot C_{\text{FN}} ] + P(\text{Legit}) \cdot \text{FPR}(\theta) \cdot (C_{\text{FP\_review}} + C_{\text{FP\_lost\_revenue}})$$
   Compute $\theta^* = \arg\min_{\theta} \mathbb{E}[\text{Cost}(\theta)]$ over a validation set.
6. **Failure Handling:** Implement fallbacks. If the ML scoring service times out (> 40 ms), default to a rule-based deterministic fallback engine (e.g., block transactions from sanctioned countries or exceeding absolute velocity limits).
7. **Rollout Strategy:** Shadow deployment for 1 week, followed by canary rollout (10% traffic) with automated rollback triggers if error rates spike.

---

## Worked example

Let us work through a hypothetical batch of 4 transactions scored by our model, evaluating how dynamic threshold selection alters financial outcomes compared to a default threshold.

* **Hypothetical Costs:** $C_{\text{FN}} = \$250$, $C_{\text{FP\_review}} = \$15$, $C_{\text{FP\_lost\_revenue}} = \$10$ (Total False Positive cost $C_{\text{FP}} = \$25$).
* **Optimal Threshold ($\theta^*$):** Determined via cost curve optimization to be $\theta^* = 0.35$ (whereas default is $0.50$).

### Transaction Evaluation Table

| Tx ID | True Label ($y$) | Model Prob ($p$) | Decision at Default ($\theta=0.50$) | Outcome at $\theta=0.50$ | Cost at Default | Decision at Optimal ($\theta=0.35$) | Outcome at $\theta=0.35$ | Cost at Optimal |
|---|---|---|---|---|---|---|---|---|
| T1 | 1 (Fraud) | 0.82 | Decline | True Positive | $\$0$ | Decline | True Positive | $\$0$ |
| T2 | 0 (Legit) | 0.42 | Approve | True Negative | $\$0$ | Decline | False Positive | $\$25$ |
| T3 | 1 (Fraud) | 0.28 | Approve | False Negative | $\$250$ | Decline | True Positive | $\$0$ |
| T4 | 0 (Legit) | 0.12 | Approve | True Negative | $\$0$ | Approve | True Negative | $\$0$ |

### Financial Impact Calculation
* **Total Cost at Default ($\theta = 0.50$):** 
  * 1 False Negative $\times \$250 = \$250$.
  * 0 False Positives $= \$0$.
  * **Total Loss = $\$250$**
* **Total Cost at Optimal Threshold ($\theta = 0.35$):** 
  * 0 False Negatives (T3 caught!) $= \$0$.
  * 1 False Positive (T2 incorrectly flagged) $\times \$25 = \$25$.
  * **Total Loss = $\$25$**

By lowering the threshold to account for the high cost of missed fraud ($\$250$) versus review/friction ($\$25$), we successfully prevent a costly chargeback at the expense of a much cheaper false positive review.

---

## Evaluation plan and success metrics

* **Offline Metrics:**
  * **Area Under the Precision-Recall Curve (PR-AUC):** Preferred over ROC-AUC for extreme class imbalance ($0.1\%$) because ROC-AUC can be overly optimistic when the negative class is massive.
  * **Expected Financial Cost per 10,000 Transactions:** The primary business alignment metric.
* **Online Metrics:**
  * **Net Fraud Loss Rate:** Total chargeback dollars divided by total transaction volume.
  * **Analyst Precision:** True fraud confirmed by analysts divided by total flagged transactions sent to manual review.
  * **Inference Latency:** p95 and p99 latency of the scoring endpoint.
* **Preventing Leakage:** Ensure rolling behavioral features are computed strictly using past data points relative to the transaction timestamp (`timestamp < event_time`). Never use future-looking aggregates.

---

## Deployment, monitoring, and safety

* **Privacy & Security:** Tokenize credit card primary account numbers (PAN) before feature extraction. Ensure compliance with data minimization principles.
* **Observability:** Track feature distribution drift using Population Stability Index (PSI) computed daily. Alert engineers if input feature distributions diverge significantly from training baselines.
* **Human Escalation:** Transactions with confidence scores in an ambiguity band ($0.20 \le p < \theta^*$) are routed to an expedited human review queue with pre-computed SHAP (SHapley Additive exPlanations) values to assist analysts.
* **Latency Safeguards:** Circuit breakers on the Redis feature store; if cache latency exceeds $15\text{ ms}$, bypass non-critical features and score using baseline attributes.

---

## Trade-offs and failure modes

* **Trade-off: Precision vs. Recall vs. Latency.** Lowering thresholds catches more fraud (higher recall) but increases operational load on human reviewers and degrades merchant conversion rates (lower precision). Increasing model complexity improves accuracy but risks breaching the $50\text{ ms}$ latency SLA.
* **Failure Mode: Adversarial Concept Drift.** Fraud rings rapidly adapt when they notice patterns being blocked. If models retrain too slowly, fraud losses spike.
* **Failure Mode: Feedback Loop Bias.** Transactions that are blocked are never reviewed to see if they were actually fraudulent (unobserved counterfactuals). Mitigation requires stratified random sampling of blocked transactions for mandatory manual review to gather unbiased labels.

---

## 90-second interview answer

"To solve severe fraud classification imbalance and surging chargeback losses at FinGuard, I would avoid default accuracy metrics and static $0.5$ thresholds, which fail under a $0.1\%$ positive class prevalence. 

My approach starts with a robust GBDT model, like LightGBM, trained on rich real-time behavioral aggregates fetched from a low-latency Redis feature store to meet our $50\text{ ms}$ latency budget. Crucially, I would implement a dynamic threshold optimization service that continuously calculates the decision threshold by minimizing expected financial loss—balancing the high cost of a missed chargeback against manual review and lost revenue costs. 

For evaluation, I would prioritize PR-AUC offline and net fraud loss rate online, while safeguarding against data leakage with strict point-in-time feature engineering. Finally, I’d establish drift monitoring via PSI and incorporate random sampling of blocked transactions to combat feedback loop bias."

---

## Likely follow-up questions and answer outlines

1. **Interviewer:** *"What happens if our chargeback labels are delayed by up to 90 days? How do you train models on unconfirmed data?"*
   * **Answer Outline:** Discuss handling right-censored data. We can either train using semi-supervised learning methods treating unlabelled recent transactions as negative with down-weights, use survival analysis framing, or train our models on historical windows older than 90 days while monitoring near-term proxy labels (e.g., customer complaints or internal rule flags) for early warning signals.
2. **Interviewer:** *"How would you explain a declined transaction to a merchant or cardholder to comply with regulatory explainability requirements?"*
   * **Answer Outline:** Integrate tree-explainability libraries (e.g., TreeSHAP) at inference time. For every declined transaction, output the top 3 positive feature contributions (e.g., 'Velocity of card use in past 10 minutes exceeded threshold', 'Device fingerprint mismatch') in human-readable templates without exposing proprietary model weights.
3. **Interviewer:** *"How do you prevent concept drift from degrading model performance over time?"*
   * **Answer Outline:** Implement continuous monitoring of feature distributions using Population Stability Index (PSI). Set up automated pipeline triggers to retrain the GBDT model on sliding windows of recent data weekly, coupled with champion-challenger shadow deployments to validate newly trained models before production promotion.

---

## Study checklist

- [ ] Practice deriving the cost-minimization equation for binary classification thresholds given asymmetrical costs.
- [ ] Review how TreeSHAP computes feature attributions for gradient-boosted trees.
- [ ] Understand the mathematical differences between ROC-AUC and PR-AUC under severe class imbalance.
- [ ] Study point-in-time correct feature engineering techniques to prevent data leakage in streaming systems.
- [ ] Review latency optimization strategies for tabular inference in production environments.

***

*Note: This case study, business context, and all sample data/results are fictional, illustrative interview practice material, not verified business outcomes.*
