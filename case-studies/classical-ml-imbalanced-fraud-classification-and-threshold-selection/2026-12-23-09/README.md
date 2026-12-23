# AI-Generated Daily Case Study: Classical ML: imbalanced fraud classification and threshold selection

**Practice date:** 2026-12-23  
**Run slot:** 09:00 India Standard Time  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Role focus and learning goals

This guide prepares candidates for senior technical interviews targeting **ML Engineer, NLP Engineer, Hybrid AI/ML Engineer, and AI Scientist** roles, with a specialized focus on **classical machine learning, severe class imbalance, high-cost false positives, and optimal decision threshold selection**. 

While modern roles frequently lean toward Generative AI, high-stakes tabular and transactional domains—such as financial fraud detection, credit scoring, and cybersecurity intrusion detection—still rely heavily on robust classical ML pipelines. Mastery of this domain demonstrates a candidate’s ability to reason rigorously about cost-sensitive loss functions, precision-recall trade-offs, calibration, and operational risk mitigation.

**Core Learning Goals:**
1. **Formulate Class Imbalance Properly:** Move beyond default accuracy and ROC-AUC by utilizing PR-AUC, cost-sensitive learning, and business-aligned utility functions.
2. **Master Decision Threshold Selection:** Calculate and optimize classification thresholds based on asymmetric financial costs rather than defaulting to $p=0.5$.
3. **Compare Paradigms Objectively:** Evaluate when a deterministic tabular model beats a complex LLM/hybrid approach for structured transactional data.
4. **Defend Production Decisions:** Articulate trade-offs involving latency, operational overhead, human-in-the-loop (HITL) review capacity, and data drift.

---

## Interview scenario

### Business Context
You are joining the risk engineering team at **AuraPay**, a mid-sized fictional digital wallet provider operating globally. AuraPay processes millions of peer-to-peer (P2P) transfers and merchant checkouts daily.

### User
The end-users are everyday consumers making instant digital payments, as well as Risk Operations Analysts responsible for investigating flagged transactions.

### Symptom
AuraPay’s legacy rule-based fraud detection system generates an overwhelming volume of false positives (legitimate transactions blocked), leading to user churn and customer support bottlenecks. Simultaneously, sophisticated account-takeover (ATO) fraud rings are slipping past static rules, resulting in escalating chargeback losses.

### Impact
Friction on legitimate transactions costs AuraPay millions in lost merchant fees and churned customers. Conversely, unmitigated fraud eats directly into operating margins and triggers regulatory compliance penalties. 

### Precise Problem to Solve
Design, validate, and operationalize a scalable fraud classification pipeline that minimizes total financial loss (combining fraud chargeback costs and false positive investigation/customer friction costs) while handling severe class imbalance ($\sim 0.1\%$ positive class) and providing an adjustable decision mechanism for Risk Operations.

---

## Problem diagnosis and root cause

### Root-Cause Hypotheses
1. **Misaligned Objective Function:** The legacy model or rules were optimized for overall accuracy or high true positive rate without penalizing false positives proportionally to their real-world cost.
2. **Severe Class Imbalance Neglect:** Algorithms trained on $0.1\%$ positive data without proper sampling strategies, cost-sensitive loss weighting, or specialized evaluation metrics tend to collapse toward predicting the majority class.
3. **Feature Staleness and Lack of Behavioral Context:** Static rule engines fail to capture dynamic user behavior, velocity checks, and graph-based entity relationships (e.g., rapid device switching or unusual IP-to-account mappings).
4. **Hardcoded Thresholding ($p = 0.5$):** Using a default probability threshold fails to reflect the asymmetric economic reality where a false negative costs significantly more (or less) than a false positive.

### Evidence to Confirm or Reject Hypotheses
* **Data Audit:** Inspect historical class distributions and feature null rates to confirm class imbalance severity ($\sim 0.1\%$ fraud rate) and missing data patterns.
* **Cost Matrix Analysis:** Interview risk operations leads to quantify the exact dollar value of a chargeback (fraud loss + fees) versus an operational review of a false positive (analyst time + customer friction).
* **Error Analysis on Legacy Predictions:** Pull historical confusion matrices at various thresholds to check whether the model is operating on the wrong part of the Precision-Recall curve.

---

## Requirements, constraints, and assumptions

### Requirements
* **Latency:** Scoring must occur within $<150\text{ ms}$ p95 to support real-time checkout flows.
* **Throughput:** Handle up to 5,000 requests per second (RPS) during peak traffic windows (e.g., holiday shopping).
* **Tuneable Precision/Recall:** Provide an adjustable decision threshold so Risk Operations can dial strictness up or down based on macroeconomic fraud waves or staffing capacity.

### Constraints
* **Imbalance Ratio:** The positive class represents approximately $0.1\%$ of historical records.
* **Regulatory Compliance:** Model decisions must adhere to fair lending and explainability regulations (e.g., providing reason codes for declined transactions).
* **Cold Start:** New users and merchants have sparse historical transaction graphs, requiring robust fallback handling.

### Assumptions (Fictional Scenario Inputs)
* *Hypothetical Cost Matrix:* 
  * True Positive (Fraud caught): Saves $\$250$ average chargeback cost.
  * False Positive (Legitimate block): Costs $\$15$ in customer support overhead and brand friction.
  * False Negative (Fraud missed): Costs $\$250$ chargeback + $\$50$ penalty = $\$300$.
  * True Negative (Legitimate pass): $\$0$.
* *Data Availability:* 90 days of historical transactions with engineered user-profile features, device fingerprints, and geolocation data.

---

## Assumptions, limits, and facts to verify

*Candidates must verify the following categories against current organizational and vendor documentation before citing them in production:*

* **Model Licensing & Infrastructure:** Verify whether internal deployment relies on managed cloud ML inference endpoints or on-premise container clusters (e.g., Kubernetes with Triton Inference Server). Confirm license permissions for open-source gradient boosting libraries or deep learning frameworks.
* **Privacy & Data Governance:** Confirm compliance with regional data privacy frameworks (e.g., GDPR, CCPA) regarding the storage and transmission of Personally Identifiable Information (PII), device fingerprints, and financial telemetry.
* **Latency SLAs:** Verify whether upstream payment gateways enforce strict timeout budgets that restrict feature store lookups or complex model graph traversals.
* **Real-time Feature Store Capabilities:** Verify if the corporate feature store supports sub-50ms point-in-time feature retrieval for sliding-window aggregations (e.g., "number of transactions in the last 10 minutes").

---

## Clarifying questions to ask

An effective candidate should ask high-value questions before diving into solution design:
1. *"What is the current financial cost breakdown for a false positive versus a false negative, and does this ratio fluctuate seasonally?"*
2. *"Are we constrained to real-time synchronous scoring, or can we route ambiguous transactions through an asynchronous review queue?"*
3. *"What regulatory requirements govern our model explainability? Do we need feature attribution (SHAP/LIME) for every declined transaction?"*
4. *"How is data drift currently monitored, and what is the feedback loop window for confirmed fraud labels (chargebacks often take 30-90 days to materialize)?"*

---

## Problem framing: ML, GenAI, or hybrid?

### Paradigm Comparison

| Dimension | Conventional Tabular ML (Gradient Boosting) | LLM / GenAI Approach | Hybrid Approach |
| :--- | :--- | :--- | :--- |
| **Data Modality** | Structured, tabular, numerical, categorical, velocity aggregates. | Unstructured text, customer support chat logs, user notes. | Structured tabular features + unstructured metadata/notes. |
| **Latency & Cost** | Extremely low latency ($<20\text{ ms}$), minimal compute cost. | High latency ($>500\text{ ms}$), high token/compute cost. | Moderate latency; tabular model acts as first-pass filter, LLM handles edge cases. |
| **Imbalance Handling** | Native support via class weights, focal loss, custom objective functions. | Challenging; prompt tuning or fine-tuning required for rare event detection. | Best of both worlds for complex fraud rings involving textual narratives. |
| **Fit for Scenario** | **Optimal.** Core fraud detection operates on high-velocity structured telemetry. | Inappropriate as a primary detector due to latency and cost. | Useful only if merchants include rich textual descriptions in transaction memos. |

### Recommended Formulation
We select a **Conventional Tabular Machine Learning approach** using Gradient Boosted Decision Trees (GBDT) as the primary scorer, coupled with an automated decision threshold optimization framework. GBDTs excel at handling heterogeneous tabular data, missing values, and non-linear interactions inherent in transaction telemetry without incurring prohibitive inference latency.

---

## Recommended solution and architecture

### Text Architecture / Data-Flow Diagram
```
[User Checkout / P2P Transfer]
            │
            ▼
   [API Gateway / Ingestion]
            │
            ├──────────────────────────┐ (Async log)
            ▼                          ▼
   [Real-Time Feature Store]    [Data Lake / S3]
   (Retrieves sliding-window    (Historical logs for
    aggregates, velocity)        retraining & offline eval)
            │
            ▼
   [Inference Engine (GBDT)]
   (Computes fraud probability p)
            │
            ▼
   [Dynamic Threshold Engine]
   (Applies cost-sensitive threshold t*)
            │
      ┌─────┴─────────────────────┐
      │                           │
  (p < t*)                    (p >= t*)
      │                           │
      ▼                           ▼
[Transaction Approved]    [Risk Operations / HITL]
                          (Auto-block or Manual Review)
```

### End-to-End Request Trace
1. **Initiation:** A user initiates a $\$1,200$ international P2P transfer.
2. **Ingestion & Feature Lookup:** The API Gateway captures the request payload and queries the real-time feature store for sliding-window features (e.g., user's transaction count in the past hour, distance from home geolocation, device fingerprint match).
3. **Inference:** The GBDT inference engine scores the feature vector in $12\text{ ms}$, outputting a raw fraud probability score: $p = 0.78$.
4. **Threshold Evaluation:** The dynamic threshold engine checks the current operational threshold ($t^* = 0.65$, optimized for current cost matrices). Since $0.78 \ge 0.65$, the transaction is flagged.
5. **Action:** The transaction is routed to an automated block queue, and an SMS is dispatched to the user for identity verification, while a case is simultaneously opened in the Risk Operations dashboard.

---

## Why these tools and techniques?

* **Gradient Boosted Decision Trees (GBDT):** 
  * *What it does:* Builds an ensemble of shallow decision trees sequentially, where each tree corrects the residual errors of its predecessor.
  * *Why it fits:* Industry standard for tabular data; naturally handles mixed data types and non-linear feature interactions without extensive normalization.
  * *Costs/Risks:* Prone to overfitting if hyperparameters (depth, learning rate) are unchecked; less capable of extrapolating to unseen numerical ranges compared to linear models.
  * *Simpler Alternative:* Logistic Regression (simpler, highly interpretable, but fails to capture complex non-linear feature interactions).
* **Precision-Recall Area Under Curve (PR-AUC):**
  * *What it does:* Measures the trade-off between precision and recall across all possible classification thresholds.
  * *Why it fits:* Unlike ROC-AUC, PR-AUC is uninflated by massive true negative volumes in severely imbalanced datasets ($0.1\%$ positive class).
  * *Costs/Risks:* Requires careful baseline interpretation; a random classifier PR-AUC equals the positive class prior ($0.001$).
* **Cost-Sensitive Threshold Optimization:**
  * *What it does:* Calculates the decision threshold that minimizes total expected business cost rather than maximizing statistical accuracy.
  * *Why it fits:* Aligns machine learning outputs directly with business P&L constraints.
  * *Costs/Risks:* Sensitive to shifting economic assumptions (e.g., if chargeback costs or penalty fees change, the threshold must be re-optimized).

---

## Step-by-step implementation

1. **Data Preparation & Temporal Splitting:**
   * Split historical data strictly by time (e.g., Train on months 1–6, Validation on month 7, Test on month 8) to prevent data leakage from future financial trends.
   * Handle missing values natively within the GBDT framework.
2. **Feature Engineering:**
   * Construct velocity features (e.g., amount sum in last 10m, 1h, 24h).
   * Calculate behavioral ratios (e.g., current transaction amount divided by user's 30-day average transaction amount).
3. **Baseline Model Training:**
   * Train a default GBDT model with class weight balancing (`scale_pos_weight = 999` based on the $0.1\%$ prior) using standard hyperparameters.
4. **Advanced Optimization & Calibration:**
   * Apply Platt Scaling or Isotonic Regression to calibrate raw tree outputs into true probabilities.
   * Generate the Precision-Recall curve on the validation set.
5. **Threshold Derivation:**
   * Compute expected cost across a grid of thresholds $t \in [0, 1]$ using the business cost matrix. Select $t^*$ that minimizes total expected cost.
6. **Robustness Testing & Rollout:**
   * Run shadow deployments to monitor latency and agreement rates before ramping up traffic to live enforcement.

---

## Worked example

### Problem Setup
Consider a validation batch of **10,000 transactions**, containing **10 actual fraud cases** (positive class, $0.1\%$). 

### Cost Matrix
* Cost of False Positive ($C_{FP}$) = $\$15$
* Cost of False Negative ($C_{FN}$) = $\$300$
* Cost of True Positive ($C_{TP}$) = $-\$250$ (Savings)
* Cost of True Negative ($C_{TN}$) = $\$0$

### Evaluating Two Thresholds
* **Threshold A ($t = 0.50$):**
  * True Positives ($TP$) = $7$
  * False Positives ($FP$) = $30$
  * False Negatives ($FN$) = $3$
  * True Negatives ($TN$) = $9,960$
  * *Total Cost Calculation:* 
    $$\text{Cost}_A = (FP \times C_{FP}) + (FN \times C_{FN}) - (TP \times C_{TP})$$
    $$\text{Cost}_A = (30 \times 15) + (3 \times 300) - (7 \times 250) = 450 + 900 - 1750 = -\$400 \text{ (Net Savings)}$$

* **Threshold B ($t = 0.20$ - Cost-Optimized):**
  * $TP = 9$
  * $FP = 120$
  * $FN = 1$
  * $TN = 9,870$
  * *Total Cost Calculation:*
    $$\text{Cost}_B = (120 \times 15) + (1 \times 300) - (9 \times 250) = 1800 + 300 - 2250 = -\$150 \text{ (Net Savings)}$$

*Wait! Let's re-verify the math:*
* For Threshold A: $450 + 900 = 1350$ costs. Savings = $1750$. Net = $-\$400$ (savings).
* For Threshold B: $1800 + 300 = 2100$ costs. Savings = $2250$. Net = $-\$150$ (savings).
* *Conclusion in this hypothetical:* Threshold A actually yields greater net savings because the high volume of false positives ($120$) at Threshold B outweighs the single caught fraud case ($FN$ reduced from $3$ to $1$). This demonstrates why rigorous cost-matrix threshold optimization is essential rather than blindly maximizing recall.

---

## Evaluation plan and success metrics

### Offline Metrics
* **PR-AUC (Precision-Recall Area Under Curve):** Primary metric for ranking quality under severe class imbalance.
* **Expected Cost per Transaction:** Evaluates model performance directly in financial terms using the cost matrix.
* **Brier Score / Calibration Error:** Measures whether predicted probabilities reflect true empirical likelihoods.

### Online Metrics
* **Fraud Loss Rate (bps):** Basis points of fraud loss relative to total gross merchandise value (GMV).
* **False Positive Rate (FPR) on Legitimate Traffic:** Monitored continuously to protect customer experience.
* **Analyst Review Precision:** Percentage of manually reviewed flagged transactions that are confirmed as actual fraud.

---

## Deployment, monitoring, and safety

* **Latency & Infrastructure:** Containerize the GBDT scoring service using an optimized inference runtime, deployed on auto-scaling Kubernetes clusters behind an API Gateway.
* **Data Drift Monitoring:** Monitor feature distributions continuously using Population Stability Index (PSI) and Wasserstein distance. Trigger automated alerts when feature drift exceeds threshold bounds.
* **Concept Drift & Feedback Loops:** Ingest chargeback labels via batch feeds (30-90 day lag) to retrain models periodically. Implement delayed-label training pipelines to account for maturation windows.
* **Human-in-the-Loop (HITL) Safety Net:** Borderline transactions (scores falling in a buffer zone around $t^*$) are routed to Risk Operations analysts for manual verification before hard blocking occurs.

---

## Trade-offs and failure modes

* **Precision vs. Recall Tension:** Tuning the threshold to catch more fraud inevitably increases customer friction via false positives, risking brand erosion.
* **Adversarial Adaptation:** Fraud rings actively probe systems to reverse-engineer decision boundaries. Relying solely on static tabular features without graph-based relationship tracking leaves the system vulnerable to novel attack vectors.
* **Label Delay & Verification Bias:** Models trained only on caught fraud suffer from verification bias (un-reviewed transactions are assumed legitimate). This requires semi-supervised learning or active sampling strategies to audit a random subset of passed transactions.

---

## 90-second interview answer

*"When designing a fraud classification system for AuraPay under severe class imbalance, my primary focus is aligning model optimization directly with business unit economics rather than relying on default accuracy or uncalibrated probability thresholds. I would formulate this as a supervised binary classification task using a Gradient Boosted Decision Tree, given its strength with tabular telemetry and sub-millisecond inference requirements. To handle the $0.1\%$ positive class ratio, I evaluate performance using PR-AUC and implement cost-sensitive learning. Crucially, I separate probability calibration from decision thresholding: instead of defaulting to $p=0.5$, I construct an asymmetric cost matrix accounting for chargeback losses versus false positive investigation and friction costs. By sweeping the decision threshold across the validation PR curve, I identify the optimal operating point that minimizes total expected financial loss. In production, I would couple this with real-time feature stores for velocity metrics, strict temporal data splitting to prevent leakage, shadow deployments for latency validation, and continuous PSI monitoring to guard against data drift."*

---

## Likely follow-up questions and answer outlines

1. **Interviewer:** *"How do you handle concept drift when fraud patterns change overnight?"*
   * **Answer Outline:** Discuss short-term sliding-window features, rapid retraining cadences, ensemble weighting of recent models, and setting up automated PSI alerts on critical features.
2. **Interviewer:** *"What would you do if management demands zero false negatives?"*
   * **Answer Outline:** Explain the mathematical impossibility of zero false negatives without setting the threshold to $0$, which would result in blocking $100\%$ of legitimate traffic and collapsing the business. Walk through how to use the cost matrix to demonstrate the trade-off to stakeholders.
3. **Interviewer:** *"How do you address delayed labels in fraud where chargebacks take 90 days to appear?"*
   * **Answer Outline:** Discuss semi-supervised modeling techniques, treating unverified passed transactions as unlabelled or negatively weighted, and utilizing risk analyst review outcomes as interim proxy labels.

---

## Study checklist

- [ ] Practice calculating expected cost matrices given varying false positive and false negative costs.
- [ ] Review the mathematical differences between ROC-AUC and PR-AUC in imbalanced settings.
- [ ] Understand how gradient boosting handles missing values and split-point selection.
- [ ] Be prepared to discuss feature engineering strategies for transactional velocity and user baselines.
- [ ] Understand probability calibration techniques (Platt Scaling vs. Isotonic Regression).

---
*Note: This case study and all sample data, calculations, and results are illustrative interview practice material, not verified business outcomes from any specific company.*
