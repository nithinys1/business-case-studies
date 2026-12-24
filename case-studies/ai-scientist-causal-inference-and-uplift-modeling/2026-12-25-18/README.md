# AI-Generated Daily Case Study: AI Scientist: causal inference and uplift modeling

**Practice date:** 2026-12-25  
**Run slot:** 18:00 India Standard Time  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Role focus and learning goals

This guide prepares candidates for **AI Scientist** roles with a heavy emphasis on **causal inference** and **uplift modeling**. Interviewers for these tracks look for rigorous thinking around counterfactual reasoning, experimental design, bias correction, and the mathematical distinction between predictive modeling (what will happen) and causal/uplift modeling (what will happen *because of an intervention*).

By working through this guide, you will learn to:
1. **Differentiate correlation from causation:** Distinguish between standard user response models (which predict conversion) and uplift models (which isolate incremental conversion caused by a treatment).
2. **Handle observational and experimental data:** Reason through confounding factors, selection bias, and unobserved heterogeneity in enterprise systems.
3. **Design valid validation frameworks:** Overcome the fundamental problem of causal inference (never observing both potential outcomes for the same unit simultaneously) using synthetic data, semi-synthetic benchmarks, and shadow deployments.
4. **Architect hybrid systems:** Combine Large Language Models (LLMs) for unstructured semantic extraction with econometric and machine learning causal frameworks for robust decision-making.

---

## Interview scenario

### Business context
**NovaCart**, a hypothetical online retail platform, operates a dynamic loyalty program. To increase long-term customer value, the marketing team wants to deploy automated, personalized retention incentives (discounts and perks). 

### User
The primary users are the marketing automation system (which triggers interventions) and the executive leadership team (who need to optimize promotional budget spend without wasting capital on customers who would have purchased anyway).

### Symptom
NovaCart’s current marketing system uses a standard gradient-boosted decision tree classifier to predict which users are likely to churn within 30 days. The system targets promotions to the top 20% highest
-churn-risk users. However, financial audits reveal that this strategy yields a negative return on investment (ROI). 

### Impact
NovaCart is heavily subsidizing customers who would have renewed their subscriptions organically (**"Sure Things"**), while annoying loyal buyers who receive unwanted discount emails (**"Sleeping Dogs"**), and failing to convert persuadable customers who need an incentive to stay (**"Persuadables"**). 

### Precise problem to solve
Design an end-to-end **uplift modeling and causal inference architecture** that estimates Individual Treatment Effects (ITE) to maximize incremental retention while minimizing wasted discount spend on non-persuadable cohorts.

---

## Problem diagnosis and root cause

### Root-cause hypotheses
1. **Targeting Mismatch Hypothesis:** The current model optimizes for *prediction* ($P(\text{Churn} \mid X)$) rather than *causation* ($P(\text{Retention} \mid \text{Treat}=1, X) - P(\text{Retention} \mid \text{Treat}=0, X)$). It targets users who are either impossible to save or do not need saving.
2. **Confounding and Selection Bias Hypothesis:** Historical promotional data contains severe selection bias; past promotions were preferentially sent to high-value or highly active users, confounding the model's estimate of true intervention impact.
3. **Unobserved Heterogeneity Hypothesis:** Qualitative nuances in customer sentiment (e.g., frustration over recent shipping delays) are missing from structured tabular data, blinding the model to why a user is churning.

### Evidence to confirm or reject hypotheses
* **Confirming Hypothesis 1 (Targeting Mismatch):** Review historical randomized holdout data (if any exists). Check if the conversion rate of the top 20% churn-risk group without promotions matches their conversion rate with promotions. If the difference is near zero, the hypothesis is confirmed.
* **Confirming Hypothesis 2 (Confounding):** Inspect feature importance and propensity score distributions. If treatment assignment is heavily predicted by observable user features without random noise, confounding is present.
* **Confirming Hypothesis 3 (Unobserved Heterogeneity):** Analyze error residuals across customer support chat logs. If misclassified churners show high sentiment polarity regarding logistics failures that are absent from tabular features, the hypothesis is confirmed.

---

## Requirements, constraints, and assumptions

### Fictional scenario inputs and target metrics (Hypothetical)
* **Scale:** 10 million active monthly users; 500,000 promotional interventions available per month.
* **Latency:** Batch inference acceptable for weekly campaign generation (batch processing window < 4 hours).
* **Target Metric:** Maximize **Net Incremental Retention Rate (NIRR)** and minimize **Cost Per Incremental Retention (CPIR)**.

### Constraints
* **Budget Cap:** Maximum monthly promotional expenditure of \$2,000,000 (hypothetical).
* **Regulatory/Fairness:** Interventions must not exhibit disparate impact across demographic segments (age, region, account tenure).

### Assumptions
* Historical logged data contains at least one small, randomized exploration experiment (Propensity Score $\in (0, 1)$).
* Customer IDs are stable, and tracking spans across web and mobile app interactions.

---

## Assumptions, limits, and facts to verify

*This section separates general engineering guidance from specific product and model capabilities that must be verified in a real production environment.*

* **Model Licensing & Commercial Use:** Verify whether selected open-weight causal libraries (e.g., EconML, CausalML) or foundational LLMs permit commercial deployment without restrictive open-source copyleft clauses. *(Status: Candidate must check current repository licenses).*
* **Cloud Infrastructure Constraints:** Verify whether enterprise managed ML platforms support custom causal tree splitting criteria or if custom distributed training jobs must be orchestrated on containerized clusters. *(Status: Candidate must check cloud provider ML workflow constraints).*
* **Data Privacy Regulations (GDPR/CCPA):** Confirm whether combining behavioral logs with unstructured customer service transcripts for uplift modeling violates user consent frameworks regarding automated profiling. *(Status: Candidate must consult legal/compliance).*
* **Inference Latency & Cost SLAs:** Verify API token costs and rate limits if utilizing LLMs for unstructured feature extraction at a scale of 10 million users. *(Status: Candidate must benchmark current vendor pricing).*

---

## Clarifying questions to ask

1. *"Do we have historical randomized control trial (RCT) data, or is all historical promotional data observational (confounded by past targeting heuristics)?"*
2. *"What are the business guardrails on discount values? Are we optimizing for a binary discount (yes/no) or a continuous discount magnitude (0% to 30%)?"*
3. *"Are customer service interaction logs and support tickets available as unstructured features alongside structured account telemetry?"*
4. *"What is the acceptable exploration rate (percentage of users deliberately randomized to control) for ongoing policy optimization?"*

---

## Problem framing: ML, GenAI, or hybrid?

* **Conventional ML Approach:** Uses tabular gradient-boosted trees to predict churn probabilities. **Limitation:** Fails to isolate treatment effect; targets the wrong users.
* **GenAI / LLM Approach:** Uses an LLM to read customer support chats and synthesize a text-based "churn risk narrative." **Limitation:** Lacks formal causal grounding; prone to hallucinations when estimating counterfactuals.
* **Hybrid Approach (Recommended):** Combines **GenAI** (to process unstructured customer support logs and reviews into dense numerical sentiment embeddings) with **Causal Machine Learning** (meta-learners and causal forests operating on structured telemetry + unstructured embeddings) to accurately estimate Individual Treatment Effects and drive optimal policy allocation.

---

## Recommended solution and architecture

### System architecture and data-flow diagram

```
[Customer Support Logs & Reviews] ---> [GenAI Embedding Service (LLM)] \
                                                                       \
[Structured Telemetry & Hist. Data] ---> [Feature Store (Delta Lake)] ---> [Causal Meta-Learner (X-Learner / Causal Forest)] ---> [Policy Optimization Engine] ---> [Targeted Campaign Scheduler]
                                                                       /
[Randomized Experiment Logs]    ---> [Propensity Score Estimator] ----/
```

### End-to-end request trace
1. **Ingestion:** Weekly batch pipeline pulls structured user telemetry (tenure, spend, login frequency) and unstructured customer support transcripts.
2. **Representation:** The GenAI Embedding Service converts raw support text into dense semantic vector embeddings.
3. **Causal Estimation:** An **X-Learner** (a metalearner optimized for unbalanced treatment/control sample sizes) processes features ($X$), treatment assignment ($W \in \{0, 1\}$), and retention outcome ($Y$), computing the Individual Treatment Effect ($\tau(X) = E[Y(1) - Y(0) \mid X]$).
4. **Policy Optimization:** The Policy Optimization Engine applies budget constraints to select the top $N$ users where $\tau(X)$ exceeds a dynamically computed threshold.
5. **Action:** Targeted discount offers are dispatched to the selected "Persuadable" cohort.

---

## Why these tools and techniques?

* **Meta-Learners (X-Learner / T-Learner):** *What they do:* Algorithms that decompose causal inference into standard supervised learning sub-problems. *Why it fits:* NovaCart has highly unbalanced historical data (many control users, few treated users); X-Learners excel in unbalanced treatment-to-control ratios. *Cost/Risk:* Computationally expensive; prone to overfitting if propensity scores are misestimated. *Alternative:* Single-model direct multi-class classifiers (simpler, but biased toward standard prediction rather than treatment effect).
* **Causal Forests:** *What they do:* Non-parametric tree-based estimators combining random forests with localized linear regression for causal effects. *Why it fits:* Captures complex, non-linear heterogeneous treatment effects across customer segments. *Cost/Risk:* High memory footprint and training time. *Alternative:* Linear regression with interaction terms (faster, but unable to capture complex non-linear interactions).
* **Dense Text Embeddings (GenAI):** *What they do:* Convert variable-length text into fixed-size numerical vectors capturing semantic meaning. *Why it fits:* Unlocks unstructured customer service feedback as causal features. *Cost/Risk:* Inference cost and embedding drift. *Alternative:* Bag-of-words / TF-IDF (simpler, but misses semantic context).

---

## Step-by-step implementation

1. **Data Preparation & Hygiene:** 
   * Extract historical features $X$, treatment indicator $W$ (0 or 1), and binary retention outcome $Y$ (0 or 1).
   * Clean and impute missing tabular values; generate dense embeddings for all support tickets logged within the past 90 days.
2. **Baseline Establishment:** 
   * Build a standard uplift baseline using a **S-Learner** (a single model with the treatment flag as a feature) estimated via gradient boosting.
3. **Model Selection & Training:** 
   * Implement an **X-Learner**:
     * Stage 1: Estimate response functions for control ($\mu_0(x)$) and treated ($\mu_1(x)$) populations using standard regression/classification.
     * Stage 2: Compute imputed treatment effects for the control group and treated group.
     * Stage 3: Train two separate models to predict these imputed effects directly, then combine them using a propensity score weight.
4. **Failure Handling & Fallback:** 
   * If propensity scores approach 0 or 1 (causing division-by-zero errors in inverse probability weighting), clip propensity scores to $[\epsilon, 1-\epsilon]$ (e.g., $\epsilon = 0.01$).
5. **Rollout & Guardrails:** 
   * Deploy via a **shadow mode** for two weeks, followed by a 5% randomized exploration rollout to continuously update the causal model and prevent feedback loops.

---

## Worked example

### Hypothetical inputs and outputs
* **User Feature Vector ($X$):** Tenured 12 months, 3 support tickets regarding delayed shipping, past spend \$150.
* **Propensity Score ($e(X)$):** $P(W=1 \mid X) = 0.15$ (Low historical probability of receiving a discount).
* **Stage 1 Predictions:**
  * Predicted retention without treatment ($\mu_0(x)$): **0.40** (40 chance of renewing organically).
  * Predicted retention with treatment ($\mu_1(x)$): **0.75** (75% chance of renewing if given a 20% discount).
* **Individual Treatment Effect ($\tau(x)$ calculation):**
  $$\tau(x) = \mu_1(x) - \mu_0(x) = 0.75 - 0.40 = 0.35$$
* **Uplift Classification Result:** 
  * $\tau(x) = +0.35$. Because this exceeds the business decision threshold ($\tau > 0.10$), this user is classified as a **Persuadable**.
  * NovaCart allocates the discount. The expected incremental gain is 35 percentage points of retention probability.

---

## Evaluation plan and success metrics

### Offline evaluation metrics
* **Area Under the Uplift Curve (AUUC) / Qini Coefficient:** Measures how effectively the model ranks users by incremental treatment effect.
  $$\text{Qini Coefficient} = \int_{0}^{1} (\text{Cumulative Incremental Gain}(p) - \text{Random Baseline}(p)) \, dp$$
* **Synthetic Data Benchmarking:** Evaluate meta-learner performance against semi-synthetic datasets where true ground-truth treatment effects are known (e.g., benchmarked via ACIC competition datasets).

### Online evaluation metrics
* **Net Incremental Retention Rate (NIRR):** Measured via ongoing A/B testing (Treatment vs. True Randomized Holdout Control).
* **Cost Per Incremental Retention (CPIR):**
  $$\text{CPIR} = \frac{\text{Total Promotional Spend}}{\text{Total Organic Churners Retained} - \text{Total Promotional Churners Retained}}$$

### AI Scientist Validation & Rigor
* **Ablation Studies:** Test model performance with and without GenAI support ticket embeddings to quantify the exact uplift contribution of unstructured text features.
* **Uncertainty Quantification:** Compute bootstrap confidence intervals for $\tau(x)$ to ensure policy decisions are not made on noisy estimates with wide variance.

---

## Deployment, monitoring, and safety

* **Privacy & Security:** Ensure customer support transcripts are scrubbed of Personally Identifiable Information (PII) before passing through external embedding models.
* **Observability & Drift:** Monitor feature distribution drift in $X$ and propensity score drift. If the distribution of $e(X)$ shifts significantly, retraining is triggered.
* **Safety & Fairness Guards:** Audit uplift model predictions across demographic subgroups to verify that treatment assignment rates do not exhibit statistical bias or disparate impact.
* **Human Escalation:** High-value enterprise accounts flagged for churn with conflicting causal signals are routed to human account managers rather than automated discount scripts.

---

## Trade-offs and failure modes

* **Failure Mode 1 (Unobserved Confounding):** If an unobserved factor (e.g., competitor price drop) drives both churn and promotion acceptance, causal estimates will be biased. *Mitigation:* Implement periodic randomized exploration experiments to break hidden confounding loops.
* **Failure Mode 2 (Over-fitting to Noise in X-Learners):** Complex base learners can overfit imputed treatment effects. *Mitigation:* Apply strict regularization, tree depth limits, and cross-validation during Stage 2 estimation.
* **Trade-off (Exploration vs. Exploitation):** Deliberately randomizing promotions to a control group costs short-term revenue but is necessary to maintain unbiased causal identification over time.

---

## 90-second interview answer

> "To solve NovaCart’s negative promotional ROI, we must shift our framing from predictive machine learning—predicting who will churn—to causal inference, identifying who will churn *because* they lack an incentive. 
> 
> My approach is a hybrid architecture: we use dense text embeddings from GenAI to capture unstructured sentiment from support tickets, combining them with structured account telemetry. We feed these features into an **X-Learner meta-regressor** paired with tree-based base models, which is specifically designed to handle unbalanced observational data. 
> 
> This model outputs an Individual Treatment Effect for every user. We apply a policy optimization layer bounded by our \$2M promotional budget to target exclusively the 'Persuadable' cohort, avoiding wasted spend on 'Sure Things' and 'Sleeping Dogs.' 
> 
> We validate offline using the **Qini coefficient and synthetic benchmarks**, and online via a randomized holdout control group tracking **Net Incremental Retention Rate and Cost Per Incremental Retention**. Finally, we maintain ongoing causal validity by reserving a 5% randomized exploration slice to prevent model feedback loop degradation."

---

## Likely follow-up questions and answer outlines

1. **Interviewer:** *"Why choose an X-Learner over a simpler T-Learner or S-Learner for this problem?"*
   * **Answer Outline:** Explain that NovaCart has highly unbalanced data—treatment assignment (discounts) is historically sparse (e.g., sent to <10% of users). T-Learners train separate models for treated and control groups, performing poorly when the treated sample is small. X-Learners explicitly impute treatment effects and leverage control group data to model the counterfactual more robustly in unbalanced settings.
2. **Interviewer:** *"How do you handle unobserved confounding, such as a competitor launching a sudden flash sale that we didn't log in our feature store?"*
   * **Answer Outline:** Acknowledge that standard causal inference assumes unconfoundedness (conditional independence). Address this by implementing regularized sensitivity analysis, maintaining a live randomized exploration policy (e.g., 5% random assignment) to capture exogenous shocks, and monitoring residual variance over time.
3. **Interviewer:** *"How do you prevent the GenAI embedding features from leaking target information or hallucinating causal relationships?"*
   * **Answer Outline:** Clarify that GenAI is used strictly as a feature extractor (unsupervised embedding generation of historical logs up to time $t-1$), not as an end-to-end causal estimator. Keep embeddings static during causal model training to avoid target leakage, and evaluate model stability via ablation tests.

---

## Study checklist

* [ ] Derive the mathematical formulation of Individual Treatment Effect (ITE) and Conditional Average Treatment Effect (CATE).
* [ ] Understand the mechanics and trade-offs of S-Learners, T-Learners, X-Learners, and Doubly Robust estimators.
* [ ] Practice calculating the Qini coefficient and Area Under the Uplift Curve (AUUC).
* [ ] Review propensity score estimation, logistic regression weighting, and trimming techniques for extreme propensity scores.
* [ ] Study how to integrate unstructured text embeddings into causal feature matrices without introducing target leakage.

***

*Note: The business scenario, user symptoms, architecture diagrams, and all sample data/results in this guide are illustrative interview practice for causal inference and uplift modeling, not verified business outcomes from any specific enterprise.*
