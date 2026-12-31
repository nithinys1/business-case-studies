# AI-Generated Daily Case Study: Classical ML: demand forecasting, seasonality, and temporal validation

**Practice date:** 2026-12-31  
**Run slot:** 12:00 India Standard Time  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Role focus and learning goals

This guide prepares candidates targeting GenAI Engineer, LLM Engineer, Hybrid AI/ML Engineer, ML Engineer, NLP Engineer, or AI Scientist roles for technical interviews centered on classical machine learning, demand forecasting, seasonality handling, and temporal validation. 

### Core learning goals
- **Master time-series data engineering**: Prevent data leakage during feature generation, handle irregular time intervals, and design robust train-validation splits for sequential data using rolling origins (Time-Series Split).
- **Deconstruct temporal dynamics**: Isolate trend, multi-seasonal patterns (e.g., daily, weekly, yearly), and exogenous shocks without overfitting.
- **Architect hybrid solutions**: Determine when to apply classical statistical models, gradient-boosted decision trees (GBDTs), or large language models (LLMs)—and when to combine them (e.g., using LLMs to parse unstructured promotional calendars alongside tabular GBDTs).
- **Rigorous evaluation**: Move beyond generic metrics (RMSE) to business-aligned metrics (WAPE, pinball loss for quantile forecasting) and validate against a rolling-origin horizon matching real operational lead times.

---

## Interview scenario

### Business context
"Aegis Goods," a fictional direct-to-consumer home goods retailer operating entirely online, manages a rapidly growing catalog of 15,000 SKUs across three regional fulfillment centers. 

### User
The primary internal users are the inventory planning and supply chain procurement teams, who rely on automated weekly SKU-level demand forecasts to issue purchase orders to international suppliers.

### Symptom
Over the past three quarters, Aegis Goods experienced massive forecasting errors. During seasonal demand peaks (e.g., Black Friday and summer moving season), the inventory system under-forecasted demand by an average of 45%, leading to stockouts and lost revenue. Conversely, during post-holiday lulls, it over-forecasted by 35%, tying up valuable warehouse capital in excess safety stock.

### Impact
Stockouts degraded customer lifetime value (LTV) due to unfulfilled orders, while excess inventory triggered costly warehouse storage overages and margin-diluting clearance markdowns.

### Precise problem to solve
Build a scalable, automated demand-forecasting pipeline that generates reliable, probabilistic weekly demand forecasts for all 15,000 SKUs across three fulfillment centers, accurately capturing complex seasonality, promotional events, and recent demand shifts while eliminating data leakage in cross-validation.

---

## Problem diagnosis and root cause

To diagnose why existing forecasting methods failed, an engineer must investigate several structural and data-related hypotheses.

### Root-cause hypotheses and validation strategy

| Hypothesis | Symptom | How to Confirm / Reject (Evidence) |
| :--- | :--- | :--- |
| **H1: Data Leakage in Validation** | High offline accuracy metrics (low RMSE on validation sets), but catastrophic online degradation in production. | **Confirm:** Inspect validation splitting code. If future data points (e.g., random K-Fold splits) were used to predict past values, or if target-encoded features included future target statistics, leakage is present. |
| **H2: Static Seasonality Assumption** | Models fail to adapt when promotional calendars shift year-over-year (e.g., Easter moving months). | **Confirm:** Plot residuals over time aligned with promotional shifts. If systematic errors peak during shifted holidays, the seasonality representation is rigid. |
| **H3: Cold-Start and Sparse Data Failure** | New or slow-moving SKUs show flat, near-zero forecasts because the model cannot leverage semantic product metadata. | **Confirm:** Segment error rates by SKU velocity tier. If top-quartile error is driven by SKUs with $<5$ transactions per month, sparse history is the primary driver. |
| **H4: Aggregation Mismatch** | Forecasting at the regional center level directly without leveraging hierarchical reconciliation (top-down vs. bottom-up). | **Confirm:** Sum individual SKU forecasts and compare against total regional demand. If the sum of parts diverges wildly from the aggregate model, hierarchy is unconstrained. |

---

## Requirements, constraints, and assumptions

### Requirements
- **Granularity**: Weekly demand forecasts per SKU per fulfillment center ($15,000 \text{ SKUs} \times 3 \text{ centers} = 45,000 \text{ time series}$).
- **Horizon**: 1 to 12 weeks out, supporting both immediate procurement and long-lead planning.
- **Probabilistic Output**: Point forecasts must be accompanied by prediction intervals (e.g., 10th, 50th, and 90th percentiles) to guide safety stock calculations.

### Constraints
- **Compute Budget**: Training and inference must complete within a weekly 4-hour batch window on standard cloud compute instances.
- **Latency**: Batch inference only; sub-second real-time inference is not required.
- **Interpretability**: Supply chain planners require transparent feature importances (e.g., price elasticity, promotional impact) to override automated orders when external market intelligence dictates.

### Assumptions (Hypothetical)
- Historical transaction logs, warehouse inventory levels, and promotional calendars are cleanly stored in a centralized data warehouse.
- Supplier lead times are deterministic and handled
 downstream by inventory optimization logic.

---

## Assumptions, limits, and facts to verify

Before proposing specific cloud products, libraries, or model architectures in an interview, a candidate must explicitly separate general patterns from vendor-specific claims that require primary documentation verification.

*Note for candidates: The items below are labeled as hypothetical scenarios for interview practice. Always verify current primary documentation regarding pricing tiers, SLA guarantees, data privacy compliance (e.g., SOC2, GDPR), and technical limits before deploying any tool in production.*

- **Hypothetical Cloud Data Warehouse limits**: Assume the data warehouse can execute large parallel SQL window functions for feature engineering within minutes. *Verify*: Actual concurrency limits and query timeout thresholds.
- **Hypothetical GBDT framework limits**: Assume tree-based gradient boosting libraries can handle millions of rows and categorical embeddings efficiently without running out of RAM. *Verify*: Memory consumption scaling profiles when expanding categorical cardinality across 15,000 SKUs.
- **Hypothetical LLM API limits (if testing hybrid text processing)**: Assume external LLM APIs can parse unstructured supplier marketing PDFs to extract structured markdown event lists within rate limits. *Verify*: Token rate limits, latency guarantees, and deterministic output reliability (JSON mode).

---

## Clarifying questions to ask

An exceptional candidate does not dive straight into modeling; they ask targeted questions to scope operational realities:

1. **"How do we handle new product introductions (NPIs) or discontinued items?"**  
   *(Why it matters: Purely historical time-series models fail without historical data; this dictates whether we need a hybrid model that ingests product metadata.)*
2. **"Are promotional events planned dynamically, or do we have a static calendar of marketing campaigns?"**  
   *(Why it matters: Informs whether our feature store needs real-time text parsing of marketing briefs or can rely on structured binary flags.)*
3. **"What is the cost asymmetry between overstocking and understocking?"**  
   *(Why it matters: Dictates whether we optimize for Mean Absolute Error (MAE/median) or asymmetric pinball loss to bias forecasts upward against stockouts.)*
4. **"Do we experience supply chain disruptions or inventory rationing that artificially depresses historical demand?"**  
   *(Why it matters: Unsold items due to zero stock masquerade as zero demand in raw logs, requiring out-of-stock masking or demand-censoring corrections.)*

---

## Problem framing: ML, GenAI, or hybrid?

### Approach comparison

| Dimension | Conventional ML (GBDTs / Statistical) | GenAI / LLM Approach | Hybrid Approach (Recommended) |
| :--- | :--- | :--- | :--- |
| **Primary Strength** | Excels at tabular pattern recognition, handling large numeric feature sets, lags, and rolling windows. | Excels at semantic reasoning, zero-shot generalization, and extracting structured data from unstructured text (e.g., supplier contracts). | Combines structured tabular forecasting (GBDT) with LLM-extracted unstructured metadata (promotions, product descriptions). |
| **Primary Weakness** | Struggles with cold-start items lacking numerical history; rigid when interpreting novel textual market shifts. | Poor at raw numerical arithmetic, expensive for massive batch inference across 45,000 series, prone to hallucination on numeric values. | Increased pipeline complexity, higher maintenance overhead, and coordination across disparate training and inference jobs. |
| **Cost & Latency** | Low training cost, extremely fast batch inference (minutes for millions of rows). | High API or compute costs, high latency for massive batch processing. | Moderate cost; LLMs run once per unstructured document update, while GBDTs run weekly for bulk batch inference. |
| **Verdict** | Necessary backbone for core time-series mathematics. | Unsuitable as a primary forecaster; useful solely as an upstream feature extractor. | **Optimal.** Uses GenAI to ingest unstructured marketing intelligence and classical GBDTs to handle robust numerical forecasting. |

---

## Recommended solution and architecture

The recommended architecture is a **Hybrid Tabular-GenAI Demand Pipeline**. 

1. **Unstructured Ingestion (GenAI Layer)**: An LLM parses incoming supplier PDF contracts and marketing calendars to output structured JSON events (e.g., discount depth, promo duration).
2. **Feature Store & Tabular Engineering**: A centralized feature store computes lag features, rolling statistics, calendar harmonics, and promotional flags, avoiding data leakage via strict point-in-time joins.
3. **Core Forecasting Engine (Classical ML / GBDT)**: A gradient-boosted decision tree framework trained globally across all 15,000 SKUs with entity embeddings, optimizing quantile regression losses to generate probabilistic demand bands.
4. **Post-Processing & Reconciliation**: A hierarchical reconciliation layer ensures that regional aggregate forecasts match the sum of individual SKU predictions.

### Text architecture and data-flow diagram

```
[Unstructured Supplier PDFs & Marketing Briefs]
                     │
                     ▼
           [LLM Feature Extractor] ──(Extracts JSON metadata)──┐
                                                               │
[Raw Sales Transactions & Inventory Logs]                      │
                     │                                         ▼
                     └──────────────────────────────► [Feature Store] 
                                                               │
                                               (Point-in-Time Joins / Lag Features)
                                                               │
                                                               ▼
                                               [Global GBDT Forecaster Engine]
                                                               │
                                                    (Quantile Regression)
                                                               │
                                                               ▼
                                               [Hierarchical Reconciliation]
                                                               │
                                                               ▼
                                        [Supply Chain Dashboard & Inventory Planner]
```

### End-to-end request trace
1. **Trigger**: The weekly cron job initiates every Sunday at 02:00 UTC.
2. **Ingestion**: The LLM processor scans newly uploaded supplier contract PDFs, extracting promotional start dates and expected markdown percentages into the Feature Store.
3. **Feature Generation**: The Feature Store queries the past 104 weeks of transaction logs, computing 1-week, 2-week, and 52-week lag features, rolling means, and day-of-week sinusoidal harmonics without leaking future data.
4. **Inference**: The Global GBDT model processes the feature matrix for all 45,000 SKU-center combinations, outputting 10th, 50th, and 90th percentile weekly demand predictions for the upcoming 12-week horizon.
5. **Reconciliation**: Top-down constraints adjust SKU-level predictions to align with the regional aggregate model.
6. **Delivery**: Results load into the inventory planning dashboard for procurement review.

---

## Why these tools and techniques?

- **Gradient-Boosted Decision Trees (GBDTs)**: 
  - *What it does*: Builds an ensemble of decision trees sequentially, correcting residual errors.
  - *Why it fits*: Outperforms pure deep learning (RNNs/Transformers) on tabular retail datasets while seamlessly handling heterogeneous features (numeric prices, categorical store IDs, binary promos).
  - *Cost/Risk*: Can overfit if hyperparameters (depth, learning rate) are unconstrained; does not extrapolate linear trends outside historical bounds.
  - *Simpler Alternative*: Exponential Smoothing (ETS) or ARIMA. Better when forecasting a single isolated time series, but fails when scaling to 45,000 interacting SKUs with shared seasonal drivers.
- **Quantile Regression Loss**:
  - *What it does*: Optimizes models to predict specific conditional percentiles (e.g., $q=0.90$) rather than conditional means.
  - *Why it fits*: Directly provides probabilistic safety stock bounds needed to prevent stockouts.
  - *Cost/Risk*: Requires tuning multiple models or using multi-output quantile objectives, increasing training time.
- **Rolling-Origin Temporal Cross-Validation**:
  - *What it does*: Validates models across multiple historical cutoffs, ensuring training data always precedes validation data.
  - *Why it fits*: Mirrors production reality where future demand is unknown and prevents data leakage.

---

## Step-by-step implementation

1. **Data Preparation & Cleaning**:
   - Aggregate raw transaction timestamps into weekly buckets (Monday–Sunday).
   - Identify out-of-stock periods; flag or impute censored demand where zero sales resulted from zero inventory rather than zero customer interest.
2. **Feature Engineering (Leakage-Free)**:
   - Compute lag features ($t-1$, $t-2$, $t-52$) using strict window functions.
   - Encode categorical variables (SKU ID, category, warehouse location) using high-cardinality entity embeddings or target encoding backed by out-of-fold smoothing.
3. **Model Formulation & Baseline**:
   - Establish a naive baseline: Forecast for week $t$ equals actual demand in week $t-52$ (last year's exact week).
   - Train a global GBDT model incorporating calendar harmonics (Sine/Cosine transformations of week-of-year) and promotional flags.
4. **Hyperparameter Tuning & Quantile Training**:
   - Optimize tree depth, subsampling rates, and learning rates using time-series cross-validation splits.
   - Train separate or multi-task GBDT models for $q \in \{0.10, 0.50, 0.90\}$.
5. **Rollout & Shadow Testing**:
   - Deploy model in "shadow mode" for 4 weeks, comparing generated purchase orders against legacy manual procurement baselines without altering actual supply chain orders.

---

## Worked example

Consider a single SKU ("Ceramic Planter XL" in Fulfillment Center West) evaluated at forecast week $t$.

### Inputs (Hypothetical)
- **Lag 1 Demand ($t-1$)**: 150 units
- **Lag 52 Demand ($t-52$, last year same week)**: 200 units
- **Rolling 4-Week Mean**: 160 units
- **Promotional Flag ($t$)**: 1 (Active 20% discount campaign parsed via LLM from supplier brief)
- **Week-of-Year Harmonic**: $\sin\left(\frac{2\pi \times 44}{52}\right) = -0.42$ (Late autumn transition)

### GBDT Feature Vector Construction
$$\mathbf{x}_t = [150, 200, 160, 1, -0.42, \dots]$$

### Outputs (Hypothetical)
- **10th Percentile ($q=0.10$, safety stock floor)**: 135 units
- **50th Percentile ($q=0.50$, median expected demand)**: 185 units
- **90th Percentile ($q=0.90$, stockout prevention ceiling)**: 240 units

*Interpretation*: The procurement team orders inventory targeting the 90th percentile during high-volatility seasonal windows to absorb demand surges, and scales back toward the median during stable periods.

---

## Evaluation plan and success metrics

### Offline metrics
- **Root Mean Squared Scaled Error (RMSSE)**: Compares our model's squared error against a naive seasonal random walk baseline.
  $$\text{RMSSE} = \sqrt{\frac{\sum_{t=n+1}^{n+h} (y_t - \hat{y}_t)^2 / h}{\frac{1}{n-1} \sum_{t=2}^{n} (y_t - y_{t-52})^2}}$$
- **Pinball Loss ($L_q$)**: Evaluates probabilistic quantile forecasts:
  $$L_q(y, \hat{y}) = \max\left(q(y - \hat{y}), (1-q)(\hat{y} - y)\right)$$

### Online metrics
- **Stockout Rate (%)**: Percentage of weekly SKU fulfillment requests resulting in zero inventory. Target: $< 2\%$.
- **Inventory Holding Cost Delta (%)**: Reduction in average capital tied up in safety stock compared to the previous baseline. Target: $15\%$ reduction.

### Experimental control & rigor (AI Scientist angle)
- **Ablation Studies**: Train models removing (a) LLM-parsed promotional features, (b) lag-52 seasonal features, and (c) entity embeddings, measuring marginal degradation in RMSSE to prove the necessity of each component.
- **Leakage Audit**: Perform automated assertion checks confirming that no feature timestamp $\ge$ target timestamp exists in training batches.

---

## Deployment, monitoring, and safety

- **Privacy & Security**: Supplier contract PDFs ingested by the LLM are scrubbed of proprietary vendor pricing negotiations before entering general vector stores; IAM roles restrict warehouse log access.
- **Observability**: Track feature drift (e.g., Kolmogorov-Smirnov test on weekly input distributions) and prediction drift (sudden spikes in median forecast outputs).
- **Human Escalation**: If total predicted regional demand deviates by $>30\%$ week-over-week, trigger an automated Slack alert requiring manual sign-off from the supply chain director before purchase orders are submitted.
- **Latency & Cost**: Weekly batch inference runs on auto-scaling worker nodes, completing in 42 minutes at an estimated compute cost of $12 per run.

---

## Trade-offs and failure modes

- **Extreme Black Swan Events**: If an unprecedented macroeconomic shock occurs, historical lags ($t-52$) become misleading. *Mitigation*: Enable human override flags to dampen historical weighting during crisis periods.
- **Cold-Start Latency**: New SKUs lack lag features. *Mitigation*: Impute lag features using category-level median demand profiles until 4 weeks of actuals accumulate.
- **Over-Smoothing**: GBDTs struggle to predict sharp, discontinuous demand spikes if training loss penalizes large errors symmetrically. *Mitigation*: Use asymmetric custom loss functions that heavily penalize under-forecasting during peak seasons.

---

## 90-second interview answer

> "To solve Aegis Goods' seasonal forecasting failures, I would implement a hybrid tabular-GenAI pipeline that combines robust gradient-boosted decision trees with LLM-extracted promotional metadata. 
> 
> First, I would address root causes: eliminating data leakage by enforcing strict rolling-origin temporal cross-validation, and correcting censored demand caused by historical stockouts. 
> 
> For architecture, I'd use an LLM upstream to parse unstructured supplier marketing PDFs into structured promotional features, which flow into a centralized feature store alongside multi-year sales lags and calendar harmonics. 
> 
> The core forecasting engine would use global GBDTs optimized with quantile regression loss to output probabilistic demand bands—such as 10th, 50th, and 90th percentiles—rather than static point estimates. This directly arms inventory planners with the risk bounds needed to prevent stockouts during peak seasons while eliminating excess safety stock during lulls. 
> 
> We would validate offline using RMSSE against a seasonal naive baseline and Pinball loss for quantiles, followed by a 4-week shadow deployment in production. Finally, we'd guard against black swan shocks with automated distribution drift monitoring and human-in-the-loop override thresholds."

---

## Likely follow-up questions and answer outlines

1. **Interviewer:** *"Why did you choose GBDTs over deep learning sequence models like DeepAR or Temporal Fusion Transformers (TFT)?"*
   - **Answer Outline**: Acknowledge that TFTs model complex temporal interactions well, but GBDTs train significantly faster, require less hyperparameter tuning, handle missing data gracefully, and easily scale to 45,000 heterogeneous time series without suffering from catastrophic forgetting or overfitting on noisy retail data.
2. **Interviewer:** *"How do you handle zero-demand or intermittent demand SKUs?"*
   - **Answer Outline**: Explain zero-inflated or Tweedie loss objectives, or a two-stage hurdle model (first predict the probability of a sale occurring, then predict the volume given a sale occurs) to prevent continuous models from outputting fractional demand like 0.2 units.
3. **Interviewer:** *"What happens if the LLM downstream fails to parse a promotional PDF correctly?"*
   - **Answer Outline**: Design defensive pipelines: enforce strict JSON schema validation via structured output modes, implement fallback default flags (assume zero promotion if parsing fails), and log parsing errors to an observability dashboard for engineer review.

---

## Study checklist
- [ ] Implement a rolling-origin time-series split from scratch in Python (`pandas` / `numpy`).
- [ ] Write a custom pinball loss function for gradient boosting in `LightGBM` or `XGBoost`.
- [ ] Practice feature engineering lag features without leaking future data.
- [ ] Review hierarchical reconciliation math (MinT / Bottom-Up approaches).
- [ ] Understand how to detect and correct censored demand from stockouts.

***

*Note: The business scenario, company name (Aegis Goods), and all sample data, calculations, and architectural outcomes presented in this guide are entirely fictional and created solely for technical interview preparation practice.*
