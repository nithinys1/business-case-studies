# AI-Generated Daily Case Study: Classical ML: demand forecasting, seasonality, and temporal validation

**Practice date:** 2026-12-22  
**Run slot:** 21:00 India Standard Time  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Role focus and learning goals

This guide is designed for candidates interviewing for **ML Engineer**, **Hybrid AI/ML Engineer**, **NLP Engineer**, and **AI Scientist** positions. Modern AI applications frequently require integrating structured predictive modeling with unstructured language interfaces. This session targets classical machine learning foundations applied to demand forecasting, seasonality handling, and temporal validation, paired with considerations for hybrid architectures.

By the end of this guide, you will be able to:
- Diagnose systemic forecasting failures caused by structural breaks, promotional artifacts, and improper temporal cross-validation.
- Contrast classical time-series models (e.g., Exponential Smoothing, Gradient Boosted Trees) with hybrid approaches (e.g., LLM-driven textual feature extraction feeding tabular models).
- Design leakage-free temporal cross-validation pipelines.
- Frame metrics rigorously to avoid over-indexing on aggregate bias at the expense of sparse SKU-level volatility.
- Defend your design choices during a 90-second pitch and technical follow-up questions.

---

## Interview scenario

### Business context
You are an ML Engineer at "AetherSupply," a fictional omnichannel retailer managing inventory across 45 regional fulfillment centers for 120,000 active Stock Keeping Units (SKUs). 

### User
The primary internal users are inventory planners and supply chain directors who rely on weekly demand forecasts to set safety stock levels and purchase orders from tier-1 suppliers.

### Symptom
Over the past three quarters, inventory costs have spiked by **34% (hypothetical metric)** due to persistent over-forecasting of slow-moving items, while simultaneous stockouts of high-velocity promotional items have occurred during unseasonal weather shifts and marketing campaigns.

### Impact
Capital is trapped in excess inventory of obsolete goods, and top-line revenue is suppressed by stockouts. The incumbent forecasting system—a legacy statistical Exponential Smoothing package—fails to capture complex promotional calendars, sudden trend reversals, and unstructured marketing notes.

### Precise problem to solve
Design a robust, scalable forecasting architecture that predicts weekly SKU-level demand across all regional centers, handles multi-scale seasonality and promotional lift, prevents data leakage in validation, and optionally integrates unstructured textual context (e.g., marketing briefs) without introducing latency or hallucination risks.

---

## Problem diagnosis and root cause

Before building a new system, you must diagnose why the incumbent model fails. In demand forecasting interviews, failing to inspect data generation processes is a major red flag.

### Root-cause hypotheses and validation strategy

1. **Hypothesis 1: Target Leakage via Rolling Feature Engineering.**
   - *Symptom:* High offline performance ($R^2 > 0.85$), catastrophic online performance ($R^2 < 0.20$).
   - *Evidence to confirm:* Inspect the feature engineering script. If rolling window statistics (e.g., 4-week moving average) or target encodings are computed on the entire dataset *before* the temporal train/test split, future information has leaked into the training features.
   - *Rejection criteria:* If temporal splitting was strictly enforced prior to feature extraction, rule this out.

2. **Hypothesis 2: Inappropriate Aggregation and Horizon Mismatch.**
   - *Symptom:* Models trained to minimize global Mean Squared Error (MSE) default to predicting the conditional mean, completely flattening out sparse, intermittent demand peaks for long-tail SKUs.
   - *Evidence to confirm:* Check the error distribution per SKU volume tier. If high-volume SKUs show low error while low-volume SKUs show extreme relative bias (over-forecasting zeros), the loss function is misaligned with business utility.

3. **Hypothesis 3: Omission of Unstructured Exogenous Variables.**
   - *Symptom:* Sudden spikes caused by unmodeled marketing campaigns, flash sales, or localized social media trends are treated as random noise.
   - *Evidence to confirm:* Analyze residual errors against qualitative logs (e.g., marketing calendars, competitor outages). High residual variance co-occurring with uncaptured categorical events confirms this hypothesis.

---

## Requirements, constraints, and assumptions

When presenting a solution, explicitly state your constraints. In interviews, this demonstrates production maturity.

### Functional requirements
- **Granularity:** Weekly demand forecasts per SKU per fulfillment center ($120,000 \text{ SKUs} \times 45 \text{ centers} = 5.4 \text{ million time-series streams}$).
- **Horizon:** 1-to-12 weeks ahead.
- **Exogenous Inputs:** Must incorporate structured promotional calendars, pricing data, regional weather forecasts, and unstructured marketing copy.

### Non-functional constraints
- **Latency:** Batch inference pipeline must generate 5.4 million predictions within a 4-hour nightly window.
- **Cost:** Compute budget must remain under $0.001 per forecast run to ensure positive ROI against inventory savings.
- **Interpretability:** Supply chain managers must be able to audit *why* a forecast surged (e.g., distinguishing between a permanent trend shift and a one-off promotion).

### Assumptions (Hypothetical)
- Historical sales data is available for the past 5 years at daily granularity, aggregated to weekly periods.
- Missing values due to stockouts are flagged via inventory audit logs, not treated as true zero demand.

---

## Assumptions, limits, and facts to verify

*Candidate note: The following claims regarding product capabilities, pricing, and infrastructure performance are illustrative examples. Before citing specific vendor systems or open-source weights in production, you must verify current primary documentation.*

- **Vector Database Latency:** Verify whether chosen vector indexes (e.g., HNSW vs. IVF-FLAT) maintain sub-50ms retrieval latencies at multi-million scale under concurrent write loads.
- **LLM Context Window Costs:** Confirm token pricing, rate limits, and context window stability for proprietary models if utilizing them for unstructured feature parsing.
- **Open-Source Weight Licenses:** Verify commercial use permissions (e.g., Apache 2.0 vs. custom commercial licenses) for any fine-tuned foundation models.
- **Cloud Storage I/O Bottlenecks:** Verify distributed file system throughput (e.g., Apache Spark partitions on cloud object storage) to ensure feature joining does not bottleneck the training pipeline.

---

## Clarifying questions to ask

Never jump straight into modeling. Ask targeted questions to narrow the problem scope:

1. *"What is the ratio of fast-moving items to intermittent/slow-moving items in our catalog?"*
   *(Determines whether zero-inflated or Poisson-based loss functions are required).*
2. *"Are promotional calendars and pricing changes known deterministically in advance for the full 12-week horizon?"*
   *(Clarifies whether future exogenous features are known or must themselves be forecasted).*
3. *"Do we have compute constraints that prohibit deep learning architectures, requiring us to rely strictly on tree-based models or statistical baselines?"*
   *(Guides model selection towards operational feasibility).*
4. *"How are stockouts currently handled in the historical data? Are unmet demands captured, or are zero sales recorded during stockout weeks?"*
   *(Crucial for un-censoring demand data).*

---

## Problem framing: ML, GenAI, or hybrid?

Evaluating different paradigms demonstrates technical breadth:

| Dimension | Conventional ML (GBDT / Statistical) | GenAI / LLM Approach | Hybrid Architecture (Recommended) |
| :--- | :--- | :--- | :--- |
| **Primary Strength** | Excels at tabular numerics, handles missing values, highly efficient inference, natively supports non-linear interactions. | Exceptional at parsing unstructured text (e.g., marketing briefs, customer sentiment). | Leverages LLMs to extract structured embeddings/features from text, feeding them into a high-performance tabular GBDT. |
| **Primary Weakness** | Struggles to ingest unstructured text without manual feature engineering (e.g., bag-of-words). | Prone to hallucinations, computationally expensive, difficult to enforce deterministic mathematical bounds on continuous numerical forecasting. | Increased pipeline complexity; requires maintaining both an NLP embedding pipeline and a tabular training pipeline. |
| **Verdict** | Necessary foundation, but insufficient for rich qualitative context. | Unsuitable as a standalone forecaster for millions of numerical time series. | **Optimal.** Combines the predictive robustness of gradient-boosted trees with the semantic parsing power of language models. |

---

## Recommended solution and architecture

We recommend a **Hybrid Tabular-NLP Forecasting Pipeline** powered by Gradient Boosted Decision Trees (GBDTs) augmented with dense semantic embeddings derived from unstructured marketing narratives.

### Architecture diagram (Data flow)

```
[Unstructured Marketing Briefs / PDF Notes] 
                     │
                     ▼
        [Text Embedding Model (Bi-Encoder)]
                     │
                     ▼
         [Dense Semantic Vector (d=768)]
                     │
                     ├──────────────────────────┐
                     ▼                          ▼
[Historical Sales Data (SQL)] ──► [Feature Store (Temporal Joins)] ◄── [Structured Calendars & Weather]
                                                 │
                                                 ▼
                                     [Lag & Rolling Engine]
                                                 │
                                                 ▼
                                [LightGBM / XGBoost Regressor]
                                                 │
                                                 ▼
                                     [Quantile Loss Objective]
                                                 │
                                                 ▼
                               [Weekly SKU-Center Forecasts (P10, P50, P90)]
```

### End-to-end request trace
1. **Ingestion:** Weekly sales, inventory audits, promotional schedules, weather forecasts, and unstructured marketing PDF briefs are ingested into a central data lake.
2. **Feature Extraction:** 
   - Numerical pipelines compute lag features ($t-1, t-2, \dots, t-52$), rolling means, and standard deviations, strictly partitioned by time.
   - Textual pipelines pass marketing briefs through a frozen open-source embedding model to generate a 768-dimensional semantic vector representing campaign intensity and tone.
3. **Feature Store Join:** Point-in-time correct joins combine tabular features and text embeddings without leakage.
4. **Inference:** A trained Gradient Boosted Decision Tree (e.g., LightGBM) optimized with quantile loss outputs probabilistic forecasts ($P_{10}, P_{50}, P_{90}$) for each SKU-center pair.
5. **Consumption:** Forecasts are written to the operational database for supply chain planners.

---

## Why these tools and techniques?

- **Gradient Boosted Decision Trees (LightGBM):** 
  * *What it does:* Builds ensembles of decision trees sequentially to minimize residual errors.
  * *Why it fits:* Superior handling of tabular data, fast training speeds, native support for categorical features, and robust handling of missing values.
  * *Cost/Risk:* Prone to overfitting if hyperparameters (e.g., max depth, min data in leaf) are not tuned; does not extrapolate linear trends outside training bounds.
  * *Simpler alternative:* Exponential Smoothing (Holt-Winters) or ARIMA. Rejected because they cannot easily incorporate rich exogenous covariates (promotions, weather, text embeddings) across millions of series.
- **Quantile Loss Function:**
  * *What it does:* Optimizes the model to predict specific quantiles (e.g., $P_{90}$ for safety stock) rather than conditional means.
  * *Why it fits:* Supply chain planning requires asymmetric risk management (cost of stockout > cost of overstock).
  * *Cost/Risk:* Slower convergence than standard MSE; requires careful calibration.
- **Transformer-based Bi-Encoder (Text Embedding):**
  * *What it does:* Maps variable-length text into fixed-size dense vector representations.
  * *Why it fits:* Enables the GBDT to ingest qualitative marketing notes as numerical features.
  * *Cost/Risk:* Additional compute overhead during feature generation; requires version control for embedding models.

---

## Step-by-step implementation

### 1. Data preparation and cleaning
- Aggregate daily point-of-sale (POS) data to weekly buckets ($W-SUN$ to $S-SAT$).
- Impute stockout weeks using historical average sales during non-stockout periods under similar promotional conditions, ensuring binary flags denote true stockout events.

### 2. Leakage-free temporal cross-validation
- Implement a **rolling-origin time-series split** (Walk-Forward Validation). 
- *Rule:* Training fold includes data up to time $T$; validation fold evaluates horizons $T+1$ to $T+12$. Never use random K-fold cross-validation, as it introduces future leakage into past lag features.

### 3. Feature engineering
- **Lag Features:** $y_{t-1}, y_{t-2}, y_{t-4}, y_{t-52}$ (capturing weekly inertia and YoY seasonality).
- **Rolling Statistics:** Rolling mean and standard deviation of demand over 4, 8, and 12-week windows.
- **Exogenous Variables:** Binary promotion flag, price discount percentage, categorical store ID, and text embeddings of marketing briefs reduced via Principal Component Analysis (PCA) to 16 dimensions to prevent GBDT overfitting.

### 4. Baseline model
- Establish a naive seasonal baseline: Predict demand for week $T$ equal to actual demand at week $T-52$ (Year-over-Year persistence).

### 5. Training and hyperparameter tuning
- Train LightGBM using `objective='quantile'` for $\alpha \in [0.10, 0.50, 0.90]$.
- Tune learning rate, max depth, and feature fraction using Optuna on validation folds.

### 6. Failure handling and rollout
- Implement fallback logic: If a newly introduced SKU has $< 4$ weeks of history, fallback to category-level median demand multiplied by store capacity scaling factors.

---

## Worked example

### Scenario setup (Hypothetical)
Consider a single SKU ("Aether-Widget-X") at Fulfillment Center 45. We are forecasting demand for week $T = 30$.

### Step 1: Feature vector construction
- **Lag features:** $y_{t-1} = 120, y_{t-2} = 115, y_{t-52} = 100$
- **Rolling features:** 4-week moving average $= 118.5$
- **Exogenous features:** Promotion active $= 1$ (Binary), Price Discount $= 15\%$, Text embedding PCA vector $= [0.42, -0.11, \dots]$

### Step 2: Model inference ($P_{50}$ prediction)
The LightGBM ensemble evaluates the feature splits:
- Since Promotion $= 1$ and Lag $t-52 = 100$, the boosted trees apply positive lift adjustments.
- **Predicted Median Demand ($P_{50}$):** $142$ units.
- **Predicted Upper Bound ($P_{90}$ for safety stock):** $178$ units.

### Step 3: Evaluation against actuals
At the end of week 30, actual demand is recorded as $150$ units.
- **Pinball Loss (for $P_{90}$, $\alpha = 0.90$):**
  $$\text{Loss} = \max(\alpha \cdot (y - \hat{y}), (1 - \alpha) \cdot (\hat{y} - y))$$
  $$\text{Loss} = \max(0.9 \cdot (150 - 178), 0.1 \cdot (178 - 150)) = \max(-25.2, 2.8) = 2.8$$

---

## Evaluation plan and success metrics

### Offline metrics
- **Root Mean Squared Scaled Error (RMSSE):** Evaluates forecast accuracy relative to a naive seasonal baseline.
  $$\text{RMSSE} = \sqrt{\frac{\sum_{t=n+1}^{n+h} (y_t - \hat{y}_t)^2 / h}{\frac{1}{n-1} \sum_{t=2}^{n} (y_t - y_{t-1})^2}}$$
- **Pinball Loss (Quantile Loss):** Primary metric for probabilistic forecasting to ensure appropriate safety stock sizing across $P_{10}, P_{50}, P_{90}$.
- **WAPE (Weighted Absolute Percentage Error):** Prevents division-by-zero errors common with low-volume SKUs by weighting errors by actual volume.

### Online business metrics (Post-deployment)
- **Stockout Rate:** Percentage of weekly demand fulfillment requests resulting in zero inventory ($\le 1.5\%$ target).
- **Days of Inventory (DOI):** Reduction in average excess inventory holding days ($\ge 20\%$ reduction target).

---

## Deployment, monitoring, and safety

### Observability & monitoring
- **Data Drift Detection:** Monitor PSI (Population Stability Index) on incoming feature distributions (e.g., shifting promotional frequencies or pricing distributions) weekly.
- **Prediction Drift:** Track rolling bias (sum of actuals vs. sum of forecasts) to detect systematic over- or under-forecasting trends.

### Safety & human escalation
- **Anomaly Circuit Breaker:** If a predicted demand spike exceeds $5\times$ historical moving average for a SKU, flag the record for human review by a supply chain planner before purchase orders are auto-generated.

---

## Trade-offs and failure modes

- **Cold Start Failure:** New SKUs lack historical lag features. *Mitigation:* Hierarchical forecasting (fallback to category/brand level patterns).
- **Promotional Cannibalization:** Promoting product A may depress sales of product B. *Mitigation:* Include cross-product pricing and categorical promotion indicators in the feature store.
- **Overfitting to Noise:** Highly flexible GBDTs can memorize erratic short-term spikes in sparse series. *Mitigation:* Strict tree depth constraints, L1/L2 regularization, and robust walk-forward cross-validation.

---

## 90-second interview answer

*"To solve AetherSupply’s forecasting crisis, we need to move away from legacy statistical smoothing and address structural root causes: data leakage in rolling features, inadequate handling of sparse intermittent demand, and the omission of qualitative promotional context.* 

*I propose a hybrid architecture. We ingest historical sales, structured calendars, and unstructured marketing notes. Unstructured text is parsed into dense semantic embeddings using a frozen bi-encoder model, which are joined point-in-time into a centralized feature store. We train an ensemble of Gradient Boosted Decision Trees using LightGBM optimized with quantile loss functions. This allows us to predict not just the median demand, but specific probabilistic quantiles like $P_{90}$ to directly inform safety stock sizing. 

*We validate using strict walk-forward temporal cross-validation to eliminate leakage, evaluate success via RMSSE and Pinball loss, and protect the supply chain with anomaly circuit breakers that flag extreme demand spikes for human review. This balances computational efficiency with robust exogenous integration, driving down excess inventory without increasing stockouts."*

---

## Likely follow-up questions and answer outlines

### Q1: How do you handle SKUs with intermittent or zero demand for weeks at a time?
* **Answer Outline:** 
  - Standard MSE/MAE loss functions force models to predict fractional numbers (e.g., 0.2 units/week), which rounds down to zero and causes chronic stockouts during sudden bursts.
  - *Solution:* Reformulate the problem or use compound loss functions (e.g., Tweedie loss for compound Poisson-gamma distributions) which naturally handle continuous-positive data with exact zeros. Alternatively, use two-part models: model probability of demand occurrence separately from demand magnitude.

### Q2: What if the marketing team changes promotional plans mid-horizon? How does your model adapt?
* **Answer Outline:** 
  - Since our pipeline runs weekly batch inferences, any updated promotional calendar or revised text brief uploaded to the feature store is ingested during the next nightly run.
  - For intra-week emergency changes, we implement a lightweight adjustment heuristic where regional planners can apply multiplicative override coefficients to $P_{50}$ and $P_{90}$ forecasts, logged for auditability.

### Q3: Why use GBDTs instead of a Deep Learning time-series architecture like N-BEATS or PatchTST?
* **Answer Outline:** 
  - Deep learning models can capture complex temporal dependencies, but they require massive compute, are harder to regularize on sparse tabular retail data, and lack native handling of heterogeneous tabular features (categorical store IDs, floating-point prices, dense text embeddings) without complex embedding layers.
  - LightGBM trains orders of magnitude faster, meets our sub-4-hour inference SLA, handles tabular/exogenous combinations seamlessly, and is more interpretable for supply chain stakeholders.

---

## Study checklist

- [ ] Practice writing a leakage-free temporal train/test split function in Python (using Pandas/NumPy or Polars).
- [ ] Review the mathematical formulation of Pinball Loss and RMSSE.
- [ ] Understand how Tweedie regression handles zero-inflated continuous data.
- [ ] Explain the difference between bi-encoders and cross-encoders for text embedding extraction.
- [ ] Design a feature store schema joining weekly lag metrics with static SKU metadata.

---

*Note: The business scenario, company name (AetherSupply), user personas, data schemas, and illustrative outcomes in this guide are entirely fictional, created solely for technical interview preparation practice.*
