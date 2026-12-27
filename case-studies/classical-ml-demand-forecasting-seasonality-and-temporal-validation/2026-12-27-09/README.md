# AI-Generated Daily Case Study: Classical ML: demand forecasting, seasonality, and temporal validation

**Practice date:** 2026-12-27  
**Run slot:** 09:00 India Standard Time  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Role focus and learning goals

This guide prepares you for technical interviews spanning ML Engineer, NLP Engineer, and Hybrid AI/ML roles, with a deep dive into **Classical Machine Learning applied to demand forecasting, multi-scale seasonality, and temporal cross-validation**. 

While modern system design interviews lean heavily toward Generative AI and Large Language Models (LLMs), top-tier engineering organizations frequently test core predictive modeling fundamentals. Demand forecasting is a canonical test of your ability to handle structured time-series data, engineer features that capture temporal dependencies, prevent data leakage, and structure robust validation schemes.

**Primary Learning Goals:**
1. **Master Temporal Validation:** Learn how to design rolling-origin time-series cross-validation splits to prevent look-ahead bias.
2. **Deconstruct Seasonality:** Architect feature pipelines that isolate multi-frequency seasonalities (daily, weekly, yearly) alongside exogenous shocks.
3. **Hybrid Modeling Awareness:** Understand when a purely classical statistical or gradient-boosted tree approach outperforms LLMs/GenAI for numerical forecasting, and conversely, where hybrid workflows (using LLMs for unstructured text feature extraction) add value.
4. **Rigorous Evaluation:** Quantify performance using business-aligned error metrics without falling into the trap of train-set overfitting.

---

## Interview scenario

### Business Context
You are interviewing at *AeroSpares Corp*, a fictional global distributor of commercial aviation replacement parts. The company manages a massive catalog of specialized, high-cost components subject to stringent regulatory lifecycles and highly volatile demand patterns.

### User
The primary internal users are the **Inventory Planning and Supply Chain Operations teams**, who rely on automated demand forecasts to purchase stock, allocate warehousing space, and negotiate supplier contracts.

### Symptom
Over the past four quarters, the inventory team experienced chronic forecasting errors. The legacy system—a simple moving-average heuristic paired with manual adjustments—frequently underpredicted demand for fast-moving maintenance items during peak overhaul seasons (leading to costly stockouts and grounded aircraft) while severely overpredicting demand for slow-moving parts (leading to millions of dollars in trapped working capital and expired shelf-life components).

### Impact
Inaccurate forecasts resulted in an estimated **\$14.2M (hypothetical)** in excess carrying costs and emergency expedited freight fees last year alone, alongside strained vendor relationships.

### Precise Problem to Solve
Build a scalable, robust, production-grade demand forecasting engine for AeroSpares Corp's SKU catalog that minimizes predictive error across heterogeneous demand horizons (7-day, 30-day, and 90-day rolling windows) while explicitly capturing complex multi-scale seasonality, intermittent demand, and temporal dependencies without leaking future information into past training partitions.

---

## Problem diagnosis and root cause

To diagnose why legacy forecasting failed, you must investigate structural flaws in data utilization, feature engineering, and validation logic.

### Root-Cause Hypotheses & Evidence

1. **Hypothesis 1: Non-Stationarity and Uncaptured Seasonality.** 
   * *Mechanism:* The legacy moving average assumes stationary demand, ignoring multi-frequency seasonality (e.g., airline maintenance cycles peaking in spring/autumn and annual regulatory inspection windows).
   * *Evidence to Confirm:* Autocorrelation Function (ACF) and Partial Autocorrelation Function (PACF) plots showing significant spikes at lag 7, lag 30, and lag 365, coupled with rolling window variance instability.

2. **Hypothesis 2: Temporal Data Leakage in Validation.**
   * *Mechanism:* Previous ad-hoc models evaluated performance using randomized k-fold cross-validation, randomly shuffling timestamps. This allowed the model to train on future data to predict past values, yielding deceptively low offline error that collapsed in production.
   * *Evidence to Confirm:* Inspection of the validation split code revealing random splitting; training metrics showing near-zero error while live tracking errors exceed 40% Mean Absolute Percentage Error (MAPE).

3. **Hypothesis 3: Intermittent Demand Zero-Inflation.**
   * *Mechanism:* Many high-value aviation parts experience months of zero demand followed by sudden bulk orders. Standard regression models trained on Mean Squared Error (MSE) predict fractional values (e.g., 0.3 parts), which rounds down to zero and misses the spike entirely.
   * *Evidence to Confirm:* Demand distribution histograms showing greater than 60% zero-value entries across the SKU catalog, indicating intermittent or lumpy demand profiles.

---

## Requirements, constraints, and assumptions

* **Latency:** Batch inference must execute for all 50,000 active SKUs nightly within a 2-hour window.
* **Scale:** Historical transactional data spans 7 years across 50,000 active SKUs (approx. 127 million rows of daily SKU-location-warehouse transactions).
* **Interpretability:** Supply chain planners require feature attribution (e.g., Shapley values) to understand *why* a forecast spiked, allowing manual overrides for known external events (e.g., sudden airline fleet groundings).
* **Cost:** Compute budget is constrained; model training must run on standard CPU/GPU cloud instances without excessive GPU cluster overhead.

---

## Assumptions, limits, and facts to verify

* *Fictional Scenario Assumption:* All transactional data is clean, uncorrupted, and available in a centralized data warehouse by 01:00 UTC daily.
* *Hypothetical Operational Constraint:* API rate limits do not apply since this is an internal batch pipeline.
* *Candidate Verification Checklist:* 
  * Confirm database read/write concurrency limits with the data platform engineering team before scheduling nightly batch runs.
  * Verify whether external macroeconomic indices (e.g., jet fuel price indexes, airline passenger revenue kilometers) are reliably updated upstream before incorporating them as exogenous features.
  * Check corporate data governance policies regarding how long historical inventory logs must be retained.

---

## Clarifying questions to ask

1. *"Are we forecasting demand (customer orders/consumption) or net replenishment orders (orders placed to suppliers)?"*
   * *(Clarification: Forecast actual consumption/demand; replenishment is a downstream policy decision).*
2. *"How should we handle newly introduced SKUs with zero historical data (cold-start problem)?"*
   * *(Clarification: Group new SKUs into product categories and impute demand using category-level baseline profiles until 90 days of history accumulate).*
3. *"Is our primary business loss symmetric (over-forecasting costs equal under-forecasting costs), or is under-forecasting significantly more expensive?"*
   * *(Clarification: Under-forecasting risks aircraft downtime and carries a 5× higher financial penalty than over-forecasting holding costs; our loss function must be asymmetric).*

---

## Problem framing: ML, GenAI, or hybrid?

* **Conventional ML (Recommended):** Gradient Boosted Decision Trees (GBDTs) and statistical decomposition models excel at structured time-series forecasting, handling non-linear feature interactions, and scaling efficiently across tens of thousands of SKUs.
* **GenAI / LLM Approach:** Using an LLM (e.g., via prompt-based time-series forecasting) is computationally prohibitive, highly prone to hallucination on numerical regression tasks, and lacks native handling of massive tabular historical tensors without complex context window engineering.
* **Hybrid Approach:** Highly valuable if enriched with unstructured data. We use a **Hybrid Architecture** where a text embedding model or small LLM extracts sentiment and risk scores from unstructured maintenance logs, safety directives, and supplier contract notes. These unstructured insights are then fed as tabular embedding features into our classical GBDT forecasting pipeline.

---

## Recommended solution and architecture

We recommend a **Two-Stage Hybrid GBDT Pipeline with Temporal Cross-Validation and Asymmetric Loss Optimization**.

### Data Flow Diagram

```
[Raw ERP Transactions] ──> [Feature Engineering Pipeline]
                                  │
                                  ├─> Lag & Rolling Features
                                  ├─> Calendar & Seasonality Encodings
                                  └─> Unstructured Logs ──> [Embedding Model] ──> [Dense Features]
                                                                                          │
                                                                                          ▼
[Inference Engine] <── [Model Registry (GBDT)] <── [Temporal Rolling-Origin CV Train]
         │
         ▼
[Supply Chain Dashboard (Predictions + SHAP Explanations)]
```

### End-to-End Request Trace
1. **Ingestion:** Daily transactional records for SKU-10492 are pulled from the enterprise data warehouse.
2. **Feature Construction:** The feature pipeline computes 7-day, 30-day, and 365-day rolling means, cyclical Fourier terms for seasonality, and processes recent supplier maintenance notices through an embedding model.
3. **Inference:** The trained GBDT model processes the feature vector for SKU-10492, outputting a 30-day ahead demand distribution.
4. **Post-Processing:** Predictions pass through an asymmetric pinball loss adjustment to skew forecasts slightly upward, mitigating the high cost of stockouts.
5. **Delivery:** Forecast values and SHAP interpretability charts are written to the inventory planning dashboard by 03:00 UTC.

---

## Why these tools and techniques?

* **Gradient Boosted Decision Trees (GBDTs):** 
  * *What it does:* Builds an ensemble of shallow decision trees sequentially, where each tree corrects the residual errors of its predecessor.
  * *Why it fits:* Handles tabular interactions, missing values, and non-linear relationships out of the box far better than traditional ARIMA models at scale.
  * *Cost/Risk:* Prone to overfitting if hyperparameters (max depth, learning rate) are unchecked; does not extrapolate linear trends outside the training range.
  * *Simpler Alternative:* Exponential Smoothing (Holt-Winters) or Moving Averages—rejected because they fail to capture multi-variable exogenous drivers (pricing, maintenance schedules).
* **Rolling-Origin Temporal Cross-Validation:**
  * *What it does:* Evaluates models by training on data up to time $t$ and validating on $t+1$, rolling forward iteratively.
  * *Why it fits:* Mimics real-world deployment conditions, completely eliminating data leakage.
  * *Cost/Risk:* Computationally expensive; requires training multiple models across historical folds.
* **Fourier Terms for Seasonality:**
  * *What it does:* Represents seasonal cycles using sine and cosine wave pairs of varying frequencies.
  * *Why it fits:* Compactly encodes complex annual and weekly cycles without creating hundreds of sparse one-hot encoded categorical columns.

---

## Step-by-step implementation

1. **Data Preparation & Cleaning:**
   * Aggregate raw transaction logs to daily grain per SKU-Warehouse pair.
   * Explicitly insert zero-demand rows for days with no transactions to prevent bias.
2. **Feature Engineering:**
   * *Lag Features:* $y_{t-1}, y_{t-7}, y_{t-30}$.
   * *Rolling Statistics:* Rolling mean and rolling standard deviation over 7, 30, and 90-day windows.
   * *Calendar Encodings:* Day of week, month of year, and Fourier expansion terms ($k=3$ for annual seasonality).
3. **Validation Framework Setup:**
   * Implement a rolling-origin split with a 30-day forecast horizon and a 5-fold expanding window history.
4. **Model Training & Hyperparameter Tuning:**
   * Train a GBDT regressor using an asymmetric pinball loss function (giving higher penalty to under-predictions).
   * Tune hyperparameters via Bayesian optimization on validation folds.
5. **Rollout & Monitoring:**
   * Deploy batch inference script to orchestrate nightly runs, storing predictions in a low-latency serving store with automated drift alerts.

---

## Worked example

Consider a single high-value hydraulic pump SKU with the following hypothetical inputs for inference day $T$:
* **Recent Demand History:** $y_{T-1} = 0$, $y_{T-2} = 2$, $y_{T-7} = 1$.
* **Rolling Statistics:** 30-day rolling mean = $0.4$, 30-day rolling max = $3$.
* **Calendar Features:** Month = 4 (April, marking the start of spring aircraft maintenance season), Fourier Sine term ($\sin(\frac{2\pi \cdot \text{DayOfYear}}{365}) = 0.86$).
* **Unstructured Log Feature:** Supplier maintenance advisory sentiment score = $+0.7$ (indicating heightened inspection frequency).

**Computation:**
1. The feature vector is assembled: $[0, 2, 1, 0.4, 3, 0.86, 0.7]$.
2. The GBDT model evaluates the splits. Tree 1 checks if Month is peak season ($\ge 3$) and if rolling mean $> 0.2$. Both conditions are true.
3. The leaf nodes sum the gradient adjustments, yielding a base raw prediction of $1.8$ units for the next 30 days.
4. Applying the asymmetric penalty multiplier ($1.2\times$ for under-forecast risk), the final adjusted forecast is **2.2 units**. Since fractional parts cannot be ordered, this is rounded up to **3 units** for inventory stocking buffers.

---

## Evaluation plan and success metrics

### Offline Metrics
* **Root Mean Squared Scaled Error (RMSSE):** Compares our model's squared error against a naïve seasonal baseline.
  $$\text{RMSSE} = \sqrt{\frac{\sum_{t=n+1}^{n\hphantom{0}h} (y_t - \hat{y}_t)^2 / h}{\frac{1}{n-1} \sum_{t=2}^{n} (y_t - y_{t-1})^2}}$$
* **WAPE (Weighted Absolute Percentage Error):** Ensures high-volume SKUs do not get overshadowed by noisy low-volume SKUs.
  $$\text{WAPE} = \frac{\sum |y_t - \hat{y}_t|}{\sum y_t}$$

### Online / Business Metrics
* **Stockout Rate:** Percentage of customer orders unfulfilled due to zero inventory (Target: $< 1.5\%$).
* **Inventory Holding Value:** Total capital tied up in excess safety stock (Target: 20% reduction YoY).

---

## Deployment, monitoring, and safety

* **Privacy & Security:** Inventory data is internal, but supplier contract embeddings must be processed within secure enterprise VPC boundaries to prevent proprietary supply chain leakages.
* **Observability:** Track data drift daily using Population Stability Index (PSI) on feature distributions. If incoming feature distributions drift past a threshold of 0.25, trigger an automated retraining alert.
* **Human Escalation:** Any SKU experiencing greater than a 300% demand surge week-over-week automatically bypasses automated purchasing and routes to a human supply chain planner for review.

---

## Trade-offs and failure modes

* **Trade-off:** GBDT models cannot extrapolate trends outside historical bounds. If global aviation demand doubles permanently overnight, the model will lag until new training data reflects the shift.
* **Failure Mode (Cold Start):** New parts lack historical lags. *Mitigation:* Fall back to hierarchical forecasting, grouping new parts by equipment category and inheriting aggregate category demand curves.
* **Failure Mode (Intermittent Spikes):** Extreme outliers caused by rare emergency part orders can distort gradient boosting trees. *Mitigation:* Winsorize extreme demand values or model demand frequency and severity separately (Croston's method adapted for ML).

---

## 90-second interview answer

*"To solve AeroSpares Corp's inventory forecasting crisis, I would move away from legacy moving averages and unvalidated random splits, implementing a robust GBDT pipeline with rolling-origin temporal cross-validation. First, I’d engineer multi-scale features—capturing rolling statistics, cyclical Fourier seasonality terms, and embedding insights from unstructured supplier maintenance logs. Second, I would enforce strict temporal validation to completely eliminate look-ahead bias and mirror real-world deployment. Finally, because stockouts cost five times more than holding excess inventory, I'd optimize our loss function using asymmetric pinball loss to bias predictions toward preventing grounded aircraft, while establishing daily PSI drift monitoring to trigger automated retraining when feature distributions shift."*

---

## Likely follow-up questions and answer outlines

1. **Interviewer:** *"How do you handle intermittent demand where 70% of your target values are zero?"*
   * **Answer Outline:** Discuss two-part models (zero-probability classification combined with regression for non-zero magnitudes) or Poisson/Negative Binomial regression objectives natively supported by modern GBDTs.
2. **Interviewer:** *"Why not use a transformer-based time-series model (like PatchTST or TimeGPT) instead of GBDTs?"*
   * **Answer Outline:** Acknowledge that foundation models for time series are emerging, but highlight that GBDTs offer faster training times, lower inference costs, native interpretability via SHAP, and superior handling of heterogeneous tabular exogenous features without requiring massive GPU infrastructure.
3. **Interviewer:** *"How do you prevent data leakage when calculating rolling features?"*
   * **Answer Outline:** Explain that rolling features must be calculated using strictly past data relative to index $t$ (e.g., shifting the dataframe before computing rolling windows) and ensuring feature engineering occurs *inside* each cross-validation fold, never globally prior to splitting.

---

## Study checklist

- [ ] Practice coding a rolling-origin time-series cross-validation iterator in Python (`pandas` or `scikit-learn`).
- [ ] Review the mathematical formulation of Fourier terms for modeling multi-frequency seasonality.
- [ ] Understand how asymmetric loss functions (pinball or custom custom objective functions) alter tree-based gradient optimization.
- [ ] Study the differences between global models (one model for all SKUs) versus local models (one model per SKU).
- [ ] Refresh your knowledge on Population Stability Index (PSI) and feature drift detection mechanisms.

*Note: The case study above, including all company names, operational figures, data distributions, and sample results, is a fictional scenario designed exclusively for technical interview preparation and practice. It does not represent verified business outcomes or capabilities from any real-world entity.*
