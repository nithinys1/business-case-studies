# AI-Generated Daily Case Study: Forecasting: uncertainty, calibration, and cold-start behavior

**Practice date:** 2026-12-22  
**Run slot:** 15:00 India Standard Time  
**Disclosure:** AI-generated interview practice; scenario and example metrics are illustrative.

## Role focus and learning goals

This guide prepares candidates for senior technical interviews targeting GenAI Engineer, LLM Engineer, Hybrid AI/ML Engineer, ML Engineer, NLP Engineer, or AI Scientist roles. The core focus is **Forecasting under uncertainty, model calibration, and cold-start behavior**, blending traditional statistical/machine learning time-series methods with modern Large Language Model (LLM) and retrieval-augmented workflows.

### Learning Goals
1. **Uncertainty Quantification (UQ):** Moving beyond point predictions to generate calibrated prediction intervals (e.g., via conformal prediction, quantile regression, or probabilistic autoregression).
2. **Probability Calibration:** Ensuring that predicted probabilities or confidence intervals reflect empirical frequencies (e.g., avoiding overconfident LLM generations or miscalibrated regression bounds).
3. **Cold-Start Handling:** Solving the zero-data or sparse-data problem for newly introduced entities, SKUs, or contexts by transferring prior knowledge via textual descriptions, metadata, and foundation model embeddings.
4. **Hybrid System Architecture:** Effectively combining structured numerical time-series pipelines with unstructured contextual data processed via LLMs/Retrieval-Augmented Generation (RAG).

---

## Interview scenario

### Business Context
You are a senior ML/AI engineer at **AetherSupply**, a fictional global B2B industrial component marketplace. AetherSupply lists millions of niche, highly specialized parts sourced from third-party manufacturers.

### User
Category Managers and Supply Chain Planners who must manually set monthly inventory holding targets and reorder points for thousands of low-turnover, highly volatile industrial parts.

### Symptom
Planners are experiencing widespread inventory failures. For newly onboarded parts (cold-start), forecasts are entirely missing or wildly inaccurate, leading to either stockouts of mission-critical components or massive overstocking of obsolete parts. Furthermore, existing numerical forecasting models output single-point estimates without confidence bounds, leaving planners blind to demand volatility and tail risk.

### Impact
Stockouts of critical industrial components cause costly downtime for industrial buyers, while overstocking ties up working capital. Planners spend hours manually overriding automated forecasts using anecdotal supplier notes, PDFs, and unstructured product specifications.

### Precise Problem to Solve
Design a hybrid forecasting system that:
1. Generates reliable, calibrated probabilistic forecasts (prediction intervals) for established items.
2. Solves the cold-start problem for newly listed parts by ingesting unstructured product metadata, technical datasheets, and category analogs using modern embedding/LLM techniques.
3. Quantifies and communicates uncertainty so that inventory planners can make risk-informed stock decisions.

---

## Problem diagnosis and root cause

### Root-Cause Hypotheses
1. **Hypothesis A (Cold-Start Information Gap):** Traditional numerical models (e.g., exponential smoothing, gradient-boosted trees) rely purely on historical numeric
 transaction logs. When an item has zero or near-zero history, these models fail because they cannot interpret unstructured semantic signals (e.g., "heavy-duty hydraulic valve compatible with Series-4 units").
2. **Hypothesis B (Miscalibration and Point-Prediction Blindness):** Existing models output a single expected value (Mean Squared Error optimized). They do not model heteroscedasticity or demand intermittency, resulting in catastrophic under-estimation of peak demand tails.
3. **Hypothesis C (Unstructured Context Isolation):** Rich contextual signals buried in manufacturer PDFs, specification sheets, and supply chain notes are locked away from the numerical forecasting pipeline.

### Evidence to Confirm or Reject
* **Feature Importance & Ablation Logs:** Check if cold-start errors correlate strictly with age-in-catalog. If adding text embeddings drastically reduces error on items with $<30$ days of history, Hypothesis A is confirmed.
* **Reliability Diagrams (Calibration Curves):** Evaluate whether empirical coverage matches nominal coverage (e.g., do nominal 90% prediction intervals actually capture 90% of observed outcomes?). If coverage sits at 60%, Hypothesis B is confirmed.

---

## Requirements, constraints, and assumptions

### Requirements
* **Probabilistic Output:** Must produce prediction intervals (e.g., P10, P50, P90) alongside point forecasts.
* **Cold-Start Integration:** Must ingest unstructured text descriptions, technical specifications, and category taxonomies to bootstrap forecasts for new parts.
* **Scalability:** Must support weekly batch inference across 500,000+ active SKUs while keeping latency within operational batch windows (under 4 hours total).

### Constraints
* **Latency & Compute:** Heavy LLM calls must be restricted to cold-start feature extraction and periodic semantic clustering; primary forecasting inference must run efficiently on CPU/GPU clusters without expensive per-timestep LLM generation loops.
* **Data Privacy:** Supplier datasheets and internal margin data cannot be sent to third-party model APIs without strict data-processing agreements (DPAs) or zero-retention policies.

### Assumptions
* Historical transaction logs are available and clean for established SKUs.
* Unstructured manufacturer metadata (PDFs, spec sheets) is accessible in a central data lakehouse.

---

## Assumptions, limits, and facts to verify

*Note: In an actual interview or production deployment, verify the following claims against current primary documentation, internal enterprise agreements, and compliance reviews.*

* **Model Licensing & API Terms:** Verify whether commercial LLM provider endpoints guarantee zero data retention for fine-tuning or inference payloads.
* **Inference Costs:** Confirm token-cost projections for batch embedding generation across millions of product manuals.
* **Vector Database Scalability:** Verify whether the chosen vector database tier supports hybrid search (dense vector + sparse keyword) at the required QPS and latency limits.
* **Conformal Prediction Validity:** Confirm that exchangeability assumptions hold for the industrial supply chain data across seasonal shifts.

---

## Clarifying questions to ask

1. *"Are we forecasting intermittent demand (many periods with zero sales), or is demand continuous for established items?"*
   *(Interviewer guidance: Assume mixed demand—high volume for standard fasteners, highly intermittent for heavy machinery components.)*
2. *"What is the acceptable latency for a planner requesting an ad-hoc cold-start forecast when onboarding a new SKU?"*
   *(Interviewer guidance: Asynchronous batch processing overnight is acceptable, but on-demand re-forecasting should take under 5 seconds.)*
3. *"How do we handle supply chain disruptions or macro shocks that aren't reflected in historical sales?"*
   *(Interviewer guidance: The system should allow planners to inject textual scenario overrides that modulate the forecast.)*

---

## Problem framing: ML, GenAI, or hybrid?

* **Conventional ML Approach:** Gradient-boosted decision trees (GBDTs) with engineered lag features and quantile loss objectives. Excellent for established tabular data, but fails completely on cold-start items lacking historical rows.
* **Pure GenAI / LLM Approach:** Prompting an LLM to read a product description and directly output numerical sales forecasts. Highly unreliable for precise numeric calculations, prone to hallucinations, computationally expensive, and difficult to calibrate.
* **Hybrid Approach (Recommended):** Use **Retrieval-Augmented Generation (RAG) and Embedding-based Transfer Learning** to map unstructured cold-start text into numerical feature spaces, combined with a **probabilistic gradient-boosted tree / deep time-series architecture** to generate calibrated prediction intervals. This leverages LLMs where they excel (semantic understanding, unstructured data parsing) and traditional ML where it excels (tabular numerical forecasting, calibration).

---

## Recommended solution and architecture

### System Architecture & Data Flow

```
[Unstructured Datasheets / PDFs] 
       │
       ▼
[Parsing & Chunking] ──► [Embedding Model] ──► [Vector Database (Analog Retrieval)]
                                                          │
[Historical Sales Logs] ──► [Feature Store] ◄─────────────┘
                                  │
                                  ▼
                   [Probabilistic GBDT / Deep Forecaster]
                                  │
                                  ▼
                   [Conformal Prediction Calibration]
                                  │
                                  ▼
                   [Downstream Inventory Planner UI (P10, P50, P90)]
```

### End-to-End Request Trace
1. **Ingestion & Cold-Start Setup:** A new SKU is added with a PDF spec sheet. The document is parsed, chunked, and embedded into a vector database.
2. **Analog Retrieval:** The system queries the vector database for the top $K$ most semantically similar established SKUs based on technical specifications.
3. **Feature Construction:** Historical sales velocity, seasonality indices, and price points of these analogs are aggregated into "prior" pseudo-features for the new SKU.
4. **Forecasting Inference:** A quantile-loss gradient boosted tree ingests both the pseudo-features (for cold-start) and true history (for established items) to output P10, P50, and P90 demand forecasts.
5. **Post-Processing Calibration:** Conformal prediction wrappers adjust intervals to ensure empirical coverage guarantees.

---

## Why these tools and techniques?

* **Embedding Models (e.g., Domain-tuned Transformers):** Convert raw product specifications into dense vector representations. Fits cold-start bridging by finding historical structural analogs. Risk: Out-of-vocabulary technical jargon. Mitigation: Domain-adapted embedding models.
* **Vector Databases:** Enable rapid nearest-neighbor similarity search for analog retrieval. Cost: Memory and indexing overhead. Simpler alternative: Exact nearest-neighbor matrix multiplication if SKU count is under 10,000.
* **Quantile Regression GBDTs / Deep Probabilistic Models:** Directly optimize for pinball loss across multiple quantiles (e.g., 0.1, 0.5, 0.9) to yield uncertainty bounds without assuming a rigid parametric Gaussian error distribution.
* **Conformal Prediction:** A distribution-free calibration technique wrapping any base forecaster to guarantee finite-sample coverage validity. Fits the requirement for rigorous uncertainty quantification.

---

## Step-by-step implementation

1. **Data Preparation & Parsing:**
   * Ingest historical sales time-series into a feature store.
   * Parse manufacturer PDFs into clean markdown text; extract structured attributes (voltage, material, weight) using lightweight extraction models.
2. **Embedding & Vector Indexing:**
   * Generate dense embeddings for all product descriptions and specs. Store in a managed vector database with metadata filtering (e.g., category ID).
3. **Cold-Start Analog Mapping:**
   * For new SKUs with zero history ($T = 0$), query the vector store for top-$K$ historical neighbors. Compute weighted average sales velocity as prior features.
4. **Baseline Modeling:**
   * Train a standard Mean Squared Error GBDT as a naive baseline, and a median-regressing GBDT as a robust baseline.
5. **Probabilistic Forecasting & Calibration:**
   * Train multi-quantile GBDTs optimizing pinball loss ($\mathcal{L}_{q}$).
   * Apply split conformal prediction on a held-out calibration set to scale prediction intervals.
6. **Rollout & Integration:**
   * Deploy batch inference jobs via orchestration pipelines; expose forecasts through an internal dashboard for supply chain planners.

---

## Worked example

### Hypothetical Inputs
* **Target Item:** SKU-99901 (New hydraulic seal, operating pressure 3000 PSI, nitrile rubber).
* **Catalog History:** 0 days of sales history.
* **Retrieved Analogs:** SKU-1042 (Pressure 2800 PSI, nitrile rubber, avg monthly sales = 45 units, std dev = 12) and SKU-3088 (Pressure 3200 PSI, synthetic rubber, avg monthly sales = 52 units, std dev = 15).

### Calculation Steps
1. **Analog Aggregation:** Compute similarity-weighted average base demand prior $\hat{Y}_{\text{prior}} = 47$ units/month.
2. **Uncertainty Expansion:** Because SKU-99901 is cold-start, add an epistemic uncertainty penalty scaling factor $\alpha = 1.3$.
3. **Quantile Outputs:**
   * **P10 (Optimistic Lower Bound):** $\hat{Y}_{0.1} = \max(0, 47 - (1.645 \times 13.5 \times 1.3)) \approx 0$ units.
   * **P50 (Median Point Forecast):** $\hat{Y}_{0.5} = 47$ units.
   * **P90 (Conservative Upper Bound):** $\hat{Y}_{0.9} = 47 + (1.645 \times 13.5 \times 1.3) \approx 76$ units.

### Output Interpretation
The inventory planner sees that while expected monthly demand is 47 units, demand could reach up to 76 units with 90% confidence, allowing them to size safety stock appropriately without over-ordering.

---

## Evaluation plan and success metrics

### Offline Metrics
* **Pinball Loss (Quantile Loss):** Measures the accuracy of probabilistic quantile forecasts.
  $$\mathcal{L}_q(y, \hat{y}_q) = \max\left(q(y - \hat{y}_q), (1-q)(\hat{y}_q - y)\right)$$
* **Prediction Interval Coverage Probability (PICP):** Evaluates calibration. For a nominal 90% interval, PICP measures the empirical percentage of actual values falling between P05 and P95.
* **Mean Absolute Scaled Error (MASE):** Evaluates point forecast accuracy relative to a naive seasonal baseline.

### Online Business Metrics
* **Stockout Rate:** Percentage of order cycles resulting in zero inventory.
* **Inventory Holding Value:** Total capital tied up in safety stock across cold-start and established SKUs.
* **Planner Override Rate:** Frequency with which human planners manually modify automated forecasts (lower rate indicates higher trust).

### AI Scientist Rigor
* **Ablation Studies:** Compare model performance with vs. without RAG analog features to isolate the exact lift provided by unstructured text embeddings in cold-start scenarios.
* **Randomized Control Split:** Evaluate cold-start forecasts across newly onboarded categories using temporal cross-validation to prevent look-ahead bias and data leakage.

---

## Deployment, monitoring, and safety

* **Data Drift & Concept Drift Monitoring:** Continuously track shifts in embedding distributions of newly ingested documents and Kolmogorov-Smirnov tests on sales feature distributions.
* **Latency & Cost Guardrails:** Cache vector retrieval results for static product descriptions; run batch inference asynchronously outside peak hours.
* **Human-in-the-Loop Safeguards:** If an item's prediction interval width exceeds a critical uncertainty threshold, flag the SKU for mandatory planner review rather than automated reordering.

---

## Trade-offs and failure modes

* **Trade-off (Complexity vs. Interpretability):** Deep probabilistic models can capture complex temporal dependencies but are harder for inventory planners to audit than transparent GBDTs with engineered features.
* **Failure Mode (Semantic Hallucination):** Vector retrieval might match a product description to an analog based on shared buzzwords (e.g., "heavy duty") rather than core functional physics, leading to poor cold-start priors.
* **Mitigation:** Require category manager validation for top retrieved analogs during the initial onboarding period.

---

## 90-second interview answer

"To solve AetherSupply's forecasting challenge—balancing cold-start volatility with rigorous uncertainty quantification—I propose a hybrid AI architecture. Instead of relying solely on sparse historical sales data or unreliable pure-LLM generation, we combine structured time-series features with unstructured semantic understanding. 

We parse manufacturer specifications and PDFs into a vector database to identify historical analog products for newly onboarded cold-start SKUs, generating reliable prior features. We then feed these priors and historical logs into a quantile regression gradient-boosted tree to output calibrated probabilistic intervals—specifically P10, P50, and P90. Finally, we apply conformal prediction to guarantee empirical coverage validity. This hybrid approach ensures inventory planners receive actionable risk bounds, slashing stockouts while protecting working capital."

---

## Likely follow-up questions and answer outlines

1. **Interviewer:** *"How do you ensure your prediction intervals are well-calibrated and not just arbitrary numbers?"*
   * **Answer Outline:** Discuss Split Conformal Prediction. Explain that we hold out a calibration dataset not used during training, compute non-conformity scores (e.g., absolute errors), and use the empirical quantile of those scores to widen or narrow the prediction bands to guarantee target coverage (e.g., 90%).
2. **Interviewer:** *"What happens if the vector database retrieves irrelevant analogs for a truly unprecedented new product category?"*
   * **Answer Outline:** Address fallback mechanisms. Measure maximum cosine similarity scores against a threshold; if similarity falls below the threshold, fall back to a hierarchical category-level median baseline and flag the SKU for immediate human review.
3. **Interviewer:** *"How do you handle computational costs when scaling this to millions of SKUs?"*
   * **Answer Outline:** Emphasize batch processing separation. Text embedding and analog retrieval occur asynchronously upon SKU creation. Forecasting inference runs in scheduled batch jobs over tabular features, avoiding expensive per-step LLM calls during nightly forecasting runs.

---

## Study checklist

- [ ] Master the mathematical formulation of Pinball Loss and Quantile Regression.
- [ ] Understand Split Conformal Prediction and how it guarantees finite-sample coverage.
- [ ] Practice designing hybrid retrieval-augmented tabular ML pipelines.
- [ ] Review methods for evaluating probabilistic calibration (Reliability diagrams, PICP, MPIW).
- [ ] Understand cold-start mitigation strategies using embeddings and transfer learning.

***

*Disclaimer: The fictional business scenario, company name, architecture, sample data, and results presented in this guide are strictly illustrative interview practice exercises and do not represent verified business outcomes or operational benchmarks.*
