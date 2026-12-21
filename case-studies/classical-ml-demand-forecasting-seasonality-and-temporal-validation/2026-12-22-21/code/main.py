# AI-generated illustrative interview demo. Review before running.
"""
Demonstration of core demand forecasting mechanics:
1. Leakage-free temporal train/test split (Walk-Forward Validation).
2. Lag and rolling feature engineering respecting temporal boundaries.
3. Quantile loss (Pinball loss) calculation for probabilistic forecasting.
"""

from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class WeeklyRecord:
    sku_id: str
    week_index: int
    demand: float
    promotion: int


def generate_synthetic_series(sku_id: str, num_weeks: int = 104) -> List[WeeklyRecord]:
    """Generates deterministic synthetic weekly demand data."""
    records = []
    base_demand = 50.0
    for w in range(num_weeks):
        # Deterministic seasonal pattern + promotion lift
        seasonal = 10.0 * ((w % 52) / 26.0 - 1.0)
        promo = 1 if (w % 8 == 0) or (w % 13 == 0) else 0
        promo_lift = 25.0 if promo == 1 else 0.0
        # Pseudo-random deterministic noise based on week index
        noise = ((w * 37) % 11) - 5.0
        demand = max(0.0, base_demand + seasonal + promo_lift + noise)
        records.append(WeeklyRecord(sku_id=sku_id, week_index=w, demand=demand, promotion=promo))
    return records


@dataclass
class FeatureRow:
    week_index: int
    lag_1: float
    lag_2: float
    rolling_mean_4: float
    promotion: int
    actual_demand: float


def build_features(records: List[WeeklyRecord]) -> List[FeatureRow]:
    """Engineers lag and rolling features without future leakage."""
    features = []
    # Start at week 4 to ensure sufficient history for lag/rolling features
    for i in range(4, len(records)):
        curr = records[i]
        lag_1 = records[i - 1].demand
        lag_2 = records[i - 2].demand
        rolling_window = [records[i - j].demand for j in range(1, 5)]
        rolling_mean = sum(rolling_window) / len(rolling_window)

        features.append(
            FeatureRow(
                week_index=curr.week_index,
                lag_1=lag_1,
                lag_2=lag_2,
                rolling_mean_4=rolling_mean,
                promotion=curr.promotion,
                actual_demand=curr.demand,
            )
        )
    return features


def temporal_split(
    features: List[FeatureRow], train_cutoff_week: int
) -> Tuple[List[FeatureRow], List[FeatureRow]]:
    """Splits features strictly by time to prevent leakage."""
    train = [f for f in features if f.week_index <= train_cutoff_week]
    test = [f for f in features if f.week_index > train_cutoff_week]
    return train, test


def calculate_pinball_loss(actuals: List[float], preds: List[float], quantile: float) -> float:
    """Computes average Pinball (Quantile) Loss."""
    losses = []
    for y, y_hat in zip(actuals, preds):
        error = y - y_hat
        if error >= 0:
            loss = quantile * error
        else:
            loss = (quantile - 1.0) * error
        losses.append(loss)
    return sum(losses) / len(losses)


class SimpleBaselineForecaster:
    """A naive baseline predicting P90 demand using rolling mean + safety buffer."""

    def __init__(self, quantile: float = 0.90):
        self.quantile = quantile

    def predict(self, batch: List[FeatureRow]) -> List[float]:
        preds = []
        for row in batch:
            # P90 heuristic: rolling mean scaled by promotion and quantile target
            mult = 1.35 if row.promotion == 1 else 1.15
            pred = row.rolling_mean_4 * mult
            preds.append(pred)
        return preds


def main() -> None:
    print("Initializing AetherSupply Demand Forecasting Pipeline Demo...")

    # 1. Generate synthetic data for a target SKU
    raw_data = generate_synthetic_series("Aether-Widget-X", num_weeks=104)
    print(f"Generated {len(raw_data)} weekly records for SKU 'Aether-Widget-X'.")

    # 2. Extract features (lag and rolling windows)
    feature_table = build_features(raw_data)
    print(f"Constructed {len(feature_table)} feature rows (accounting for 4-week warm-up).")

    # 3. Perform leakage-free temporal split (First 78 weeks for train, remaining for validation)
    train_set, test_set = temporal_split(feature_table, train_cutoff_week=78)
    print(f"Train set size: {len(train_set)} weeks | Test set size: {len(test_set)} weeks.")

    # 4. Fit & Predict using baseline forecaster optimized for P90 (Safety Stock)
    forecaster = SimpleBaselineForecaster(quantile=0.90)
    predictions = forecaster.predict(test_set)
    actuals = [row.actual_demand for row in test_set]

    # 5. Evaluate via Pinball Loss
    p90_loss = calculate_pinball_loss(actuals, predictions, quantile=0.90)
    print(f"Evaluation Complete. P90 Pinball Loss on Test Set: {p90_loss:.4f}")


if __name__ == "__main__":
    main()
