# AI-generated illustrative interview demo. Review before running.
import math


def generate_synthetic_series(days: int = 365) -> list[float]:
    """Generates deterministic synthetic daily demand data with weekly seasonality

    and a slight upward trend.
    """
    data = []
    for day in range(days):
        # Base trend + weekly seasonality (sine wave) + deterministic pseudo-noise
        trend = 10.0 + (0.01 * day)
        weekly = 3.0 * math.sin(2.0 * math.pi * (day % 7) / 7.0)
        noise = 1.0 * math.sin(day * 12.34)  # Deterministic pseudo-random pattern
        val = max(0.0, trend + weekly + noise)
        data.append(val)
    return data


def rolling_origin_splits(
    data_length: int, train_window: int, horizon: int, step: int
):
    """Yields train and validation index ranges for rolling-origin temporal CV.

    Prevents look-ahead bias by ensuring validation data strictly follows
    training data.
    """
    start_idx = train_window
    while start_idx + horizon <= data_length:
        train_indices = list(range(start_idx))
        val_indices = list(range(start_idx, start_idx + horizon))
        yield train_indices, val_indices
        start_idx += step


def compute_naive_forecast(train_data: list[float], horizon: int) -> list[float]:
    """Simple baseline: uses the last observed value as the forecast for the

    entire horizon (persistence model).
    """
    last_value = train_data[-1]
    return [last_value] * horizon


def evaluate_wape(actuals: list[float], forecasts: list[float]) -> float:
    """Computes Weighted Absolute Percentage Error (WAPE)."""
    abs_errors = sum(abs(a - f) for a, f in zip(actuals, forecasts))
    total_actual = sum(actuals)
    if total_actual == 0.0:
        return 0.0
    return abs_errors / total_actual


def main() -> None:
    print("AeroSpares Corp - Demand Forecasting Temporal Validation Demo")
    print("----------------------------------------------------------")

    # 1. Generate synthetic demand history (1 year of daily data)
    series = generate_synthetic_series(days=365)
    print(f"Generated synthetic demand dataset: {len(series)} days.")

    # 2. Configure rolling-origin temporal cross-validation parameters
    train_window = 90  # Use 90 days of history to train
    horizon = 7  # Forecast 7 days ahead
    step = 30  # Roll forward by 30 days each fold

    print(
        f"\nRunning Rolling-Origin Cross-Validation (Train Window: {train_window}d, Horizon: {horizon}d):"
    )

    fold_wapes = []
    fold_count = 0

    for train_idx, val_idx in rolling_origin_splits(
        len(series), train_window, horizon, step
    ):
        fold_count += 1
        train_data = [series[i] for i in train_idx]
        val_actuals = [series[i] for i in val_idx]

        # Generate persistence forecast (naive baseline mimicking legacy heuristics)
        forecasts = compute_naive_forecast(train_data, horizon)

        # Evaluate performance using WAPE (business-aligned error metric)
        wape = evaluate_wape(val_actuals, forecasts)
        fold_wapes.append(wape)

        print(
            f"  - Fold {fold_count}: Train ends at day {train_idx[-1]}, "
            f"Val range [{val_idx[0]}..{val_idx[-1]}], WAPE: {wape:.4f}"
        )

    # 3. Summarize results
    mean_wape = sum(fold_wapes) / len(fold_wapes) if fold_wapes else 0.0
    print("\nValidation Summary:")
    print(f"  - Total evaluation folds: {fold_count}")
    print(f"  - Mean Out-of-Sample WAPE: {mean_wape:.4f}")
    print(
        "  - Status: Temporal splits executed successfully without data leakage."
    )


if __name__ == "__main__":
    main()
