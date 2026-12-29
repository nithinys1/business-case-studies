# AI-generated illustrative interview demo. Review before running.
import math

def pinball_loss(y_true: list[float], y_pred: list[float], tau: float) -> float:
    """Compute the pinball loss (quantile loss) for a given quantile tau."""
    losses = []
    for yt, yp in zip(y_true, y_pred):
        error = yt - yp
        if error >= 0:
            losses.append(tau * error)
        else:
            losses.append((tau - 1.0) * error)
    return sum(losses) / len(losses)

def empirical_coverage(y_true: list[float], y_lower: list[float], y_upper: list[float]) -> float:
    """Compute Prediction Interval Coverage Probability (PICP)."""
    covered = sum(1 for yt, yl, yu in zip(y_true, y_lower, y_upper) if yl <= yt <= yu)
    return covered / len(y_true)

def main() -> None:
    # Deterministic synthetic actual demand values for a cold-start SKU
    y_true = [45.0, 52.0, 49.0, 61.0, 58.0, 70.0, 65.0, 72.0, 80.0, 77.0]

    # Simulated probabilistic quantile predictions (P10, P50, P90)
    # P10: lower bound (tau = 0.10)
    # P50: median expected demand (tau = 0.50)
    # P90: upper conservative buffer (tau = 0.90)
    p10_preds = [38.0, 42.0, 40.0, 50.0, 48.0, 55.0, 52.0, 58.0, 64.0, 62.0]
    p50_preds = [46.0, 51.0, 48.0, 59.0, 57.0, 68.0, 63.0, 70.0, 78.0, 75.0]
    p90_preds = [54.0, 60.0, 57.0, 68.0, 66.0, 77.0, 74.0, 82.0, 90.0, 88.0]

    # Calculate Pinball Losses
    loss_10 = pinball_loss(y_true, p10_preds, 0.10)
    loss_50 = pinball_loss(y_true, p50_preds, 0.50)
    loss_90 = pinball_loss(y_true, p90_preds, 0.90)

    # Calculate uncertainty calibration coverage ([P10, P90] interval nominal target = 80%)
    picp = empirical_coverage(y_true, p10_preds, p90_preds)

    print("=== VeloChain Hybrid Forecasting Engine UQ Demo ===")
    print(f"Sample Size (Weeks): {len(y_true)}")
    print(f"Pinball Loss (tau = 0.10): {loss_10:.4f}")
    print(f"Pinball Loss (tau = 0.50): {loss_50:.4f}")
    print(f"Pinball Loss (tau = 0.90): {loss_90:.4f}")
    print(f"Prediction Interval Coverage Probability [P10, P90]: {picp * 100.0:.1f}%")

if __name__ == "__main__":
    main()
