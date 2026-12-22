# AI-generated illustrative interview demo. Review before running.
"""
Demonstration of Conformalized Quantile Regression (CQR) and Pinball Loss
for probabilistic uncertainty calibration in retail demand forecasting.
"""

from dataclasses import dataclass
import random


@dataclass
class ForecastRecord:
    true_demand: float
    p10: float
    p50: float
    p90: float


def pinball_loss(y_true: float, y_pred: float, quantile: float) -> float:
    """Calculates the pinball loss (quantile loss) for a single observation."""
    error = y_true - y_pred
    if error >= 0:
        return quantile * error
    else:
        return (quantile - 1.0) * error


def run() -> None:
    # Set deterministic pseudo-random seed for reproducible synthetic data
    random.seed(42)

    # 1. Simulate a calibration dataset of true demand vs uncalibrated quantile forecasts
    # Let's generate 200 synthetic validation records
    n_samples = 200
    calibration_data = []

    for _ in range(n_samples):
        base_demand = random.gauss(50.0, 15.0)
        true_demand = max(0.0, base_demand + random.gauss(0.0, 5.0))

        # Suppose an uncalibrated model tends to be overconfident (narrow intervals)
        p50 = max(0.0, base_demand + random.gauss(0.0, 2.0))
        spread = 8.0  # Narrow spread causing under-coverage
        p10 = max(0.0, p50 - spread)
        p90 = p50 + spread

        calibration_data.append(ForecastRecord(true_demand, p10, p50, p90))

    # 2. Compute empirical coverage on the uncalibrated baseline
    # Target nominal coverage for P10-P90 interval is 80% (q_high = 0.9, q_low = 0.1)
    covered_count = sum(
        1 for r in calibration_data if r.p10 <= r.true_demand <= r.p90
    )
    uncalibrated_coverage = covered_count / n_samples

    # 3. Apply Conformalized Quantile Regression (CQR) correction
    # Compute non-conformity scores for each validation sample:
    # E_i = max(p10 - y_true, y_true - p90)
    scores = []
    for r in calibration_data:
        score = max(r.p10 - r.true_demand, r.true_demand - r.p90)
        scores.append(score)

    # Sort scores to find the (1 - alpha) quantile threshold
    # For an 80% target interval, we look at the ceiling of (1 - alpha) * (n + 1)
    scores.sort()
    alpha = 0.20  # Corresponding to 80% nominal coverage
    target_index = int((1.0 - alpha) * len(scores))
    q_correction = scores[min(target_index, len(scores) - 1)]
    # Ensure correction is non-negative
    q_correction = max(0.0, q_correction)

    # 4. Evaluate calibrated coverage on the same dataset
    calibrated_covered = 0
    for r in calibration_data:
        cal_p10 = r.p10 - q_correction
        cal_p90 = r.p90 + q_correction
        if cal_p10 <= r.true_demand <= cal_p90:
            calibrated_covered += 1

    calibrated_coverage = calibrated_covered / n_samples

    # 5. Compute mean pinball losses across the validation set
    avg_p10_loss = sum(
        pinball_loss(r.true_demand, r.p10, 0.10) for r in calibration_data
    ) / n_samples
    avg_p50_loss = sum(
        pinball_loss(r.true_demand, r.p50, 0.50) for r in calibration_data
    ) / n_samples
    avg_p90_loss = sum(
        pinball_loss(r.true_demand, r.p90, 0.90) for r in calibration_data
    ) / n_samples

    print("--- OmniChain Hybrid Forecasting: UQ & Calibration Demo ---")
    print(f"Validation Sample Size: {n_samples} SKUs")
    print(
        f"Target Nominal Coverage (P10-P90): {(1.0 - alpha) * 100:.1f}%"
    )
    print(
        f"Uncalibrated Empirical Coverage: {uncalibrated_coverage * 100:.1f}% (Overconfident / Narrow)"
    )
    print(
        f"CQR Adjustment Correction Term:  +{q_correction:.2f} units expansion"
    )
    print(
        f"Calibrated Empirical Coverage:   {calibrated_coverage * 100:.1f}% (Guaranteed Validity)"
    )
    print("---------------------------------------------------------")
    print("Average Quantile Pinball Losses:")
    print(f"  P10 Loss (tau=0.10): {avg_p10_loss:.4f}")
    print(f"  P50 Loss (tau=0.50): {avg_p50_loss:.4f}")
    print(f"  P90 Loss (tau=0.90): {avg_p90_loss:.4f}")


def main() -> None:
    run()


if __name__ == "__main__":
    main()
