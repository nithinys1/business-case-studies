# AI-generated illustrative interview demo. Review before running.
"""
Demonstration of Split Conformal Prediction for Cold-Start Probabilistic Forecasting.
Illustrates how to wrap a baseline point/quantile predictor to guarantee valid
empirical coverage intervals on out-of-distribution or cold-start entities.
"""

import math

def pinball_loss(y_true: float, y_pred: float, tau: float) -> float:
    """Computes pinball (quantile) loss for a single observation."""
    diff = y_true - y_pred
    return max(tau * diff, (tau - 1.0) * diff)

def main() -> None:
    # 1. Deterministic synthetic calibration residuals (simulating holdout data)
    # Suppose we have true delivery times and point predictions from our base model.
    # Non-conformity score S_i = |y_true - y_pred|
    calibration_scores = [1.2, 0.4, 2.1, 0.8, 1.9, 0.3, 1.5, 2.7, 0.9, 1.1]
    
    # 2. Target confidence level (1 - alpha), e.g., 80% coverage -> alpha = 0.20
    alpha = 0.20
    n = len(calibration_scores)
    
    # Sort non-conformity scores
    sorted_scores = sorted(calibration_scores)
    
    # Compute the quantile index for split conformal prediction
    # index = ceil((n + 1) * (1 - alpha)) - 1 (0-indexed)
    index = math.ceil((n + 1) * (1.0 - alpha)) - 1
    index = max(0, min(index, n - 1))
    
    conformal_margin = sorted_scores[index]
    
    # 3. Simulate a new cold-start corridor prediction request
    payload_weight_kg = 5.0
    elevation_change_m = 200.0
    
    # Base model point prediction (e.g., median delivery time in minutes)
    base_point_pred = 12.5 + (0.5 * payload_weight_kg) + (0.01 * elevation_change_m)
    
    # 4. Construct Calibrated Prediction Interval
    lower_bound = max(0.0, base_point_pred - conformal_margin)
    upper_bound = base_point_pred + conformal_margin
    
    # Print concise results
    print("=== AeroTransit Cold-Start Conformal Forecasting Demo ===")
    print(f"Target Coverage Level: {int((1.0 - alpha) * 100)}%")
    print(f"Calibration Margin (epsilon): {conformal_margin:.2f} minutes")
    print(f"Base Point Prediction: {base_point_pred:.2f} minutes")
    print(f"Calibrated Prediction Interval: [{lower_bound:.2f}, {upper_bound:.2f}] minutes")

if __name__ == "__main__":
    main()
