# AI-generated illustrative interview demo. Review before running.
"""
Demonstration of LLM Judge Calibration & Agreement Metrics (QWK)
Using Python standard library (deterministic synthetic data, no external dependencies).
"""

def calculate_quadratic_weighted_kappa(y_true: list[int], y_pred: list[int], min_rating: int = 1, max_rating: int = 5) -> float:
    """
    Computes Quadratic Weighted Kappa (QWK) between human gold-standard ratings
    and LLM judge ratings on an ordinal scale (e.g., 1 to 5).
    """
    num_ratings = max_rating - min_rating + 1
    
    # Initialize confusion matrix
    confusion_matrix = [[0.0 for _ in range(num_ratings)] for _ in range(num_ratings)]
    for true_val, pred_val in zip(y_true, y_pred):
        confusion_matrix[true_val - min_rating][pred_val - min_rating] += 1.0

    total = sum(sum(row) for row in confusion_matrix)
    if total == 0:
        return 0.0

    # Initialize weight matrix for ordinal disagreement penalties
    weight_matrix = [[0.0 for _ in range(num_ratings)] for _ in range(num_ratings)]
    for i in range(num_ratings):
        for j in range(num_ratings):
            weight_matrix[i][j] = ((i - j) ** 2) / ((num_ratings - 1) ** 2)

    # Calculate expected ratings matrix based on outer product of marginals
    true_hist = [sum(row) for row in confusion_matrix]
    pred_hist = [sum(confusion_matrix[i][j] for i in range(num_ratings)) for j in range(num_ratings)]

    expected_matrix = [[0.0 for _ in range(num_ratings)] for _ in range(num_ratings)]
    for i in range(num_ratings):
        for j in range(num_ratings):
            expected_matrix[i][j] = (true_hist[i] * pred_hist[j]) / total

    # Normalize matrices
    num_rows = len(confusion_matrix)
    num_cols = len(confusion_matrix[0])
    
    observed_sum = sum(
        confusion_matrix[i][j] * weight_matrix[i][j]
        for i in range(num_rows) for j in range(num_cols)
    )
    expected_sum = sum(
        expected_matrix[i][j] * weight_matrix[i][j]
        for i in range(num_rows) for j in range(num_cols)
    )

    if expected_sum == 0:
        return 1.0 if observed_sum == 0 else 0.0

    qwk = 1.0 - (observed_sum / expected_sum)
    return qwk


def simulate_judge_calibration() -> None:
    # Synthetic gold-standard clinician annotations (1-5 Likert scale)
    human_gold_standards = [5, 4, 3, 5, 2, 1, 4, 5, 3, 2, 5, 4, 1, 3, 5, 4, 2, 3, 5, 4]

    # Uncalibrated zero-shot LLM judge outputs (suffering from verbosity / optimism bias)
    uncalibrated_llm_preds = [5, 5, 4, 5, 4, 2, 5, 5, 4, 3, 5, 5, 2, 4, 5, 5, 3, 4, 5, 5]

    # Calibrated prompt LLM judge outputs (with Chain-of-Thought & strict rubrics)
    calibrated_llm_preds   = [5, 4, 3, 5, 2, 1, 4, 5, 3, 2, 5, 4, 1, 3, 5, 4, 2, 3, 4, 4]

    qwk_uncalibrated = calculate_quadratic_weighted_kappa(human_gold_standards, uncalibrated_llm_preds)
    qwk_calibrated = calculate_quadratic_weighted_kappa(human_gold_standards, calibrated_llm_preds)

    print("=== Aura Health LLM Judge Calibration Demo ===")
    print(f"Dataset Size: {len(human_gold_standards)} evaluation examples")
    print(f"Target QWK Threshold: >= 0.75\n")
    print(f"Uncalibrated Judge QWK: {qwk_uncalibrated:.3f} (Status: FAILED REGRESSION GATE)")
    print(f"Calibrated Judge QWK:   {qwk_calibrated:.3f}   (Status: PASSED PROMOTION GATE)")


def main() -> None:
    simulate_judge_calibration()


if __name__ == "__main__":
    main()
