# AI-generated illustrative interview demo. Review before running.
"""
AuraPay Fraud Classification & Threshold Optimization Demo
Python 3.12 Standard Library Only
"""

from typing import List, Tuple


def generate_synthetic_data() -> Tuple[List[float], List[int]]:
    """Generates a deterministic synthetic list of fraud probabilities and true labels.

    Simulates 1,000 transactions with a low fraud rate.
    """
    scores: List[float] = []
    labels: List[int] = []

    for i in range(1000):
        val = (i * 37 % 1000) / 1000.0
        is_fraud = 1 if i in [42, 189, 310, 755, 920] else 0
        if is_fraud:
            val = 0.65 + (i % 30) / 100.0
        else:
            val = val * 0.7
            if val > 0.9:
                val = 0.12

        scores.append(round(val, 4))
        labels.append(is_fraud)

    return scores, labels


def evaluate_cost_at_threshold(
    scores: List[float], labels: List[int], threshold: float
) -> float:
    """Calculates total financial cost using AuraPay's cost matrix.

    Cost Matrix:
      - False Positive (FP): $15
      - False Negative (FN): $300
      - True Positive (TP): -$250 (Savings)
      - True Negative (TN): $0
    """
    cost_fp = 15.0
    cost_fn = 300.0
    cost_tp = -250.0
    cost_tn = 0.0

    total_cost = 0.0

    for score, label in zip(scores, labels):
        predicted_positive = score >= threshold

        if predicted_positive and label == 1:
            total_cost += cost_tp
        elif predicted_positive and label == 0:
            total_cost += cost_fp
        elif not predicted_positive and label == 1:
            total_cost += cost_fn
        else:
            total_cost += cost_tn

    return total_cost


def main() -> None:
    scores, labels = generate_synthetic_data()

    thresholds = [0.10, 0.30, 0.50, 0.70, 0.90]
    best_threshold = thresholds[0]
    min_cost = float("inf")

    print("AuraPay Threshold Optimization Demo")
    print("-" * 40)
    print(f"{'Threshold':<12} | {'Total Cost ($)':<15}")
    print("-" * 40)

    for t in thresholds:
        cost = evaluate_cost_at_threshold(scores, labels, t)
        print(f"{t:<12.2f} | ${cost:<15.2f}")
        if cost < min_cost:
            min_cost = cost
            best_threshold = t

    print("-" * 40)
    print(
        f"Optimal Decision Threshold (t*): {best_threshold} with Net Cost/Savings: ${min_cost:.2f}"
    )


if __name__ == "__main__":
    main()
