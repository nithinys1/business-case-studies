# AI-generated illustrative interview demo. Review before running.
class CostSensitiveThresholdOptimizer:
    """Calculates the mathematically optimal decision threshold that minimizes

    expected financial loss under severe class imbalance and asymmetric costs.
    """

    def __init__(
        self,
        cost_fn: float = 250.0,
        cost_fp_review: float = 15.0,
        cost_fp_lost_revenue: float = 10.0,
    ):
        self.c_fn = cost_fn
        self.c_fp = cost_fp_review + cost_fp_lost_revenue

    def expected_cost(
        self, y_true: list[int], y_prob: list[float], threshold: float
    ) -> float:
        """Computes the total expected financial cost for a given classification threshold."""
        total_cost = 0.0
        n = len(y_true)
        if n == 0:
            return 0.0

        for true_label, prob in zip(y_true, y_prob):
            pred_label = 1 if prob >= threshold else 0

            if true_label == 1 and pred_label == 0:
                # False Negative: Missed fraud, incur chargeback cost
                total_cost += self.c_fn
            elif true_label == 0 and pred_label == 1:
                # False Positive: Legitimate transaction blocked, incur review + friction cost
                total_cost += self.c_fp
            else:
                # True Positive or True Negative: Zero misclassification cost
                pass

        return total_cost / n

    def find_optimal_threshold(
        self, y_true: list[int], y_prob: list[float], steps: int = 101
    ) -> tuple[float, float]:
        """Sweeps thresholds from 0.0 to 1.0 to find the cost-minimizing decision boundary."""
        best_threshold = 0.5
        min_cost = float("inf")

        for i in range(steps):
            threshold = i / (steps - 1)
            current_cost = self.expected_cost(y_true, y_prob, threshold)
            if current_cost < min_cost:
                min_cost = current_cost
                best_threshold = threshold

        return best_threshold, min_cost


def main() -> None:
    # Deterministic synthetic validation dataset representing heavily imbalanced transactions
    # 0 = Legitimate (majority), 1 = Fraud (minority ~0.1% real-world, simulated here for demonstration)
    y_true = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0]
    y_prob = [0.05, 0.12, 0.15, 0.22, 0.28, 0.35, 0.42, 0.45, 0.48, 0.82, 0.08, 0.11, 0.19, 0.65, 0.02]

    # Initialize optimizer with FinGuard business cost parameters
    # C_FN = $250, C_FP_review = $15, C_FP_lost_revenue = $10 ($25 total FP cost)
    optimizer = CostSensitiveThresholdOptimizer(
        cost_fn=250.0, cost_fp_review=15.0, cost_fp_lost_revenue=10.0
    )

    default_cost = optimizer.expected_cost(y_true, y_prob, threshold=0.50)
    optimal_threshold, optimal_cost = optimizer.find_optimal_threshold(y_true, y_prob)

    print("FinGuard Fraud Classification - Dynamic Threshold Optimization Demo")
    print(f"Dataset Size: {len(y_true)} transactions")
    print(f"Default Threshold (p = 0.50) Average Cost: ${default_cost:.2f}")
    print(f"Optimal Threshold (theta*) Found: {optimal_threshold:.2f}")
    print(f"Optimal Threshold Average Cost: ${optimal_cost:.2f}")


if __name__ == "__main__":
    main()
