# AI-generated illustrative interview demo. Review before running.
import random

def main() -> None:
    # Set seed for deterministic synthetic validation scores and true labels
    random.seed(42)

    # Simulate 1,000 validation transactions
    # 0 = Legitimate, 1 = Fraud
    n_samples = 1000
    true_labels = [1 if i < 40 else 0 for i in range(n_samples)]
    random.shuffle(true_labels)

    # Generate synthetic predicted risk probabilities aligned with true labels
    predicted_probs = []
    for label in true_labels:
        if label == 1:
            # Fraud transactions tend to have higher risk scores
            predicted_probs.append(round(random.uniform(0.55, 0.99), 4))
        else:
            # Legitimate transactions tend to have lower risk scores
            predicted_probs.append(round(random.uniform(0.01, 0.45), 4))

    # Business cost parameters per the case study
    cost_fn = 1200.0  # False Negative: Average financial loss per fraudulent transaction
    cost_fp = 45.0    # False Positive: Customer lifetime value lost due to a false decline
    cost_review = 15.0 # Manual Review operational cost (applied in uncertainty band)

    # Threshold sweep to find optimal decision boundary minimizing total cost
    best_threshold = 0.5
    min_total_cost = float('inf')

    # Evaluate thresholds from 0.05 to 0.95
    thresholds = [round(t * 0.01, 2) for t in range(5, 96, 5)]

    for t in thresholds:
        current_cost = 0.0
        for label, prob in zip(true_labels, predicted_probs):
            if prob >= t:
                # Predicted Positive (Auto-Decline or flagged)
                if label == 0:
                    current_cost += cost_fp
            else:
                # Predicted Negative (Auto-Approve)
                if label == 1:
                    current_cost += cost_fn

        if current_cost < min_total_cost:
            min_total_cost = current_cost
            best_threshold = t

    print("=== Fraud Classification Cost-Sensitive Threshold Optimization ===")
    print(f"Evaluated Transactions: {n_samples}")
    print(f"Optimal Decision Threshold: {best_threshold}")
    print(f"Minimum Total Expected Cost: ${min_total_cost:,.2f}")

if __name__ == "__main__":
    main()
