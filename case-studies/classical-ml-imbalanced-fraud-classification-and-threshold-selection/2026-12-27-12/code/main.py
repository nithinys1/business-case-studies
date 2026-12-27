# AI-generated illustrative interview demo. Review before running.
def main():
    # Deterministic simulation of cost-sensitive threshold selection
    # Business parameters from the case study worked example
    cost_fp = 10.0   # Cost of False Positive (analyst review + friction)
    cost_fn = 500.0  # Cost of False Negative (chargeback loss)

    # Simulated probability predictions and true labels for a validation batch
    # Format: (predicted_probability, true_label)
    # True label: 1 = Fraud, 0 = Legitimate
    eval_set = [
        (0.85, 1),
        (0.72, 1),
        (0.64, 0),
        (0.45, 1),
        (0.38, 0),
        (0.12, 1),
        (0.08, 0),
        (0.05, 0),
        (0.02, 0),
        (0.01, 0),
    ]

    # Evaluate potential thresholds
    thresholds = [0.01, 0.05, 0.50, 0.80]
    best_threshold = None
    min_total_cost = float('inf')

    print("Evaluating decision thresholds using business cost matrix:")
    print(f"Cost Matrix: FP = ${cost_fp:.2f}, FN = ${cost_fn:.2f}\n")

    for tau in thresholds:
        fp_count = 0
        fn_count = 0
        tp_count = 0
        tn_count = 0

        for prob, true_label in eval_set:
            pred_label = 1 if prob >= tau else 0
            if pred_label == 1 and true_label == 1:
                tp_count += 1
            elif pred_label == 1 and true_label == 0:
                fp_count += 1
            elif pred_label == 0 and true_label == 1:
                fn_count += 1
            elif pred_label == 0 and true_label == 0:
                tn_count += 1

        total_cost = (fp_count * cost_fp) + (fn_count * cost_fn)
        print(f"Threshold tau={tau:.2f} -> FP: {fp_count}, FN: {fn_count} | Total Cost: ${total_cost:.2f}")

        if total_cost < min_total_cost:
            min_total_cost = total_cost
            best_threshold = tau

    print(f"\nOptimal Decision Threshold (tau*): {best_threshold}")
    print(f"Minimum Expected Cost: ${min_total_cost:.2f}")

if __name__ == "__main__":
    main()
