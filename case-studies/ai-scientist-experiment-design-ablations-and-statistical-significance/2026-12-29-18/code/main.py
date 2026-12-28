# AI-generated illustrative interview demo. Review before running.
import random

def bootstrap_confidence_interval(control_scores: list[float], treatment_scores: list[float], num_samples: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Computes bootstrap confidence intervals for the paired mean difference 
    between treatment and control evaluation runs.
    """
    rng = random.Random(seed)
    n = len(control_scores)
    differences = []

    for _ in range(num_samples):
        # Sample with replacement
        sample_ctrl = [control_scores[rng.randrange(n)] for _ in range(n)]
        sample_trt = [treatment_scores[rng.randrange(n)] for _ in range(n)]
        
        mean_ctrl = sum(sample_ctrl) / n
        mean_trt = sum(sample_trt) / n
        differences.append(mean_trt - mean_ctrl)

    differences.sort()
    mean_diff = sum(differences) / num_samples
    ci_lower = differences[int(0.025 * num_samples)]
    ci_upper = differences[int(0.975 * num_samples)]

    return mean_diff, ci_lower, ci_upper

def main() -> None:
    # Deterministic synthetic evaluation scores (Faithfulness metric [0, 1])
    # representing N=100 compliance queries across baseline (control) vs ablation (treatment).
    seed = 20261229
    rng = random.Random(seed)

    # Control: Production pipeline with cross-encoder reranker
    control_scores = [min(1.0, max(0.0, rng.gauss(0.92, 0.05))) for _ in range(100)]
    
    # Treatment: Ablation removing the cross-encoder reranker
    treatment_scores = [min(1.0, max(0.0, rng.gauss(0.82, 0.07))) for _ in range(100)]

    mean_diff, ci_lower, ci_upper = bootstrap_confidence_interval(
        control_scores, treatment_scores, num_samples=1000, seed=seed
    )

    print("Aetheris AI Scientist Experiment Demo: Ablation & Uncertainty Quantification")
    print(f"Evaluated Queries (N): {len(control_scores)}")
    print(f"Control Mean Faithfulness: {sum(control_scores)/len(control_scores):.4f}")
    print(f"Treatment (No-Reranker) Mean Faithfulness: {sum(treatment_scores)/len(treatment_scores):.4f}")
    print(f"Mean Performance Delta (Treatment - Control): {mean_diff:.4f}")
    print(f"95% Bootstrap Confidence Interval of Delta: [{ci_lower:.4f}, {ci_upper:.4f}]")
    
    if ci_upper < 0:
        print("Conclusion: Reject Null Hypothesis. The cross-encoder reranker provides a statistically significant positive contribution to answer faithfulness.")
    else:
        print("Conclusion: Fail to Reject Null Hypothesis. Performance difference is inconclusive or not statistically significant.")

if __name__ == "__main__":
    main()
