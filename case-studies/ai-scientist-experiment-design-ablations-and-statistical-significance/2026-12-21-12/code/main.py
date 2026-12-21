# AI-generated illustrative interview demo. Review before running.
import random

def main() -> None:
    # Set seed for deterministic synthetic results
    random.seed(42)

    print("=== AetherHealth: RAG Factorial Ablation & Statistical Significance Demo ===")
    print("Goal: Isolate causal drivers of factual hallucination across pipeline components.\n")

    # Synthetic benchmark scores (Mean Factual Accuracy across N=300 queries)
    # Factor A: Prompt Style (0 = Direct Extraction, 1 = Chain-of-Thought)
    # Factor B: Chunking Strategy (0 = Flat 500-token, 1 = Hierarchical)
    
    configurations = {
        "Cfg 0 (Baseline: CoT + Hierarchical)": [random.gauss(0.842, 0.012) for _ in range(50)],
        "Cfg 1 (Direct + Hierarchical)":         [random.gauss(0.891, 0.010) for _ in range(50)],
        "Cfg 2 (CoT + Flat)":                    [random.gauss(0.855, 0.011) for _ in range(50)],
        "Cfg 3 (Control: Direct + Flat)":        [random.gauss(0.910, 0.009) for _ in range(50)],
    }

    print(f"{'Configuration':<35} | {'Mean Accuracy':<15} | {'Std Error':<10}")
    print("-" * 68)

    summary_stats = {}
    for name, scores in configurations.items():
        mean_score = sum(scores) / len(scores)
        variance = sum((s - mean_score) ** 2 for s in scores) / (len(scores) - 1)
        std_error = (variance ** 0.5) / (len(scores) ** 0.5)
        summary_stats[name] = mean_score
        print(f"{name:<35} | {mean_score:.4f}          | {std_error:.4f}")

    print("\n--- Paired Permutation Test for Hypothesis A (Prompt Effect) ---")
    # Test whether Cfg 0 (CoT) vs Cfg 1 (Direct) difference is statistically significant
    cot_scores = configurations["Cfg 0 (Baseline: CoT + Hierarchical)"]
    direct_scores = configurations["Cfg 1 (Direct + Hierarchical)"]
    
    observed_diff = (sum(direct_scores) / len(direct_scores)) - (sum(cot_scores) / len(cot_scores))
    
    # Simple Monte Carlo permutation test approximation
    combined = cot_scores + direct_scores
    n = len(cot_scores)
    extreme_count = 0
    num_permutations = 1000

    for _ in range(num_permutations):
        random.shuffle(combined)
        perm_cot = combined[:n]
        perm_direct = combined[n:]
        perm_diff = (sum(perm_direct) / len(perm_direct)) - (sum(perm_cot) / len(perm_cot))
        if perm_diff >= observed_diff:
            extreme_count += 1

    p_value = extreme_count / num_permutations

    print(f"Observed Accuracy Gain (Direct vs CoT): +{observed_diff:.4f}")
    print(f"Empirical p-value (Permutation Test, {num_permutations} iterations): {p_value:.4f}")
    
    if p_value < 0.05:
        print("Conclusion: Reject H0. The Direct Extraction prompt yields a statistically")
        print("significant improvement in factual accuracy over Chain-of-Thought (p < 0.05).")
    else:
        print("Conclusion: Fail to reject H0. Insufficient evidence to claim superiority.")

if __name__ == "__main__":
    main()
