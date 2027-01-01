# AI-generated illustrative interview demo. Review before running.
import random
import math

def paired_bootstrap_test(baseline_scores: list[float], new_scores: list[float], num_bootstrap_samples: int = 1000) -> tuple[float, tuple[float, float], float]:
    """
    Performs a paired bootstrap hypothesis test to determine if the new pipeline
    scores are significantly different from the baseline scores.
    
    Null Hypothesis (H0): Mean difference between new and baseline is <= 0.
    
    Returns:
        mean_diff: Observed mean difference (new - baseline)
        ci: 95% confidence interval of the mean difference
        p_value: Empirical p-value under H0
    """
    assert len(baseline_scores) == len(new_scores)
    n = len(baseline_scores)
    
    # Observed difference in means
    obs_diff = sum(n_s - b_s for n_s, b_s in zip(new_scores, baseline_scores)) / n
    
    # Shifted scores to simulate H0 (mean difference = 0) for p-value calculation
    overall_mean_diff = obs_diff
    shifted_new = [n_s - overall_mean_diff for n_s in new_scores]
    
    bootstrap_diffs = []
    rng = random.Random(42)  # Deterministic seed for reproducibility
    
    for _ in range(num_bootstrap_samples):
        # Sample with replacement indices
        indices = [rng.randrange(n) for _ in range(n)]
        b_sample = [baseline_scores[i] for i in indices]
        n_sample = [new_scores[i] for i in indices]
        
        sample_diff = sum(n_s - b_s for n_s, b_s in zip(n_sample, b_sample)) / n
        bootstrap_diffs.append(sample_diff)
        
    # Compute 95% Confidence Interval from unshifted bootstrap distribution
    # (re-center bootstrap distribution around observed diff for accurate CI)
    unshifter_boot_diffs = []
    for _ in range(num_bootstrap_samples):
        indices = [rng.randrange(n) for _ in range(n)]
        b_sample = [baseline_scores[i] for i in indices]
        n_sample = [new_scores[i] for i in indices]
        sample_diff = (sum(n_s - b_s for n_s, b_s in zip(n_sample, b_sample)) / n)
        unshifter_boot_diffs.append(sample_diff)
        
    unshifter_boot_diffs.sort()
    ci_lower = unshifter_boot_diffs[int(0.025 * num_bootstrap_samples)]
    ci_upper = unshifter_boot_diffs[int(0.975 * num_bootstrap_samples)]
    
    # Compute p-value: proportion of centered bootstrap samples >= observed difference
    # Using shifted_new for H0 distribution
    shifted_boot_diffs = []
    for _ in range(num_bootstrap_samples):
        indices = [rng.randrange(n) for _ in range(n)]
        b_sample = [baseline_scores[i] for i in indices]
        n_sample = [shifted_new[i] for i in indices]
        sample_diff = sum(n_s - b_s for n_s, b_s in zip(n_sample, b_sample)) / n
        shifted_boot_diffs.append(sample_diff)
        
    extreme_count = sum(1 for d in shifted_boot_diffs if d >= obs_diff)
    p_value = extreme_count / num_bootstrap_samples
    
    return obs_diff, (ci_lower, ci_upper), p_value


def main() -> None:
    print("AetherHealth Analytics - AI Scientist Evaluation Harness")
    print("Running rigorous statistical significance test on ablation results...\n")

    # Generate synthetic deterministic evaluation scores (e.g., Critical Exclusion Recall per patient vignette)
    # Baseline: legacy RAG pipeline
    # New: Hybrid RAG + cross-encoder reranker pipeline
    rng = random.Random(1337)
    sample_size = 200
    
    baseline_scores = []
    new_scores = []
    
    for _ in range(sample_size):
        # Simulate baseline performance (mean ~0.92, bounded at 1.0)
        b_score = min(1.0, max(0.0, rng.gauss(0.92, 0.08)))
        # Simulate new pipeline performance with a slight true positive improvement (mean ~0.96)
        n_score = min(1.0, max(0.0, rng.gauss(0.96, 0.05)))
        
        baseline_scores.append(b_score)
        new_scores.append(n_score)

    mean_baseline = sum(baseline_scores) / sample_size
    mean_new = sum(new_scores) / sample_size

    print(f"Sample Size (Golden Validation Dataset): {sample_size} clinical vignettes")
    print(f"Legacy Pipeline Mean Critical Exclusion Recall: {mean_baseline:.4f}")
    print(f"New Pipeline Mean Critical Exclusion Recall:    {mean_new:.4f}")

    # Execute Paired Bootstrap Hypothesis Test
    obs_diff, ci_95, p_value = paired_bootstrap_test(baseline_scores, new_scores, num_bootstrap_samples=2000)

    print("\n--- Statistical Significance Test Results ---")
    print(f"Observed Mean Improvement (New - Baseline): {obs_diff:+.4f}")
    print(f"95% Paired Bootstrap Confidence Interval:   ({ci_95[0]:+.4f}, {ci_95[1]:+.4f})")
    print(f"Empirical p-value (H0: diff <= 0):          {p_value:.4f}")

    alpha = 0.05
    if p_value < alpha and ci_95[0] > 0:
        print(f"\nConclusion: Reject H0 (p < {alpha}). The performance improvement is STATISTICALLY SIGNIFICANT.")
        print("Recommendation: Proceed with staged canary deployment of the new pipeline modification.")
    else:
        print(f"\nConclusion: Fail to reject H0 (p >= {alpha}). Improvement is not statistically significant.")
        print("Recommendation: Halt rollout; re-evaluate model components via feature ablation.")


if __name__ == "__main__":
    main()
