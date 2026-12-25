# AI-generated illustrative interview demo. Review before running.
import random

def bootstrap_confidence_interval(baseline_scores: list[float], treatment_scores: list[float], num_bootstraps: int = 1000, alpha: float = 0.05) -> tuple[float, float, float]:
    """Computes bootstrap confidence intervals for paired score differences."""
    n = len(baseline_scores)
    differences = []
    
    # Set a deterministic seed for reproducibility
    rng = random.Random(42)
    
    observed_diff = sum(t - b for t, b in zip(treatment_scores, baseline_scores)) / n
    
    for _ in range(num_bootstraps):
        # Resample indices with replacement
        indices = [rng.randrange(n) for _ in range(n)]
        boot_base = [baseline_scores[i] for i in indices]
        boot_treat = [treatment_scores[i] for i in indices]
        
        boot_diff = sum(t - b for t, b in zip(boot_treat, boot_base)) / n
        differences.append(boot_diff)
        
    differences.sort()
    lower_idx = int((alpha / 2) * num_bootstraps)
    upper_idx = int((1 - alpha / 2) * num_bootstraps)
    
    return observed_diff, differences[lower_idx], differences[upper_idx]

def benjamini_hochberg_correction(p_values: list[float], q: float = 0.05) -> list[bool]:
    """Applies Benjamini-Hochberg procedure to control False Discovery Rate."""
    m = len(p_values)
    indexed_p = sorted(list(enumerate(p_values)), key=lambda x: x[1])
    
    rejected = [False] * m
    max_k = -1
    
    for rank, (orig_idx, p_val) in enumerate(indexed_p, start=1):
        if p_val <= (rank / m) * q:
            max_k = rank
            
    if max_k != -1:
        for rank, (orig_idx, p_val) in enumerate(indexed_p[:max_k], start=1):
            rejected[orig_idx] = True
            
    return rejected

def main() -> None:
    print("Initializing AetherDocs Experimentation & Statistical Harness...")
    
    # Synthetic evaluation scores (Security Token Exact Match across 50 samples)
    # Baseline vs Treatment (e.g., Re-ranker enabled vs disabled)
    rng = random.Random(2026)
    baseline = [rng.choice([0.0, 1.0]) if rng.random() > 0.2 else 1.0 for _ in range(50)]
    treatment = [min(1.0, val + (1.0 if rng.random() > 0.4 else 0.0)) for val in baseline]
    
    obs_diff, ci_lower, ci_upper = bootstrap_confidence_interval(baseline, treatment, num_bootstraps=2000)
    
    print(f"\n--- Bootstrap Resampling Results (N={len(baseline)}) ---")
    print(f"Observed Mean Security Token Accuracy Delta: {obs_diff * 100:+.2f}%")
    print(f"95% Confidence Interval (Empirical): [{ci_lower * 100:+.2f}%, {ci_upper * 100:+.2f}%]")
    
    if ci_lower > 0.0:
        print("Decision: Reject Null Hypothesis ($H_0$). Improvement is statistically significant.")
    else:
        print("Decision: Fail to Reject Null Hypothesis ($H_0$). Delta may be stochastic noise.")
        
    # Multiple Hypothesis Testing Correction Demo
    p_values = [0.002, 0.041, 0.085, 0.520]
    significance_decisions = benjamini_hochberg_correction(p_values, q=0.05)
    
    print("\n--- Benjamini-Hochberg Correction (FDR q=0.05) ---")
    for i, (p, rej) in enumerate(zip(p_values, significance_decisions)):
        print(f"Ablation Test {i+1} | p-value: {p:.3f} | Significant after BH: {rej}")

if __name__ == "__main__":
    main()
