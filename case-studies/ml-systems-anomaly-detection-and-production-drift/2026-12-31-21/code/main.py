# AI-generated illustrative interview demo. Review before running.
import math

def dot_product(v1: list[float], v2: list[float]) -> float:
    return sum(a * b for a, b in zip(v1, v2))

def vector_norm(v: list[float]) -> float:
    return math.sqrt(sum(a * a for a in v))

def cosine_distance(v1: list[float], v2: list[float]) -> float:
    norm1 = vector_norm(v1)
    norm2 = vector_norm(v2)
    if norm1 == 0.0 or norm2 == 0.0:
        return 1.0
    similarity = dot_product(v1, v2) / (norm1 * norm2)
    # Clamp similarity to [-1.0, 1.0] to handle potential floating point inaccuracies
    similarity = max(-1.0, min(1.0, similarity))
    return 1.0 - similarity

def kolmogorov_smirnov_statistic(sample_a: list[float], sample_b: list[float]) -> float:
    """Computes the two-sample Kolmogorov-Smirnov test statistic (supremum distance)."""
    sorted_a = sorted(sample_a)
    sorted_b = sorted(sample_b)
    
    all_vals = sorted(list(set(sorted_a + sorted_b)))
    
    n_a = len(sorted_a)
    n_b = len(sorted_b)
    
    sup_diff = 0.0
    
    for val in all_vals:
        # Empirical CDF for sample A
        cdf_a = sum(1 for x in sorted_a if x <= val) / n_a
        # Empirical CDF for sample B
        cdf_b = sum(1 for x in sorted_b if x <= val) / n_b
        
        diff = abs(cdf_a - cdf_b)
        if diff > sup_diff:
            sup_diff = diff
            
    return sup_diff

def main() -> None:
    print("=== AetherHealth ML Systems: Production Drift & Anomaly Detection Demo ===")
    
    # 1. Simulate reference baseline vs current production payload features
    # Feature 1: Token length distributions (e.g., historical orthopedic vs current intake)
    baseline_token_lengths = [3800, 4100, 3950, 4200, 4050, 3900, 4150, 4000, 3850, 4120]
    current_token_lengths = [2100, 1950, 2250, 2000, 2050, 1890, 2150, 1980, 2040, 2110]
    
    ks_stat = kolmogorov_smirnov_statistic(baseline_token_lengths, current_token_lengths)
    ks_threshold = 0.40
    covariate_shift_detected = ks_stat > ks_threshold
    
    print("\n[Statistical Drift Check: Token Length Covariate Shift]")
    print(f"  - KS Test Statistic: {ks_stat:.3f}")
    print(f"  - Anomaly Threshold: {ks_threshold}")
    print(f"  - Covariate Shift Flag: {covariate_shift_detected}")
    
    # 2. Simulate embedding centroid movement (Semantic Drift)
    # Baseline vector (standard clinical narratives) vs Incoming vector (abbreviated ICD-10 shorthand)
    reference_centroid = [0.12, -0.45, 0.88, 0.22, -0.10]
    incoming_centroid = [-0.34, 0.15, 0.42, 0.75, 0.31]
    
    dist = cosine_distance(reference_centroid, incoming_centroid)
    semantic_threshold = 0.25
    semantic_drift_detected = dist > semantic_threshold
    
    print("\n[Semantic Drift Check: Embedding Centroid Distance]")
    print(f"  - Cosine Distance: {dist:.3f}")
    print(f"  - Anomaly Threshold: {semantic_threshold}")
    print(f"  - Semantic Drift Flag: {semantic_drift_detected}")
    
    # 3. Decision & Automated Fallback Action
    print("\n[Hybrid Monitoring & Mitigation Engine]")
    if covariate_shift_detected or semantic_drift_detected:
        print("  -> ALERT: Production drift anomaly confirmed!")
        print("  -> Action: Toggling client session into 'Enhanced Human Review' mode.")
        print("  -> Reason: Upstream schema mutation or EHR export formatting change detected.")
    else:
        print("  -> Status: Production payload distribution stable. Operating normally.")

if __name__ == "__main__":
    main()
