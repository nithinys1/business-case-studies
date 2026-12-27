# AI-generated illustrative interview demo. Review before running.
import math


def calculate_psi(expected: list[float], actual: list[float], bins: int = 5) -> float:
    """Computes the Population Stability Index (PSI) between an expected

    (reference/baseline) distribution and an actual (production) distribution
    across numeric bins.
    """
    min_val = min(min(expected), min(actual))
    max_val = max(max(expected), max(actual))

    if math.isclose(min_val, max_val):
        return 0.0

    bin_width = (max_val - min_val) / bins
    edges = [min_val + i * bin_width for i in range(bins + 1)]
    edges[-1] += 1e-5  # Ensure upper bound inclusivity

    def get_proportions(data: list[float]) -> list[float]:
        counts = [0] * bins
        total = len(data)
        for val in data:
            for i in range(bins):
                if edges[i] <= val < edges[i + 1]:
                    counts[i] += 1
                    break
        # Apply smoothing to prevent division by zero or log(0)
        return [max(count / total, 1e-4) for count in counts]

    exp_props = get_proportions(expected)
    act_props = get_proportions(actual)

    psi_value = 0.0
    for e, a in zip(exp_props, act_props):
        psi_value += (a - e) * math.log(a / e)

    return psi_value


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """Computes the cosine similarity between two numeric vectors."""
    dot_product = sum(a * b for a, b in zip(v1, v2))
    norm_v1 = math.sqrt(sum(a * a for a in v1))
    norm_v2 = math.sqrt(sum(b * b for b in v2))
    if norm_v1 == 0.0 or norm_v2 == 0.0:
        return 0.0
    return dot_product / (norm_v1 * norm_v2)


def main() -> None:
    # 1. Deterministic synthetic reference baseline vs production feature data
    # Representing transaction amounts ($)
    reference_baseline = [100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0, 500.0, 600.0]
    production_stream = [110.0, 420.0, 850.0, 1200.0, 1450.0, 2200.0, 3100.0, 4500.0, 5200.0, 6100.0]

    psi = calculate_psi(reference_baseline, production_stream, bins=4)

    # 2. Semantic drift check using text embeddings (e.g., 4-dimensional toy embeddings)
    baseline_centroid = [0.85, 0.12, 0.05, 0.01]
    incoming_text_embedding = [0.10, 0.78, 0.51, 0.35]

    cos_sim = cosine_similarity(baseline_centroid, incoming_text_embedding)
    cosine_distance = 1.0 - cos_sim

    # 3. Gating decision logic
    psi_threshold = 0.25
    distance_threshold = 0.30

    structural_drift_flag = psi > psi_threshold
    semantic_drift_flag = cosine_distance > distance_threshold
    trigger_genai_explanation = structural_drift_flag and semantic_drift_flag

    print("--- FinGuard Systems Production Drift & Anomaly Monitor ---")
    print(f"Population Stability Index (PSI): {psi:.4f} (Threshold: {psi_threshold})")
    print(f"Structural Covariate Shift Detected: {structural_drift_flag}")
    print(
        f"Embedding Cosine Distance: {cosine_distance:.4f} (Threshold: {distance_threshold})"
    )
    print(f"Semantic Drift Detected: {semantic_drift_flag}")
    print(f"Trigger Local GenAI Rationale Layer: {trigger_genai_explanation}")


if __name__ == "__main__":
    main()
