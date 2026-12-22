# AI-generated illustrative interview demo. Review before running.
"""
AetherShop Offline-Online Metric Alignment Demonstration
Python 3.12 Standard Library Only
"""

import math


def compute_dcg(relevances: list[float]) -> float:
    """Compute Discounted Cumulative Gain (DCG)."""
    dcg = 0.0
    for i, rel in enumerate(relevances):
        # Standard rank position index starting at 1
        rank = i + 1
        dcg += rel / math.log2(rank + 1)
    return dcg


def compute_ndcg(predicted_ranking: list[float], ideal_ranking: list[float]) -> float:
    """Compute Normalized Discounted Cumulative Gain (NDCG)."""
    dcg = compute_dcg(predicted_ranking)
    idcg = compute_dcg(ideal_ranking)
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def inverse_propensity_score(click: int, propensity: float) -> float:
    """Compute Inverse Propensity Scoring (IPS) weight for debiasing logs."""
    if propensity <= 0.0:
        return 0.0
    return float(click) / propensity


def main() -> None:
    print("--- AetherShop Ranking Alignment Demo ---")

    # 1. Candidate Items with Multi-Objective Ground Truth
    # Each item has: (sku_id, semantic_relevance, historical_ctr, margin, historical_position)
    candidates = [
        {"sku": "SKU-A", "semantic": 0.31, "ctr": 0.92, "margin": 0.80, "pos": 1},
        {"sku": "SKU-B", "semantic": 0.95, "ctr": 0.05, "margin": 0.90, "pos": 5},
        {"sku": "SKU-C", "semantic": 0.82, "ctr": 0.40, "margin": 0.60, "pos": 2},
        {"sku": "SKU-D", "semantic": 0.78, "ctr": 0.35, "margin": 0.85, "pos": 4},
    ]

    # 2. Baseline Model (GBDT purely driven by historical CTR/Position bias)
    # Ranks strictly by historical CTR
    baseline_ranked = sorted(candidates, key=lambda x: x["ctr"], reverse=True)

    # 3. Hybrid Blended Model (Combines Semantic Cross-Encoder + GBDT + Margin)
    # Weights: w1 (Semantic) = 0.5, w2 (CTR) = 0.3, w3 (Margin) = 0.2
    w1, w2, w3 = 0.5, 0.3, 0.2
    scored_candidates = []
    for item in candidates:
        hybrid_score = (
            w1 * item["semantic"] + w2 * item["ctr"] + w3 * item["margin"]
        )
        scored_candidates.append({**item, "score": hybrid_score})

    hybrid_ranked = sorted(scored_candidates, key=lambda x: x["score"], reverse=True)

    print("\nBaseline Ranking (Favors historical click popularity/position bias):")
    for rank, item in enumerate(baseline_ranked, 1):
        print(f"  {rank}. {item['sku']} (CTR: {item['ctr']}, Semantic: {item['semantic']})")

    print("\nHybrid Re-Ranked (Balances semantic intent, CTR, and business margin):")
    for rank, item in enumerate(hybrid_ranked, 1):
        print(
            f"  {rank}. {item['sku']} (Hybrid Score: {item['score']:.3f}, "
            f"Semantic: {item['semantic']}, Margin: {item['margin']})"
        )

    # 4. Offline Metric Evaluation (Simulated Ideal vs Predicted Relevances)
    # True relevance grades (0 to 3 scale) based on expert intent evaluation
    relevance_grades_ideal = [3.0, 2.0, 1.0, 0.0]
    # Map item positions back to relevance grades
    baseline_grades = [
        next(g for g, item in zip(relevance_grades_ideal, candidates, strict=True) if item["sku"] == b["sku"])
        for b in baseline_ranked
    ]
    hybrid_grades = [
        next(g for g, item in zip(relevance_grades_ideal, candidates, strict=True) if item["sku"] == h["sku"])
        for h in hybrid_ranked
    ]

    ndcg_baseline = compute_ndcg(baseline_grades, relevance_grades_ideal)
    ndcg_hybrid = compute_ndcg(hybrid_grades, relevance_grades_ideal)

    print(f"\nOffline Metric Comparison (NDCG@4):")
    print(f"  Baseline NDCG: {ndcg_baseline:.4f}")
    print(f"  Hybrid Model NDCG: {ndcg_hybrid:.4f}")

    # 5. Counterfactual Logging & Position Debiasing (IPS) Demo
    # Suppose SKU-B was displayed at position 5 with a low historical exposure propensity
    position_propensity = {1: 0.85, 2: 0.60, 3: 0.40, 4: 0.25, 5: 0.15}
    sample_click = 1  # User clicked SKU-B despite unfavorable position
    propensity = position_propensity[5]
    ips_weight = inverse_propensity_score(sample_click, propensity)

    print("\nCounterfactual Logging & Position Debiasing (IPS):")
    print(f"  Item: SKU-B at Position 5 (Propensity: {propensity})")
    print(f"  Raw Interaction Click: {sample_click}")
    print(f"  Computed Inverse Propensity Weight (IPW): {ips_weight:.2f} (Corrects positional penalty)")


if __name__ == "__main__":
    main()
