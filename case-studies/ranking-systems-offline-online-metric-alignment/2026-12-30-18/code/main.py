# AI-generated illustrative interview demo. Review before running.
from __future__ import annotations

import math
from typing import Any, Dict, List


def compute_position_propensities(historical_logs: List[Dict[str, Any]]) -> Dict[int, float]:
    """Compute empirical exposure probability P(Position = k) from logs."""
    position_counts: Dict[int, int] = {}
    total_impressions = len(historical_logs)

    for log in historical_logs:
        pos = int(log["position"])
        position_counts[pos] = position_counts.get(pos, 0) + 1

    propensities = {
        pos: count / total_impressions for pos, count in position_counts.items()
    }
    return propensities


def calculate_ips_weight(position: int, propensities: Dict[int, float], max_weight: float = 10.0) -> float:
    """Calculate clipped Inverse Propensity Score (IPS) weight to prevent variance explosion."""
    p_exp = propensities.get(position, 1e-4)
    weight = 1.0 / max(p_exp, 1e-4)
    return min(weight, max_weight)


def dcg_at_k(relevances: List[float], k: int) -> float:
    """Compute Discounted Cumulative Gain at rank K."""
    dcg = 0.0
    for i, rel in enumerate(relevances[:k]):
        dcg += rel / math.log2(i + 2)
    return dcg


def ndcg_at_k(predicted_relevances: List[float], ideal_relevances: List[float], k: int) -> float:
    """Compute Normalized Discounted Cumulative Gain at rank K."""
    dcg = dcg_at_k(predicted_relevances, k)
    idcg = dcg_at_k(sorted(ideal_relevances, reverse=True), k)
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def multi_objective_reward(click: int, code_copied: int, reformulation_penalty: int) -> float:
    """Multi-objective reward function combining click utility, explicit action, and penalty."""
    w_click = 0.2
    w_copy = 1.0
    w_penalty = 0.5
    
    reward = (w_click * click) + (w_copy * code_copied) - (w_penalty * reformulation_penalty)
    return max(0.0, reward)


def main() -> None:
    historical_logs = [
        {"query_id": 1, "doc_id": "Doc_A", "position": 1, "click": 1, "code_copied": 0, "reformulation": 0},
        {"query_id": 1, "doc_id": "Doc_B", "position": 2, "click": 0, "code_copied": 0, "reformulation": 0},
        {"query_id": 2, "doc_id": "Doc_B", "position": 1, "click": 1, "code_copied": 1, "reformulation": 0},
        {"query_id": 2, "doc_id": "Doc_A", "position": 2, "click": 0, "code_copied": 0, "reformulation": 1},
        {"query_id": 3, "doc_id": "Doc_C", "position": 1, "click": 1, "code_copied": 0, "reformulation": 0},
        {"query_id": 3, "doc_id": "Doc_B", "position": 2, "click": 1, "code_copied": 1, "reformulation": 0},
    ]

    print("--- 1. Position Propensity Estimation ---")
    propensities = compute_position_propensities(historical_logs)
    for pos, p in sorted(propensities.items()):
        print(f"Position {pos}: Exposure Probability = {p:.2f}, IPS Weight = {calculate_ips_weight(pos, propensities):.2f}")

    print("\n--- 2. Multi-Objective Reward & IPS-Adjusted Evaluation ---")
    candidate_ranking = [
        {"doc_id": "Doc_A", "legacy_click_score": 1.0, "position": 1, "click": 1, "code_copied": 0, "reformulation": 0},
        {"doc_id": "Doc_B", "legacy_click_score": 0.4, "position": 2, "click": 1, "code_copied": 1, "reformulation": 0}
    ]

    print(f"{'Doc ID':<8} | {'Position':<8} | {'Unadjusted Rel':<15} | {'IPS Multi-Obj Reward':<20}")
    print("-" * 60)

    ideal_relevances_unadjusted = []
    predicted_relevances_unadjusted = []
    ideal_relevances_ips = []
    predicted_relevances_ips = []

    for item in candidate_ranking:
        pos = item["position"]
        ips_w = calculate_ips_weight(pos, propensities)
        
        unadj_rel = float(item["click"])
        
        raw_reward = multi_objective_reward(item["click"], item["code_copied"], item["reformulation"])
        ips_rel = raw_reward * ips_w

        predicted_relevances_unadjusted.append(unadj_rel)
        ideal_relevances_unadjusted.append(unadj_rel)

        predicted_relevances_ips.append(ips_rel)
        ideal_relevances_ips.append(ips_rel)

        print(f"{item['doc_id']:<8} | {pos:<8} | {unadj_rel:<15.2f} | {ips_rel:<20.2f}")

    ndcg_unadjusted = ndcg_at_k(predicted_relevances_unadjusted, ideal_relevances_unadjusted, k=2)
    ndcg_ips = ndcg_at_k(predicted_relevances_ips, ideal_relevances_ips, k=2)

    print("-" * 60)
    print(f"Standard Offline NDCG@2 (Biased by Position): {ndcg_unadjusted:.4f}")
    print(f"IPS-Adjusted NDCG@2 (Aligned with Session Success): {ndcg_ips:.4f}")


if __name__ == "__main__":
    main()
