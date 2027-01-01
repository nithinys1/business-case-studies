# AI-generated illustrative interview demo. Review before running.
"""
Demonstration of Reciprocal Rank Fusion (RRF) and simple reranking simulation
for AetherHealth clinical semantic search pipeline.
"""

from typing import Dict, List, Tuple


def reciprocal_rank_fusion(
    ranked_lists: List[List[str]], k: int = 60
) -> List[Tuple[str, float]]:
    """Combines multiple ranked lists using Reciprocal Rank Fusion (RRF).

    Formula: RRF_score(d) = sum_{m in M} (1 / (k + rank_m(d)))
    """
    fusion_scores: Dict[str, float] = {}

    for ranked_list in ranked_lists:
        for rank, doc_id in enumerate(ranked_list, start=1):
            if doc_id not in fusion_scores:
                fusion_scores[doc_id] = 0.0
            fusion_scores[doc_id] += 1.0 / (k + rank)

    # Sort documents by accumulated RRF score in descending order
    sorted_docs = sorted(fusion_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_docs


def main() -> None:
    # Simulated sparse retrieval (BM25) ranking for a clinical query
    bm25_results = [
        "doc_vancomycin_pediatric_guideline",
        "doc_general_antibiotic_protocol",
        "doc_renal_adjustment_table",
        "doc_pediatric_sepsis_sop",
    ]

    # Simulated dense vector retrieval (Bi-Encoder) ranking for the same query
    vector_results = [
        "doc_pediatric_sepsis_sop",
        "doc_vancomycin_pediatric_guideline",
        "doc_neonatal_dosing_manual",
        "doc_general_antibiotic_protocol",
    ]

    print("=== AetherHealth Hybrid Retrieval Demo ===")
    print(f"BM25 Top Results: {bm25_results[:2]}")
    print(f"Bi-Encoder Top Results: {vector_results[:2]}")

    # Combine via RRF
    fused_results = reciprocal_rank_fusion([bm25_results, vector_results], k=60)

    print("\n--- Reciprocal Rank Fusion (RRF) Output (Top 3 Candidates) ---")
    for rank, (doc_id, score) in enumerate(fused_results[:3], start=1):
        print(f"Rank {rank}: {doc_id} (RRF Score: {score:.4f})")

    # Simulate Cross-Encoder Reranking adjustment on the top fused candidates
    print("\n--- Neural Cross-Encoder Reranking Simulation ---")
    # Cross-encoder evaluates deep token interactions and exact contraindications
    reranked_scores = [
        (fused_results[0][0], 0.95),  # doc_vancomycin_pediatric_guideline
        (fused_results[1][0], 0.82),  # doc_pediatric_sepsis_sop
        (fused_results[2][0], 0.54),  # doc_general_antibiotic_protocol
    ]

    for rank, (doc_id, score) in enumerate(reranked_scores, start=1):
        print(f"Final Rank {rank}: {doc_id} (Cross-Encoder Score: {score:.2f})")


if __name__ == "__main__":
    main()
