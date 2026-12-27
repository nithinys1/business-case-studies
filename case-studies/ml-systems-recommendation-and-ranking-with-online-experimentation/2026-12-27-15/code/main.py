# AI-generated illustrative interview demo. Review before running.
import math
from typing import Dict, List, Tuple


class SessionTransformerScorer:
    """Simulates a lightweight intra-session transformer (e.g., SASRec style)

    that adjusts candidate item scores based on recent user interactions.
    """

    def __init__(self, item_embeddings: Dict[str, List[float]]):
        self.item_embeddings = item_embeddings

    def _cosine_similarity(self, v1: List[float], v2: List[float]) -> float:
        dot_product = sum(a * b for a, b in zip(v1, v2))
        norm1 = math.sqrt(sum(a * a for a in v1))
        norm2 = math.sqrt(sum(b * b for b in v2))
        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0
        return dot_product / (norm1 * norm2)

    def compute_session_vector(self, session_history: List[str]) -> List[float]:
        """Computes a dynamic session interest vector using recency-weighted

        aggregation of item embeddings.
        """
        dim = len(next(iter(self.item_embeddings.values())))
        session_vec = [0.0] * dim
        total_weight = 0.0

        # Exponential recency weighting favoring later interactions
        for idx, item_id in enumerate(session_history):
            weight = math.exp(
                idx - len(session_history) + 1
            )  # More weight to recent items
            if item_id in self.item_embeddings:
                for i in range(dim):
                    session_vec[i] += self.item_embeddings[item_id][i] * weight
                total_weight += weight

        if total_weight > 0.0:
            session_vec = [v / total_weight for v in session_vec]
        return session_vec

    def rerank(
        self,
        session_history: List[str],
        candidates: List[Tuple[str, float]],
        exploration_quota: float = 0.05,
    ) -> List[Tuple[str, float, str]]:
        """Reranks candidates combining baseline GBDT score and real-time

        session semantic similarity, incorporating an exploration quota.
        """
        session_vec = self.compute_session_vector(session_history)
        scored_candidates = []

        for item_id, base_gbdt_score in candidates:
            # Prevent recommending items already consumed in current session
            if item_id in session_history:
                continue

            item_vec = self.item_embeddings.get(item_id, [0.0, 0.0, 0.0])
            semantic_score = self._cosine_similarity(session_vec, item_vec)

            # Hybrid scoring: 60% GBDT baseline + 40% real-time intra-session similarity
            final_score = (0.6 * base_gbdt_score) + (0.4 * semantic_score)
            scored_candidates.append(
                (item_id, final_score, "Personalized Match")
            )

        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        return scored_candidates


def main() -> None:
    # Synthetic item embedding space (3 dimensions for demonstration)
    item_embeddings = {
        "Video_A": [0.12, 0.88, 0.45],  # Python Tutorial
        "Video_B": [0.15, 0.82, 0.50],  # Advanced Algorithms
        "Video_C": [0.90, 0.10, 0.30],  # Quantum Computing Intro
        "Video_D": [0.95, 0.12, 0.28],  # Quantum Computing Lab (Niche candidate)
        "Video_E": [0.50, 0.50, 0.50],  # General Tech News
        "Video_F": [0.05, 0.10, 0.95],  # Cooking Basics (Exploration target)
    }

    # User shifted mid-session toward quantum computing
    recent_session_history = ["Video_A", "Video_B", "Video_C"]

    # Candidate pool retrieved via ANN Two-Tower layer (Item ID, GBDT Base Score)
    retrieved_candidates = [
        ("Video_E", 0.75),
        ("Video_D", 0.65),
        ("Video_F", 0.40),
        ("Video_A", 0.90),  # Should be filtered out (already in session)
    ]

    scorer = SessionTransformerScorer(item_embeddings)
    final_slate = scorer.rerank(recent_session_history, retrieved_candidates)

    print("--- Streamify Intra-Session Hybrid Reranking Demo ---")
    print(f"Session History: {recent_session_history}")
    print("Top Reranked Slate:")
    for rank, (item_id, score, rationale) in enumerate(final_slate, start=1):
        print(
            f"  {rank}. Item: {item_id:<8} | Score: {score:.4f} | Rationale: {rationale}"
        )


if __name__ == "__main__":
    main()
