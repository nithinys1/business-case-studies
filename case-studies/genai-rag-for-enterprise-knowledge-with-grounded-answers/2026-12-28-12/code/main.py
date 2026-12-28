# AI-generated illustrative interview demo. Review before running.
"""
Demonstration of Enterprise RAG Core Mechanics:
1. Role-Based Access Control (RBAC) Pre-filtering on Document Chunks
2. Hybrid Retrieval (Dense Vector Similarity + Sparse BM25 Keyword Matching)
3. Reciprocal Rank Fusion (RRF) for Combining Retrieval Results
"""

import math
from typing import Dict, List, Set, Tuple


class EnterpriseRAGDemo:
    def __init__(self):
        # Synthetic document corpus with ACL metadata and rich financial terms
        self.corpus: List[Dict] = [
            {
                "id": "doc_1",
                "title": "Vanguard Growth Fund III Prospectus",
                "content": "Section 4.2. The maximum allowable gross leverage ratio for Growth Fund III is capped at 2.5x net asset value under standard market conditions.",
                "acl": {"wealth_advisor", "compliance_officer"},
            },
            {
                "id": "doc_2",
                "title": "Vanguard Risk Policy Manual",
                "content": "General leverage limits across all equity funds must not exceed 3.0x unless approved by the Risk Committee under SEC Rule 144 compliance guidelines.",
                "acl": {"compliance_officer"},  # Restricted to compliance
            },
            {
                "id": "doc_3",
                "title": "European Real Estate Fund Q3 Outlook",
                "content": "Q3 liquidity requirements for European real estate funds under the revised compliance framework demand a minimum cash buffer of 12 percent.",
                "acl": {"wealth_advisor", "compliance_officer"},
            },
        ]

    def filter_by_acl(self, user_role: str) -> List[Dict]:
        """Enforces document-level access permissions pre-retrieval."""
        accessible_chunks = []
        for doc in self.corpus:
            if user_role in doc["acl"]:
                accessible_chunks.append(doc)
        return accessible_chunks

    def dense_search(self, query: str, candidate_chunks: List[Dict]) -> List[Tuple[str, float]]:
        """Simulates dense vector similarity using simple token overlap weighting."""
        query_terms = set(query.lower().split())
        results = []
        for doc in candidate_chunks:
            doc_terms = set(doc["content"].lower().split())
            # Deterministic synthetic similarity score
            overlap = len(query_terms.intersection(doc_terms))
            score = float(overlap) / float(max(len(query_terms), 1))
            results.append((doc["id"], score))
        # Sort descending by score
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def sparse_search(self, query: str, candidate_chunks: List[Dict]) -> List[Tuple[str, float]]:
        """Simulates BM25 keyword matching for exact terminology and tickers."""
        query_terms = set(query.lower().split())
        results = []
        for doc in candidate_chunks:
            content_lower = doc["content"].lower()
            # Count exact occurrences of query tokens
            score = sum(content_lower.count(term) for term in query_terms)
            results.append((doc["id"], float(score)))
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def reciprocal_rank_fusion(
        self, dense_results: List[Tuple[str, float]], sparse_results: List[Tuple[str, float]], k: int = 60
    ) -> List[Tuple[str, float]]:
        """Combines dense and sparse ranked lists using Reciprocal Rank Fusion (RRF)."""
        rrf_scores: Dict[str, float] = {}

        for rank, (doc_id, _) in enumerate(dense_results, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (k + rank))

        for rank, (doc_id, _) in enumerate(sparse_results, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (k + rank))

        sorted_fusion = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_fusion


def main() -> None:
    print("--- Enterprise RAG Core Mechanics Demonstration ---")
    rag = EnterpriseRAGDemo()

    # Scenario: Wealth Advisor executing a multi-document query
    user_role = "wealth_advisor"
    query = "What is the maximum allowable leverage ratio for Growth Fund III under SEC Rule 144?"

    print(f"\nUser Role: {user_role}")
    print(f"Query: '{query}'")

    # Step 1: Pre-retrieval Access Control Filtering
    accessible_docs = rag.filter_by_acl(user_role)
    print(f"\n[Step 1] ACL Filtering: {len(accessible_docs)} documents accessible out of {len(rag.corpus)} total.")
    for doc in accessible_docs:
        print(f"  - Approved: [{doc['id']}] {doc['title']}")

    # Step 2: Hybrid Retrieval (Dense + Sparse)
    dense_scores = rag.dense_search(query, accessible_docs)
    sparse_scores = rag.sparse_search(query, accessible_docs)

    print(f"\n[Step 2] Hybrid Retrieval Executed")
    print(f"  - Dense Bi-Encoder Ranking: {dense_scores}")
    print(f"  - Sparse BM25 Keyword Ranking: {sparse_scores}")

    # Step 3: Reciprocal Rank Fusion (RRF)
    fused_ranking = rag.reciprocal_rank_fusion(dense_scores, sparse_scores)
    print(f"\n[Step 3] Reciprocal Rank Fusion (RRF) Result:")
    for rank, (doc_id, score) in enumerate(fused_ranking, start=1):
        print(f"  Rank {rank}: Document ID '{doc_id}' (RRF Score: {score:.4f})")

    print("\nDemonstration completed successfully.")


if __name__ == "__main__":
    main()
