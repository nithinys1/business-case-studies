# AI-generated illustrative interview demo. Review before running.
def main():
    # Simulate Reciprocal Rank Fusion (RRF) core component of the hybrid pipeline
    # k constant standard in RRF
    k = 60

    # Fictional candidate ranks from sparse (BM25) and dense (ANN) retrieval
    # Document IDs and their respective 1-based ranks
    bm25_ranks = {"Doc_A": 1, "Doc_B": 15, "Doc_C": 5}
    dense_ranks = {"Doc_A": 4, "Doc_B": 1, "Doc_C": 10}

    all_docs = set(bm25_ranks.keys()).union(set(dense_ranks.keys()))
    rrf_scores = {}

    for doc in all_docs:
        score = 0.0
        if doc in bm25_ranks:
            score += 1.0 / (k + bm25_ranks[doc])
        if doc in dense_ranks:
            score += 1.0 / (k + dense_ranks[doc])
        rrf_scores[doc] = score

    # Sort candidates by RRF score descending
    sorted_candidates = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    print("AetherMed Hybrid Pipeline - RRF Demonstration")
    print(f"Fusion Constant k: {k}")
    print("Top Fused Candidates:")
    for rank, (doc_id, score) in enumerate(sorted_candidates, start=1):
        print(f"Rank {rank}: {doc_id} (RRF Score: {score:.5f})")


if __name__ == "__main__":
    main()
