# AI-generated illustrative interview demo. Review before running.
import json
import random
from typing import Dict, List


class MetadataLedger:
    """Tracks experimental state, parameters, and versioning for reproducibility."""

    def __init__(self, seed: int, model_name: str, index_version: str):
        self.seed = seed
        self.model_name = model_name
        self.index_version = index_version
        self.run_id = self._generate_run_id()

    def _generate_run_id(self) -> str:
        # Deterministic custom ID generation without hashlib
        payload = f"{self.seed}-{self.model_name}-{self.index_version}"
        val = sum(ord(c) for c in payload) * 31
        return f"run-{self.seed}-{val % 10000:04d}"

    def export_audit_trail(self, query: str, output: str) -> Dict:
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "model_name": self.model_name,
            "index_version": self.index_version,
            "query": query,
            "output": output,
        }


class ContradictionClusteringModule:
    """Groups retrieved source passages into agreement and disagreement clusters."""

    def cluster_evidence(self, chunks: List[Dict]) -> Dict[str, List[Dict]]:
        clusters: Dict[str, List[Dict]] = {"support": [], "contradict": []}
        for chunk in chunks:
            stance = chunk.get("stance", "support")
            if stance in clusters:
                clusters[stance].append(chunk)
            else:
                clusters["support"].append(chunk)
        return clusters


class EntailmentVerifier:
    """Mock NLI entailment verifier validating generated claims against source text."""

    def verify_sentence(self, sentence: str, source_text: str) -> float:
        # Deterministic synthetic entailment score based on keyword overlap
        sentence_words = set(sentence.lower().split())
        source_words = set(source_text.lower().split())
        if not sentence_words:
            return 0.0
        overlap = len(sentence_words.intersection(source_words))
        score = min(1.0, max(0.2, overlap / max(1, len(sentence_words) * 0.4)))
        return round(score, 2)


def main() -> None:
    # 1. Initialize reproducibility ledger
    seed = 42
    random.seed(seed)
    ledger = MetadataLedger(
        seed=seed,
        model_name="llama-3-70b-instruct-pinned",
        index_version="snapshot-v4",
    )

    # 2. Mock retrieved documents with explicit contradictions
    retrieved_chunks = [
        {
            "id": "Doc_A",
            "stance": "support",
            "text": "Combination of anti-CTLA-4 and anti-PD-1 showed progression-free survival of 11.5 months.",
        },
        {
            "id": "Doc_B",
            "stance": "contradict",
            "text": "Subgroup analysis in elderly patients revealed no significant PFS benefit due to toxicity.",
        },
    ]

    # 3. Cluster evidence
    clusterer = ContradictionClusteringModule()
    clusters = clusterer.cluster_evidence(retrieved_chunks)

    # 4. Synthesize response (simulating deterministic generation)
    query = "Evaluate combination therapy vs monotherapy in refractory melanoma."
    generated_sentences = [
        (
            "Combination therapy improves progression-free survival (11.5 months).",
            "Doc_A",
        ),
        (
            "However, elderly patients show no significant benefit due to toxicity.",
            "Doc_B",
        ),
    ]

    # 5. Verify entailment
    verifier = EntailmentVerifier()
    verified_output_parts = []

    for sentence, source_id in generated_sentences:
        source_text = next(
            c["text"] for c in retrieved_chunks if c["id"] == source_id
        )
        score = verifier.verify_sentence(sentence, source_text)
        if score >= 0.5:
            verified_output_parts.append(f"{sentence} [{source_id}, score={score}]")
        else:
            verified_output_parts.append(
                f"[REJECTED: Low entailment score {score}]"
            )

    final_output = " ".join(verified_output_parts)
    audit_record = ledger.export_audit_trail(query, final_output)

    # 6. Print concise deterministic result
    print("--- NexusBio Reproducible Research AI Demonstration ---")
    print(json.dumps(audit_record, indent=2))
    print(f"\nContradiction Clusters Identified: {list(clusters.keys())}")
    print(f"Final Verified Generation:\n{final_output}")


if __name__ == "__main__":
    main()
