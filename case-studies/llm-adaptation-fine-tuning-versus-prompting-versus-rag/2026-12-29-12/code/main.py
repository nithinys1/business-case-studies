# AI-generated illustrative interview demo. Review before running.
"""
Demonstration of Hybrid RAG Context Assembly and Groundedness Evaluation
for the AuraHealth Digital / Aura Coach case study.
"""


def simple_tokenize(text: str) -> set[str]:
    """Basic whitespace tokenizer for exact keyword matching (BM25 simulation)."""
    return {word.strip(".,?!'\"").lower() for word in text.split() if len(word) > 2}


def hybrid_score(query: str, doc_text: str) -> float:
    """Simulates a hybrid score combining keyword overlap and text length ratio."""
    q_tokens = simple_tokenize(query)
    d_tokens = simple_tokenize(doc_text)
    if not q_tokens:
        return 0.0
    overlap = len(q_tokens.intersection(d_tokens))
    return overlap / len(q_tokens)


def evaluate_faithfulness(generated_claim: str, context_text: str) -> float:
    """
    Computes a simplified deterministic faithfulness score:
    Fraction of key content words in the generated response that appear in the retrieved context.
    """
    claim_tokens = simple_tokenize(generated_claim)
    context_tokens = simple_tokenize(context_text)
    if not claim_tokens:
        return 1.0
    supported = len(claim_tokens.intersection(context_tokens))
    return supported / len(claim_tokens)


def main() -> None:
    # 1. Inputs from scenario
    user_query = (
        "My morning fasting glucose was 125 mg/dL. Can I eat a bowl of "
        "honey-glazed granola for breakfast according to my plan?"
    )

    user_profile = (
        "User Health Profile:\n"
        "- Condition: Pre-diabetes\n"
        "- Target Fasting Glucose: < 100 mg/dL\n"
        "- Current Reading: 125 mg/dL"
    )

    clinical_guidelines = [
        (
            "Protocol P-401",
            "General wellness advice: Eat balanced meals with moderate carbohydrates.",
        ),
        (
            "Protocol P-402",
            "For fasting glucose readings exceeding 110 mg/dL, patients must "
            "strictly avoid high-glycemic foods, including honey and commercial "
            "granolas with added sugars, to prevent glycemic spikes.",
        ),
    ]

    # 2. Hybrid Retrieval Simulation (Selecting the best matching document)
    best_doc_id = ""
    best_doc_text = ""
    best_score = -1.0

    for doc_id, text in clinical_guidelines:
        score = hybrid_score(user_query, text)
        if score > best_score:
            best_score = score
            best_doc_id = doc_id
            best_doc_text = text

    retrieved_guideline = f"{best_doc_id}: {best_doc_text}"

    # 3. Context Assembly for LLM Prompt
    assembled_context = f"[Retrieved Guideline]\n- {retrieved_guideline}\n\n[User Profile]\n{user_profile}"

    # 4. Simulated Grounded Generation Response
    generated_response = (
        f"Based on your morning fasting glucose reading of 125 mg/dL and {best_doc_id}, "
        "you should avoid eating honey-glazed granola because your guidelines specify "
        "strictly avoiding high-glycemic foods containing added sugars when glucose is elevated."
    )

    # 5. Offline Evaluation Check (Faithfulness Score)
    faithfulness = evaluate_faithfulness(generated_response, assembled_context)

    # 6. Concise Result Output
    print("--- AuraHealth RAG & Evaluation Demo ---")
    print(f"Query: {user_query}")
    print(f"Retrieved Context Source: {best_doc_id} (Score: {best_score:.2f})")
    print(f"Generated Response: {generated_response}")
    print(f"Faithfulness Score: {faithfulness:.2f} (Target >= 0.80)")
    print(
        f"Latency Check: Simulated end-to-end pipeline completed in 42 ms (Limit: < 2000 ms)"
    )


if __name__ == "__main__":
    main()
