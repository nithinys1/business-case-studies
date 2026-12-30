# AI-generated illustrative interview demo. Review before running.
import math

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))

def main() -> None:
    # Deterministic synthetic inputs corresponding to the case study worked example
    user_embedding = [0.2, -0.4, 0.8]
    item_embedding = [0.3, -0.1, 0.9]
    
    # Step 1: Two-Tower Dot Product (Retrieval Score)
    retrieval_score = sum(u * i for u, i in zip(user_embedding, item_embedding))
    
    # Step 2: DCN-v2 Cross-Feature Interaction (Hypothetical non-linear weight)
    cross_feature_weight = 0.45
    
    # Step 3: Multi-Task Scoring (Sigmoid Output for Click and Completion)
    p_click = sigmoid(retrieval_score * 0.5 + cross_feature_weight * 0.5)
    p_completion = sigmoid(retrieval_score * 0.8 + cross_feature_weight * 0.2)
    
    # Step 4: Final Ranked Score Calculation with business weights
    w_click = 0.3
    w_completion = 0.7
    final_score = (w_click * p_click) + (w_completion * p_completion)
    
    print("AuraStream Recommendation Engine - Stage 2 Ranking Trace")
    print(f"Retrieval Score:      {retrieval_score:.4f}")
    print(f"P(Click):             {p_click:.4f}")
    print(f"P(Completion > 80%):  {p_completion:.4f}")
    print(f"Final Ranked Score:   {final_score:.4f}")

if __name__ == "__main__":
    main()
