# AI-generated illustrative interview demo. Review before running.
dataclass = None

class CandidateScorer:
    def __init__(self, alpha:
 float, beta: float, gamma: float):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def score(self, p_click: float, dwell_time: float, is_clickbait: bool) -> float:
        # Multi-objective utility formula aligned with long-term retention
        penalty = 1.0 if is_clickbait else 0.0
        utility = (self.alpha * p_click) + (self.beta * dwell_time) - (self.gamma * penalty)
        return utility

def main() -> None:
    # Initialize the multi-objective scorer with balanced weights
    # alpha: weight for click probability
    # beta: weight for predicted dwell time
    # gamma: penalty for clickbait features
    scorer = CandidateScorer(alpha=0.3, beta=0.7, gamma=0.5)

    candidates = [
        {
            "name": "Item A (Clickbait)",
            "p_click": 0.9,
            "dwell_time": 0.1,
            "is_clickbait": True,
        },
        {
            "name": "Item B (Substantive)",
            "p_click": 0.7,
            "dwell_time": 0.9,
            "is_clickbait": False,
        },
    ]

    print("Evaluating offline-online alignment via multi-objective utility scoring:")
    for item in candidates:
        utility_score = scorer.score(
            item["p_click"], item["dwell_time"], item["is_clickbait"]
        )
        print(f"- {item['name']}: Utility Score = {utility_score:.2f}")

if __name__ == "__main__":
    main()
