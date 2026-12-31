# AI-generated illustrative interview demo. Review before running.
import math


def calculate_kendall_tau(human_scores: list[float], judge_scores: list[float]) -> float:
    """Calculates Kendall's Tau rank correlation coefficient between two score vectors.

    Tau = (P - Q) / (0.5 * N * (N - 1))
    where P is concordant pairs and Q is discordant pairs.
    """
    n = len(human_scores)
    if n < 2:
        return 0.0

    concordant = 0
    discordant = 0

    for i in range(n):
        for j in range(i + 1, n):
            h_diff = human_scores[i] - human_scores[j]
            j_diff = judge_scores[i] - judge_scores[j]

            if h_diff * j_diff > 0:
                concordant += 1
            elif h_diff * j_diff < 0:
                discordant += 1

    total_pairs = 0.5 * n * (n - 1)
    if total_pairs == 0:
        return 0.0

    return (concordant - discordant) / total_pairs


def calibrate_scores(raw_scores: list[float], alpha: float, beta: float) -> list[float]:
    """Applies a linear calibration model to correct systemic LLM judge bias.

    Score_calibrated = alpha + (beta * Score_raw)
    """
    return [alpha + (beta * score) for score in raw_scores]


def main() -> None:
    # Synthetic evaluation dataset (10 items comparing Human consensus vs Raw LLM Judge)
    human_consensus = [4.5, 3.0, 4.0, 2.0, 5.0, 3.5, 2.5, 4.5, 3.5, 4.0]
    raw_judge_scores = [4.8, 3.8, 4.2, 2.9, 5.0, 4.0, 3.1, 4.6, 3.9, 4.1]

    print("=== Aura Health LLM Judge Calibration Demo ===")
    print(f"Total evaluation samples: {len(human_consensus)}")

    # Compute pre-calibration rank correlation
    initial_tau = calculate_kendall_tau(human_consensus, raw_judge_scores)
    print(f"Initial Kendall's Tau (Raw Judge vs Human): {initial_tau:.4f}")

    # Derived linear regression parameters (Alpha for offset, Beta for scaling down leniency/verbosity bias)
    alpha = -0.2
    beta = 0.95

    calibrated_scores = calibrate_scores(raw_judge_scores, alpha, beta)

    # Compute post-calibration rank correlation
    calibrated_tau = calculate_kendall_tau(human_consensus, calibrated_scores)
    print(f"Calibrated Kendall's Tau (Adjusted Judge vs Human): {calibrated_tau:.4f}")

    target_threshold = 0.80
    success = calibrated_tau >= target_threshold
    print(f"Target Threshold (Tau >= {target_threshold}): {'MET' if success else 'UNMET'}")


if __name__ == "__main__":
    main()
