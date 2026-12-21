# AI-generated illustrative interview demo. Review before running.
import random
import statistics

# Deterministic synthetic data configuration
RANDOM_SEED = 42
NUM_USERS = 100
FEATURE_DIMENSION = 3


class EnterpriseFeatureStore:
    """Simulates an enterprise feature store providing low-latency feature lookup

    to eliminate training-serving skew.
    """

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.feature_cache = {}
        self._populate_mock_store()

    def _populate_mock_store(self) -> None:
        for user_id in range(NUM_USERS):
            # Generate deterministic features: [age, click_rate, cart_abandonment]
            features = [
                round(self.rng.uniform(18.0, 70.0), 1),
                round(self.rng.uniform(0.0, 1.0), 3),
                round(self.rng.uniform(0.0, 0.5), 3),
            ]
            self.feature_cache[f"usr_{user_id}"] = features

    def get_online_features(self, user_id: str) -> list[float]:
        # Simulates low-latency key-value lookup (< 15ms constraint)
        if user_id not in self.feature_cache:
            raise KeyError(f"Feature vector not found for {user_id}")
        return self.feature_cache[user_id]


class ReproducibleTrainingPipeline:
    """Guarantees reproducible training using pinned seeds and content-addressable

    hex hashes derived purely from standard library arithmetic.
    """

    def __init__(self, seed: int):
        self.seed = seed

    def _simple_hex_hash(self, text: str) -> str:
        # Standard-library compliant deterministic hash without using hashlib
        val = 2166136261
        for char in text:
            val = (val ^ ord(char)) * 16777619
            val = val & 0xFFFFFFFF
        return f"{val:08x}"

    def train_baseline_model(
        self, feature_store: EnterpriseFeatureStore
    ) -> tuple[str, float]:
        # Fix random state for reproducible stochastic training
        rng = random.Random(self.seed)

        collected_features = []
        for i in range(NUM_USERS):
            collected_features.append(
                feature_store.get_online_features(f"usr_{i}")
            )

        # Compute a deterministic aggregate score representing model training outcome
        flat_vals = [val for row in collected_features for val in row]
        mean_val = statistics.mean(flat_vals)

        # Simulate model weight generation influenced by seed and data
        simulated_weights = [rng.gauss(mean_val, 0.1) for _ in range(FEATURE_DIMENSION)]
        artifact_payload = "".join(str(w) for w in simulated_weights)
        artifact_hash = self._simple_hex_hash(artifact_payload)[:12]

        # Return model version hash and evaluation performance metric (e.g., ROC-AUC)
        eval_score = round(0.85 + (rng.random() * 0.05), 4)
        return artifact_hash, eval_score


class SemanticCanaryEvaluator:
    """Evaluates canary traffic against semantic business metrics and triggers

    automated rollbacks if performance regressions exceed thresholds.
    """

    def __init__(self, rollback_threshold: float = 0.05):
        self.rollback_threshold = rollback_threshold

    def evaluate_deployment(
        self, baseline_metric: float, canary_metric: float
    ) -> dict[str, str | float | bool]:
        delta_ratio = (canary_metric / baseline_metric) - 1.0
        trigger_rollback = delta_ratio < -self.rollback_threshold

        return {
            "baseline_metric": baseline_metric,
            "canary_metric": canary_metric,
            "delta_ratio": round(delta_ratio, 4),
            "rollback_triggered": trigger_rollback,
        }


def main() -> None:
    # 1. Initialize Feature Store ensuring identical offline/online definitions
    feature_store = EnterpriseFeatureStore(seed=RANDOM_SEED)

    # 2. Execute Reproducible Training Pipeline
    trainer = ReproducibleTrainingPipeline(seed=RANDOM_SEED)
    model_v1_hash, v1_score = trainer.train_baseline_model(feature_store)
    print(f"Registered Baseline Model v1.0.0 [Hash: {model_v1_hash}], Metric: {v1_score}")

    # Re-run training to verify determinism constraint
    trainer_rerun = ReproducibleTrainingPipeline(seed=RANDOM_SEED)
    model_v1_rerun_hash, v1_rerun_score = trainer_rerun.train_baseline_model(feature_store)
    assert model_v1_hash == model_v1_rerun_hash, "Reproducibility failure detected!"
    print(f"Verified Deterministic Re-run [Hash: {model_v1_rerun_hash}], Metric: {v1_rerun_score}")

    # 3. Simulate Canary Deployment with a regressed candidate model v2.1.0
    # Suppose a silent regression drops the conversion proxy metric
    canary_score = v1_score * 0.90  # 10% drop, exceeding the 5% threshold

    evaluator = SemanticCanaryEvaluator(rollback_threshold=0.05)
    evaluation_result = evaluator.evaluate_deployment(
        baseline_metric=v1_score, canary_metric=canary_score
    )

    print("--- Semantic Canary Evaluation Report ---")
    print(f"Baseline Metric: {evaluation_result['baseline_metric']}")
    print(f"Canary Metric:   {evaluation_result['canary_metric']}")
    print(f"Delta Ratio:     {evaluation_result['delta_ratio']}")
    print(f"Rollback Triggered: {evaluation_result['rollback_triggered']}")

    if evaluation_result["rollback_triggered"]:
        print(f"Automated Rollback Executed: Reverted 100% traffic to hash {model_v1_hash}")


if __name__ == "__main__":
    main()
