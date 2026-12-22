# AI-generated illustrative interview demo. Review before running.
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple


class FeatureStore:
    """Simulates a centralized feature store with point-in-time correctness

    and unified offline/online capability.
    """

    def __init__(self) -> None:
        self._offline_store: Dict[str, List[Tuple[str, Dict[str, float]]]] = {}
        self._online_store: Dict[str, Dict[str, float]] = {}

    def ingest(self, entity_id: str, timestamp: str, features: Dict[str, float]) -> None:
        if entity_id not in self._offline_store:
            self._offline_store[entity_id] = []
        self._offline_store[entity_id].append((timestamp, features))
        self._online_store[entity_id] = features

    def get_online_features(self, entity_id: str) -> Dict[str, float]:
        if entity_id not in self._online_store:
            raise KeyError(f"Entity {entity_id} not found in online store.")
        return self._online_store[entity_id]

    def get_offline_point_in_time(self, entity_id: str, timestamp: str) -> Dict[str, float]:
        if entity_id not in self._offline_store:
            raise KeyError(f"Entity {entity_id} not found in offline store.")
        valid_features = None
        for ts, feats in sorted(self._offline_store[entity_id]):
            if ts <= timestamp:
                valid_features = feats
            else:
                break
        if valid_features is None:
            raise ValueError(f"No features available for {entity_id} at or before {timestamp}")
        return valid_features


class ModelRegistry:
    """Immutable model registry using simple deterministic content IDs."""

    def __init__(self) -> None:
        self._registry: Dict[str, Dict[str, Any]] = {}
        self._counter = 0

    def register_model(self, model_logic: Any, metadata: Dict[str, Any]) -> str:
        self._counter += 1
        payload = json.dumps(metadata, sort_keys=True)
        artifact_id = f"model-id-{self._counter}-{len(payload)}"
        self._registry[artifact_id] = {
            "logic": model_logic,
            "metadata": metadata,
        }
        return artifact_id

    def load_model(self, artifact_id: str) -> Any:
        if artifact_id not in self._registry:
            raise KeyError(f"Artifact {artifact_id} not found in registry.")
        return self._registry[artifact_id]["logic"]


class DeploymentRouter:
    """Manages zero-downtime canary deployments and safe automated rollbacks."""

    def __init__(self, initial_artifact_id: str) -> None:
        self.active_artifact_id = initial_artifact_id
        self.previous_artifact_id = initial_artifact_id
        self.error_count = 0
        self.total_requests = 0

    def update_deployment(self, new_artifact_id: str) -> None:
        self.previous_artifact_id = self.active_artifact_id
        self.active_artifact_id = new_artifact_id
        self.error_count = 0
        self.total_requests = 0

    def record_request(self, is_error: bool) -> None:
        self.total_requests += 1
        if is_error:
            self.error_count += 1

    def check_and_rollback(self, error_rate_threshold: float = 0.05) -> bool:
        if self.total_requests == 0:
            return False
        current_error_rate = self.error_count / self.total_requests
        if current_error_rate > error_rate_threshold:
            self.active_artifact_id = self.previous_artifact_id
            self.error_count = 0
            self.total_requests = 0
            return True
        return False


def dummy_model_v1(features: Dict[str, float]) -> float:
    return 0.1 * features["historical_delay_rate"] + 0.05 * features["route_congestion_index"]


def main() -> None:
    store = FeatureStore()
    entity_id = "SHP-8842"
    timestamp = "2026-12-22T08:00:00Z"
    features = {
        "historical_delay_rate": 0.12,
        "route_congestion_index": 3.45,
        "driver_tenure_months": 24.0,
    }
    store.ingest(entity_id, timestamp, features)

    online_feats = store.get_online_features(entity_id)

    registry = ModelRegistry()
    metadata = {
        "framework": "linear_regressor",
        "author": "mlops_pipeline",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    artifact_id = registry.register_model("dummy_model_v1_logic", metadata)

    router = DeploymentRouter(initial_artifact_id=artifact_id)
    _ = registry.load_model(router.active_artifact_id)
    
    prediction = dummy_model_v1(online_feats)

    router.record_request(is_error=False)
    router.record_request(is_error=True)
    is_rolled_back = router.check_and_rollback(error_rate_threshold=0.01)

    print("--- AuraLogix MLOps Pipeline Demonstration ---")
    print(f"Entity ID: {entity_id}")
    print(f"Online Features Retrieved: {online_feats}")
    print(f"Registered Model Artifact: {artifact_id}")
    print(f"Tabular Prediction Output: {prediction:.4f}")
    print(f"Safe Rollback Triggered: {is_rolled_back}")
    print(f"Active Model Artifact Post-Check: {router.active_artifact_id}")


if __name__ == "__main__":
    main()
