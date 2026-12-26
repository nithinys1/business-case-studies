# AI-generated illustrative interview demo. Review before running.
import math

def pinball_loss(y_true: float, y_pred: float, tau: float) -> float:
    """Computes the pinball loss (quantile loss) for a single observation."""
    error = y_true - y_pred
    if error >= 0:
        return tau * error
    else:
        return (tau - 1.0) * error

def mock_semantic_encoder(release_notes: str) -> float:
    """Mock semantic encoder mapping release notes text to a scalar scaling prior."""
    if "high-throughput" in release_notes.lower() or "batch" in release_notes.lower():
        return 1.2
    elif "lightweight" in release_notes.lower():
        return 0.4
    else:
        return 0.8

def main() -> None:
    # Cold-start microservice scenario
    service_name = "service-delta-v2"
    release_notes = "High-concurrency batch ETL worker processing large payloads."
    
    # Step 1: Extract semantic prior from unstructured release notes
    prior_factor = mock_semantic_encoder(release_notes)
    
    # Base historical population median for cold-start tier
    base_load = 800.0
    estimated_median_load = base_load * prior_factor
    
    # Step 2: Generate prediction intervals using quantile estimates (P10, P50, P90)
    p10 = estimated_median_load * 0.5  # Lower bound
    p50 = estimated_median_load        # Median point estimate
    p90 = estimated_median_load * 1.4  # Upper bound (captures tail risk)
    
    # Step 3: Evaluate sample actual telemetry against quantile predictions using Pinball Loss
    actual_telemetry = 1100.0
    taus = [0.1, 0.5, 0.9]
    preds = {0.1: p10, 0.5: p50, 0.9: p90}
    
    print(f"Entity: {service_name}")
    print(f"Semantic Prior Factor: {prior_factor}")
    print(f"Quantile Bounds -> P10: {p10:.1f}, P50: {p50:.1f}, P90: {p90:.1f}")
    print(f"Auto-scaler Provisioning Target (P90): {math.ceil(p90)} req/min")
    
    for tau in taus:
        loss = pinball_loss(actual_telemetry, preds[tau], tau)
        print(f"Pinball Loss (tau={tau}): {loss:.2f}")

if __name__ == "__main__":
    main()
