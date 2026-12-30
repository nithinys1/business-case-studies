# AI-generated illustrative interview demo. Review before running.
import json
from dataclasses import dataclass
from typing import Dict, List, Any

@dataclass
class DisruptionAlert:
    alert_id: str
    raw_text: str
    part_id: str
    current_stock: int
    daily_burn_rate: int
    port_delay_hours: int

class PredictiveMLScorer:
    """Simulates a calibrated GBDT predictive model outputting delay probability & risk."""
    @staticmethod
    def evaluate(alert: DisruptionAlert) -> Dict[str, Any]:
        runway_days = alert.current_stock / max(alert.daily_burn_rate, 1)
        delay_prob = 0.92 if alert.port_delay_hours > 48 and runway_days < 5 else 0.25
        risk_score = "HIGH" if delay_prob > 0.8 else "LOW"
        return {
            "risk_score": risk_score,
            "delay_probability": delay_prob,
            "runway_days": runway_days
        }

class DeterministicGuardrail:
    """Validates LLM and ML outputs against enterprise ERP state."""
    KNOWN_PARTS = {"B-404": 120, "A-102": 500, "X-991": 50}

    @classmethod
    def validate(cls, payload: Dict[str, Any]) -> Dict[str, Any]:
        part_id = payload.get("part_id")
        valid_part = part_id in cls.KNOWN_PARTS
        stock_available = cls.KNOWN_PARTS.get(part_id, 0)
        
        payload["verified_entities"] = {
            "part_id_valid": valid_part,
            "warehouse_stock_verified": stock_available
        }
        payload["guardrail_passed"] = valid_part and stock_available >= 0
        return payload

def main() -> None:
    # 1. Inbound Heterogeneous Disruption Alert
    alert = DisruptionAlert(
        alert_id="ALT-2026-9901",
        raw_text="Customs hold at Port of Singapore for vessel MSK-78. Documentation mismatch.",
        part_id="B-404",
        current_stock=120,
        daily_burn_rate=40,
        port_delay_hours=72
    )

    # 2. Predictive ML Scoring
    ml_results = PredictiveMLScorer.evaluate(alert)

    # 3. Simulated LLM Reasoning & Constrained JSON Output Generation
    llm_draft = {
        "alert_id": alert
.alert_id,
        "part_id": alert.part_id,
        "risk_assessment": {
            "severity": ml_results["risk_score"],
            "ml_delay_probability": ml_results["delay_probability"],
            "runway_days_remaining": ml_results["runway_days"]
        },
        "root_cause_summary": "Customs documentation mismatch causing port delay.",
        "recommended_mitigations": [
            {
                "action_type": "BROKER_ESCALATION",
                "description": "Submit amended Form 7-B via local broker.",
                "cost_impact_usd": 350
            }
        ]
    }

    # 4. Deterministic Guardrail Enforcement
    final_output = DeterministicGuardrail.validate(llm_draft)

    # 5. Output concise result as strict JSON
    print(json.dumps(final_output, indent=2))

if __name__ == "__main__":
    main()
