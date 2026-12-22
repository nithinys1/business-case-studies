# AI-generated illustrative interview demo. Review before running.
import json
import re
from typing import Dict, Any, List, Tuple

def validate_invoice_math(data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Deterministic validator checking line-item calculations and grand totals.
    Implements the validation logic described in the case study.
    """
    errors = []
    calculated_subtotal = 0.0

    line_items = data.get("line_items", [])
    for idx, item in enumerate(line_items):
        qty = item.get("quantity", 0)
        unit_price = item.get("unit_price", 0.0)
        reported_total = item.get("total", 0.0)
        
        expected_total = round(qty * unit_price, 2)
        if abs(expected_total - reported_total) > 0.01:
            errors.append(
                f"Line item {idx + 1} calculation mismatch: "
                f"{qty} * {unit_price} = {expected_total}, but got {reported_total}"
            )
        calculated_subtotal += reported_total

    freight_charge = data.get("freight_charge", 0.0)
    grand_total = data.get("grand_total", 0.0)
    expected_grand_total = round(calculated_subtotal + freight_charge, 2)

    if abs(expected_grand_total - grand_total) > 0.01:
        errors.append(
            f"Grand total mismatch: subtotal ({calculated_subtotal}) + "
            f"freight ({freight_charge}) = {expected_grand_total}, but got {grand_total}"
        )

    return len(errors) == 0, errors


def compute_confidence_score(data: Dict[str, Any], math_valid: bool) -> float:
    """
    Computes a composite confidence score based on structural presence 
    and deterministic validation results.
    """
    score = 1.0
    required_fields = ["shipper_name", "tax_id", "invoice_number", "line_items", "grand_total"]
    
    for field in required_fields:
        if field not in data or data[field] is None:
            score -= 0.2

    if not math_valid:
        score -= 0.3

    return max(0.0, round(score, 2))


def main() -> None:
    # Simulated extracted output from a hybrid OCR + LLM structured extraction pipeline
    extracted_payload = {
        "shipper_name": "Acme Global Freight LLC",
        "tax_id": "US-9876543",
        "invoice_number": "INV-2026-8891",
        "line_items": [
            {"description": "Industrial Widget A", "quantity": 500, "unit_price": 12.50, "total": 6250.00},
            {"description": "Control Valve B", "quantity": 50, "unit_price": 150.00, "total": 7500.00}
        ],
        "freight_charge": 1200.00,
        "grand_total": 14950.00
    }

    print("--- Vertex Logistics Document Intelligence Demo ---")
    print(f"Processing Invoice: {extracted_payload['invoice_number']}")
    
    # Run deterministic validation
    is_valid, validation_errors = validate_invoice_math(extracted_payload)
    confidence = compute_confidence_score(extracted_payload, is_valid)
    
    routing_decision = "Auto-approved -> Enterprise ERP" if confidence >= 0.85 else "Human-in-the-Loop (HITL) Review Queue"

    result_summary = {
        "invoice_number": extracted_payload["invoice_number"],
        "math_validation_passed": is_valid,
        "validation_errors": validation_errors,
        "confidence_score": confidence,
        "routing_action": routing_decision
    }

    print("\nExtraction & Validation Summary:")
    print(json.dumps(result_summary, indent=2))


if __name__ == "__main__":
    main()
