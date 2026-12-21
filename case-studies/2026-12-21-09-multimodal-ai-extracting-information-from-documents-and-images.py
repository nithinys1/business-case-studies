# AI-generated illustrative interview demo. Review before running.
"""
Demonstration of the core hybrid multimodal extraction and deterministic guardrail
approach for Aegis Financial Logistics.

This script simulates:
1. Receiving structured spatial tokens/layout representation from a document parser.
2. Performing semantic extraction into a strict schema.
3. Executing deterministic guardrails (arithmetic cross-checks, currency validation)
   to catch probabilistic hallucinations before persistence or auto-approval.
"""

import json
from typing import Any, Dict, List


def mock_vlm_extraction_step(layout_tokens: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Simulate a VLM extracting structured key-value pairs and line items

    from layout tokens and visual elements under schema constraints.
    """
    # In a full production system, this is where the VLM output constrained
    # by a JSON schema / grammar decoder would be generated.
    extracted_data = {
        "vendor": "Aegis Supplies Co.",
        "currency": "USD",
        "line_items": [
            {"description": "Widget A", "quantity": 10, "unit_price": 50.00, "total": 500.00},
            {"description": "Widget B", "quantity": 5, "unit_price": 20.00, "total": 100.00},
        ],
        "subtotal": 600.00,
    }
    return extracted_data


def run_deterministic_guardrails(data: Dict[str, Any]) -> Dict[str, Any]:
    """Execute programmatic validation checks (arithmetic consistency, currency validation)

    to eliminate silent hallucinations in numeric financial fields.
    """
    errors: List[str] = []
    line_items = data.get("line_items", [])
    reported_subtotal = data.get("subtotal", 0.0)
    currency = data.get("currency", "")

    # Validate currency code
    valid_currencies = {"USD", "EUR", "GBP", "CAD"}
    if currency not in valid_currencies:
        errors.append(f"Invalid or unsupported currency code: {currency}")

    calculated_subtotal = 0.0
    for idx, item in enumerate(line_items):
        qty = item.get("quantity", 0)
        unit_price = item.get("unit_price", 0.0)
        line_total = item.get("total", 0.0)

        expected_line_total = qty * unit_price
        # Floating point tolerance check
        if abs(expected_line_total - line_total) > 1e-2:
            errors.append(
                f"Line item {idx+1} math mismatch: {qty} * {unit_price} = {expected_line_total}, "
                f"but extracted total was {line_total}"
            )
        calculated_subtotal += line_total

    if abs(calculated_subtotal - reported_subtotal) > 1e-2:
        errors.append(
            f"Subtotal mismatch: sum of line items ({calculated_subtotal}) "
            f"does not match reported subtotal ({reported_subtotal})"
        )

    is_valid = len(errors) == 0
    return {
        "is_valid": is_valid,
        "errors": errors,
        "calculated_subtotal": calculated_subtotal,
    }


def main() -> None:
    print("=== Aegis Financial Logistics: Multimodal Extraction Guardrail Demo ===")

    # Synthetic layout tokens simulating the output of visual layout parsing
    synthetic_layout_tokens = [
        {"type": "header", "text": "Aegis Supplies Co. Commercial Invoice"},
        {"type": "table", "bbox": [100, 200, 500, 400], "content": "Line items table region"},
        {"type": "total", "bbox": [400, 410, 500, 430], "text": "Subtotal: $600.00"},
    ]

    print("\n1. Running VLM semantic extraction with strict schema enforcement...")
    extracted_payload = mock_vlm_extraction_step(synthetic_layout_tokens)
    print("Extracted Payload:")
    print(json.dumps(extracted_payload, indent=2))

    print("\n2. Executing deterministic guardrails...")
    validation_result = run_deterministic_guardrails(extracted_payload)

    print("Validation Results:")
    print(json.dumps(validation_result, indent=2))

    if validation_result["is_valid"]:
        print("\n[SUCCESS] Guardrails passed. Routing document to auto-approve workflow.")
    else:
        print("\n[FAILURE] Guardrails failed. Routing document to HITL review queue.")


if __name__ == "__main__":
    main()
