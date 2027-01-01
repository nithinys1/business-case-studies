# AI-generated illustrative interview demo. Review before running.
import json

def main() -> None:
    # Deterministic synthetic VLM extraction output from a trade document
    raw_extraction = {
        "invoice_number": "99821",
        "supplier": "Global Widget Corp.",
        "line_items": [
            {
                "description": "Steel Brackets",
                "quantity": 100,
                "unit_price": 12.50,
                "total": 1250.00
            },
            {
                "description": "Rubber Gaskets",
                "quantity": 500,
                "unit_price": 1.20,
                "total": 600.00
            },
            {
                "description": "Expedited freight (Handwritten)",
                "quantity": 1,
                "unit_price": 150.00,
                "total": 150.00
            }
        ],
        "grand_total": 2000.00
    }

    # Core Technical Approach: Deterministic Post-Processor & Arithmetic Validator
    # This validates mathematical consistency and schema integrity, mitigating VLM hallucination risks.
    
    calculated_sum = 0.0
    validation_errors = []

    for idx, item in enumerate(raw_extraction.get("line_items", [])):
        qty = item.get("quantity", 0)
        price = item.get("unit_price", 0.0)
        reported_total = item.get("total", 0.0)
        
        expected_total = round(qty * price, 2)
        if abs(expected_total - reported_total) > 1e-5:
            validation_errors.append(
                f"Line item {idx + 1} math mismatch: {qty} * {price} = {expected_total}, but reported {reported_total}"
            )
        calculated_sum += reported_total

    grand_total = raw_extraction.get("grand_total", 0.0)
    if abs(calculated_sum - grand_total) > 1e-5:
            validation_errors.append(
                f"Grand total mismatch: sum of line items is {calculated_sum}, but reported grand total is {grand_total}"
            )

    is_valid = len(validation_errors) == 0

    result = {
        "status": "APPROVED" if is_valid else "HITL_REVIEW_REQUIRED",
        "is_valid": is_valid,
        "calculated_grand_total": round(calculated_sum, 2),
        "validation_errors": validation_errors
    }

    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
