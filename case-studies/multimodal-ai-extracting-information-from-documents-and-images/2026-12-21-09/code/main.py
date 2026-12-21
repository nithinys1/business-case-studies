# AI-generated illustrative interview demo. Review before running.
from dataclasses import dataclass
from typing import List, Dict, Any


@dataclass
class LineItem:
    description: str
    quantity: int
    unit_price: float
    total_price: float


@dataclass
class InvoiceExtraction:
    invoice_number: str
    date: str
    shipper: str
    destination: str
    line_items: List[LineItem]
    surcharge: float
    grand_total: float


def validate_invoice(extraction: InvoiceExtraction) -> Dict[str, Any]:
    """
    Performs deterministic validation checks on the extracted invoice data:
    1. Verifies that each line item's total matches quantity * unit_price.
    2. Verifies that the sum of line items plus surcharge equals the grand total.
    """
    errors = []
    calculated_subtotal = 0.0

    for idx, item in enumerate(extraction.line_items):
        expected_total = item.quantity * item.unit_price
        # Using a small epsilon for floating-point comparison
        if abs(expected_total - item.total_price) > 1e-2:
            errors.append(
                f"Line item {idx} math mismatch: {item.quantity} * {item.unit_price} "
                f"= {expected_total}, but got {item.total_price}"
            )
        calculated_subtotal += item.total_price

    expected_grand_total = calculated_subtotal + extraction.surcharge
    if abs(expected_grand_total - extraction.grand_total) > 1e-2:
        errors.append(
            f"Grand total mismatch: subtotal ({calculated_subtotal}) + surcharge ({extraction.surcharge}) "
            f"= {expected_grand_total}, but got {extraction.grand_total}"
        )

    is_valid = len(errors) == 0
    return {
        "is_valid": is_valid,
        "errors": errors,
        "calculated_grand_total": expected_grand_total
    }


def main() -> None:
    # Simulate parsed output from a Vision-Language Model
    sample_extraction = InvoiceExtraction(
        invoice_number="99823",
        date="2026-12-15",
        shipper="Acme Cargo Ltd.",
        destination="Port of Rotterdam",
        line_items=[
            LineItem(
                description="Industrial Pump (Model X)",
                quantity=4,
                unit_price=1250.0,
                total_price=5000.0
            )
        ],
        surcharge=150.0,
        grand_total=5150.0
    )

    print("Running Hybrid Validation Engine Demonstration...")
    result = validate_invoice(sample_extraction)

    print(f"Invoice Number: {sample_extraction.invoice_number}")
    print(f"Validation Status: {'PASS' if result['is_valid'] else 'FAIL'}")
    print(f"Calculated Grand Total: ${result['calculated_grand_total']:.2f}")
    
    if result["errors"]:
        print("Validation Errors:")
        for err in result["errors"]:
            print(f" - {err}")
    else:
        print("Deterministic validation passed successfully. Routing directly to ERP.")


if __name__ == "__main__":
    main()
