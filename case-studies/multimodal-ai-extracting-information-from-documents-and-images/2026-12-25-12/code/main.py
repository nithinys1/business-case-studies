# AI-generated illustrative interview demo. Review before running.
import json
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class LineItem:
    item_code: str
    description: str
    quantity: int
    unit_price: float

    @property
    def total_price(self) -> float:
        return self.quantity * self.unit_price


@dataclass
class InvoiceExtraction:
    shipper_name: str
    shipper_address: str
    invoice_number: str
    invoice_date: str
    total_amount: float
    line_items: List[LineItem]


class DeterministicValidator:
    """Replicates the post-processing validation and reconciliation engine

    from the case study architecture.
    """

    @staticmethod
    def validate_invoice(extraction: InvoiceExtraction) -> Dict[str, any]:
        errors = []
        warnings = []

        # Check 1: Mathematical summation of line items vs total amount
        calculated_sum = sum(item.total_price for item in extraction.line_items)
        # Allow small floating point tolerance
        if abs(calculated_sum - extraction.total_amount) > 0.01:
            errors.append(
                f"Total amount mismatch: header states {extraction.total_amount}, "
                f"but line items sum to {calculated_sum}"
            )

        # Check 2: Date format regex check (YYYY-MM-DD)
        date_parts = extraction.invoice_date.split("-")
        if (
            len(date_parts) != 3
            or len(date_parts[0]) != 4
            or len(date_parts[1]) != 2
            or len(date_parts[2]) != 2
        ):
            errors.append(
                f"Invalid date format: '{extraction.invoice_date}'. Expected YYYY-MM-DD."
            )

        # Check 3: Basic field presence and sanity checks
        if not extraction.shipper_name.strip():
            errors.append("Shipper name is empty.")

        if not extraction.line_items:
            errors.append("Invoice contains no line items.")

        is_valid = len(errors) == 0
        confidence_score = 1.0 if is_valid else 0.65

        return {
            "is_valid": is_valid,
            "confidence_score": confidence_score,
            "errors": errors,
            "warnings": warnings,
        }


def main() -> None:
    # Simulated VLM output (constrained decoding output matching schema)
    raw_vlm_output = {
        "shipper_name": "Apex Global Manufacturing Ltd.",
        "shipper_address": "100 Industrial Parkway, Frankfurt, Germany",
        "invoice_number": "INV-2026-99821",
        "invoice_date": "2026-12-20",
        "total_amount": 124500.00,
        "line_items": [
            {
                "item_code": "8471.30",
                "description": "Industrial Robotics Controller Unit",
                "quantity": 50,
                "unit_price": 2490.00,
            }
        ],
    }

    # Instantiate structured domain objects
    line_items = [
        LineItem(
            item_code=item["item_code"],
            description=item["description"],
            quantity=item["quantity"],
            unit_price=item["unit_price"],
        )
        for item in raw_vlm_output["line_items"]
    ]

    extraction = InvoiceExtraction(
        shipper_name=raw_vlm_output["shipper_name"],
        shipper_address=raw_vlm_output["shipper_address"],
        invoice_number=raw_vlm_output["invoice_number"],
        invoice_date=raw_vlm_output["invoice_date"],
        total_amount=raw_vlm_output["total_amount"],
        line_items=line_items,
    )

    # Run deterministic validation and reconciliation
    validation_result = DeterministicValidator.validate_invoice(extraction)

    # Print concise structured evaluation results
    print("=== Hybrid Multimodal Extraction Pipeline Demo ===")
    print(f"Target Invoice: {extraction.invoice_number}")
    print(f"Schema Validation Passed: {validation_result['is_valid']}")
    print(f"Assigned Confidence Score: {validation_result['confidence_score']}")
    print(
        f"Routing Decision: {'ERP Ingestion' if validation_result['is_valid'] else 'HITL Review Queue'}"
    )
    if validation_result["errors"]:
        print(f"Validation Errors: {validation_result['errors']}")
    else:
        print("Validation Errors: None")


if __name__ == "__main__":
    main()
