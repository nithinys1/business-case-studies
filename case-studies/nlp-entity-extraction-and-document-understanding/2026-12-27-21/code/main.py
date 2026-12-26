# AI-generated illustrative interview demo. Review before running.
import json
import re

class DeterministicValidator:
    """Simulates the deterministic post-processing & validation engine
    described in the Vanguard Logistics Tech document understanding architecture.
    """
    def __init__(self, tolerance: float = 0.01):
        self.tolerance = tolerance

    def validate_document(self, raw_data: dict) -> tuple[bool, list[str]]:
        errors = []

        # 1. Check Invoice Number Regex
        inv_no = raw_data.get("invoice_number", "")
        if not re.match(r"^INV-\d{4}-\d{5}$", inv_no):
            errors.append(f"Invalid invoice number format: '{inv_no}'")

        # 2. Check HS Code Validation (6 to 10 digits with dot notation)
        line_items = raw_data.get("line_items", [])
        if not line_items:
            errors.append("Document contains no line items.")
        
        calculated_total = 0.0
        for idx, item in enumerate(line_items):
            hs_code = item.get("hs_code", "")
            if not re.match(r"^\d{4}\.\d{2}(\.\d{2})?$", hs_code):
                errors.append(f"Line {idx+1}: Invalid HS code format: '{hs_code}'")

            qty = item.get("quantity", 0)
            unit_price = item.get("unit_price_usd", 0.0)
            item_total = item.get("total_price_usd", 0.0)

            expected_item_total = qty * unit_price
            if abs(expected_item_total - item_total) > self.tolerance:
                errors.append(
                    f"Line {idx+1}: Price mismatch. Qty ({qty}) * Unit Price ({unit_price}) "
                    f"= {expected_item_total}, but stated total is {item_total}"
                )
            
            calculated_total += item_total

            # Weight relational integrity check
            gross_wt = item.get("gross_weight_kg", 0.0)
            net_wt = item.get("net_weight_kg", 0.0)
            if gross_wt < net_wt:
                errors.append(f"Line {idx+1}: Gross weight ({gross_wt}kg) cannot be less than net weight ({net_wt}kg).")

        # 3. Cross-Field Math Validation: Sum of line items equals total invoice value
        stated_total = raw_data.get("total_invoice_value_usd", 0.0)
        if abs(calculated_total - stated_total) > self.tolerance:
            errors.append(
                f"Invoice total mismatch: Sum of line items ({calculated_total}) "
                f"does not match stated invoice value ({stated_total})."
            )

        is_valid = len(errors) == 0
        return is_valid, errors

def main() -> None:
    # Synthetic payload simulating extracted output from VLM engine
    sample_extraction = {
        "shipper_name": "Global Apex Manufacturing Ltd.",
        "invoice_number": "INV-2026-99812",
        "invoice_date": "2026-12-15",
        "consignee": "Vanguard Logistics Hub, Rotterdam",
        "line_items": [
            {
                "item_description": "Industrial Hydraulic Valves",
                "hs_code": "8481.20",
                "quantity": 500,
                "unit_price_usd": 45.00,
                "total_price_usd": 22500.00,
                "gross_weight_kg": 1250.0,
                "net_weight_kg": 1180.0
            }
        ],
        "incoterms": "CIF Rotterdam",
        "total_invoice_value_usd": 22500.00,
        "extraction_confidence_score": 0.98
    }

    validator = DeterministicValidator()
    is_valid, validation_errors = validator.validate_document(sample_extraction)

    print("=== Vanguard Logistics Tech: Document Understanding Pipeline ===")
    print(f"Invoice Number: {sample_extraction['invoice_number']}")
    print(f"Confidence Score: {sample_extraction['extraction_confidence_score']}")
    print(f"Deterministic Validation Passed: {is_valid}")
    
    if is_valid:
        print("Status: Straight-Through Processing (STP) Approved. Routing to ERP.")
    else:
        print("Status: Validation Failed. Routing to Human-in-the-Loop (HITL) Portal.")
        for err in validation_errors:
            print(f" - Error: {err}")

if __name__ == "__main__":
    main()
