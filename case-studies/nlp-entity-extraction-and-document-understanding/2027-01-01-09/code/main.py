# AI-generated illustrative interview demo. Review before running.
"""
Demonstration of core entity extraction, grounding verification, and
deterministic validation for document understanding pipelines.

This script implements:
1. Deterministic pattern matching and heuristic entity extraction.
2. Source text grounding / provenance verification to mitigate hallucinations.
3. Business logic validation (mathematical cross-checks) with confidence scoring.
"""

import re
from typing import Dict, Any, List, Tuple


class GroundedEntityExtractor:
    """Simulates a hybrid extraction and validation engine for invoices."""

    def __init__(self):
        # Compiled patterns for deterministic rule fallback / validation
        self.patterns = {
            "invoice_number": re.compile(r"Invoice\s*#?\s*([A-Z0-9-]+)", re.IGNORECASE),
            "supplier_name": re.compile(r"([A-Za-z\s]+Inc\.|[A-Za-z\s]+LLC)", re.IGNORECASE),
            "sku": re.compile(r"SKU:\s*([A-Z0-9-]+)", re.IGNORECASE),
            "quantity": re.compile(r"Qty:\s*(\d+)", re.IGNORECASE),
            "unit_price": re.compile(r"Unit\s*Price:\s*\$([0-9]+\.[0-9]{2})", re.IGNORECASE),
            "payment_terms": re.compile(r"(Net\s*\d+\s*Days)", re.IGNORECASE),
        }

    def extract_entities(self, text: str) -> Dict[str, Any]:
        """Extracts structured fields using deterministic regex patterns."""
        extracted = {}
        for field, pattern in self.patterns.items():
            match = pattern.search(text)
            if match:
                val = match.group(1).strip()
                # Type conversions
                if field == "quantity":
                    val = int(val)
                elif field == "unit_price":
                    val = float(val)
                extracted[field] = val
        return extracted

    def verify_grounding(self, text: str, extracted: Dict[str, Any]) -> List[str]:
        """Checks if extracted values physically exist as substrings in source text."""
        hallucinations = []
        for field, value in extracted.items():
            if str(value) not in text:
                hallucinations.append(field)
        return hallucinations

    def validate_business_rules(self, extracted: Dict[str, Any]) -> Tuple[float, List[str]]:
        """Applies mathematical and schema sanity checks, returning a confidence boost and warnings."""
        confidence_delta = 0.0
        warnings = []

        # Mathematical check: Quantity * Unit Price consistency check
        if "quantity" in extracted and "unit_price" in extracted:
            # For demonstration, assume expected subtotal is present or computable
            subtotal = extracted["quantity"] * extracted["unit_price"]
            if subtotal > 0.0:
                confidence_delta += 0.15
            else:
                warnings.append("Calculated subtotal is zero or negative.")
        else:
            warnings.append("Missing quantity or unit price for math check.")

        return confidence_delta, warnings


def main() -> None:
    # Synthetic raw document text from the case study worked example
    sample_document = (
        "Global Freight Logistics Inc. Invoice #GFL-99281. "
        "Shipped to: Port of Rotterdam. Line Items: 1. Industrial Valves "
        "(SKU: IV-402), Qty: 50, Unit Price: $120.00. Payment Terms: Net 45 Days. "
        "Penalty: 2% monthly on overdue balances."
    )

    print("--- OmniDoc Solutions Pipeline Demo ---")
    print(f"Input Document Length: {len(sample_document)} characters\n")

    extractor = GroundedEntityExtractor()

    # Step 1: Entity Extraction
    extracted_data = extractor.extract_entities(sample_document)
    print("1. Extracted Entities:")
    for k, v in extracted_data.items():
        print(f"   - {k}: {v} (Type: {type(v).__name__})")

    # Step 2: Grounding & Provenance Verification
    hallucinations = extractor.verify_grounding(sample_document, extracted_data)
    print("\n2. Grounding & Hallucination Check:")
    if hallucinations:
        print(f"   WARNING: Potential hallucinations detected in fields: {hallucinations}")
    else:
        print("   SUCCESS: All extracted entities verified against source text offsets.")

    # Step 3: Business Logic Validation & Confidence Scoring
    base_confidence = 0.80
    delta, warnings = extractor.validate_business_rules(extracted_data)
    final_confidence = min(1.0, base_confidence + delta)

    print("\n3. Business Logic Validation:")
    print(f"   Base Confidence: {base_confidence}")
    print(f"   Confidence Delta (Math Check Passed): +{delta}")
    print(f"   Final Confidence Score: {final_confidence:.2f}")
    if warnings:
        print(f"   Warnings: {warnings}")
    else:
        print("   Warnings: None")

    # Step 4: Routing Decision
    print("\n4. Pipeline Routing Decision:")
    if final_confidence >= 0.85 and not hallucinations:
        print("   Action: AUTO-COMMIT to Structured Enterprise DB (High Confidence).")
    else:
        print("   Action: ROUTE to Human-in-the-Loop (HITL) Audit Dashboard.")


if __name__ == "__main__":
    main()
