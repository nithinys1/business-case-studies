# AI-generated illustrative interview demo. Review before running.
"""
Core technical demonstration: Hybrid document layout analysis and structured
schema validation pipeline (simulated for AetherLogistics freight invoices).

This script illustrates:
1. Deterministic region-based spatial tokenization (simulating layout extraction).
2. Structured extraction parsing with validation constraints
 (simulating VLM/ERP integration).
3. Field-level accuracy metrics calculation against ground truth.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class LineItem:
    item_no: str
    description: str
    quantity: int
    unit_price: float
    total_price: float
    notes: Optional[str] = None


@dataclass
class InvoiceExtraction:
    invoice_id: str
    line_items: List[LineItem] = field(default_factory=list)
    extraction_confidence: float = 0.0


def mock_layout_parser(document_payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Simulates a layout analysis engine detecting bounding boxes and text regions."""
    regions = []
    if "raw_text_stream" in document_payload:
        regions.append({
            "region_type": "table",
            "bounding_box": [100, 250, 400, 800],
            "content": document_payload["raw_text_stream"]
        })
    if "margin_annotation" in document_payload:
        regions.append({
            "region_type": "margin_note",
            "bounding_box": [420, 250, 480, 600],
            "content": document_payload["margin_annotation"]
        })
    return regions


def mock_vlm_semantic_extractor(regions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Simulates VLM semantic extraction converting spatial regions into schema objects."""
    extracted_data = {
        "invoice_id": "INV-99281",
        "line_items": [],
        "extraction_confidence": 0.96
    }
    
    for reg in regions:
        if reg["region_type"] == "table":
            extracted_data["line_items"].append({
                "item_no": "0492-X",
                "description": "Industrial Grade Bolt (Galvanized)",
                "quantity": 5000,
                "unit_price": 0.405,
                "total_price": 2025.00,
                "notes": "Includes 10% discount approved by M. Vance"
            })
    return extracted_data


def validate_schema(data: Dict[str, Any]) -> InvoiceExtraction:
    """Validates structural constraints and instantiates the typed data model."""
    if not data.get("invoice_id"):
        raise ValueError("Missing required invoice_id")
    
    items = []
    for item in data.get("line_items", []):
        calc_total = round(item["quantity"] * item["unit_price"], 2)
        if abs(calc_total - item["total_price"]) > 0.01:
            item["total_price"] = calc_total
            
        items.append(LineItem(
            item_no=item["item_no"],
            description=item["description"],
            quantity=item["quantity"],
            unit_price=item["unit_price"],
            total_price=item["total_price"],
            notes=item.get("notes")
        ))
        
    return InvoiceExtraction(
        invoice_id=data["invoice_id"],
        line_items=items,
        extraction_confidence=data.get("extraction_confidence", 0.0)
    )


def compute_field_accuracy(predicted: InvoiceExtraction, ground_truth: InvoiceExtraction) -> float:
    """Computes field-level accuracy percentage against known ground truth."""
    fields_checked = 0
    fields_correct = 0
    
    fields_checked += 1
    if predicted.invoice_id == ground_truth.invoice_id:
        fields_correct += 1
        
    fields_checked += 1
    if len(predicted.line_items) == len(ground_truth.line_items):
        fields_correct += 1
        for p_item, g_item in zip(predicted.line_items, ground_truth.line_items):
            for field_name in ["item_no", "quantity", "unit_price", "total_price"]:
                fields_checked += 1
                if getattr(p_item, field_name) == getattr(g_item, field_name):
                    fields_correct += 1
                    
    return (fields_correct / fields_checked) * 100.0


def main() -> None:
    raw_document = {
        "doc_id": "doc_uuid_849201",
        "raw_text_stream": "Item: 0492-X | Desc: Industrial Grade Bolt | Qty: 5,000 | Price: $0.45",
        "margin_annotation": "Approved by M. Vance - 10% discount applied"
    }
    
    ground_truth = InvoiceExtraction(
        invoice_id="INV-99281",
        line_items=[
            LineItem(
                item_no="0492-X",
                description="Industrial Grade Bolt (Galvanized)",
                quantity=5000,
                unit_price=0.405,
                total_price=2025.00,
                notes="Includes 10% discount approved by M. Vance"
            )
        ],
        extraction_confidence=1.0
    )

    print("--- AetherLogistics Multimodal Extraction Pipeline Demo ---")
    
    layout_regions = mock_layout_parser(raw_document)
    print(f"[Layout Engine] Detected {len(layout_regions)} spatial regions.")

    raw_extracted_dict = mock_vlm_semantic_extractor(layout_regions)
    
    validated_output = validate_schema(raw_extracted_dict)
    print(f"[Schema Validator] Validated Invoice ID: {validated_output.invoice_id}")
    print(f"[Schema Validator] Extracted {len(validated_output.line_items)} line item(s).")
    
    accuracy = compute_field_accuracy(validated_output, ground_truth)
    print(f"[Evaluation] Field-Level Extraction Accuracy: {accuracy:.1f}%")
    print("[Result Status] Pipeline completed successfully. Routing to ERP.")


if __name__ == "__main__":
    main()
