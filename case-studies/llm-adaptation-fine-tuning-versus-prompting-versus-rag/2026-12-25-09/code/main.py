# AI-generated illustrative interview demo. Review before running.
"""
AetherMed Clinical Documentation Demonstration (Python 3.12)
Illustrates a deterministic hybrid RAG + Schema Enforcement pipeline for post-operative notes.
"""

from dataclasses import dataclass
import json
from typing import Dict, List, Optional


@dataclass(frozen=True)
class ProtocolDocument:
    doc_id: str
    procedure_name: str
    weight_bearing_restriction: str
    range_of_motion_limit: str
    follow_up_timeline: str


class SimpleVectorRetriever:
    """Simulates hybrid dense/sparse keyword matching over institutional guidelines."""

    def __init__(self, documents: List[ProtocolDocument]):
        self.documents = documents

    def retrieve(self, query: str) -> Optional[ProtocolDocument]:
        query_lower = query.lower()
        # Simple keyword matching simulation for deterministic retrieval
        for doc in self.documents:
            # Check for procedure keywords in query
            keywords = doc.procedure_name.lower().split()
            if any(kw in query_lower for kw in keywords if len(kw) > 3):
                return doc
        return None


class StructuredPromptAssembler:
    """Assembles prompt payload combining system instructions, retrieved context, and dictation."""

    def assemble(
        self, protocol: Optional[ProtocolDocument], dictation: str
    ) -> Dict[str, str]:
        guideline_text = (
            f"Procedure: {protocol.procedure_name}\n"
            f"Weight-Bearing: {protocol.weight_bearing_restriction}\n"
            f"Range of Motion: {protocol.range_of_motion_limit}\n"
            f"Follow-up: {protocol.follow_up_timeline}"
            if protocol
            else "No matching guideline found. Flag for manual review."
        )

        system_prompt = (
            "You are an expert clinical documentation assistant. "
            "Use ONLY the provided institutional guidelines to populate post-operative restrictions."
        )

        user_prompt = f"[Context - Guidelines]\n{guideline_text}\n\n[Context - Dictation]\n{dictation}"

        return {"system": system_prompt, "user": user_prompt}


class ConstrainedJSONGenerator:
    """Simulates constrained decoding / schema enforcement ensuring valid EHR JSON output."""

    def generate(
        self, protocol: Optional[ProtocolDocument], dictation: str
    ) -> str:
        # Fallback handling if protocol is missing
        if not protocol:
            payload = {
                "procedure": "Unknown / Unresolved",
                "weight_bearing_restriction": "Manual Review Required",
                "range_of_motion_limit": "Manual Review Required",
                "follow_up_timeline": "Manual Review Required",
                "status": "FLAGGED",
            }
            return json.dumps(payload, indent=2)

        # Grounded generation strictly adhering to retrieved protocol
        payload = {
            "procedure": protocol.procedure_name,
            "weight_bearing_restriction": protocol.weight_bearing_restriction,
            "range_of_motion_limit": protocol.range_of_motion_limit,
            "follow_up_timeline": protocol.follow_up_timeline,
            "status": "VALIDATED",
        }
        return json.dumps(payload, indent=2)


def main() -> None:
    # 1. Establish institutional guideline repository (Synthetic Data)
    repository = [
        ProtocolDocument(
            doc_id="OA-402",
            procedure_name="Primary Total Knee Arthroplasty",
            weight_bearing_restriction="Weight Bearing As Tolerated (WBAT)",
            range_of_motion_limit="0 to 90 degrees braced",
            follow_up_timeline="2 weeks",
        ),
        ProtocolDocument(
            doc_id="OA-405",
            procedure_name="Primary Total Hip Arthroplasty",
            weight_bearing_restriction="Weight Bearing As Tolerated with posterior precautions",
            range_of_motion_limit="Avoid hip flexion past 90 degrees",
            follow_up_timeline="6 weeks",
        ),
    ]

    retriever = SimpleVectorRetriever(repository)
    assembler = StructuredPromptAssembler()
    generator = ConstrainedJSONGenerator()

    # 2. Simulate incoming physician dictation
    physician_dictation = (
        "Did total left knee replacement on 62-year-old female. "
        "Patient is cleared for weight bearing as tolerated on the left lower extremity. "
        "Pain well controlled. Follow-up in 2 weeks."
    )

    print("--- 1. PHYSICIAN DICTATION INPUT ---")
    print(physician_dictation)
    print()

    # 3. Retrieve relevant clinical guideline (RAG step)
    retrieved_protocol = retriever.retrieve(physician_dictation)
    print("--- 2. RETRIEVED INSTITUTIONAL GUIDELINE ---")
    if retrieved_protocol:
        print(f"Matched Doc ID: {retrieved_protocol.doc_id}")
        print(f"Protocol: {retrieved_protocol.procedure_name}")
        print(f"Restriction: {retrieved_protocol.weight_bearing_restriction}")
    else:
        print("No guideline found.")
    print()

    # 4. Assemble prompt
    prompt_payload = assembler.assemble(retrieved_protocol, physician_dictation)
    print("--- 3. ASSEMBLED PROMPT PAYLOAD (Abbreviated) ---")
    print(f"System: {prompt_payload['system']}")
    print()

    # 5. Generate structured output with schema enforcement
    final_output_json = generator.generate(
        retrieved_protocol, physician_dictation
    )
    print("--- 4. FINAL VALIDATED EHR JSON OUTPUT ---")
    print(final_output_json)


if __name__ == "__main__":
    main()
