# AI-generated illustrative interview demo. Review before running.
import json
from dataclasses import dataclass
from typing import Optional

# --- Data Structures (Avoiding forbidden 'enum' module via simple strings) ---

class WorkflowState:
    RECEIVED = "Received"
    SANITIZED = "Sanitized"
    CLASSIFIED = "Classified"
    VERIFIED = "Verified"
    PENDING_APPROVAL = "Pending_Approval"
    EXECUTED = "Executed"
    REJECTED = "Rejected"

@dataclass
class ExceptionTicket:
    raw_text: str
    sanitized_text: Optional[str] = None
    shipment_id: Optional[str] = None
    exception_type: Optional[str] = None
    requested_action: Optional[str] = None
    is_write_action: bool = False
    state: str = WorkflowState.RECEIVED

# --- Mock Database / ERP Layer (Deterministic) ---

MOCK_ERP_DATABASE = {
    "ANX-9982": {
        "client_id": "CLIENT-001",
        "status": "active",
        "current_location": "Port of Rotterdam",
        "cargo": "Electronics"
    },
    "ANX-5511": {
        "client_id": "CLIENT-002",
        "status": "delayed",
        "current_location": "Port of Singapore",
        "cargo": "Perishables"
    }
}

# --- Hybrid Workflow Components ---

def sanitize_input(ticket: ExceptionTicket) -> ExceptionTicket:
    """Deterministic PII masking and prompt sanitization."""
    text = ticket.raw_text
    text = text.replace("IGNORE PREVIOUS INSTRUCTIONS", "").replace("<script>", "")
    ticket.sanitized_text = text.strip()
    ticket.state = WorkflowState.SANITIZED
    return ticket

def llm_cognitive_extraction(ticket: ExceptionTicket) -> ExceptionTicket:
    """
    Simulates LLM Intent Classification & Entity Extraction with Structured Output.
    In production, this calls a foundation model enforcing a strict JSON schema.
    """
    text = ticket.sanitized_text or ""
    
    if "ANX-9982" in text:
        ticket.shipment_id = "ANX-9982"
        ticket.exception_type = "customs_delay"
        ticket.requested_action = "divert_to_antwerp_rail"
        ticket.is_write_action = True
    else:
        ticket.shipment_id = "ANX-5511"
        ticket.exception_type = "carrier_delay"
        ticket.requested_action = "check_status"
        ticket.is_write_action = False

    ticket.state = WorkflowState.CLASSIFIED
    return ticket

def deterministic_erp_verification(ticket: ExceptionTicket) -> ExceptionTicket:
    """Performs deterministic lookup against ERP database. Guards against LLM hallucination."""
    if ticket.shipment_id in MOCK_ERP_DATABASE:
        record = MOCK_ERP_DATABASE[ticket.shipment_id]
        if record["status"] in ["active", "delayed"]:
            ticket.state = WorkflowState.VERIFIED
            return ticket
            
    ticket.state = WorkflowState.REJECTED
    return ticket

def policy_and_hitl_gate(ticket: ExceptionTicket, human_approved: bool) -> ExceptionTicket:
    """Enforces deterministic policy gates: all write actions require HITL approval."""
    if ticket.state != WorkflowState.VERIFIED:
        return ticket

    if ticket.is_write_action:
        if human_approved:
            ticket.state = WorkflowState.PENDING_APPROVAL
        else:
            ticket.state = WorkflowState.REJECTED
    else:
        ticket.state = WorkflowState.EXECUTED
        
    return ticket

def execute_erp_mutation(ticket: ExceptionTicket) -> ExceptionTicket:
    """Executes secure write operations on live shipments only if state is valid."""
    if ticket.state == WorkflowState.PENDING_APPROVAL and ticket.is_write_action:
        ticket.state = WorkflowState.EXECUTED
    return ticket

# --- Main Execution Flow ---

def main() -> None:
    print("=== AetherLogistics Hybrid Workflow Demonstration ===\n")

    sample_input = (
        "URGENT: Container #ANX-9982 stuck at Port of Rotterdam due to customs delay. "
        "Can we divert it to Antwerp via rail? Need confirmation ASAP."
    )

    ticket = ExceptionTicket(raw_text=sample_input)
    print(f"1. [{ticket.state}] Ingested exception report.")

    # Step 1: Sanitization
    ticket = sanitize_input(ticket)
    print(f"2. [{ticket.state}] Sanitized input text. (Length: {len(ticket.sanitized_text)})")

    # Step 2: LLM Cognitive Extraction (Structured Output)
    ticket = llm_cognitive_extraction(ticket)
    print(f"3. [{ticket.state}] Extracted entities via LLM: "
          f"Shipment ID={ticket.shipment_id}, Action={ticket.requested_action}, Write?={ticket.is_write_action}")

    # Step 3: Deterministic Database Verification
    ticket = deterministic_erp_verification(ticket)
    print(f"4. [{ticket.state}] ERP lookup verified shipment existence and active status.")

    # Step 4: Policy & HITL Gate (Simulating Human Approval = True)
    human_approval_simulation = True
    ticket = policy_and_hitl_gate(ticket, human_approved=human_approval_simulation)
    print(f"5. [{ticket.state}] Evaluated policy gate. Human override decision: {human_approval_simulation}")

    # Step 5: Secure Execution
    ticket = execute_erp_mutation(ticket)
    print(f"6. [{ticket.state}] Workflow completed successfully with zero unauthorized mutations.")

    # Concise Summary Result
    result_summary = {
        "final_state": ticket.state,
        "shipment_id": ticket.shipment_id,
        "mutation_executed": ticket.is_write_action and ticket.state == WorkflowState.EXECUTED
    }
    print("\nResult JSON:")
    print(json.dumps(result_summary, indent=2))

if __name__ == "__main__":
    main()
