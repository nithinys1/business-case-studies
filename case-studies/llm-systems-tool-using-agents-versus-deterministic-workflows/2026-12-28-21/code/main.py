# AI-generated illustrative interview demo. Review before running.
import json

class DeterministicPolicyGate:
    """Enforces business rules via code rather than LLM reasoning."""
    def __init__(self, max_automated_discount: float):
        self.max_automated_discount = max_automated_discount

    def evaluate(self, requested_discount: float) -> tuple[bool, str]:
        if requested_discount <= self.max_automated_discount:
            return True, "Discount within policy limits."
        return False, f"Requested discount {requested_discount*100}% exceeds automated limit of {self.max_automated_discount*100}%."

def mock_constrained_llm_extractor(prompt: str) -> dict:
    """Simulates LLM intent extraction with strict JSON output."""
    # In a real system, this would be an LLM call using constrained decoding/schema enforcement.
    return {
        "intent": "reroute_and_discount",
        "container_id": "C-9982",
        "new_route": "port_B",
        "requested_discount": 0.15
    }

def main() -> None:
    print("OmniLogistics Hybrid Pipeline Demonstration")
    print("------------------------------------------")

    user_prompt = "Container C-9982 is stuck in customs. Reroute via port B and give me a 15% discount for the delay."
    client_tier_max_discount = 0.05 # Standard tier: 5% max automated discount

    print(f"User Request: {user_prompt}")

    # Step 1: Semantic extraction via bounded LLM node
    extracted_data = mock_constrained_llm_extractor(user_prompt)
    print("\n[Step 1] Extracted Payload (JSON Mode):")
    print(json.dumps(extracted_data, indent=2))

    # Step 2: Deterministic Policy & Safety Gate
    gate = DeterministicPolicyGate(max_automated_discount=client_tier_max_discount)
    is_approved, message = gate.evaluate(extracted_data["requested_discount"])

    print("\n[Step 2] Deterministic Policy Gate Evaluation:")
    print(f"Decision: {'APPROVED' if is_approved else 'ESCALATED TO HUMAN'}")
    print(f"Reason: {message}")

    # Step 3: Workflow Routing based on Gate Results
    print("\n[Step 3] Workflow Execution Summary:")
    if is_approved:
        print("-> Executing ERP dispatch and applying discount automatically.")
    else:
        print("-> Bypassing discount tool execution.")
        print("-> Creating human escalation queue ticket for account manager review.")
        print("-> Proceeding with safe container reroute action.")

    print("\nPipeline completed successfully without unconstrained agent loops or policy breaches.")

if __name__ == "__main__":
    main()
