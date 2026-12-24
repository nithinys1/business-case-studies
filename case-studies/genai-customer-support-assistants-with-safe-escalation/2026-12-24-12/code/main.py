# AI-generated illustrative interview demo. Review before running.
import re
from typing import Dict, List, Tuple


class DeterministicSafetyClassifier:
    """Classifies user input for sentiment, urgency, and escalation triggers."""

    ESCALATION_KEYWORDS = [
        "refund immediately",
        "speak to a manager",
        "reporting this",
        "lawyer",
        "sue",
    ]

    def classify(self, text: str) -> Dict[str, any]:
        lower_text = text.lower()
        urgency = "high" if any(k in lower_text for k in ["immediately", "now", "urgent", "stuck"]) else "normal"
        sentiment = "negative" if any(w in lower_text for w in ["stuck", "frustrated", "bad", "delay"]) else "neutral"

        triggers = [kw for kw in self.ESCALATION_KEYWORDS if kw in lower_text]
        needs_escalation = len(triggers) > 0 or (urgency == "high" and sentiment == "negative")

        return {
            "urgency": urgency,
            "sentiment": sentiment,
            "needs_escalation": needs_escalation,
            "matched_triggers": triggers,
        }


class MockHybridRetriever:
    """Simulates hybrid dense/sparse search over OmniStore policies."""

    def __init__(self):
        self.policies = [
            {
                "id": "POL-001",
                "category": "shipping",
                "content": "For shipments delayed past the carrier delivery window by more than 48 hours, customers may request a formal trace or file a carrier claim. Refunds are issued only after carrier confirmation of loss.",
            },
            {
                "id": "POL-002",
                "category": "returns",
                "content": "Standard return windows are 30 days from delivery. Items must be unopened and in original packaging to qualify for a full refund.",
            },
        ]

    def search(self, query: str, top_k: int = 1) -> List[Dict[str, str]]:
        # Simple deterministic keyword scoring to mimic hybrid retrieval
        scored = []
        q_lower = query.lower()
        for p in self.policies:
            score = sum(1 for word in q_lower.split() if word in p["content"].lower())
            scored.append((score, p))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scored[:top_k]]


class CustomerSupportAssistantPipeline:
    """Orchestrates the hybrid routing, guardrails, retrieval, and handoff."""

    def __init__(self):
        self.classifier = DeterministicSafetyClassifier()
        self.retriever = MockHybridRetriever()

    def process_query(self, user_query: str, order_id: str) -> Dict[str, str]:
        # Step 1: Gateway & Safety Guardrail
        classification = self.classifier.classify(user_query)

        # Step 2: Retrieval for context
        retrieved_docs = self.retriever.search(user_query, top_k=1)
        policy_snippet = retrieved_docs[0]["content"] if retrieved_docs else "No specific policy found."

        # Step 3: Decision Logic & Escalation Routing
        if classification["needs_escalation"]:
            response_text = (
                f"I understand your frustration regarding order {order_id}. "
                "Based on our shipping policies, immediate refunds cannot be processed while items are in transit. "
                "However, because of the urgency, I am transferring you to a senior support specialist right now."
            )
            handoff_payload = {
                "status": "ESCALATED",
                "order_id": order_id,
                "urgency": classification["urgency"],
                "reason": f"Matched triggers: {classification['matched_triggers']}",
                "policy_referenced": policy_snippet,
            }
            action = "human_handoff"
        else:
            response_text = f"Thank you for contacting OmniStore. Regarding your query: {policy_snippet}"
            handoff_payload = {"status": "RESOLVED_BY_BOT"}
            action = "automated_response"

        return {
            "action": action,
            "response_text": response_text,
            "handoff_payload": str(handoff_payload),
        }


def main():
    pipeline = CustomerSupportAssistantPipeline()

    user_query = "My order #99882 was supposed to arrive three days ago, and now tracking shows it's stuck in transit. I need a full refund immediately or I'm reporting this!"
    order_id = "#99882"

    print("--- OmniStore Hybrid GenAI Assistant Demo ---")
    print(f"User Query: {user_query}")
    print(f"Order ID:   {order_id}\n")

    result = pipeline.process_query(user_query, order_id)

    print(f"Pipeline Action:    {result['action']}")
    print(f"Bot Response:       {result['response_text']}")
    print(f"Handoff Payload:    {result['handoff_payload']}")


if __name__ == "__main__":
    main()
