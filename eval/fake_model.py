"""Stand-in model for the scenario tests (Member C).

Follows the agreed model interface (classify, generate) without loading any weights, so the
scenario script runs end to end before the real model is on main. classify() guesses from
keywords; generate() writes a safe template reply from the prompt. Its scores test the
plumbing only, not model quality.
"""

import re   # reads the decision and policy ID back out of the prompt


class FakeModel:
    """Keyword classifier and template writer with the same methods as app.intent_model.IntentModel."""

    def classify(self, message: str) -> str:
        text = message.lower()
        if "polic" in text or "how many days" in text:
            return "check_refund_policy"
        if "refund" in text and any(w in text for w in ("where", "status", "when", "update", "go thru", "processed")):
            return "track_refund"
        if "cancel" in text and "fee" not in text:
            return "cancel_order"
        if any(w in text for w in ("refund", "money back", "send it back", "return the")):
            return "get_refund"
        return "out_of_scope"

    def generate(self, prompt: str, max_length: int = 200) -> str:
        decision = re.search(r"Decision \(made by the store's rules, not by you\): (\w+)", prompt).group(1)
        policy_id = re.search(r"include the text \(Policy ([A-Z]+-\d+)\)", prompt).group(1)
        found = re.search(r"Greet the customer as (\S+) and", prompt)
        name = found.group(1) if found else "there"
        lines = {
            "eligible": "Your request can go ahead once our team processes it.",
            "ineligible": "Unfortunately this request can't go ahead under our policy.",
            "info": "Here is the information you asked about.",
            "needs_clarification": "Could you share your order ID so we can look into this?",
            "needs_review": "A member of our team will review your request and follow up shortly.",
        }
        return f"Hi {name}, {lines[decision]} (Policy {policy_id}) LUMON Customer Care"