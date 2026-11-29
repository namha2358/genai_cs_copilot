"""Two-request check (Member C).

The intent model returns one label per message, so a message with a second, different
request ("cancel my order and update my address") would otherwise be handled as a plain
request and the second ask would be missed. looks_multi_intent() spots common second
requests by keyword and the pipeline sends those messages to needs_review (kickoff Step 0
routing rule). It is deliberately simple: a missed case is a known limitation, a false
flag only means a person replies.
"""

from __future__ import annotations   # lets "list[str]" type hints work on Python 3.9

import re   # keyword patterns

# Second requests the assistant does not handle, grouped by type. Cancel + refund together
# is NOT listed: "cancel and refund me" is one normal cancellation request.
SECOND_REQUESTS = {
    "address change": r"\b(shipping|delivery) address\b|\b(update|change) (my|the) address\b",
    "exchange": r"\bexchange\b|\bswap (it|them)\b|\bsize (up|down)\b",
    "complaint": r"\b(damaged|broken|super late|arrived late|was late|complain|complaint)\b",
    "new order": r"\b(place|make) (a )?new (order|one)\b|\bnew one\b|\border (another|a new)\b",
    "order tracking": r"\bwhere (is )?my (next|other) order\b|\bwhere my (next|other) order\b"
                      r"|\btrack(ing)? (my )?(next |other )?order\b",
    "invoice": r"\b(invoice|receipt)\b",
    "account or payment": r"\bpassword\b|\bmy account\b|\binstallments?\b|\bpayment method\b",
}
PATTERNS = {name: re.compile(p, re.IGNORECASE) for name, p in SECOND_REQUESTS.items()}


def second_requests(message: str) -> list[str]:
    """Names of the second-request types found in the message (empty list if none)."""
    return [name for name, pattern in PATTERNS.items() if pattern.search(message)]


def looks_multi_intent(message: str) -> bool:
    """True if the message also asks for something the assistant does not handle."""
    return len(second_requests(message)) > 0