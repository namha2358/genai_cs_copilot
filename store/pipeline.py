"""The full drafting pipeline in one function (Member C, for Member B and the tests).

run_pipeline() does every /draft_reply step in the agreed order:
classify -> routing (out of scope, two requests) -> rules -> prompt -> model draft
-> commitment check -> status. The app (Member B) can call it from /draft_reply, and the
scenario tests call the same function, so the tests check exactly what the app runs.
The model is passed in, so the fake model, the base model and the fine-tuned model all work.
"""

from __future__ import annotations   # lets "dict | None" type hints work on Python 3.9

from store.checks import check_draft
from store.multi_intent import second_requests
from store.prompt import build_prompt
from store.rules import IN_SCOPE, RuleResult, check_request, load_policies

# Agreed decision -> status mapping (decisions log)
STATUS_FOR = {"eligible": "pending_approval", "ineligible": "pending_approval", "info": "pending_approval",
              "needs_clarification": "needs_clarification", "needs_review": "needs_review"}
DRAFT_MAX_TOKENS = 160   # max new tokens for a draft (about 90 words; keeps CPU replies fast)
APP_LABELS = IN_SCOPE + ["out_of_scope", "unknown"]   # every label the pipeline accepts


SIGN_OFFS = ("best regards", "kind regards", "warm regards", "sincerely", "thank you,")


def add_citation(text: str, policy_id: str, policies: dict) -> str:
    """Insert a policy reference line before the sign-off when the model left it out."""
    title = next(p["title"] for p in policies["policies"] if p["id"] == policy_id)
    line = f"(Policy {policy_id}: {title})"
    lines = text.split("\n")
    for i, current in enumerate(lines):                 # first sign-off line, if the model wrote one
        if current.strip().lower().startswith(SIGN_OFFS):
            return "\n".join(lines[:i] + [line, ""] + lines[i:])
    return f"{text}\n\n{line}"                            # no sign-off found: add it at the end


def run_pipeline(message: str, order: dict | None, model, policies: dict | None = None,
                 intent: str | None = None, draft: bool = True) -> dict:
    """Run one customer message through the pipeline and return the agreed response fields.

    model:  any object with classify(message) -> label and generate(prompt, max_length) -> text.
    intent: pass a known label to skip classification (used by the rules-only test mode).
    draft:  False skips the model draft and the commitment check (rules-only test mode).
    """
    policies = policies or load_policies()
    predicted = intent or model.classify(message)                   # 1. intent label
    if predicted not in APP_LABELS:
        predicted = "unknown"                                        # anything unexpected goes to a person

    extra = second_requests(message)                                 # 2. second requests, if any
    if predicted in IN_SCOPE and extra:
        result = RuleResult("needs_review", "REV-01", policies["policy_by_id"]["REV-01"],
                            f"The message also asks about something else ({', '.join(extra)}), "
                            "so a staff member should reply.")
    else:
        result = check_request(predicted, order, policies)          # 3. rules decide

    response = {
        "intent": predicted,
        "order_id": order["order_id"] if order else None,
        "decision": result.decision,
        "policy_id": result.policy_id,
        "policy_text": result.policy_text,
        "reason": result.reason,
        "second_requests": extra,
        "draft": None,
        "model_cited_policy": None,
        "check_passed": None,
        "check_reasons": [],
        "status": STATUS_FOR[result.decision],
    }
    if not draft:
        return response

    prompt = build_prompt(order, result, message, policies)         # 4. prompt
    text = model.generate(prompt, DRAFT_MAX_TOKENS).strip()          # 5. model writes the draft
    model_cited = result.policy_id.lower() in text.lower()          # did the model cite the policy itself?
    if text and not model_cited:
        text = add_citation(text, result.policy_id, policies)        # the reference is always attached
    passed, reasons = check_draft(text, result.decision, result.policy_id)   # 6. commitment check
    if not text:
        passed, reasons = False, reasons + ["The model returned an empty draft."]
    response.update(draft=text, model_cited_policy=model_cited, check_passed=passed, check_reasons=reasons)
    if not passed:
        response["status"] = "needs_review"                          # 7. flagged drafts go to a person
    return response