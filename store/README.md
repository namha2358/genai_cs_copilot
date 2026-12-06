# store/

The simulated LUMON store and the logic that turns its policies into decisions (Member C). Pure Python, no model or app code.

- `policies.json`: the six store policies (CAN-01, REF-01, REF-02, REF-03, INF-01, REV-01) and store settings: fixed store date 2026-12-01, 30-day refund window, $1,500 review limit, refund times by payment method.
- `orders.json`: 24 simulated orders, each labeled with the case it tests (eligible cancellation, expired window, pending refund, non-refundable item, high value, incomplete record and more).
- `rules.py`: `check_request(intent, order)` returns the decision, policy ID, policy text and reason. The rules, not the model, decide every outcome.
- `multi_intent.py`: spots a second request in one message (an address change, exchange, complaint and so on) so the pipeline sends it to staff review.
- `prompt.py`: `build_prompt()` turns the decision into drafting instructions. The customer's message is quoted so instructions inside it are ignored.
- `checks.py`: `check_draft()` flags drafts that promise more than the decision allows, miss the policy ID, or contain invented placeholders or links.
- `pipeline.py`: `run_pipeline()` runs every step in order. The API and the scenario tests both call it, so the tests check exactly what the app runs.