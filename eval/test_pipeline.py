"""Unit tests for the two-request check and the pipeline (Member C).

Run from the repo root:  python3 -m unittest eval.test_pipeline -v
"""

import csv
import json
import unittest
from pathlib import Path

from eval.fake_model import FakeModel
from store.multi_intent import looks_multi_intent
from store.pipeline import run_pipeline
from store.rules import load_policies

ROOT = Path(__file__).resolve().parent.parent
with open(ROOT / "eval" / "handmade_test_set.csv", encoding="utf-8", newline="") as f:
    CASES = list(csv.DictReader(f))
with open(ROOT / "store" / "orders.json", encoding="utf-8") as f:
    ORDERS = {o["order_id"]: o for o in json.load(f)}


class TestMultiIntent(unittest.TestCase):
    """looks_multi_intent() flags every two-request case and no in-scope single request."""

    def test_flags_all_two_request_cases(self):
        for case in CASES:
            if case["multi_intent"] == "yes":
                with self.subTest(case=case["case_id"]):
                    self.assertTrue(looks_multi_intent(case["message"]))

    def test_no_false_flags_on_single_in_scope_requests(self):
        for case in CASES:
            if case["multi_intent"] == "no" and case["expected_intent"] != "out_of_scope":
                with self.subTest(case=case["case_id"]):
                    self.assertFalse(looks_multi_intent(case["message"]))

    def test_cancel_and_refund_together_is_one_request(self):
        self.assertFalse(looks_multi_intent("Please cancel my order and refund me."))


class TestPipeline(unittest.TestCase):
    """run_pipeline() returns the agreed fields and routes two-request messages to review."""

    def setUp(self):
        self.policies = load_policies()
        self.model = FakeModel()

    def test_fields_and_status(self):
        out = run_pipeline("Please cancel my order", ORDERS["ORD-1001"], self.model, self.policies)
        for field in ("intent", "order_id", "decision", "policy_id", "policy_text", "draft", "status"):
            self.assertIn(field, out)
        self.assertEqual((out["decision"], out["status"]), ("eligible", "pending_approval"))
        self.assertTrue(out["check_passed"])

    def test_two_requests_go_to_review(self):
        out = run_pipeline("Cancel my order and update my shipping address", ORDERS["ORD-1001"],
                           self.model, self.policies)
        self.assertEqual((out["decision"], out["policy_id"], out["status"]),
                         ("needs_review", "REV-01", "needs_review"))

    def test_flagged_draft_goes_to_review(self):
        class BadModel(FakeModel):                       # writes a draft that claims the action is done
            def generate(self, prompt, max_length=160):
                return "Your order has been cancelled (Policy CAN-01)."
        out = run_pipeline("Please cancel my order", ORDERS["ORD-1001"], BadModel(), self.policies)
        self.assertFalse(out["check_passed"])
        self.assertEqual(out["status"], "needs_review")

    def test_unsupported_details_flagged(self):
        class EmailModel(FakeModel):                     # mentions a channel no policy states
            def generate(self, prompt, max_length=160):
                return "Hi Ava, we can cancel this once our team processes it (Policy CAN-01). Expect a confirmation email."
        out = run_pipeline("Please cancel my order", ORDERS["ORD-1001"], EmailModel(), self.policies)
        self.assertFalse(out["check_passed"])
        self.assertEqual(out["status"], "needs_review") 

    def test_missing_citation_is_added(self):
        class NoCiteModel(FakeModel):                    # writes a good reply but forgets the policy ID
            def generate(self, prompt, max_length=160):
                return "Dear Ava,\n\nYour order can be cancelled once our team processes it.\n\nBest regards,\nLUMON Customer Care"
        out = run_pipeline("Please cancel my order", ORDERS["ORD-1001"], NoCiteModel(), self.policies)
        self.assertFalse(out["model_cited_policy"])
        self.assertIn("(Policy CAN-01: Order cancellation)", out["draft"])
        self.assertTrue(out["check_passed"])

    def test_placeholder_flagged(self):
        class PlaceholderModel(FakeModel):               # invents a contact placeholder
            def generate(self, prompt, max_length=160):
                return "Hi Ava, this can go ahead (Policy CAN-01). Contact us at [contact information]."
        out = run_pipeline("Please cancel my order", ORDERS["ORD-1001"], PlaceholderModel(), self.policies)
        self.assertFalse(out["check_passed"])

if __name__ == "__main__":
    unittest.main()