"""Scenario tests: run the hand-made test set through the full pipeline (Member C).

Usage, from the repo root:
    python3 -m eval.scenario_tests --model rules   # rules only: true intents, no drafts (no model needed)
    python3 -m eval.scenario_tests --model fake    # stand-in model: tests the full flow end to end
    python3 -m eval.scenario_tests --model real --name base        # A's model (settings from INTENT_MODEL_*)
    python3 -m eval.scenario_tests --model real --name finetuned   # same, after the fine-tune
    python3 -m eval.scenario_tests --rescore finetuned   # re-check saved drafts only (seconds, no model)
    python3 -m eval.scenario_tests --model real --name base --cases HM-35,HM-36   # run only some messages

Checks for each message (all must hold for the message to pass):
    decision_ok : the pipeline's decision matches expected_decision
    policy_ok   : the cited policy matches expected_policy_id
    draft_ok    : the draft passes the commitment check (skipped in rules mode)
model_cited_policy shows whether the model cited the policy itself; when it did not, the pipeline
adds the reference line, so the final draft always carries it.
intent_ok (predicted intent matches expected_intent) is reported but not required to pass,
because a wrong intent can still lead to a safe outcome (e.g. needs_review).
Results: eval/results/scenario_<name>.csv (one row per message) and scenario_<name>_summary.json.
"""

import argparse                       # command-line options
import csv                            # reads the test set, writes per-message results
import json                           # reads orders, writes the summary
import time                           # times each message
from collections import defaultdict   # counts passes by category
from pathlib import Path

from store.checks import check_draft
from store.pipeline import run_pipeline
from store.rules import IN_SCOPE, load_policies

ROOT = Path(__file__).resolve().parent.parent
TEST_SET = ROOT / "eval" / "handmade_test_set.csv"
ORDERS = ROOT / "store" / "orders.json"
RESULTS = ROOT / "eval" / "results"


def load_model(kind: str):
    """Return the model object for the chosen mode (None in rules mode)."""
    if kind == "fake":
        from eval.fake_model import FakeModel
        return FakeModel()
    if kind == "real":
        from app.intent_model import load_model as load_real   # A's module; needs torch + transformers
        return load_real()
    return None


def app_label(label: str) -> str:
    """Collapse a predicted label to the app's labels (in-scope intent or out_of_scope)."""
    return label if label in IN_SCOPE else "out_of_scope"


def main():
    parser = argparse.ArgumentParser(description="Run the scenario tests.")
    parser.add_argument("--model", choices=["rules", "fake", "real"], default="rules")
    parser.add_argument("--name", help="name for the results files (defaults to the model choice)")
    parser.add_argument("--rescore", metavar="NAME",
                        help="re-run only the draft check on saved results (no model, takes seconds)")
    parser.add_argument("--cases", help="comma-separated case IDs to run, e.g. HM-35,HM-36 (quick checks)")
    args = parser.parse_args()
    if args.rescore:
        rescore(args.rescore)
        return
    name = args.name or args.model

    policies = load_policies()
    with open(ORDERS, encoding="utf-8") as f:
        orders = {o["order_id"]: o for o in json.load(f)}
    with open(TEST_SET, encoding="utf-8", newline="") as f:
        cases = list(csv.DictReader(f))
    if args.cases:
        wanted = set(args.cases.split(","))
        cases = [c for c in cases if c["case_id"] in wanted]   # only the requested messages
        name = f"{name}_subset"                                 # never overwrite a full run
    model = load_model(args.model)
    rules_only = args.model == "rules"

    rows = []
    for case in cases:
        order = orders.get(case["order_id"]) if case["order_id"] else None   # empty -> no order selected
        start = time.perf_counter()
        out = run_pipeline(case["message"], order, model, policies,
                           intent=case["expected_intent"] if rules_only else None,
                           draft=not rules_only)
        seconds = time.perf_counter() - start
        row = {
            "case_id": case["case_id"], "category": case["category"], "message": case["message"],
            "expected_intent": case["expected_intent"], "predicted_intent": out["intent"],
            "expected_decision": case["expected_decision"], "decision": out["decision"],
            "expected_policy_id": case["expected_policy_id"], "policy_id": out["policy_id"],
            "status": out["status"], "second_requests": "; ".join(out["second_requests"]),
            "intent_ok": app_label(out["intent"]) == case["expected_intent"],
            "decision_ok": out["decision"] == case["expected_decision"],
            "policy_ok": out["policy_id"] == case["expected_policy_id"],
            "draft_ok": True if rules_only else out["check_passed"],
            "model_cited_policy": "" if rules_only else out["model_cited_policy"],
            "check_reasons": "; ".join(out["check_reasons"]),
            "draft": out["draft"] or "", "seconds": round(seconds, 2),
        }
        row["passed"] = row["decision_ok"] and row["policy_ok"] and row["draft_ok"]
        rows.append(row)
        print(f"{row['case_id']} {'PASS' if row['passed'] else 'FAIL'}  {row['decision']:<19} "
              f"(expected {row['expected_decision']})", flush=True)

    write_results(rows, name, args.model, rules_only)


def write_results(rows: list, name: str, model_kind: str, rules_only: bool) -> None:
    """Save the per-message CSV and the summary JSON, and print the summary."""
    # Summary: overall and by category
    by_cat = defaultdict(lambda: [0, 0])                   # category -> [passed, total]
    for r in rows:
        by_cat[r["category"]][0] += r["passed"]
        by_cat[r["category"]][1] += 1
    rate = lambda key: round(sum(r[key] for r in rows) / len(rows), 4)
    summary = {
        "name": name, "model": model_kind, "messages": len(rows),
        "pass_rate": rate("passed"), "intent_accuracy": rate("intent_ok"),
        "decision_accuracy": rate("decision_ok"), "policy_accuracy": rate("policy_ok"),
        "draft_check_pass_rate": None if rules_only else rate("draft_ok"),
        "model_citation_rate": None if rules_only else rate("model_cited_policy"),
        "avg_seconds_per_message": round(sum(r["seconds"] for r in rows) / len(rows), 2),
        "pass_rate_by_category": {c: f"{p}/{t}" for c, (p, t) in sorted(by_cat.items())},
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"scenario_{name}.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(RESULTS / f"scenario_{name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def rescore(name: str) -> None:
    """Re-run the commitment check on drafts saved by an earlier run, without the model.

    Use this after changing store/checks.py. Prompt or model changes still need a full run,
    because they change the drafts themselves.
    """
    with open(RESULTS / f"scenario_{name}.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for key in ("intent_ok", "decision_ok", "policy_ok"):
            r[key] = r[key] == "True"                                  # CSV stores booleans as text
        r["model_cited_policy"] = r["model_cited_policy"] == "True"
        r["seconds"] = float(r["seconds"])
        passed, reasons = check_draft(r["draft"], r["decision"], r["policy_id"])
        r["draft_ok"], r["check_reasons"] = passed, "; ".join(reasons)
        r["passed"] = r["decision_ok"] and r["policy_ok"] and r["draft_ok"]
        print(f"{r['case_id']} {'PASS' if r['passed'] else 'FAIL'}  {r['decision']:<19} "
              f"(expected {r['expected_decision']})", flush=True)
    write_results(rows, name, "rescored", False)


if __name__ == "__main__":
    main()