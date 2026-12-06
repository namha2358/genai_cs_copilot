# eval/

Tests and results (Member C, with Member A for intent scoring). Run every command from the repo root.

- `handmade_test_set.csv`: 48 team-written messages with expected intent, decision and policy, covering clean and messy wording, two requests, out-of-scope questions, missing orders and prompt injection. Never used for training.
- `test_rules.py`, `test_pipeline.py`: 29 unit tests, with every expected answer worked out by hand from the policies.
  `uv run python -m unittest eval.test_rules eval.test_pipeline -v`
- `scenario_tests.py`: runs all 48 messages through the full pipeline and scores the decision, policy and draft check.
  - `--model rules`: true intents, rules only (no model)
  - `--model fake`: the stand-in model, tests the full flow in seconds
  - `--model real --name finetuned`: the real model, using the INTENT_MODEL_* settings
- `fake_model.py`: the stand-in model, also used by the app's fake mode (`USE_FAKE_MODEL=1`).
- `results/`: saved runs. `scenario_base_summary.json` and `scenario_finetuned_summary.json` are the final base vs. fine-tuned results.