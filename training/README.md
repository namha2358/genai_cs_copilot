# training/

Member A. Bitext download and split scripts, baselines, the LoRA training notebook, intent scoring, the CPU speed test and training notes. Data and model weights are never committed. Run every command from the repo root.

Typical order: download, splits, baselines, fine-tune, eval, speed test.

- `download_bitext.py`: downloads the Bitext customer-support dataset from Hugging Face into `data/bitext/` (git-ignored) and writes the intent counts, checking that the in-scope intents exist.
  `python training/download_bitext.py`
- `make_splits.py`: groups near-duplicate messages (TF-IDF character n-grams, similarity >= 0.9) and splits by group into train / val / test, about 80/10/10 within each intent, so near-copies never cross splits. Writes `data/bitext/{train,val,test}.csv` and `results/split_summary.csv`.
  `python training/make_splits.py [--threshold 0.9] [--seed 42]`
- `tfidf_baseline.py`: optional non-LLM baseline, logistic regression on TF-IDF features, scored on the same splits with the same metrics.
  `python training/tfidf_baseline.py`
- `finetune_intent_lora.ipynb` (source `finetune_intent_lora.py`, paired with jupytext): LoRA fine-tune of Qwen2.5-1.5B-Instruct for intent identification, adapted from the course notebook (Module 9 Practical 2). Run it in Colab on a T4 GPU (the full run took 58 min in bfloat16); it evaluates on val and test, then merges and publishes the model to Hugging Face. `QUICK_RUN = True` gives a CPU smoke test.
- `eval_intents.py`: scores any intent model the same way: accuracy, macro-F1, in-scope accuracy and F1, unknown rate, confusion matrix. Works for the few-shot base model, the fine-tuned model (pinned revision), the hand-made set in `eval/`, or predictions that already exist.
  `python training/eval_intents.py --name fewshot_base --model-id Qwen/Qwen2.5-1.5B-Instruct --prompt few_shot`
- `cpu_speed_test.py`: times one intent classification and one 150-token draft on CPU for each model and dtype (1.5B / 0.5B, float32 / bfloat16), each in a fresh process so peak memory is per configuration. Writes `results/cpu_speed_test.csv`.
  `python training/cpu_speed_test.py`
- `results/`: committed metrics (JSON), confusion matrices (CSV and PNG), training loss plots, the training run summary, the speed tests and `published_model.json` (published model id and revision). Prediction CSVs contain Bitext text, so they are git-ignored.
- `NOTES_member_a.md`: training notes and decisions: data, splits, baselines, training settings, results and the precision note.
- `HANDOFF_model_loading.md`: how the app loads the model (`app/intent_model.py`): interface and `INTENT_MODEL_*` settings.
