# AI Customer Support and Refund Assistance Copilot

Final project for Applied Generative AI. A FastAPI assistant for a simulated online store: staff enter a customer message and select an order, and the assistant identifies the request (cancellation, refund, refund status), checks the order against store policies with Python rules, and drafts a reply that cites the policy. Staff approve every reply through `/approve`. No refunds or messages are ever sent.

This repo extends the course API built since Assignment 1 (sps_genai). The earlier endpoints are kept below.

## Status

Core project pipeline is implemented. The API classifies messages, applies store rules,
generates and checks drafts, persists them in SQLite, and records staff approval.

## Folder layout

- `app/`: API code and model loading (Member B, with Member A's loading module). Also holds the earlier assignment models.
- `store/`: policies, orders, rule engine, drafting prompt, commitment check (Member C)
- `training/`: Bitext data scripts and the LoRA training notebook (Member A)
- `eval/`: test sets, scenario tests, unit tests, results (Member C, with Member A)
- `data/`: downloaded datasets, git-ignored, created by scripts
- `main.py`: FastAPI entry point

## Team workflow

- Work on your own branch (`member-a`, `member-b`, `member-c`, or a short feature name) and merge into `main` by pull request.
- Never commit datasets, model weights, the SQLite database or `.env`.
- Any change to the kickoff agreements (labels, response fields, order fields, interfaces) goes in the decisions log first.
- Pull the latest `main` before each work session.

## Run with Docker

    docker build -t cs-copilot .
    docker run --rm -p 8000:80 -v cs-copilot-data:/code/data cs-copilot

Docs: http://127.0.0.1:8000/docs

The volume keeps SQLite draft records when the container is stopped and restarted. The
real fine-tuned model is selected by the pinned settings in the Dockerfile.

For fast local smoke tests without loading the real model, use the fake model:

    docker run --rm -p 8000:80 -e USE_FAKE_MODEL=1 -v cs-copilot-data:/code/data cs-copilot

The real model needs about 8 GB of host memory. The image downloads the pinned model
during `docker build`, so normal startup does not need Hugging Face network access.

## Customer support endpoints

- `GET /health`: reports model and store loading state.
- `GET /orders`: lists simulated orders for staff selection.
- `GET /orders/{order_id}`: returns one order or a clear 404.
- `POST /classify_intent`: classifies a customer message without making a policy decision.
- `POST /draft_reply`: classifies, applies rules, generates and checks a draft, then saves it.
- `GET /drafts/{draft_id}`: retrieves a saved draft without generating a new one.
- `POST /approve`: approves a passing draft, or accepts edited text and rechecks it first.

Example requests:

    curl http://127.0.0.1:8000/health
    curl -X POST http://127.0.0.1:8000/classify_intent \
      -H 'Content-Type: application/json' \
      -d '{"message":"I want to cancel my order"}'
    curl -X POST http://127.0.0.1:8000/draft_reply \
      -H 'Content-Type: application/json' \
      -d '{"message":"I want to cancel my order", "order_id":"ORD-1001"}'
    curl http://127.0.0.1:8000/drafts/{draft_id}
    curl -X POST http://127.0.0.1:8000/approve \
      -H 'Content-Type: application/json' \
      -d '{"draft_id":"{draft_id}", "approved_by":"Staff"}'

On the tested MacBook Air, the fake model starts quickly and the real model takes
about 1.3 seconds to load. Measure endpoint latency with the server logs for the
specific machine and model mode being used.

Approval only records staff approval. The service never sends messages, issues refunds, or
changes an order.

## Local development

    uv run --locked uvicorn main:app --host 127.0.0.1 --port 8010

## Earlier course endpoints (kept)

- `POST /generate`: bigram text generation, `{"start_word": "bigram", "length": 5}`
- `POST /embedding`: spaCy word vector, `{"word": "apple"}`
- `POST /similarity`: `{"word1": "apple", "word2": "orange"}`
- `POST /classify`: CNN image classifier (CIFAR10), image upload
- `POST /generate_digits`: GAN digits, `{"num_samples": 10, "seed": 42}`
- `POST /generate_diffusion`: diffusion model images, `{"num_samples": 10, "diffusion_steps": 50, "seed": 42}`
- `POST /generate_ebm`: energy-based model images, `{"num_samples": 10, "langevin_steps": 256, "seed": 42}`

## Data and licenses

- Bitext Customer Support dataset (CDLA-Sharing-1.0), downloaded by script, not redistributed
- Qwen2.5-Instruct (Apache 2.0)
- Store policies, orders and the hand-made test set were written by the team
