FROM python:3.12-slim-bookworm

# Install curl (needed to fetch uv) and certificates, then delete the apt cache to shrink the image
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
    
ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh
ENV PATH="/root/.local/bin/:$PATH"

WORKDIR /code

COPY pyproject.toml uv.lock /code/
RUN uv sync --frozen

# Download the pinned fine-tuned weights while building the image so runtime
# does not require Hugging Face network access.
RUN uv run python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='lt3025/qwen2.5-1.5b-instruct-bitext-intent', revision='4b6e1b593a4e19cd37300386dba3b275a9ce43c1')"
ENV HF_HUB_OFFLINE=1

COPY ./app /code/app
COPY ./helper_lib /code/helper_lib
COPY ./store /code/store
COPY ./eval /code/eval
COPY main.py /code/

# Reproducible real-model settings used by the final pipeline.
ENV INTENT_MODEL_ID="lt3025/qwen2.5-1.5b-instruct-bitext-intent"
ENV INTENT_MODEL_REVISION="4b6e1b593a4e19cd37300386dba3b275a9ce43c1"
ENV INTENT_MODEL_DTYPE="bfloat16"
ENV INTENT_PROMPT="zero_shot"

CMD ["uv", "run", "fastapi", "run", "main.py", "--port", "80"]
