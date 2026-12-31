# Remote MCP server and indexer using an OpenAI-compatible embeddings API.
# No torch and no local model: embeddings come from RSI_EMBEDDING_BASE_URL / OPENAI_BASE_URL.
ARG PYTHON_VERSION=3.12
FROM ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 AS uv
FROM python:${PYTHON_VERSION}-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/rsi \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken \
    RSI_EMBEDDING_PROVIDER=openai \
    RSI_LLM_PROVIDER=openai \
    RSI_LLM_MODEL=gpt-4o-mini \
    RSI_DB_PATH=/data/index

RUN useradd --uid 1000 --create-home --home-dir /home/rsi rsi

WORKDIR /app

# Install dependencies without building a placeholder package. README edits reuse this layer.
COPY pyproject.toml ./
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    uv pip install --system --no-cache -r pyproject.toml --extra index --extra embed-openai --extra mcp --extra chat-openai \
    && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')" \
    && chmod -R a+rX /opt/tiktoken

COPY README.md LICENSE ./
COPY src ./src
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    uv pip install --system --no-cache --no-deps . && uv pip check --system && rm -rf /app/src \
    && mkdir -p /data && chown 1000:1000 /data

USER 1000
VOLUME ["/data"]
EXPOSE 8765

HEALTHCHECK --interval=60s --timeout=20s --start-period=30s --retries=3 CMD ["rsi", "health"]

ENTRYPOINT ["rsi"]
CMD ["mcp", "--transport", "http", "--host", "0.0.0.0", "--port", "8765"]
