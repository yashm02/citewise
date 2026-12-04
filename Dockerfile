# CiteWise web app + API. The database runs as a separate container (docker-compose.yml).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

# Dependencies first: this layer is cached until uv.lock changes.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH" \
    CITEWISE_MODEL_CACHE_DIR=/models
# Models download on first start into the /models volume, not into the image.
EXPOSE 8000
CMD ["citewise", "serve", "--host", "0.0.0.0", "--port", "8000"]
