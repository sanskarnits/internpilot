# Runs on Hugging Face Spaces (Docker SDK, port 7860) or any container host.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1 \
    MODEL_CACHE_DIR=/app/models_cache \
    HOME=/app \
    PORT=7860

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Create the runtime user first and copy files already owned by it: a later `chown -R`
# would duplicate the whole /app layer (venv + models) and double the image size.
RUN useradd -m -u 1000 -d /app user
WORKDIR /app
USER user

COPY --chown=user pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY --chown=user . .
# Bake the ONNX models into the image so cold starts don't download them.
RUN uv run --no-sync python -c "from app.search.embed import _embedder, _reranker; _embedder(); _reranker()"

EXPOSE 7860
CMD ["sh", "-c", "uv run --no-sync alembic upgrade head && uv run --no-sync uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers"]
