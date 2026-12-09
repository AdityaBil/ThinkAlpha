# Stage 1: build the Vite frontend bundle
FROM node:22-alpine AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend ./
RUN npm run build

# Stage 2: Python runtime + FastAPI backend
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ALPHA_HOST=0.0.0.0 \
    PORT=8000

WORKDIR /app

# Default extras keep the container compact (~350-500 MB) without multi-GB CUDA PyTorch.
# Pass --build-arg ALPHA_EXTRAS="llm,prices,store,graph,pdf,ml,dl" if FinBERT / Two-Tower DL is enabled.
ARG ALPHA_EXTRAS="llm,prices,store,graph,pdf,ml"

COPY pyproject.toml README.md ./
COPY alpha ./alpha
COPY scripts ./scripts
COPY migrations ./migrations
COPY data/universe.json ./data/universe.json
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist

RUN pip install --upgrade pip \
    && pip install ".[${ALPHA_EXTRAS}]" \
    && groupadd --system app \
    && useradd --system --gid app --home-dir /app app \
    && mkdir -p /app/data/prices /app/data/models /app/outputs \
    && chown -R app:app /app

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=4)"

# Single worker is required while BM25Index and BackgroundTasks stay in-process.
CMD ["sh", "-c", "exec uvicorn alpha.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
