# syntax=docker/dockerfile:1
# --- Dépendances installées avec uv ---
FROM python:3.14-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-dev
COPY src ./src
RUN uv sync --frozen --no-dev

# --- Base d'exécution ---
FROM python:3.14-slim AS base
RUN useradd --create-home --uid 1000 app
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1

# --- Image de test (CI et `docker compose --profile test`) ---
FROM builder AS test-deps
RUN uv sync --frozen --group dev
FROM base AS test
# libgomp est requis par LightGBM, auquel les tests comparent la version ONNX
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=test-deps --chown=app:app /app /app
COPY --chown=app:app models ./models
COPY --chown=app:app tests ./tests
USER app
CMD ["pytest", "-p", "no:cacheprovider"]

# --- Tableau de bord de suivi ---
FROM builder AS dashboard-deps
RUN uv sync --frozen --no-dev --group monitoring
FROM base AS dashboard
COPY --from=dashboard-deps /app /app
COPY models/reference.json ./models/
COPY monitoring/dashboard.py ./monitoring/
USER app
EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request as u; u.urlopen(f'http://localhost:{os.environ.get(\"PORT\", 8501)}/_stcore/health', timeout=4)"
CMD ["sh", "-c", "exec streamlit run monitoring/dashboard.py --server.address 0.0.0.0 --server.port ${PORT:-8501} --server.headless true --browser.gatherUsageStats false --client.toolbarMode minimal --theme.base light"]

# --- Image de l'API : ni uv, ni tests, utilisateur non root ---
FROM base AS runtime
COPY --from=builder /app /app
COPY models/model.onnx models/metadata.json ./models/
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request as u; u.urlopen(f'http://localhost:{os.environ.get(\"PORT\", 8000)}/health', timeout=4)"
# PORT est imposé par certaines plateformes (Railway)
CMD ["sh", "-c", "exec uvicorn --factory credit_scoring.api.app:create_app --host 0.0.0.0 --port ${PORT:-8000}"]
