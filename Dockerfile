FROM python:3.12-slim AS build

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.18 /uv /uvx /bin/
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY . .
RUN git init -q \
    && uv run python src/download.py \
    && uv run dvc repro

FROM python:3.12-slim AS runtime

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /app/.venv ./.venv
COPY --from=build /app/params.yaml ./params.yaml
COPY --from=build /app/src/ ./src/
COPY --from=build /app/models/lgbm.joblib /app/models/lgbm_quantiles.joblib ./models/
COPY --from=build /app/data/features/features.json /app/data/features/spec.json ./data/features/

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
