# API image: FastAPI app, migrations and the CLI. No GPU libraries; the worker has its own image.
# Build from the repository root:  docker build -f infra/docker/api.Dockerfile -t pickleball-api .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PB_ENV=prod
# OpenCV needs these two system libraries even when it is only used to read video headers.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY shared/schemas shared/schemas
COPY shared/metric_definitions shared/metric_definitions
COPY ml/pyproject.toml ml/pyproject.toml
COPY ml/pbml ml/pbml
COPY apps/api/pyproject.toml apps/api/alembic.ini apps/api/
COPY apps/api/pbapi apps/api/pbapi
COPY apps/api/migrations apps/api/migrations
RUN pip install -e shared/schemas -e ml -e "apps/api[postgres,s3]"

RUN useradd --create-home --uid 10001 app && mkdir -p /srv/apps/api/var && chown -R app /srv/apps/api/var
USER app
EXPOSE 8000
# Migrations run as their own step (see docker-compose.yml), not on every API start.
CMD ["uvicorn", "pbapi.asgi:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
