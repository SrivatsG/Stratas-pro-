# Worker image: the job worker plus the ML runtime (PyTorch with CUDA). Run it on a GPU host,
# started on demand; it also works on CPU, slowly.
# Build from the repository root:  docker build -f infra/docker/worker.Dockerfile -t pickleball-worker .
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PB_ENV=prod PB_INLINE_WORKER=0 \
    HF_HOME=/models/huggingface TORCH_HOME=/models/torch
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY shared/schemas shared/schemas
COPY shared/metric_definitions shared/metric_definitions
COPY ml/pyproject.toml ml/pyproject.toml
COPY ml/pbml ml/pbml
COPY ml/configs ml/configs
COPY apps/api/pyproject.toml apps/api/alembic.ini apps/api/
COPY apps/api/pbapi apps/api/pbapi
COPY apps/api/migrations apps/api/migrations
# torch and torchvision come from the base image; the train extra adds the rest.
RUN pip install -e shared/schemas -e "ml[train]" -e "apps/api[postgres,s3]"

# /models holds the pretrained-weight cache and the trained checkpoints (mount a volume there).
RUN useradd --create-home --uid 10001 app && mkdir -p /models /srv/apps/api/var && chown -R app /models /srv/apps/api/var
USER app
CMD ["pbapi", "worker"]
