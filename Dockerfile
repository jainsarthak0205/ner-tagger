# syntax=docker/dockerfile:1.6
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NER_MODEL_PATH=/data/ner.pkl

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir uv==0.5.* \
 && uv pip install --system --no-cache -r requirements.txt

COPY ner ./ner
COPY README.md LICENSE pyproject.toml ./

# Train on the bundled corpus at image-build time so the container starts ready.
RUN mkdir -p /data \
 && python -m ner train --out /data/ner.pkl --seed 0

EXPOSE 8000

CMD ["uvicorn", "ner.api:app", "--host", "0.0.0.0", "--port", "8000"]
