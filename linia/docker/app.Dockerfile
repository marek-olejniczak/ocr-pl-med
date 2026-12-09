# Linia: backend + built frontend in one image. Build context: ocr-app/ (see ../compose.yaml).

# 1. Build the frontend (npm run build -> /frontend/dist).
FROM node:20-bookworm-slim@sha256:2cf067cfed83d5ea958367df9f966191a942351a2df77d6f0193e162b5febfc0 AS frontend
WORKDIR /frontend
COPY linia/frontend/package*.json ./
RUN npm ci
COPY linia/frontend ./
RUN npm run build

# 2. The backend, which also serves the built frontend.
FROM python:3.11-slim@sha256:db20d8506e2f15b6db39b40b6015ca46bae855dec6dd326d462cfe79ae972893
WORKDIR /workspace
# libraries OpenCV needs (used by the team's preprocessing.py)
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY linia/requirements.txt linia/docker/constraints/web.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt -c /tmp/web.txt
COPY preprocessing.py /workspace/preprocessing.py
COPY linia /workspace/linia
COPY --from=frontend /frontend/dist /workspace/linia/frontend/dist
# run as a normal user, data in the /data volume
RUN useradd --uid 10001 --create-home linia && mkdir -p /data && chown linia:linia /data
USER linia
ENV OCR_DATA_DIR=/data \
    OCR_MODELS_CONFIG=/workspace/linia/docker/models.yaml \
    OCR_COMPOSE_PATH=/nonexistent \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
EXPOSE 8787
CMD ["uvicorn", "linia.backend.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8787"]
