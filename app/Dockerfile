FROM node:20-bookworm-slim@sha256:2cf067cfed83d5ea958367df9f966191a942351a2df77d6f0193e162b5febfc0 AS frontend
WORKDIR /frontend
COPY app/frontend/package*.json ./
RUN npm ci
COPY app/frontend ./
RUN npm run build

FROM python:3.11-slim@sha256:db20d8506e2f15b6db39b40b6015ca46bae855dec6dd326d462cfe79ae972893
WORKDIR /workspace
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY app/requirements-web.txt app/constraints/web.txt /workspace/app/
RUN pip install --no-cache-dir -r app/requirements-web.txt -c app/web.txt
COPY app /workspace/app
COPY preprocessing.py /workspace/preprocessing.py
COPY benchmark/docker-compose.yml /workspace/benchmark/docker-compose.yml
COPY --from=frontend /frontend/dist /workspace/app/frontend/dist
RUN useradd --uid 10001 --create-home workbench && mkdir -p /data && chown workbench:workbench /data
USER workbench
ENV OCR_DATA_DIR=/data PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
EXPOSE 8787
CMD ["uvicorn", "app.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8787"]