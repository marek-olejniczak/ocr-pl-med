# Model services: line detectors (YOLO, Surya) and Surya OCR. Build context: ocr-app/.
# One file, several targets; ../compose.yaml picks the target for each service.
# TORCH_INDEX_URL: CPU wheels by default, CUDA wheels in ../compose.gpu.yaml.

FROM python:3.11-slim@sha256:db20d8506e2f15b6db39b40b6015ca46bae855dec6dd326d462cfe79ae972893 AS base
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
WORKDIR /workspace
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url ${TORCH_INDEX_URL}
COPY linia/docker/constraints /workspace/constraints
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
EXPOSE 8000

# YOLO line detector (the team's weights are mounted at /models/best.pt)
FROM base AS yolo
RUN pip install --no-cache-dir -c constraints/yolo.txt fastapi uvicorn pillow ultralytics
COPY linia/docker/detector_service.py /workspace/detector_service.py
ENV DETECTOR_BACKEND=yolo DETECTOR_DEVICE=cpu DETECTOR_IMGSZ=512
CMD ["uvicorn", "detector_service:create_detector_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

# Surya line detector
FROM base AS surya-detector
RUN pip install --no-cache-dir -c constraints/surya.txt fastapi uvicorn pillow surya-ocr transformers
COPY linia/docker/detector_service.py /workspace/detector_service.py
ENV DETECTOR_BACKEND=surya TORCH_DEVICE=cpu MODEL_CACHE_DIR=/models/cache
CMD ["uvicorn", "detector_service:create_detector_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

# Surya OCR: the benchmark's service, the same one the team measured
FROM base AS ocr-surya
COPY benchmark/docker/surya/requirements.txt /workspace/requirements-ocr.txt
RUN pip install --no-cache-dir -r requirements-ocr.txt -c constraints/surya.txt
COPY benchmark/docker/__init__.py benchmark/docker/common.py benchmark/docker/logging_utils.py /workspace/docker/
COPY benchmark/docker/surya /workspace/docker/surya
ENV TORCH_DEVICE=cpu MODEL_CACHE_DIR=/models/cache
CMD ["uvicorn", "docker.surya.app:app", "--host", "0.0.0.0", "--port", "8000"]
