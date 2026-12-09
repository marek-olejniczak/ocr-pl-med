"""Line detection service: one model (YOLO or Surya) behind a small HTTP API.

Runs in its own container, separate from the app. The app talks to it like this:
  GET  /health   the process is alive
  GET  /ready    the model is in memory (200) or not (503)
  POST /load     load the model now
  POST /detect   {"image_base64": ..., "options": {...}} -> {"lines": [{"bbox": [x, y, w, h], "score": s}]}

Environment:
  DETECTOR_BACKEND         yolo (default) or surya
  DETECTOR_WEIGHTS         YOLO weights file (default /models/best.pt)
  DETECTOR_WEIGHTS_SHA256  expected checksum of the weights; empty = no check
  DETECTOR_DEVICE          cpu (default) or cuda
  DETECTOR_IMGSZ           YOLO input size (default 512)
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import os
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

MAX_PAGE_PIXELS = 30_000_000


class LoadRequest(BaseModel):
    options: dict = Field(default_factory=dict)


class DetectRequest(LoadRequest):
    image_base64: str = Field(max_length=45_000_000)


def verify_weights(path: str, expected_sha256: str) -> None:
    """Refuse a missing weights file, or one that is not the file we expect."""
    weights_path = Path(path)
    if not weights_path.is_file():
        raise ValueError("Nie znaleziono wag detektora.")
    if not expected_sha256:
        return
    digest = hashlib.sha256()
    with weights_path.open("rb") as weights:
        while True:
            chunk = weights.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    if digest.hexdigest() != expected_sha256.strip().lower():
        raise ValueError("Wagi detektora mają inną sumę SHA-256 niż oczekiwana.")


def clip_box(left: float, top: float, right: float, bottom: float, width: int, height: int):
    """[x, y, w, h] of a box cut to the page, or None if almost nothing is left."""
    left = max(0.0, left)
    top = max(0.0, top)
    right = min(float(width), right)
    bottom = min(float(height), bottom)
    if right - left < 1 or bottom - top < 1:
        return None
    for value in (left, top, right, bottom):
        if not math.isfinite(value):
            return None
    return [left, top, right - left, bottom - top]


class YoloDetector:
    def __init__(self):
        from ultralytics import RTDETR, YOLO

        weights = os.environ.get("DETECTOR_WEIGHTS", "/models/best.pt")
        verify_weights(weights, os.environ.get("DETECTOR_WEIGHTS_SHA256", ""))
        if os.environ.get("DETECTOR_ARCH", "yolo") == "rtdetr":
            self.model = RTDETR(weights)
        else:
            self.model = YOLO(weights)

    def detect(self, image: Image.Image, options: dict) -> list:
        result = self.model.predict(image, imgsz=int(os.environ.get("DETECTOR_IMGSZ", "512")),
                                    conf=float(options.get("conf", 0.25)),
                                    device=os.environ.get("DETECTOR_DEVICE", "cpu"), verbose=False)[0]
        lines = []
        for box in result.boxes:
            left, top, right, bottom = box.xyxy[0].tolist()
            bbox = clip_box(left, top, right, bottom, image.width, image.height)
            if bbox is not None:
                lines.append({"bbox": bbox, "score": float(box.conf[0])})
        return lines


class SuryaDetector:
    def __init__(self):
        from surya.detection import DetectionPredictor

        self.predictor = DetectionPredictor()

    def detect(self, image: Image.Image, options: dict) -> list:
        result = self.predictor([image])[0]
        lines = []
        for box in result.bboxes:
            left, top, right, bottom = box.bbox
            bbox = clip_box(left, top, right, bottom, image.width, image.height)
            if bbox is not None:
                lines.append({"bbox": bbox, "score": float(box.confidence)})
        return lines


def default_loader():
    if os.environ.get("DETECTOR_BACKEND") == "surya":
        return SuryaDetector()
    return YoloDetector()


def create_detector_app(loader=None) -> FastAPI:
    """`loader` builds the model; tests pass a fake one."""
    if loader is None:
        loader = default_loader
    app = FastAPI(title="Linia line detection")
    lock = threading.Lock()  # one image at a time, and only one load
    state = {"model": None, "error": None}

    def ensure_loaded() -> None:
        if state["model"] is not None:
            return
        try:
            state["model"] = loader()
            state["error"] = None
        except Exception as error:  # noqa: BLE001 - report any load failure as 503
            state["error"] = "Błąd ładowania modelu. Sprawdź wagi i zależności."
            raise HTTPException(503, state["error"]) from error

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        loaded = state["model"] is not None
        status = 503
        if loaded:
            status = 200
        return JSONResponse({"ready": loaded, "error": state["error"]}, status_code=status)

    @app.post("/load")
    def load(request: Optional[LoadRequest] = None):
        with lock:
            ensure_loaded()
        return {"ready": True}

    @app.post("/detect")
    def detect(request: DetectRequest):
        try:
            content = base64.b64decode(request.image_base64, validate=True)
            with Image.open(io.BytesIO(content)) as source:
                if source.width * source.height > MAX_PAGE_PIXELS:
                    raise ValueError("page too large")
                image = source.convert("RGB")
        except Exception as error:  # noqa: BLE001 - any broken image is the client's error
            raise HTTPException(422, "Nieprawidłowy obraz.") from error
        with lock:
            ensure_loaded()
            try:
                return {"lines": state["model"].detect(image, request.options)}
            except Exception as error:  # noqa: BLE001
                raise HTTPException(503, "Detekcja nie powiodła się.") from error

    return app
