from __future__ import annotations

import base64
import hashlib
import io
import os
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

from .model_services import validate_bbox


class LoadRequest(BaseModel):
    options: dict = Field(default_factory=dict)


class DetectRequest(LoadRequest):
    image_base64: str = Field(max_length=45_000_000)


def verify_weights(path, expected_sha256):
    path = Path(path)
    if not path.is_file():
        raise ValueError("Nie znaleziono wag detektora.")
    if expected_sha256:
        digest = hashlib.sha256()
        with path.open("rb") as weights:
            for chunk in iter(lambda: weights.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected_sha256.strip().lower():
            raise ValueError("Wagi detektora maja inna sume SHA-256 niz oczekiwana.")


class YoloDetector:
    def __init__(self):
        from ultralytics import RTDETR, YOLO
        weights = os.environ.get("DETECTOR_WEIGHTS", "/models/best.pt")
        verify_weights(weights, os.environ.get("DETECTOR_WEIGHTS_SHA256", ""))
        loader = RTDETR if os.environ.get("DETECTOR_ARCH", "yolo") == "rtdetr" else YOLO
        self.model = loader(weights)

    def detect(self, image, options):
        result = self.model.predict(image, imgsz=int(os.environ.get("DETECTOR_IMGSZ", "512")),
                                    conf=float(options.get("conf", 0.25)),
                                    device=os.environ.get("DETECTOR_DEVICE", "cpu"), verbose=False)[0]
        lines = []
        for box in result.boxes:
            left, top, right, bottom = box.xyxy[0].tolist()
            left, top = max(0, left), max(0, top)
            right, bottom = min(image.width, right), min(image.height, bottom)
            if right - left >= 1 and bottom - top >= 1:
                lines.append({"bbox": [left, top, right - left, bottom - top], "score": float(box.conf[0])})
        return lines


class SuryaDetector:
    def __init__(self):
        from surya.detection import DetectionPredictor
        self.predictor = DetectionPredictor()

    def detect(self, image, options):
        result = self.predictor([image])[0]
        lines = []
        for box in result.bboxes:
            left, top, right, bottom = box.bbox
            left, top = max(0, left), max(0, top)
            right, bottom = min(image.width, right), min(image.height, bottom)
            if right - left >= 1 and bottom - top >= 1:
                lines.append({"bbox": [left, top, right - left, bottom - top], "score": float(box.confidence)})
        return lines


def create_detector_app(loader=None):
    application = FastAPI(title="Line detection service")
    lock = threading.RLock()
    state = {"model": None, "error": None}
    factory = loader or (SuryaDetector if os.environ.get("DETECTOR_BACKEND") == "surya" else YoloDetector)

    def ensure_loaded():
        if state["model"] is None:
            try:
                state["model"] = factory()
                state["error"] = None
            except Exception as error:
                state["error"] = "Blad ladowania modelu. Sprawdz wagi i zaleznosci."
                raise HTTPException(503, state["error"]) from error

    @application.get("/health")
    def health():
        return {"status": "ok"}

    @application.get("/ready")
    def ready():
        return JSONResponse({"ready": state["model"] is not None, "error": state["error"]},
                            status_code=200 if state["model"] is not None else 503)

    @application.post("/load")
    def load(request: Optional[LoadRequest] = None):
        with lock:
            ensure_loaded()
        return {"ready": True}

    @application.post("/detect")
    def detect(request: DetectRequest):
        try:
            content = base64.b64decode(request.image_base64, validate=True)
            with Image.open(io.BytesIO(content)) as source:
                if source.width * source.height > 30_000_000:
                    raise ValueError("Strona jest zbyt duza.")
                image = source.convert("RGB")
        except Exception as error:
            raise HTTPException(422, "Nieprawidlowy obraz.") from error
        with lock:
            ensure_loaded()
            try:
                lines = state["model"].detect(image, request.options)
                for line in lines:
                    line["bbox"] = validate_bbox(line["bbox"], image.width, image.height)
                return {"lines": lines}
            except Exception as error:
                raise HTTPException(503, "Detekcja nie powiodla sie.") from error

    return application