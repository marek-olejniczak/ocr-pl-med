import io
import base64
import hashlib

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.detection_service import create_detector_app, verify_weights


def test_weights_must_match_the_expected_checkpoint(tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"checkpoint")
    verify_weights(weights, "")
    verify_weights(weights, hashlib.sha256(b"checkpoint").hexdigest().upper())
    with pytest.raises(ValueError, match="SHA-256"):
        verify_weights(weights, hashlib.sha256(b"other").hexdigest())
    with pytest.raises(ValueError, match="Nie znaleziono"):
        verify_weights(tmp_path / "missing.pt", "")


class ExampleDetector:
    def detect(self, image, options):
        return [{"bbox": [1, 2, 20, 10], "score": 0.8}]


def test_model_is_not_ready_until_loaded():
    with TestClient(create_detector_app(lambda: ExampleDetector())) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/load", json={"options": {}}).status_code == 200
        assert client.get("/ready").json()["ready"] is True
        buffer = io.BytesIO()
        Image.new("RGB", (40, 40)).save(buffer, format="PNG")
        response = client.post("/detect", json={"image_base64": base64.b64encode(buffer.getvalue()).decode()})
        assert response.json()["lines"] == [{"bbox": [1.0, 2.0, 20.0, 10.0], "score": 0.8}]


def test_bad_input_and_loading_failure_are_not_ready():
    def broken():
        raise RuntimeError("missing weights")

    with TestClient(create_detector_app(broken)) as client:
        assert client.post("/load", json={"options": {}}).status_code == 503
        assert client.get("/ready").status_code == 503
        assert client.post("/detect", json={"image_base64": "not an image"}).status_code == 422