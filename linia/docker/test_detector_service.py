"""The detection service with a fake model (no YOLO needed).
Run: .venv/bin/python -m pytest linia/docker -q"""

from __future__ import annotations

import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

from linia.docker.detector_service import clip_box, create_detector_app


class FakeModel:
    def detect(self, image, options):
        return [{"bbox": clip_box(-5, 10, 50, 20, image.width, image.height), "score": 0.9}]


def png_base64(width=100, height=60) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_not_ready_until_loaded():
    client = TestClient(create_detector_app(FakeModel))

    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").status_code == 503
    assert client.post("/load").json() == {"ready": True}
    assert client.get("/ready").status_code == 200


def test_detect_clips_boxes_to_the_page():
    client = TestClient(create_detector_app(FakeModel))

    response = client.post("/detect", json={"image_base64": png_base64(), "options": {}})

    assert response.json() == {"lines": [{"bbox": [0.0, 10.0, 50.0, 10.0], "score": 0.9}]}


def test_broken_image_is_422():
    client = TestClient(create_detector_app(FakeModel))

    assert client.post("/detect", json={"image_base64": "bm90IGFuIGltYWdl"}).status_code == 422


def test_failed_load_is_503():
    def broken():
        raise RuntimeError("no weights")

    client = TestClient(create_detector_app(broken))

    assert client.post("/load").status_code == 503


def test_box_outside_the_page_is_dropped():
    assert clip_box(200, 0, 300, 10, 100, 100) is None
