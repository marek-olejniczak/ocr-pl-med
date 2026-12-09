"""The "Przeróbka obrazu" switch: the user can send the detector the plain page
instead of the team's photometric preprocessing. It is on unless switched off,
and it only matters for detectors whose catalog entry has `photometric: true`."""

from __future__ import annotations

import base64
import io

import httpx
import pytest
from PIL import Image

from linia.backend.tests.helpers import upload
from linia.backend.tests.test_jobs import DETECTOR, OCR, run_job
from linia.backend.tests.test_stages import page_with_ink


@pytest.fixture
def catalog():
    detector = dict(DETECTOR)
    detector["photometric"] = True
    return [detector, dict(OCR)]


@pytest.fixture
def detector_images(model_responses):
    """Images the detector received, as PIL images."""
    received = []

    def ok(request):
        return httpx.Response(200, json={"status": "ok"})

    def detect(request):
        encoded = request.read().decode()
        start = encoded.index('"image_base64":"') + len('"image_base64":"')
        data = encoded[start:encoded.index('"', start)]
        received.append(Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB"))
        return httpx.Response(200, json={"lines": [{"bbox": [10, 20, 120, 25], "score": 0.9}]})

    model_responses.update({"/health": ok, "/load": ok, "/detect": detect})
    return received


def prepared_page(client, document):
    page_id = document["pages"][0]["id"]
    response = client.get(f"/api/documents/{document['id']}/pages/{page_id}/stages/prepared")
    return Image.open(io.BytesIO(response.content)).convert("RGB")


def test_detector_gets_preprocessed_page_by_default(client, detector_images):
    document = upload(client, page_with_ink()).json()

    run_job(client, document["id"], action="detect", detector_id="det")

    assert detector_images[0].tobytes() != prepared_page(client, document).tobytes()


def test_switched_off_the_detector_gets_the_plain_page(client, detector_images):
    document = upload(client, page_with_ink()).json()

    run_job(client, document["id"], action="detect", detector_id="det", photometric=False)

    assert detector_images[0].tobytes() == prepared_page(client, document).tobytes()


def test_models_list_says_which_detector_has_preprocessing(client):
    models = client.get("/api/models").json()

    flags = {}
    for model in models:
        flags[model["id"]] = model["photometric"]
    assert flags == {"det": True, "ocr": False}


def test_stage_preview_with_the_switch_off_explains_why(client):
    document = upload(client, page_with_ink()).json()
    page_url = f"/api/documents/{document['id']}/pages/{document['pages'][0]['id']}"

    response = client.get(f"{page_url}/stages/detector_input?detector_id=det&photometric=false")

    assert response.status_code == 404
    assert "wyłączona" in response.json()["detail"]
