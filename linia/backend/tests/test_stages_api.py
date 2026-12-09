"""HTTP endpoints of the stage preview."""

from __future__ import annotations

import pytest

from linia.backend.tests.helpers import png_bytes, upload
from linia.backend.tests.test_stages import page_with_ink

DETECTOR = {"id": "det", "name": "Detektor", "kind": "detector", "url": "http://127.0.0.1:8101",
            "options": {}, "photometric": True}
OCR = {"id": "ocr", "name": "OCR", "kind": "ocr", "url": "http://127.0.0.1:8008", "options": {}}


@pytest.fixture
def catalog():
    return [dict(DETECTOR), dict(OCR)]


def new_page(client, content=None):
    """Upload a one-page document; return the URL prefix of its page."""
    if content is None:
        content = png_bytes()
    document = upload(client, content).json()
    page = document["pages"][0]
    return f"/api/documents/{document['id']}/pages/{page['id']}"


def save_line(client, page_url):
    """Put one line on the page; return its id."""
    response = client.put(f"{page_url}/lines", json={
        "revision": 0, "lines": [{"bbox": [10, 10, 50, 20], "text": "linia 1"}]})
    return response.json()["lines"][0]["id"]


@pytest.mark.parametrize("stage", ["original", "prepared", "boxes"])
def test_stage_returns_png(client, stage):
    page_url = new_page(client)

    response = client.get(f"{page_url}/stages/{stage}")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"


def test_detector_input_with_photometric_detector(client):
    page_url = new_page(client, page_with_ink())

    response = client.get(f"{page_url}/stages/detector_input?detector_id=det")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"


def test_detector_input_without_detector_id_is_422(client):
    page_url = new_page(client)

    assert client.get(f"{page_url}/stages/detector_input").status_code == 422


def test_detector_input_with_ocr_model_id_is_rejected(client):
    page_url = new_page(client)

    response = client.get(f"{page_url}/stages/detector_input?detector_id=ocr")

    assert response.status_code in (404, 422)


def test_unknown_stage_is_422(client):
    page_url = new_page(client)

    assert client.get(f"{page_url}/stages/foo").status_code == 422


def test_crops_lists_lines(client):
    page_url = new_page(client)
    line_id = save_line(client, page_url)

    response = client.get(f"{page_url}/stages/crops")

    assert response.status_code == 200
    assert response.json() == [{"line_id": line_id, "text": "linia 1"}]


def test_crops_of_empty_page_is_empty_list(client):
    page_url = new_page(client)

    assert client.get(f"{page_url}/stages/crops").json() == []


def test_line_crop_returns_png(client):
    page_url = new_page(client)
    line_id = save_line(client, page_url)

    response = client.get(f"{page_url}/lines/{line_id}/crop")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"


def test_line_crop_unknown_line_is_404(client):
    page_url = new_page(client)

    assert client.get(f"{page_url}/lines/missing/crop").status_code == 404


def test_stage_of_deleted_document_is_404(client):
    page_url = new_page(client)
    document_url = page_url.split("/pages/")[0]
    client.delete(document_url)

    assert client.get(f"{page_url}/stages/prepared").status_code == 404
