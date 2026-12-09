from __future__ import annotations

import json
import threading
import time

import httpx
import pytest
from PIL import Image

from linia.backend.errors import Invalid
from linia.backend.imaging.crops import crop_batches, crop_line
from linia.backend.models.catalog import load_catalog, validate_catalog
from linia.backend.models.client import ModelClient
from linia.backend.settings import Settings

DETECTOR = {"id": "det", "name": "Detektor", "kind": "detector", "url": "http://127.0.0.1:8101", "options": {}}
OCR = {"id": "ocr", "name": "OCR", "kind": "ocr", "url": "http://127.0.0.1:8008", "options": {"batch_size": 8}}
LOCAL = {"localhost", "127.0.0.1"}


@pytest.fixture
def catalog():
    return [dict(DETECTOR), dict(OCR)]


def make_client(handler, catalog=None):
    return ModelClient(catalog or [dict(DETECTOR), dict(OCR)], httpx.MockTransport(handler), LOCAL)


def predict_returning(count_for):
    """OCR handler answering `count_for(n)` texts for a batch of n images."""
    def handler(request):
        if request.url.path == "/predict_batch":
            batch = json.loads(request.content)["images_base64"]
            return httpx.Response(200, json={"texts": ["tekst"] * count_for(len(batch))})
        return httpx.Response(200, json={})
    return handler


def test_compose_services_discovered(tmp_path):
    (tmp_path / "models.yaml").write_text("models:\n  - id: det\n    name: D\n    kind: detector\n"
                                          "    url: http://127.0.0.1:8101\n", encoding="utf-8")
    (tmp_path / "compose.yml").write_text("services:\n  surya:\n    ports:\n      - \"8008:8000\"\n"
                                          "  no-ports:\n    image: x\n", encoding="utf-8")
    settings = Settings(models_config=tmp_path / "models.yaml", compose_path=tmp_path / "compose.yml")

    profiles = load_catalog(settings)

    assert [profile["id"] for profile in profiles] == ["det", "surya"]
    assert profiles[1] == {"id": "surya", "name": "surya", "kind": "ocr",
                           "url": "http://127.0.0.1:8008", "options": {}}


def test_service_host_replaces_localhost(tmp_path):
    (tmp_path / "models.yaml").write_text("models:\n  - id: det\n    name: D\n    kind: detector\n"
                                          "    url: http://127.0.0.1:8101\n", encoding="utf-8")
    settings = Settings(models_config=tmp_path / "models.yaml", compose_path=tmp_path / "none.yml",
                        service_host="host.docker.internal")

    assert load_catalog(settings)[0]["url"] == "http://host.docker.internal:8101"


def test_conflicting_ocr_profiles_rejected():
    other = dict(OCR, id="ocr-2", options={"batch_size": 16})

    with pytest.raises(Invalid):
        validate_catalog([dict(OCR), other])
    with pytest.raises(Invalid):
        validate_catalog([dict(OCR), dict(OCR)])


def test_status_offline_when_service_down():
    def handler(request):
        raise httpx.ConnectError("down", request=request)

    status = make_client(handler).status("ocr")

    assert status["status"] == "offline"
    assert status["kind"] == "ocr"


def test_detector_not_loaded_is_unloaded_not_offline():
    """The detector service answers /ready with 503 until its model is loaded."""
    def handler(request):
        if request.url.path == "/ready":
            return httpx.Response(503, json={"ready": False, "error": None})
        return httpx.Response(200, json={"status": "ok"})

    assert make_client(handler).status("det")["status"] == "unloaded"


def test_detector_ready_from_ready_endpoint():
    def handler(request):
        return httpx.Response(200, json={"ready": request.url.path == "/ready"})

    assert make_client(handler).status("det")["status"] == "ready"


def test_ocr_unloaded_until_loaded():
    client = make_client(lambda request: httpx.Response(200, json={}))

    assert client.status("ocr")["status"] == "unloaded"
    assert client.load("ocr")["status"] == "ready"


def test_remote_flag():
    remote = dict(OCR, id="remote", url="http://10.0.0.5:8008")
    client = make_client(lambda request: httpx.Response(200, json={}), [dict(OCR), remote])

    assert client.status("remote")["remote"] is True
    assert client.status("ocr")["remote"] is False


def test_models_endpoint_lists_all(client, model_responses):
    model_responses["/health"] = lambda request: httpx.Response(200, json={"status": "ok"})
    model_responses["/ready"] = lambda request: httpx.Response(200, json={"ready": False})

    statuses = {model["id"]: model["status"] for model in client.get("/api/models").json()}

    assert statuses == {"det": "unloaded", "ocr": "unloaded"}


def test_load_endpoint_marks_ocr_ready(client, model_responses):
    sent = []
    model_responses["/health"] = lambda request: httpx.Response(200, json={"status": "ok"})

    def load(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "loaded"})

    model_responses["/load"] = load

    response = client.post("/api/models/ocr/load")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert sent == [{"options": {"batch_size": 8}}]


def test_load_endpoint_reports_failure(client, model_responses):
    model_responses["/load"] = lambda request: httpx.Response(500)

    response = client.post("/api/models/ocr/load")

    assert response.status_code == 502
    assert response.json()["detail"] == "Nie udało się załadować modelu."


def test_unknown_model_load_is_404(client):
    assert client.post("/api/models/nope/load").status_code == 404


def test_recognize_rejects_wrong_count():
    client = make_client(predict_returning(lambda n: n - 1))
    crops = [Image.new("RGB", (20, 10))] * 2

    with pytest.raises(Invalid):
        client.recognize("ocr", crops)
    assert client.state("ocr") == "error"


def test_recognize_batches_by_16():
    sizes = []
    handler = predict_returning(lambda n: n)

    def counting(request):
        if request.url.path == "/predict_batch":
            sizes.append(len(json.loads(request.content)["images_base64"]))
        return handler(request)

    texts = make_client(counting).recognize("ocr", [Image.new("RGB", (20, 10))] * 20)

    assert sizes == [16, 4]
    assert texts == ["tekst"] * 20


def test_detect_returns_lines_in_service_order():
    def handler(request):
        return httpx.Response(200, json={"lines": [
            {"bbox": [5, 100, 50, 20], "score": 0.7},
            {"bbox": [5, 10, 50, 20], "score": 0.9},
        ]})

    lines = make_client(handler).detect("det", Image.new("RGB", (200, 300)))

    assert lines == [{"bbox": [5.0, 100.0, 50.0, 20.0], "score": 0.7},
                     {"bbox": [5.0, 10.0, 50.0, 20.0], "score": 0.9}]


def test_parallel_loads_send_one_load_request():
    loads = []

    def handler(request):
        if request.url.path == "/load":
            loads.append(1)
            time.sleep(0.2)
        return httpx.Response(200, json={})

    client = make_client(handler)
    threads = [threading.Thread(target=client.load, args=("ocr",)) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(loads) == 1
    assert client.state("ocr") == "ready"


def test_detect_rejects_box_outside_page():
    def handler(request):
        return httpx.Response(200, json={"lines": [{"bbox": [190, 10, 50, 20], "score": 0.9}]})

    client = make_client(handler)
    with pytest.raises(Invalid):
        client.detect("det", Image.new("RGB", (200, 300)))
    assert client.state("det") == "error"


def test_detect_rejects_bad_score():
    def handler(request):
        return httpx.Response(200, json={"lines": [{"bbox": [5, 10, 50, 20], "score": 1.5}]})

    with pytest.raises(Invalid):
        make_client(handler).detect("det", Image.new("RGB", (200, 300)))


def test_crop_line_adds_padding_inside_page():
    crop = crop_line(Image.new("RGB", (200, 300)), [2, 10, 50, 20])

    assert crop.size == (56, 28)  # 4 px each side, clipped to x=0 on the left


def test_crop_batches_respects_pixel_budget():
    image = Image.new("L", (3100, 3100))
    lines = [{"bbox": [0, row * 1000, 3000, 1000]} for row in range(3)]

    batches = list(crop_batches(image, lines))

    assert [len(batch) for batch in batches] == [2, 1]
