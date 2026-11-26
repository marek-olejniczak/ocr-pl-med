import io
import threading

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api import create_app


def image_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (200, 300), "white").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def setup(tmp_path):
    calls = []

    def respond(request):
        calls.append(request.url.path)
        if request.url.path == "/detect":
            return httpx.Response(200, json={"lines": [
                {"bbox": [10, 20, 120, 25], "score": 0.9},
                {"bbox": [10, 70, 120, 25], "score": 0.8},
            ]})
        if request.url.path == "/predict_batch":
            import json
            count = len(json.loads(request.content)["images_base64"])
            return httpx.Response(200, json={"texts": ["wynik OCR"] * count})
        return httpx.Response(200, json={"status": "ok"})

    catalog = [
        {"id": "det", "name": "YOLO", "kind": "detector", "url": "http://detector", "options": {}},
        {"id": "ocr", "name": "Surya", "kind": "ocr", "url": "http://ocr", "options": {}},
    ]
    application = create_app(tmp_path, catalog, httpx.MockTransport(respond))
    with TestClient(application) as client:
        yield client, application, calls, catalog


def upload(client):
    response = client.post("/api/documents", files={"file": ("notatka.png", image_bytes(), "image/png")})
    assert response.status_code == 201, response.text
    return response.json()


def run_job(client, application, document_id, **options):
    response = client.post(f"/api/documents/{document_id}/jobs", json=options)
    assert response.status_code == 202, response.text
    application.state.runner.wait(response.json()["id"])
    return client.get(f"/api/jobs/{response.json()['id']}").json()


def test_upload_edit_restart_and_export(setup, tmp_path):
    client, application, _, catalog = setup
    document = upload(client)
    document_id = document["id"]
    page_id = document["pages"][0]["id"]
    assert client.get(f"/api/documents/{document_id}/pages/{page_id}/image").status_code == 200
    response = client.put(f"/api/documents/{document_id}/pages/{page_id}/lines", json={
        "revision": 0, "lines": [{"bbox": [10, 20, 100, 25], "text": "ręczna korekta"}],
    })
    assert response.status_code == 200, response.text
    assert response.json()["lines"][0]["corrected"] is True
    assert client.get(f"/api/documents/{document_id}/export?format=txt").text == "ręczna korekta"
    with TestClient(create_app(tmp_path, catalog, httpx.MockTransport(lambda _: httpx.Response(503)))) as reopened:
        restored = reopened.get(f"/api/documents/{document_id}").json()
        assert restored["pages"][0]["lines"][0]["text"] == "ręczna korekta"
        assert len(reopened.get("/api/documents").json()) == 1


def test_detect_recognize_and_manual_box(setup):
    client, application, _, _ = setup
    document = upload(client)
    document_id = document["id"]
    job = run_job(client, application, document_id, action="pipeline", detector_id="det", ocr_id="ocr")
    assert job["status"] == "done", job
    page = client.get(f"/api/documents/{document_id}").json()["pages"][0]
    assert [line["text"] for line in page["lines"]] == ["wynik OCR", "wynik OCR"]
    edits = [{"id": line["id"], "bbox": line["bbox"], "text": line["text"]} for line in page["lines"]]
    edits[0]["text"] = "poprawione"
    edits[1]["bbox"] = [10, 75, 120, 25]
    edits.append({"bbox": [10, 120, 120, 25], "text": ""})
    saved = client.put(f"/api/documents/{document_id}/pages/{page['id']}/lines", json={
        "revision": page["revision"], "lines": edits,
    }).json()
    assert saved["lines"][1]["stale"] is True
    job = run_job(client, application, document_id, action="recognize", ocr_id="ocr")
    assert job["status"] == "done"
    lines = client.get(f"/api/documents/{document_id}").json()["pages"][0]["lines"]
    assert [line["text"] for line in lines] == ["poprawione", "wynik OCR", "wynik OCR"]
    assert all(not line["stale"] for line in lines)


def test_invalid_geometry_and_revision_conflicts(setup):
    client, _, _, _ = setup
    document = upload(client)
    route = f"/api/documents/{document['id']}/pages/{document['pages'][0]['id']}/lines"
    for bbox in ([0, 0, 0, 2], [-1, 0, 5, 5], [190, 0, 20, 2]):
        assert client.put(route, json={"revision": 0, "lines": [{"bbox": bbox}]}).status_code == 422
    assert client.put(route, json={"revision": 0, "lines": []}).status_code == 200
    assert client.put(route, json={"revision": 0, "lines": []}).status_code == 409


def test_corrupt_upload_and_delete(setup):
    client, _, _, _ = setup
    assert client.post("/api/documents", files={"file": ("broken.png", b"bad")}).status_code == 422
    assert client.get("/api/documents").json() == []
    document = upload(client)
    assert client.delete(f"/api/documents/{document['id']}").status_code == 204
    assert client.get(f"/api/documents/{document['id']}").status_code == 404


def test_multipage_pdf_uses_page_pixels_and_exports_all_pages(setup):
    import fitz
    client, application, _, _ = setup
    with fitz.open() as pdf:
        pdf.new_page(width=72, height=108)
        pdf.new_page(width=72, height=108)
        content = pdf.tobytes()
    response = client.post("/api/documents", files={"file": ("scan.pdf", content, "application/pdf")})
    assert response.status_code == 201, response.text
    document = response.json()
    assert [(page["width"], page["height"]) for page in document["pages"]] == [(200, 300), (200, 300)]
    job = run_job(client, application, document["id"], action="pipeline", detector_id="det", ocr_id="ocr")
    assert job["status"] == "done"
    assert job["completed"] == 2
    assert client.get(f"/api/documents/{document['id']}/export?format=txt").text == "wynik OCR\nwynik OCR\n\nwynik OCR\nwynik OCR"


def test_auto_job_reads_rotated_pdf_and_checkbox_without_models(setup):
    import fitz

    client, application, calls, _ = setup
    with fitz.open() as pdf:
        page = pdf.new_page(width=72, height=108)
        page.insert_text((12, 24), "Formularz", fontsize=9)
        box = fitz.Widget()
        box.field_name = "consent"
        box.field_type = fitz.PDF_WIDGET_TYPE_CHECKBOX
        box.rect = fitz.Rect(12, 40, 22, 50)
        page.add_widget(box)
        box = next(page.widgets())
        box.field_value = box.on_state()
        box.update()
        page.set_rotation(90)
        content = pdf.tobytes()
    document = client.post("/api/documents", files={"file": ("form.pdf", content, "application/pdf")}).json()
    assert document["pages"][0]["has_pdf_text"] is True
    job = run_job(client, application, document["id"], action="auto")
    assert (job["status"], job["completed"]) == ("done", 1)
    lines = client.get(f"/api/documents/{document['id']}").json()["pages"][0]["lines"]
    assert {line["text"] for line in lines} == {"Formularz", "[x]"}
    text = next(line for line in lines if line["text"] == "Formularz")
    assert 220 <= text["bbox"][0] <= 230 and 30 <= text["bbox"][1] <= 35
    assert text["original_text"] == "Formularz" and not text["corrected"]
    assert calls == []


def test_auto_job_uses_ocr_only_for_scan_and_protects_existing_lines(setup):
    import fitz

    client, application, calls, _ = setup
    with fitz.open() as pdf:
        pdf.new_page(width=72, height=108).insert_text((10, 25), "Tekst PDF")
        pdf.new_page(width=72, height=108).insert_image(fitz.Rect(0, 0, 72, 108), stream=image_bytes())
        content = pdf.tobytes()
    document = client.post("/api/documents", files={"file": ("mixed.pdf", content, "application/pdf")}).json()
    route = f"/api/documents/{document['id']}"
    options = {"action": "auto", "detector_id": "det", "ocr_id": "ocr"}
    job = run_job(client, application, document["id"], **options)
    assert (job["status"], job["completed"], job["page_number"]) == ("done", 2, 2)
    assert calls.count("/detect") == calls.count("/predict_batch") == 1
    assert client.get(f"{route}/export?format=txt").text == "Tekst PDF\n\nwynik OCR\nwynik OCR"
    first, second = client.get(f"{route}/export?format=layout").text.split("\n\f\n")
    assert first.strip() == "Tekst PDF"
    assert second.count("wynik OCR") == 2
    assert client.post(f"{route}/jobs", json=options).status_code == 409


def test_layout_export_aligns_columns_and_normalizes_checkbox_symbols(setup):
    client, _, _, _ = setup
    document = upload(client)
    route = f"/api/documents/{document['id']}"
    page_id = document["pages"][0]["id"]
    assert client.put(f"{route}/pages/{page_id}/lines", json={"revision": 0, "lines": [
        {"bbox": [10, 20, 35, 10], "text": "Zgoda"},
        {"bbox": [120, 21, 45, 10], "text": "☑ Tak"},
        {"bbox": [10, 70, 35, 10], "text": "Druk"},
        {"bbox": [120, 70, 45, 10], "text": "☐ Nie"},
    ]}).status_code == 200
    result = client.get(f"{route}/export?format=layout")
    assert result.status_code == 200
    first, *gap, last = result.text.splitlines()
    assert first.lstrip().startswith("Zgoda") and last.lstrip().startswith("Druk")
    assert first.index("[x] Tak") == last.index("[ ] Nie") > 10
    assert gap and all(not row for row in gap)
    assert "☑ Tak" in client.get(f"{route}/export?format=txt").text


def test_deleted_queued_document_is_never_recreated(setup, tmp_path):
    client, application, _, _ = setup
    document = upload(client)
    entered, release = threading.Event(), threading.Event()
    blocker = application.state.runner.pool.submit(lambda: (entered.set(), release.wait(5)))
    assert entered.wait(5)
    response = client.post(f"/api/documents/{document['id']}/jobs", json={"action": "detect", "detector_id": "det"})
    try:
        assert client.delete(f"/api/documents/{document['id']}").status_code == 204
    finally:
        release.set()
    blocker.result()
    application.state.runner.wait(response.json()["id"])
    assert client.get(f"/api/jobs/{response.json()['id']}").json()["status"] == "error"
    assert client.get(f"/api/documents/{document['id']}").status_code == 404
    assert not (tmp_path / document["id"]).exists()


def test_ocr_cardinality_failure_leaves_lines_untouched(setup):
    client, application, _, _ = setup
    document = upload(client)
    run_job(client, application, document["id"], action="detect", detector_id="det")
    application.state.models.client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"texts": []}) if request.url.path == "/predict_batch"
        else httpx.Response(200, json={"status": "ok"})))
    job = run_job(client, application, document["id"], action="recognize", ocr_id="ocr")
    assert job["status"] == "error"
    lines = client.get(f"/api/documents/{document['id']}").json()["pages"][0]["lines"]
    assert len(lines) == 2
    assert all(line["text"] == "" for line in lines)


def test_status_does_not_claim_readiness_from_health(setup):
    client, _, _, _ = setup
    models = client.get("/api/models").json()
    assert all(model["status"] == "unloaded" for model in models)


def test_unknown_page_returns_404(setup):
    client, _, _, _ = setup
    document = upload(client)
    response = client.get(f"/api/documents/{document['id']}/pages/missing/image")
    assert response.status_code == 404


def test_cross_origin_mutation_is_rejected(setup):
    client, _, _, _ = setup
    response = client.post("/api/documents", files={"file": ("image.png", image_bytes())},
                           headers={"Origin": "https://untrusted.example"})
    assert response.status_code == 403


def test_untrusted_host_is_rejected_even_without_origin(setup):
    client, _, _, _ = setup
    assert client.get("/api/documents", headers={"Host": "attacker.invalid"}).status_code == 400
    assert client.post("/api/documents", headers={"Origin": "http://testserver:9999"}).status_code == 403


def test_undo_delete_restores_original_line_metadata(setup):
    client, application, _, _ = setup
    document = upload(client)
    run_job(client, application, document["id"], action="pipeline", detector_id="det", ocr_id="ocr")
    page = client.get(f"/api/documents/{document['id']}").json()["pages"][0]
    route = f"/api/documents/{document['id']}/pages/{page['id']}"
    changed = client.put(route + "/lines", json={"revision": page["revision"], "lines": []}).json()
    restored = client.post(route + "/restore", json={"revision": changed["revision"], "target_revision": page["revision"]})
    assert restored.status_code == 200, restored.text
    assert restored.json()["lines"] == page["lines"]


def test_ocr_profiles_cannot_share_endpoint_with_different_weights(tmp_path):
    catalog = [
        {"id": "base", "name": "Base", "kind": "ocr", "url": "http://ocr", "options": {}},
        {"id": "lora", "name": "LoRA", "kind": "ocr", "url": "http://ocr/", "options": {"lora_adapter_path": "/adapter"}},
    ]
    with pytest.raises(ValueError, match="endpoint"):
        create_app(tmp_path, catalog)


def test_crop_batches_are_lazy_and_pixel_bounded(monkeypatch):
    import app.runtime as runtime
    calls = []

    def fake_crop(image, line):
        calls.append(line)
        return object()

    monkeypatch.setattr(runtime, "crop_line", fake_crop)
    lines = [{"bbox": [0, 0, 400, 400]}] * 2000
    batches = runtime.iter_crop_batches(None, lines, max_pixels=500_000)
    assert calls == []
    first = next(batches)
    assert len(first) == 3
    assert len(calls) == 3


def test_queued_detection_does_not_replace_new_manual_boxes(setup):
    client, application, _, _ = setup
    document = upload(client)
    entered, release = threading.Event(), threading.Event()
    blocking = application.state.runner.pool.submit(lambda: (entered.set(), release.wait(5)))
    assert entered.wait(5)
    response = client.post(f"/api/documents/{document['id']}/jobs", json={"action": "detect", "detector_id": "det"})
    page = document["pages"][0]
    try:
        assert client.put(f"/api/documents/{document['id']}/pages/{page['id']}/lines", json={
            "revision": 0, "lines": [{"bbox": [0, 0, 50, 20], "text": "nowa linia"}],
        }).status_code == 200
    finally:
        release.set()
    blocking.result()
    application.state.runner.wait(response.json()["id"])
    assert client.get(f"/api/jobs/{response.json()['id']}").json()["status"] == "error"
    assert client.get(f"/api/documents/{document['id']}").json()["pages"][0]["lines"][0]["text"] == "nowa linia"


def test_late_ocr_does_not_overwrite_manual_change(setup):
    client, application, _, _ = setup
    document = upload(client)
    run_job(client, application, document["id"], action="detect", detector_id="det")
    entered, release = threading.Event(), threading.Event()

    def delayed(request):
        if request.url.path == "/predict_batch":
            entered.set()
            release.wait(5)
            return httpx.Response(200, json={"texts": ["late", "late"]})
        return httpx.Response(200, json={"status": "ok"})

    application.state.models.client = httpx.Client(transport=httpx.MockTransport(delayed))
    response = client.post(f"/api/documents/{document['id']}/jobs", json={"action": "recognize", "ocr_id": "ocr"})
    assert entered.wait(5)
    page = client.get(f"/api/documents/{document['id']}").json()["pages"][0]
    edits = [{"id": line["id"], "bbox": line["bbox"], "text": "moja zmiana"} for line in page["lines"]]
    try:
        assert client.put(f"/api/documents/{document['id']}/pages/{page['id']}/lines", json={
            "revision": page["revision"], "lines": edits,
        }).status_code == 200
    finally:
        release.set()
    application.state.runner.wait(response.json()["id"])
    job = client.get(f"/api/jobs/{response.json()['id']}").json()
    assert job["status"] == "error"
    assert client.get(f"/api/documents/{document['id']}").json()["pages"][0]["lines"][0]["text"] == "moja zmiana"