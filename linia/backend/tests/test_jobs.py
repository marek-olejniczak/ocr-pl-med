from __future__ import annotations

import json
import threading
import time

import fitz
import httpx
import pytest
from fastapi.testclient import TestClient

from linia.backend.api.app import create_app
from linia.backend.db import repository
from linia.backend.services.processing import plan_job
from linia.backend.tests.helpers import png_bytes, upload
from linia.backend.tests.test_pdf_import import pdf_upload, text_pdf

DETECTOR = {"id": "det", "name": "Detektor", "kind": "detector", "url": "http://127.0.0.1:8101", "options": {}}
OCR = {"id": "ocr", "name": "OCR", "kind": "ocr", "url": "http://127.0.0.1:8008", "options": {}}
PIPELINE = {"action": "pipeline", "detector_id": "det", "ocr_id": "ocr"}


@pytest.fixture
def catalog():
    return [dict(DETECTOR), dict(OCR)]


@pytest.fixture
def calls(model_responses):
    """Paths requested from the model services; detector finds 2 lines, OCR numbers them."""
    seen = []

    def ok(request):
        seen.append(request.url.path)
        return httpx.Response(200, json={"status": "ok"})

    def detect(request):
        seen.append("/detect")
        return httpx.Response(200, json={"lines": [
            {"bbox": [10, 20, 120, 25], "score": 0.9},
            {"bbox": [10, 70, 120, 25], "score": 0.8},
        ]})

    def predict(request):
        seen.append("/predict_batch")
        count = len(json.loads(request.content)["images_base64"])
        return httpx.Response(200, json={"texts": [f"linia {index + 1}" for index in range(count)]})

    model_responses.update({"/health": ok, "/load": ok, "/detect": detect, "/predict_batch": predict})
    return seen


def wait_for_job(client, job_id, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"done", "error"}:
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def run_job(client, document_id, **request):
    response = client.post(f"/api/documents/{document_id}/jobs", json=request)
    assert response.status_code == 202, response.text
    return wait_for_job(client, response.json()["id"])


def first_page(client, document_id):
    return client.get(f"/api/documents/{document_id}").json()["pages"][0]


def edit_line_text(client, document_id, line_id, text):
    """Simulates a person correcting a line (the edit API arrives in Task 6)."""
    state = client.app.state
    with state.db.transaction() as conn:
        page = repository.get_document(conn, document_id)["pages"][0]
        for line in page["lines"]:
            if line["id"] == line_id:
                line.update(text=text, corrected=True)
        repository.replace_page_lines(conn, document_id, page["id"], page["revision"], page["lines"])


def test_pipeline_detects_and_recognizes(client, calls):
    document = upload(client, png_bytes()).json()

    job = run_job(client, document["id"], **PIPELINE)

    assert (job["status"], job["completed"], job["total"], job["stage"]) == ("done", 1, 1, "done")
    page = first_page(client, document["id"])
    assert page["revision"] == 1
    assert [line["text"] for line in page["lines"]] == ["linia 1", "linia 2"]
    assert [line["score"] for line in page["lines"]] == [0.9, 0.8]
    assert {line["source"] for line in page["lines"]} == {"auto"}
    assert all(line["original_text"] == line["text"] and not line["corrected"] for line in page["lines"])
    assert {line["ocr_model"] for line in page["lines"]} == {"ocr"}


def test_detect_on_page_with_lines_requires_confirmation(client, calls):
    document = upload(client, png_bytes()).json()
    run_job(client, document["id"], **PIPELINE)
    route = f"/api/documents/{document['id']}/jobs"

    refused = client.post(route, json={"action": "detect", "detector_id": "det"})
    assert refused.status_code == 409
    assert refused.json()["detail"] == "Przetwarzanie zastąpi istniejące ramki i tekst. Potwierdź operację."
    assert refused.json()["confirm"] == "replace_existing"  # the flag the frontend has to set

    accepted = client.post(route, json={"action": "detect", "detector_id": "det", "replace_existing": True})
    assert accepted.status_code == 202
    assert wait_for_job(client, accepted.json()["id"])["status"] == "done"
    assert [line["text"] for line in first_page(client, document["id"])["lines"]] == ["", ""]


def test_recognize_skips_corrected_lines(client, calls):
    document = upload(client, png_bytes()).json()
    run_job(client, document["id"], **PIPELINE)
    first, second = first_page(client, document["id"])["lines"]
    edit_line_text(client, document["id"], first["id"], "poprawione")

    run_job(client, document["id"], action="recognize", ocr_id="ocr")
    lines = first_page(client, document["id"])["lines"]
    assert lines[0]["text"] == "poprawione" and lines[0]["corrected"] is True

    run_job(client, document["id"], action="recognize", ocr_id="ocr", overwrite_corrected=True)
    lines = first_page(client, document["id"])["lines"]
    assert lines[0]["text"] == "linia 1" and lines[0]["corrected"] is False


def test_recognize_selected_lines_only(client, calls):
    document = upload(client, png_bytes()).json()
    run_job(client, document["id"], **PIPELINE)
    first, second = first_page(client, document["id"])["lines"]

    run_job(client, document["id"], action="recognize", ocr_id="ocr", line_ids=[second["id"]])

    lines = first_page(client, document["id"])["lines"]
    assert [line["text"] for line in lines] == ["linia 1", "linia 1"]  # only the second was re-read


def test_auto_uses_pdf_text(client, calls):
    document = pdf_upload(client, text_pdf(pages=2)).json()

    job = run_job(client, document["id"], action="auto")

    assert (job["status"], job["completed"]) == ("done", 2)
    assert calls == []
    lines = first_page(client, document["id"])["lines"]
    assert [(line["text"], line["source"]) for line in lines] == [("Formularz", "pdf")]


def test_auto_on_scanned_pdf_uses_models(client, calls):
    with fitz.open() as pdf:
        pdf.new_page(width=72, height=108).insert_image(fitz.Rect(0, 0, 72, 108), stream=png_bytes())
        content = pdf.tobytes()
    document = pdf_upload(client, content).json()

    job = run_job(client, document["id"], action="auto", detector_id="det", ocr_id="ocr")

    assert job["status"] == "done"
    assert calls.count("/detect") == 1 and calls.count("/predict_batch") == 1
    assert [line["text"] for line in first_page(client, document["id"])["lines"]] == ["linia 1", "linia 2"]


def test_auto_with_line_ids_rejected(client, calls):
    document = upload(client, png_bytes()).json()

    response = client.post(f"/api/documents/{document['id']}/jobs",
                           json={**PIPELINE, "action": "auto", "line_ids": ["x"]})

    assert response.status_code == 422


def test_unknown_model_rejected(client, calls):
    document = upload(client, png_bytes()).json()

    response = client.post(f"/api/documents/{document['id']}/jobs", json={**PIPELINE, "ocr_id": "nope"})

    assert response.status_code == 422
    assert response.json()["detail"] == "Wybierz prawidłowy model detekcji / OCR."


def test_unknown_page_rejected(client, calls):
    document = upload(client, png_bytes()).json()

    response = client.post(f"/api/documents/{document['id']}/jobs", json={**PIPELINE, "page_ids": ["x"]})

    assert response.status_code == 422


def test_document_jobs_listed(client, calls):
    document = upload(client, png_bytes()).json()
    job = run_job(client, document["id"], **PIPELINE)

    listed = client.get(f"/api/documents/{document['id']}/jobs").json()

    assert [item["id"] for item in listed] == [job["id"]]


def planned(client, document_id, request):
    state = client.app.state
    with state.db.transaction() as conn:
        document = repository.get_document(conn, document_id)
    plan = plan_job(document, request, state.models)
    return state.runner.create_job(document_id, plan), plan


def test_page_edited_after_submit_is_skipped(client, calls):
    document = upload(client, png_bytes()).json()
    job, plan = planned(client, document["id"], dict(PIPELINE))
    page = first_page(client, document["id"])
    with client.app.state.db.transaction() as conn:
        mine = repository.replace_page_lines(conn, document["id"], page["id"], 0, [])

    client.app.state.runner.run(job["id"], plan)

    finished = client.get(f"/api/jobs/{job['id']}").json()
    assert finished["status"] == "done"
    assert finished["error"] == "Pominięto strony zmienione w trakcie przetwarzania: 1."
    assert first_page(client, document["id"]) == mine


def test_edited_page_does_not_stop_the_rest_of_the_document(client, calls):
    document = pdf_upload(client, text_pdf(pages=2)).json()
    job, plan = planned(client, document["id"], dict(PIPELINE))
    first = first_page(client, document["id"])
    with client.app.state.db.transaction() as conn:
        repository.replace_page_lines(conn, document["id"], first["id"], 0, [])

    client.app.state.runner.run(job["id"], plan)

    finished = client.get(f"/api/jobs/{job['id']}").json()
    assert (finished["status"], finished["completed"]) == ("done", 2)
    assert finished["error"] == "Pominięto strony zmienione w trakcie przetwarzania: 1."
    pages = client.get(f"/api/documents/{document['id']}").json()["pages"]
    assert pages[0]["lines"] == []
    assert [line["text"] for line in pages[1]["lines"]] == ["linia 1", "linia 2"]


def test_edit_during_inference_wins_over_the_job(client, calls, model_responses):
    document = upload(client, png_bytes()).json()
    page = first_page(client, document["id"])
    detect = model_responses["/detect"]

    def detect_while_person_edits(request):
        with client.app.state.db.transaction() as conn:
            repository.replace_page_lines(conn, document["id"], page["id"], 0, [])
        return detect(request)

    model_responses["/detect"] = detect_while_person_edits

    job = run_job(client, document["id"], **PIPELINE)

    assert job["status"] == "done"
    assert job["error"] == "Pominięto strony zmienione w trakcie przetwarzania: 1."
    assert first_page(client, document["id"])["lines"] == []


def test_detected_lines_follow_reading_order(client, calls, model_responses):
    model_responses["/detect"] = lambda request: httpx.Response(200, json={"lines": [
        {"bbox": [100, 20, 50, 25], "score": 0.9},
        {"bbox": [10, 22, 50, 21], "score": 0.8},
    ]})
    document = upload(client, png_bytes()).json()

    run_job(client, document["id"], action="detect", detector_id="det")

    assert [line["bbox"][0] for line in first_page(client, document["id"])["lines"]] == [10.0, 100.0]


REMOTE_OCR = dict(OCR, id="remote", name="Zdalny OCR", url="http://10.0.0.5:8008")


@pytest.mark.parametrize("catalog", [[dict(DETECTOR), dict(OCR), dict(REMOTE_OCR)]])
def test_remote_model_needs_confirmation(client, calls):
    document = upload(client, png_bytes()).json()
    request = {"action": "pipeline", "detector_id": "det", "ocr_id": "remote"}

    refused = client.post(f"/api/documents/{document['id']}/jobs", json=request)
    accepted = client.post(f"/api/documents/{document['id']}/jobs", json={**request, "allow_remote": True})

    assert refused.status_code == 409
    assert refused.json()["detail"] == "Obraz zostanie wysłany do zdalnego modelu Zdalny OCR. Potwierdź operację."
    assert refused.json()["confirm"] == "allow_remote"
    assert accepted.status_code == 202


def test_ocr_wrong_count_fails_job_and_keeps_page(client, calls, model_responses):
    model_responses["/predict_batch"] = lambda request: httpx.Response(200, json={"texts": ["jedna"]})
    document = upload(client, png_bytes()).json()

    job = run_job(client, document["id"], **PIPELINE)

    assert job["status"] == "error"
    assert job["error"] == "OCR zwrócił inną liczbę tekstów niż wysłanych linii."
    assert first_page(client, document["id"])["revision"] == 0


def test_service_crash_gives_generic_message(client, calls, model_responses):
    def crash(request):
        raise httpx.ConnectError("down", request=request)

    model_responses["/detect"] = crash
    document = upload(client, png_bytes()).json()

    job = run_job(client, document["id"], **PIPELINE)

    assert job["status"] == "error"
    assert job["error"] == "Operacja nie powiodła się. Sprawdź dostępność i konfigurację modelu."


def test_restart_marks_running_job_interrupted(client, settings, catalog, transport):
    with client.app.state.db.transaction() as conn:
        repository.insert_job(conn, {"id": "stuck", "document_id": "d", "action": "pipeline",
                                     "status": "running", "stage": "detecting", "completed": 0,
                                     "total": 1, "page_number": 1, "error": None})

    with TestClient(create_app(settings, catalog=catalog, transport=transport)) as restarted:
        job = restarted.get("/api/jobs/stuck").json()

    assert job["status"] == "error"
    assert job["error"] == "Przetwarzanie przerwane przez restart aplikacji."


def test_deleted_document_job_ends_cleanly(client, calls):
    document = upload(client, png_bytes()).json()
    job, plan = planned(client, document["id"], dict(PIPELINE))
    client.delete(f"/api/documents/{document['id']}")

    client.app.state.runner.run(job["id"], plan)

    finished = client.get(f"/api/jobs/{job['id']}").json()
    assert (finished["status"], finished["error"]) == ("error", "Dokument został usunięty.")


def test_queue_full(client, calls, model_responses):
    release = threading.Event()
    original_detect = model_responses["/detect"]

    def slow_detect(request):
        release.wait(10)
        return original_detect(request)

    model_responses["/detect"] = slow_detect
    document = upload(client, png_bytes()).json()
    route = f"/api/documents/{document['id']}/jobs"
    try:
        for _ in range(8):
            assert client.post(route, json=PIPELINE).status_code == 202
        response = client.post(route, json=PIPELINE)
        assert response.status_code == 429
        assert response.json()["detail"] == "Kolejka jest pełna. Poczekaj na zakończenie zadania."
    finally:
        release.set()


@pytest.mark.parametrize("action", ["detect", "pipeline"])
def test_line_selection_only_for_recognize(client, calls, action):
    document = upload(client, png_bytes()).json()
    run_job(client, document["id"], **PIPELINE)
    line_id = first_page(client, document["id"])["lines"][0]["id"]

    response = client.post(f"/api/documents/{document['id']}/jobs",
                           json={**PIPELINE, "action": action, "line_ids": [line_id], "replace_existing": True})

    assert response.status_code == 422
    assert response.json()["detail"] == "Dla wybranych linii można tylko ponownie rozpoznać tekst."
    assert [line["text"] for line in first_page(client, document["id"])["lines"]] == ["linia 1", "linia 2"]


def test_missing_page_image_reports_deleted_document(client, calls, settings):
    document = upload(client, png_bytes()).json()
    job, plan = planned(client, document["id"], dict(PIPELINE))
    page_id = document["pages"][0]["id"]
    (settings.data_dir / document["id"] / f"{page_id}.png").unlink()

    client.app.state.runner.run(job["id"], plan)

    finished = client.get(f"/api/jobs/{job['id']}").json()
    assert (finished["status"], finished["error"]) == ("error", "Dokument został usunięty.")
