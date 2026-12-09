"""Correction after OCR (Marek's ocr-postprocess service, static mode).

The corrector only gets text. It runs on the freshly read lines of a page,
before they are saved. Its answers here are fakes from httpx.MockTransport.
"""

from __future__ import annotations

import json
import sqlite3

import httpx
import pytest

from linia.backend.db.database import Database
from linia.backend.tests.helpers import png_bytes, upload
from linia.backend.tests.test_jobs import PIPELINE, catalog, calls, first_page, run_job  # noqa: F401


@pytest.fixture
def corrector(model_responses):
    """A corrector that capitalises every line; records what it was sent."""
    sent = []

    def correct(request):
        lines = json.loads(request.content)["lines"]
        sent.append(lines)
        return httpx.Response(200, json={"lines": [line.upper() for line in lines]})

    model_responses["/correct"] = correct
    return sent


def test_postprocess_corrects_text_and_keeps_ocr_text(client, calls, corrector):
    document = upload(client, png_bytes()).json()

    job = run_job(client, document["id"], **PIPELINE, postprocess=True)

    assert job["status"] == "done" and job["error"] is None
    assert corrector == [["linia 1", "linia 2"]]  # the whole page in one request
    line = first_page(client, document["id"])["lines"][0]
    assert line["text"] == "LINIA 1"
    assert line["original_text"] == "LINIA 1"  # the starting point for "corrected by a person"
    assert line["corrected"] is False
    assert line["ocr_text"] == "linia 1"  # what OCR read, for the "before correction" preview


def test_without_postprocess_the_corrector_is_not_called(client, calls, corrector):
    document = upload(client, png_bytes()).json()

    run_job(client, document["id"], **PIPELINE)

    assert corrector == []
    line = first_page(client, document["id"])["lines"][0]
    assert line["text"] == "linia 1"
    assert line["ocr_text"] is None


def test_corrector_down_keeps_ocr_text_with_a_note(client, calls, model_responses):
    def down(request):
        raise httpx.ConnectError("down", request=request)

    model_responses["/correct"] = down
    document = upload(client, png_bytes()).json()

    job = run_job(client, document["id"], **PIPELINE, postprocess=True)

    assert job["status"] == "done"
    assert job["error"] == "Korekta po OCR niedostępna – zapisano tekst prosto z OCR."
    assert first_page(client, document["id"])["lines"][0]["text"] == "linia 1"


def test_corrector_wrong_answer_keeps_ocr_text(client, calls, model_responses):
    model_responses["/correct"] = lambda request: httpx.Response(200, json={"lines": ["tylko jedna"]})
    document = upload(client, png_bytes()).json()

    job = run_job(client, document["id"], **PIPELINE, postprocess=True)

    assert job["error"] == "Korekta po OCR niedostępna – zapisano tekst prosto z OCR."
    assert first_page(client, document["id"])["lines"][1]["text"] == "linia 2"


def test_corrections_by_a_person_are_not_sent_to_the_corrector(client, calls, corrector):
    document = upload(client, png_bytes()).json()
    run_job(client, document["id"], **PIPELINE)
    page = first_page(client, document["id"])
    edits = [{"id": line["id"], "bbox": line["bbox"], "text": line["text"]} for line in page["lines"]]
    edits[0]["text"] = "moja poprawka"
    client.put(f"/api/documents/{document['id']}/pages/{page['id']}/lines",
               json={"revision": page["revision"], "lines": edits})

    run_job(client, document["id"], action="recognize", ocr_id="ocr", postprocess=True)

    assert len(corrector) == 1 and len(corrector[0]) == 1  # only the line nobody corrected
    texts = [line["text"] for line in first_page(client, document["id"])["lines"]]
    assert texts == ["moja poprawka", "LINIA 1"]  # the fake OCR numbers lines within one request


def test_corrector_status(client, model_responses):
    model_responses["/health"] = lambda request: httpx.Response(200, json={"status": "ok", "loaded": True})

    assert client.get("/api/corrector").json()["available"] is True


def test_corrector_status_when_down(client):
    status = client.get("/api/corrector").json()  # MockTransport answers 404 to everything

    assert status["available"] is False


def test_old_database_gets_the_new_column(tmp_path):
    path = tmp_path / "old.sqlite3"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE lines (id TEXT PRIMARY KEY, page_id TEXT, position INTEGER, x REAL, y REAL,"
                " w REAL, h REAL, text TEXT, original_text TEXT, score REAL, source TEXT, ocr_model TEXT,"
                " corrected INTEGER, stale INTEGER)")
    old.close()

    database = Database(path)
    with database.transaction() as conn:
        columns = [row["name"] for row in conn.execute("PRAGMA table_info(lines)")]
    database.close()

    assert "ocr_text" in columns
