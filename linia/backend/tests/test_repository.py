from __future__ import annotations

import pytest

from linia.backend.db import repository
from linia.backend.errors import Conflict, NotFound
from linia.backend.services.lines import new_line


def two_lines():
    first = new_line([10.0, 20.0, 100.0, 25.0], "pierwsza", score=0.9, source="auto")
    second = new_line([10.0, 70.0, 100.0, 25.0], "druga")
    return [first, second]


def test_document_roundtrip(db, make_document):
    document = make_document(pages=2)
    with db.transaction() as conn:
        repository.insert_document(conn, document)
        stored = repository.get_document(conn, document["id"])
        summaries = repository.list_documents(conn)

    assert stored == document
    assert summaries[0] == {"id": document["id"], "name": document["name"],
                            "created_at": document["created_at"], "page_count": 2}


def test_missing_document_raises_not_found(db):
    with db.transaction() as conn, pytest.raises(NotFound):
        repository.get_document(conn, "x")


def test_replace_lines_bumps_revision_and_keeps_order(db, make_document):
    document = make_document(pages=1)
    page_id = document["pages"][0]["id"]
    lines = two_lines()
    with db.transaction() as conn:
        repository.insert_document(conn, document)
        page = repository.replace_page_lines(conn, document["id"], page_id, 0, lines)

    assert page["revision"] == 1
    assert page["lines"] == lines
    assert page["lines"][0]["bbox"] == [10.0, 20.0, 100.0, 25.0]
    assert page["lines"][1]["corrected"] is True


def test_replace_lines_with_stale_revision_conflicts(db, make_document):
    document = make_document(pages=1)
    page_id = document["pages"][0]["id"]
    lines = two_lines()
    with db.transaction() as conn:
        repository.insert_document(conn, document)
        repository.replace_page_lines(conn, document["id"], page_id, 0, lines)

    with pytest.raises(Conflict):
        with db.transaction() as conn:
            repository.replace_page_lines(conn, document["id"], page_id, 0, [])

    with db.transaction() as conn:
        assert repository.get_page(conn, document["id"], page_id)["lines"] == lines


def test_snapshots_capped_at_60(db, make_document):
    document = make_document(pages=1)
    page_id = document["pages"][0]["id"]
    with db.transaction() as conn:
        repository.insert_document(conn, document)
        for revision in range(65):
            lines = [new_line([0.0, 0.0, 10.0, 10.0], f"wersja {revision + 1}")]
            repository.replace_page_lines(conn, document["id"], page_id, revision, lines)

        with pytest.raises(NotFound):
            repository.get_snapshot(conn, page_id, 5)
        assert repository.get_snapshot(conn, page_id, 65) == lines


def test_delete_cascades(db, make_document):
    document = make_document(pages=1)
    page_id = document["pages"][0]["id"]
    with db.transaction() as conn:
        repository.insert_document(conn, document)
        repository.replace_page_lines(conn, document["id"], page_id, 0, two_lines())
        repository.delete_document(conn, document["id"])

        for table in ("pages", "lines", "page_snapshots"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
        with pytest.raises(NotFound):
            repository.delete_document(conn, document["id"])


def job(document_id, status):
    return {"id": f"job-{status}", "document_id": document_id, "action": "pipeline",
            "status": status, "stage": "queued", "completed": 0, "total": 1,
            "page_number": None, "error": None}


def test_interrupt_unfinished_jobs(db):
    with db.transaction() as conn:
        for status in ("queued", "running", "done"):
            repository.insert_job(conn, job("doc", status))
        interrupted = repository.interrupt_unfinished_jobs(conn)

        assert interrupted == 2
        for status in ("queued", "running"):
            stored = repository.get_job(conn, f"job-{status}")
            assert stored["status"] == "error"
            assert stored["error"] == "Przetwarzanie przerwane przez restart aplikacji."
        assert repository.get_job(conn, "job-done")["status"] == "done"
