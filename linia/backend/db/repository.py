"""All SQL of the application. Functions take an open connection from
`Database.transaction()` and exchange plain dicts in the API's JSON shape."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import List

from ..errors import Conflict, NotFound

MAX_SNAPSHOTS = 60
JOB_FIELDS = ("status", "stage", "completed", "total", "page_number", "error")


# --- documents ---------------------------------------------------------------

def insert_document(conn: sqlite3.Connection, document: dict) -> None:
    """Store a freshly imported document with its (still empty) pages."""
    conn.execute("INSERT INTO documents (id, name, created_at) VALUES (?, ?, ?)",
                 (document["id"], document["name"], document["created_at"]))
    for page in document["pages"]:
        has_pdf_text = None if page["has_pdf_text"] is None else int(page["has_pdf_text"])
        conn.execute(
            "INSERT INTO pages (id, document_id, number, width, height, revision, has_pdf_text)"
            " VALUES (?, ?, ?, ?, ?, 0, ?)",
            (page["id"], document["id"], page["number"], page["width"], page["height"], has_pdf_text))
        _save_snapshot(conn, page["id"], 0, [])


def list_documents(conn: sqlite3.Connection) -> List[dict]:
    rows = conn.execute(
        "SELECT d.id, d.name, d.created_at, COUNT(p.id) AS page_count"
        " FROM documents d LEFT JOIN pages p ON p.document_id = d.id"
        " GROUP BY d.id ORDER BY d.created_at DESC, d.rowid DESC").fetchall()
    return [dict(row) for row in rows]


def get_document(conn: sqlite3.Connection, document_id: str) -> dict:
    row = conn.execute("SELECT id, name, created_at FROM documents WHERE id = ?",
                       (document_id,)).fetchone()
    if row is None:
        raise NotFound("Dokument nie istnieje.")
    pages = conn.execute("SELECT * FROM pages WHERE document_id = ? ORDER BY number",
                         (document_id,)).fetchall()
    document = dict(row)
    document["pages"] = []
    for page in pages:
        document["pages"].append(_page(conn, page))
    return document


def delete_document(conn: sqlite3.Connection, document_id: str) -> None:
    """Pages, lines and snapshots go with it (ON DELETE CASCADE)."""
    if conn.execute("DELETE FROM documents WHERE id = ?", (document_id,)).rowcount == 0:
        raise NotFound("Dokument nie istnieje.")


# --- pages and lines ---------------------------------------------------------

def get_page(conn: sqlite3.Connection, document_id: str, page_id: str) -> dict:
    row = conn.execute("SELECT * FROM pages WHERE id = ? AND document_id = ?",
                       (page_id, document_id)).fetchone()
    if row is None:
        raise NotFound("Strona nie istnieje.")
    return _page(conn, row)


def replace_page_lines(conn: sqlite3.Connection, document_id: str, page_id: str,
                       expected_revision: int, lines: List[dict]) -> dict:
    """Replace all lines of a page and start a new revision.

    `expected_revision` is the revision the caller based its change on. If the
    page changed in the meantime the write is refused, so nobody silently
    overwrites somebody else's work (optimistic concurrency control).
    """
    page = get_page(conn, document_id, page_id)
    if page["revision"] != expected_revision:
        raise Conflict("Strona zmieniła się w trakcie operacji. Odśwież dokument i ponów.")

    conn.execute("DELETE FROM lines WHERE page_id = ?", (page_id,))
    for position, line in enumerate(lines):
        x, y, w, h = line["bbox"]
        conn.execute(
            "INSERT INTO lines (id, page_id, position, x, y, w, h, text, original_text, ocr_text, score,"
            " source, ocr_model, corrected, stale) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (line["id"], page_id, position, x, y, w, h, line["text"], line["original_text"],
             line.get("ocr_text"),  # snapshots saved before this column have no ocr_text
             line["score"], line["source"], line["ocr_model"], int(line["corrected"]), int(line["stale"])))

    revision = expected_revision + 1
    conn.execute("UPDATE pages SET revision = ? WHERE id = ?", (revision, page_id))
    _save_snapshot(conn, page_id, revision, lines)
    conn.execute("DELETE FROM page_snapshots WHERE page_id = ? AND revision <= ?",
                 (page_id, revision - MAX_SNAPSHOTS))
    return get_page(conn, document_id, page_id)


def get_snapshot(conn: sqlite3.Connection, page_id: str, revision: int) -> List[dict]:
    row = conn.execute("SELECT lines_json FROM page_snapshots WHERE page_id = ? AND revision = ?",
                       (page_id, revision)).fetchone()
    if row is None:
        raise NotFound("Ta wersja strony nie jest już dostępna.")
    return json.loads(row["lines_json"])


def _save_snapshot(conn: sqlite3.Connection, page_id: str, revision: int, lines: List[dict]) -> None:
    conn.execute("INSERT INTO page_snapshots (page_id, revision, lines_json) VALUES (?, ?, ?)",
                 (page_id, revision, json.dumps(lines, ensure_ascii=False)))


def _page(conn: sqlite3.Connection, row: sqlite3.Row) -> dict:
    lines = conn.execute("SELECT * FROM lines WHERE page_id = ? ORDER BY position",
                         (row["id"],)).fetchall()
    return {
        "id": row["id"],
        "number": row["number"],
        "width": row["width"],
        "height": row["height"],
        "revision": row["revision"],
        "has_pdf_text": None if row["has_pdf_text"] is None else bool(row["has_pdf_text"]),
        "lines": [_line(line) for line in lines],
    }


def _line(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "bbox": [row["x"], row["y"], row["w"], row["h"]],
        "text": row["text"],
        "original_text": row["original_text"],
        "ocr_text": row["ocr_text"],
        "score": row["score"],
        "source": row["source"],
        "ocr_model": row["ocr_model"],
        "corrected": bool(row["corrected"]),
        "stale": bool(row["stale"]),
    }


# --- jobs --------------------------------------------------------------------

def insert_job(conn: sqlite3.Connection, job: dict) -> None:
    created_at = job.get("created_at") or datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO jobs (id, document_id, action, status, stage, completed, total,"
        " page_number, error, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (job["id"], job["document_id"], job["action"], job["status"], job["stage"],
         job["completed"], job["total"], job["page_number"], job["error"], created_at))


def get_job(conn: sqlite3.Connection, job_id: str) -> dict:
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if row is None:
        raise NotFound("Zadanie nie istnieje.")
    return _job(row)


def update_job(conn: sqlite3.Connection, job_id: str, **fields) -> None:
    unknown = set(fields) - set(JOB_FIELDS)
    if unknown:  # column names cannot be SQL parameters, so only known ones pass
        raise ValueError(f"Unknown job fields: {sorted(unknown)}")
    assignments = ", ".join(f"{name} = ?" for name in fields)
    conn.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", (*fields.values(), job_id))


def list_jobs(conn: sqlite3.Connection, document_id: str, limit: int = 20) -> List[dict]:
    rows = conn.execute("SELECT * FROM jobs WHERE document_id = ? ORDER BY created_at DESC, rowid DESC"
                        " LIMIT ?", (document_id, limit)).fetchall()
    return [_job(row) for row in rows]


def interrupt_unfinished_jobs(conn: sqlite3.Connection) -> int:
    """After a restart no worker is running them any more."""
    return conn.execute(
        "UPDATE jobs SET status = 'error', error = ? WHERE status IN ('queued', 'running')",
        ("Przetwarzanie przerwane przez restart aplikacji.",)).rowcount


def _job(row: sqlite3.Row) -> dict:
    job = dict(row)
    job.pop("created_at")
    return job
