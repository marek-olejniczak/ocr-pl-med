from __future__ import annotations

import copy
import json
import shutil
import sqlite3
import threading
from pathlib import Path
from uuid import uuid4


class Conflict(ValueError):
    pass


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.connection = sqlite3.connect(self.root / "workbench.sqlite3", check_same_thread=False)
        self.connection.execute("CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        self.connection.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        self.connection.execute("CREATE TABLE IF NOT EXISTS revisions (document_id TEXT, page_id TEXT, revision INTEGER, payload TEXT, PRIMARY KEY (document_id, page_id, revision))")
        self.connection.commit()
        for job in self.list_records("jobs"):
            if job["status"] in {"queued", "running"}:
                job.update(status="error", error="Przetwarzanie przerwane przez restart aplikacji.")
                self.save("jobs", job)

    def list_records(self, table="documents"):
        with self.lock:
            rows = self.connection.execute(f"SELECT payload FROM {table} ORDER BY rowid DESC").fetchall()
            return [json.loads(row[0]) for row in rows]

    def get(self, identity, table="documents"):
        with self.lock:
            row = self.connection.execute(f"SELECT payload FROM {table} WHERE id = ?", (identity,)).fetchone()
            if row is None:
                raise KeyError(identity)
            return json.loads(row[0])

    def save(self, table, record):
        with self.lock, self.connection:
            self.connection.execute(f"INSERT OR REPLACE INTO {table} (id, payload) VALUES (?, ?)",
                                    (record["id"], json.dumps(record, ensure_ascii=False)))

    def page(self, document_id, page_id):
        document = self.get(document_id)
        page = next((page for page in document["pages"] if page["id"] == page_id), None)
        if page is None:
            raise KeyError(page_id)
        return page

    def update_page(self, document_id, page_id, revision, update):
        with self.lock:
            document = self.get(document_id)
            page = next((page for page in document["pages"] if page["id"] == page_id), None)
            if page is None:
                raise KeyError(page_id)
            if page["revision"] != revision:
                raise Conflict("Strona zmienila sie w trakcie operacji. Odswiez dokument i ponow.")
            previous = json.dumps(page, ensure_ascii=False)
            update(page)
            self.connection.execute("INSERT OR REPLACE INTO revisions VALUES (?, ?, ?, ?)",
                                    (document_id, page_id, revision, previous))
            page["revision"] += 1
            self.connection.execute("DELETE FROM revisions WHERE document_id = ? AND page_id = ? AND revision < ?",
                                    (document_id, page_id, page["revision"] - 60))
            self.save("documents", document)
            return copy.deepcopy(page)

    def restore_page(self, document_id, page_id, revision, target_revision):
        with self.lock:
            row = self.connection.execute("SELECT payload FROM revisions WHERE document_id = ? AND page_id = ? AND revision = ?",
                                          (document_id, page_id, target_revision)).fetchone()
            if row is None:
                raise KeyError(target_revision)
            snapshot = json.loads(row[0])
            return self.update_page(document_id, page_id, revision, lambda page: page.update(lines=snapshot["lines"]))

    def delete(self, document_id):
        with self.lock, self.connection:
            self.get(document_id)
            self.connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            self.connection.execute("DELETE FROM revisions WHERE document_id = ?", (document_id,))
            shutil.rmtree(self.root / document_id, ignore_errors=True)

    def close(self):
        self.connection.close()


def new_line(bbox, text="", score=None, source="manual"):
    return {"id": uuid4().hex, "bbox": bbox, "text": text, "original_text": "",
            "score": score, "source": source, "corrected": bool(text), "stale": False}