"""Processing jobs, run one at a time on a background thread.

Model inference takes seconds per page, so the HTTP request only queues the
job and returns; the frontend then polls GET /api/jobs/{id}. A single worker
is enough for this app and means two jobs never fight over one model service.
The job's state lives in the database, so it is visible from any request.
"""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Dict
from uuid import uuid4

from ..db import repository
from ..db.database import Database
from ..errors import Conflict, LiniaError, NotFound, QueueFull
from ..models.client import ModelClient
from ..services.documents import load_pdf_items, page_image_path
from ..services.processing import process_page

logger = logging.getLogger(__name__)

MAX_ACTIVE_JOBS = 8
GENERIC_ERROR = "Operacja nie powiodła się. Sprawdź dostępność i konfigurację modelu."


class JobRunner:
    def __init__(self, db: Database, data_dir: Path, models: ModelClient):
        self.db = db
        self.data_dir = Path(data_dir)
        self.models = models
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="linia-job")
        self._futures: Dict[str, Future] = {}

    def submit(self, document_id: str, plan: dict) -> dict:
        # forget finished jobs, keep the ones still queued or running
        unfinished = {}
        for job_id, future in self._futures.items():
            if not future.done():
                unfinished[job_id] = future
        self._futures = unfinished
        if len(self._futures) >= MAX_ACTIVE_JOBS:
            raise QueueFull("Kolejka jest pełna. Poczekaj na zakończenie zadania.")
        job = self.create_job(document_id, plan)
        self._futures[job["id"]] = self._executor.submit(self.run, job["id"], plan)
        return job

    def create_job(self, document_id: str, plan: dict) -> dict:
        job = {"id": uuid4().hex, "document_id": document_id, "action": plan["action"],
               "status": "queued", "stage": "queued", "completed": 0,
               "total": len(plan["page_ids"]), "page_number": None, "error": None}
        with self.db.transaction() as conn:
            repository.insert_job(conn, job)
        return job

    def run(self, job_id: str, plan: dict) -> None:
        """Process the planned pages. Never raises: failures end up in the job."""

        def update(**fields) -> None:
            with self.db.transaction() as conn:
                repository.update_job(conn, job_id, **fields)

        try:
            update(status="running")
            with self.db.transaction() as conn:
                document_id = repository.get_job(conn, job_id)["document_id"]
            skipped = []
            notes = []  # messages that do not stop the job
            for index, page_id in enumerate(plan["page_ids"]):
                with self.db.transaction() as conn:
                    page = repository.get_page(conn, document_id, page_id)
                update(page_number=page["number"], stage="preparing")
                if not self._process(document_id, page, plan, update, notes):
                    skipped.append(str(page["number"]))
                update(completed=index + 1)
            # A finished job uses `error` for a note about the pages it left alone.
            if skipped:
                page_list = ", ".join(skipped)
                notes.append(f"Pominięto strony zmienione w trakcie przetwarzania: {page_list}.")
            note = None
            if notes:
                note = " ".join(notes)
            update(status="done", stage="done", error=note)
        except NotFound:
            update(status="error", error="Dokument został usunięty.")
        except LiniaError as error:
            update(status="error", error=str(error))
        except Exception as error:  # noqa: BLE001 - a worker thread must not die silently
            with self.db.transaction() as conn:
                stage = repository.get_job(conn, job_id)["stage"]
            # no document content in logs, only where and what kind of failure
            logger.error("Job %s failed at stage %s: %s", job_id, stage, type(error).__name__)
            update(status="error", error=GENERIC_ERROR)

    def _process(self, document_id: str, page: dict, plan: dict, update, notes: list) -> bool:
        """Process one page. False if a person edited it since the job was planned:
        their edit wins and the page is skipped, the rest of the job goes on."""
        expected = plan["revisions"][page["id"]]
        if page["revision"] != expected:
            return False

        image_path = page_image_path(self.data_dir, document_id, page["id"])
        if not image_path.exists():  # the document was deleted a moment ago
            raise NotFound("Dokument został usunięty.")
        pdf_items = []
        if plan["action"] == "auto":
            pdf_items = load_pdf_items(self.data_dir, document_id, page["id"])

        def report_stage(name: str) -> None:
            update(stage=name)

        lines = process_page(page, image_path, pdf_items, plan, self.models, report_stage, notes)
        try:
            with self.db.transaction() as conn:
                # still checks the revision: an edit during inference wins over the job
                repository.replace_page_lines(conn, document_id, page["id"], expected, lines)
        except Conflict:
            return False
        return True

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
