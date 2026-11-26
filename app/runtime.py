from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from uuid import uuid4

from PIL import Image

from .pipeline import crop_line
from .store import Conflict, new_line

logger = logging.getLogger(__name__)


def page_action(action, page):
    if action == "auto":
        return "pdf" if page.get("has_pdf_text") else "pipeline"
    return action


def iter_crop_batches(image, lines, max_pixels=8_000_000):
    batch = []
    pixels = 0
    for line in lines:
        left, top, width, height = line["bbox"]
        area = width * height
        if batch and (len(batch) == 16 or pixels + area > max_pixels):
            yield batch
            batch = []
            pixels = 0
        batch.append(crop_line(image, SimpleNamespace(x=left, y=top, w=width, h=height)))
        pixels += area
    if batch:
        yield batch


class JobRunner:
    def __init__(self, store, models):
        self.store = store
        self.models = models
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.futures = {}

    def submit(self, document_id, options):
        if sum(not future.done() for future in self.futures.values()) >= 8:
            raise ValueError("Kolejka jest pelna. Poczekaj na zakonczenie zadania.")
        job = {"id": uuid4().hex, "document_id": document_id, "status": "queued", "stage": "queued",
               "completed": 0, "total": len(options["revisions"]), "page_number": None, "error": None}
        self.store.save("jobs", job)
        self.futures[job["id"]] = self.pool.submit(self.run, job.copy(), options)
        return job

    def wait(self, job_id):
        self.futures[job_id].result(timeout=15)

    def run(self, job, options):
        def progress(**changes):
            job.update(changes)
            self.store.save("jobs", job)

        try:
            document = self.store.get(job["document_id"])
            pages = [page for page in document["pages"] if not options.get("page_ids") or page["id"] in options["page_ids"]]
            progress(status="running")
            for index, initial in enumerate(pages):
                progress(page_number=initial["number"], stage="preparing")
                page = self.store.page(document["id"], initial["id"])
                if page["revision"] != options["revisions"][page["id"]]:
                    raise Conflict("Strona zmienila sie od zlecenia zadania. Ponow przetwarzanie.")
                lines = self.process_page(document["id"], page, options, progress)
                self.store.update_page(document["id"], page["id"], page["revision"],
                                       lambda current: current.update(lines=lines))
                progress(completed=index + 1)
            progress(status="done", stage="done")
        except Exception as error:
            if not isinstance(error, ValueError):
                logger.error("Job %s failed at stage %s (%s)", job["id"], job["stage"], type(error).__name__)
            message = str(error) if isinstance(error, ValueError) else "Operacja nie powiodła się. Sprawdź dostępność i konfigurację modelu."
            progress(status="error", error=message)

    def process_page(self, document_id, page, options, progress):
        action = page_action(options["action"], page)
        base = self.store.root / document_id / page["id"]
        pdf_items = []
        if options["action"] == "auto" and "has_pdf_text" in page:
            progress(stage="reading_pdf")
            pdf_items = json.loads(base.with_suffix(".pdf-text.json").read_text(encoding="utf-8"))
        if action == "pdf":
            return self.sort_lines(pdf_items)

        with Image.open(base.with_suffix(".png")) as source:
            image = source.convert("RGB")
        lines = page["lines"]
        if action in {"detect", "pipeline"}:
            progress(stage="detecting")
            lines = [new_line(line["bbox"], score=line.get("score"), source="auto")
                     for line in self.models.detect(options["detector_id"], image)]
        if action in {"recognize", "pipeline"}:
            progress(stage="recognizing")
            self.recognize_lines(image, lines, options)
        return self.sort_lines(lines + pdf_items) if pdf_items else lines

    @staticmethod
    def sort_lines(lines):
        return sorted(lines, key=lambda line: (line["bbox"][1] + line["bbox"][3] / 2, line["bbox"][0]))

    def recognize_lines(self, image, lines, options):
        selected = [line for line in lines
                    if (not options.get("line_ids") or line["id"] in options["line_ids"])
                    and (not line["corrected"] or options.get("overwrite_corrected"))]
        texts = [text for crops in iter_crop_batches(image, selected)
                 for text in self.models.recognize(options["ocr_id"], crops)]
        for line, text in zip(selected, texts):
            line.update(text=text, original_text=text, corrected=False, stale=False, ocr_model=options["ocr_id"])

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)