from __future__ import annotations

import io
import json
import os
import shutil
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import urlparse
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .model_services import ModelServices, load_catalog, validate_bbox
from .pdf_text import PDF_DPI, extract_page_items
from .runtime import JobRunner, page_action
from .store import Conflict, Store, new_line
from .text_export import layout_text


class LineEdit(BaseModel):
    id: Optional[str] = None
    bbox: list[float]
    text: str = Field(default="", max_length=10000)


class PageEdit(BaseModel):
    revision: int = Field(ge=0)
    lines: list[LineEdit] = Field(max_length=2000)


class JobRequest(BaseModel):
    action: Literal["detect", "recognize", "pipeline", "auto"]
    detector_id: Optional[str] = None
    ocr_id: Optional[str] = None
    page_ids: list[str] = Field(default_factory=list)
    line_ids: list[str] = Field(default_factory=list)
    overwrite_corrected: bool = False
    replace_existing: bool = False


class RestoreRequest(BaseModel):
    revision: int = Field(ge=0)
    target_revision: int = Field(ge=0)


def import_document(store, name, content):
    from .preprocess import geometric

    identity = uuid4().hex
    directory = store.root / identity
    directory.mkdir()
    pages = []
    total_pixels = 0

    def add_page(image, pdf_page=None):
        nonlocal total_pixels
        total_pixels += image.width * image.height
        if min(image.size) < 16:
            raise ValueError("Obraz musi miec co najmniej 16 pikseli szerokosci i wysokosci.")
        if len(pages) >= 100 or image.width * image.height > 30_000_000 or total_pixels > 100_000_000:
            raise ValueError("Dokument przekracza limit 100 stron / 100 mln pikseli.")
        page_id = uuid4().hex
        metadata = {}
        items = []
        if pdf_page is not None:
            has_text, items = extract_page_items(pdf_page, image.width, image.height)
            metadata["has_pdf_text"] = has_text
            (directory / f"{page_id}.pdf-text.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        # Deskewing would invalidate the native PDF coordinates.
        prepared = image if items else geometric(image.convert("RGB"))
        prepared.save(directory / f"{page_id}.png")
        pages.append({"id": page_id, "number": len(pages) + 1, "width": prepared.width,
                      "height": prepared.height, "revision": 0, "lines": [], **metadata})

    try:
        if Path(name).suffix.lower() == ".pdf":
            import fitz
            with fitz.open(stream=content, filetype="pdf") as pdf:
                if pdf.is_encrypted or not 0 < len(pdf) <= 100:
                    raise ValueError("PDF jest zaszyfrowany, pusty lub ma ponad 100 stron.")
                for page in pdf:
                    if page.rect.width * page.rect.height * (PDF_DPI / 72) ** 2 > 30_000_000:
                        raise ValueError("Strona PDF jest zbyt duza.")
                    pix = page.get_pixmap(dpi=PDF_DPI, alpha=False, colorspace=fitz.csRGB)
                    add_page(Image.frombytes("RGB", (pix.width, pix.height), pix.samples), page)
        else:
            with Image.open(io.BytesIO(content)) as image:
                add_page(image)
        (directory / "original").write_bytes(content)
        document = {"id": identity, "name": Path(name).name, "created_at": datetime.now(timezone.utc).isoformat(), "pages": pages}
        store.save("documents", document)
        return document
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise


def create_app(data_dir=None, catalog=None, transport=None):
    store = Store(data_dir or os.environ.get("OCR_DATA_DIR", Path(__file__).with_name("data")))
    models = ModelServices(catalog if catalog is not None else load_catalog(), transport)
    runner = JobRunner(store, models)

    @asynccontextmanager
    async def lifespan(application):
        yield
        runner.close()
        models.client.close()
        store.close()

    application = FastAPI(title="OCR Workbench", lifespan=lifespan)
    application.state.store = store
    application.state.models = models
    application.state.runner = runner

    @application.middleware("http")
    async def same_origin(request, call_next):
        origin = request.headers.get("origin")
        allowed = os.environ.get("OCR_ALLOWED_ORIGINS", "http://127.0.0.1:8787,http://localhost:8787,http://127.0.0.1:5173,http://localhost:5173,http://testserver").split(",")
        if request.method not in {"GET", "HEAD", "OPTIONS"} and origin:
            if origin not in allowed:
                from fastapi.responses import JSONResponse
                return JSONResponse({"detail": "Zapis z obcej strony jest zablokowany."}, status_code=403)
        return await call_next(request)

    @application.exception_handler(KeyError)
    async def missing(request, error):
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": "Dokument, strona lub zadanie nie istnieje."}, status_code=404)

    @application.exception_handler(Conflict)
    async def conflict(request, error):
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": str(error)}, status_code=409)

    @application.exception_handler(ValueError)
    async def invalid(request, error):
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": str(error)}, status_code=422)

    @application.get("/api/health")
    def health():
        return {"status": "ok"}

    @application.get("/api/models")
    def model_status():
        return models.statuses()

    @application.get("/api/documents")
    def documents():
        return [{"id": doc["id"], "name": doc["name"], "created_at": doc["created_at"],
                 "page_count": len(doc["pages"])} for doc in store.list_records()]

    @application.post("/api/documents", status_code=201)
    async def upload(file: UploadFile = File(...)):
        content = await file.read(25 * 1024 * 1024 + 1)
        await file.close()
        if len(content) > 25 * 1024 * 1024:
            raise HTTPException(413, "Maksymalny rozmiar pliku to 25 MB.")
        try:
            return await run_in_threadpool(import_document, store, file.filename or "dokument", content)
        except (UnidentifiedImageError, OSError, RuntimeError) as error:
            raise HTTPException(422, "Nie mozna odczytac obrazu lub PDF.") from error

    @application.get("/api/documents/{document_id}")
    def document(document_id: str):
        return store.get(document_id)

    @application.delete("/api/documents/{document_id}", status_code=204)
    def delete(document_id: str):
        store.delete(document_id)

    @application.get("/api/documents/{document_id}/pages/{page_id}/image")
    def page_image(document_id: str, page_id: str):
        store.page(document_id, page_id)
        return FileResponse(store.root / document_id / f"{page_id}.png", media_type="image/png")

    @application.put("/api/documents/{document_id}/pages/{page_id}/lines")
    def edit_lines(document_id: str, page_id: str, payload: PageEdit):
        def edit(page):
            previous = {line["id"]: line for line in page["lines"]}
            updated = []
            seen = set()
            for item in payload.lines:
                bbox = validate_bbox(item.bbox, page["width"], page["height"])
                if item.id:
                    if item.id not in previous or item.id in seen:
                        raise ValueError("Nieznana lub powtorzona linia.")
                    seen.add(item.id)
                    line = previous[item.id].copy()
                    moved = bbox != line["bbox"]
                    line.update(bbox=bbox, text=item.text,
                                corrected=item.text != line["original_text"],
                                stale=line["stale"] or (moved and bool(line["text"])))
                else:
                    line = new_line(bbox, item.text)
                updated.append(line)
            page["lines"] = sorted(updated, key=lambda line: line["bbox"][1] + line["bbox"][3] / 2)
        return store.update_page(document_id, page_id, payload.revision, edit)

    @application.post("/api/documents/{document_id}/pages/{page_id}/restore")
    def restore(document_id: str, page_id: str, payload: RestoreRequest):
        return store.restore_page(document_id, page_id, payload.revision, payload.target_revision)

    @application.post("/api/documents/{document_id}/jobs", status_code=202)
    def start_job(document_id: str, payload: JobRequest):
        document = store.get(document_id)
        pages = [page for page in document["pages"] if not payload.page_ids or page["id"] in payload.page_ids]
        if payload.page_ids and len(pages) != len(set(payload.page_ids)):
            raise ValueError("Wybrana strona nie istnieje.")
        actions = {page_action(payload.action, page) for page in pages}
        if actions & {"detect", "pipeline"}:
            models.profile(payload.detector_id, "detector")
        if payload.action != "recognize" and not payload.replace_existing and any(page["lines"] for page in pages):
            raise Conflict("Przetwarzanie zastąpi istniejące ramki i tekst. Potwierdź operację.")
        if actions & {"recognize", "pipeline"}:
            models.profile(payload.ocr_id, "ocr")
        if payload.action == "auto" and payload.line_ids:
            raise ValueError("Automatyczne przetwarzanie działa na całych stronach.")
        if payload.line_ids and not set(payload.line_ids) <= {line["id"] for page in pages for line in page["lines"]}:
            raise ValueError("Wybrana linia nie istnieje.")
        options = payload.model_dump()
        options["revisions"] = {page["id"]: page["revision"] for page in pages}
        return runner.submit(document_id, options)

    @application.get("/api/jobs/{job_id}")
    def job(job_id: str):
        return store.get(job_id, "jobs")

    @application.get("/api/documents/{document_id}/export")
    def export(document_id: str, format: Literal["txt", "json", "layout"] = "txt"):
        document = store.get(document_id)
        if format == "json":
            content = json.dumps(document, ensure_ascii=False, indent=2)
        elif format == "layout":
            content = layout_text(document)
        else:
            content = "\n\n".join("\n".join(line["text"] for line in page["lines"]) for page in document["pages"])
        filename = "ocr-result-layout.txt" if format == "layout" else f"ocr-result.{format}"
        return Response(content, media_type="application/json" if format == "json" else "text/plain",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    frontend = Path(__file__).parent / "frontend" / "dist"
    if frontend.exists():
        application.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
    application.add_middleware(TrustedHostMiddleware, allowed_hosts=os.environ.get(
        "OCR_ALLOWED_HOSTS", "127.0.0.1,localhost,[::1],testserver").split(","))
    return application