"""HTTP endpoints. Each one only parses input, calls a service and returns JSON."""

from __future__ import annotations

import io
from typing import Literal, Optional

import httpx
from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from starlette.concurrency import run_in_threadpool

from ..db import repository
from ..errors import Invalid
from ..services import documents, editing, export, stages
from ..services.processing import plan_job
from .schemas import JobRequest, PageEdit, RestoreRequest

router = APIRouter(prefix="/api")


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/models")
def list_models(request: Request) -> list:
    return request.app.state.models.statuses()


@router.get("/corrector")
def corrector_status(request: Request) -> dict:
    return request.app.state.models.corrector_status()


@router.post("/models/{model_id}/load")
def load_model(request: Request, model_id: str) -> dict:
    try:
        return request.app.state.models.load(model_id)
    except (httpx.HTTPError, ValueError, Invalid) as error:
        raise HTTPException(502, "Nie udało się załadować modelu.") from error


@router.get("/documents")
def list_documents(request: Request) -> list:
    with request.app.state.db.transaction() as conn:
        return repository.list_documents(conn)


@router.post("/documents", status_code=201)
async def upload_document(request: Request, file: UploadFile = File(...)) -> dict:
    content = await file.read(documents.MAX_FILE_BYTES + 1)
    await file.close()
    if len(content) > documents.MAX_FILE_BYTES:
        raise HTTPException(413, "Maksymalny rozmiar pliku to 25 MB.")
    state = request.app.state
    # Rendering and deskewing take seconds; keep them off the event loop.
    return await run_in_threadpool(documents.import_document, state.db, state.settings.data_dir,
                                   file.filename or "dokument", content)


@router.get("/documents/{document_id}")
def get_document(request: Request, document_id: str) -> dict:
    with request.app.state.db.transaction() as conn:
        return repository.get_document(conn, document_id)


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(request: Request, document_id: str) -> Response:
    documents.delete_document(request.app.state.db, request.app.state.settings.data_dir, document_id)
    return Response(status_code=204)


@router.put("/documents/{document_id}/pages/{page_id}/lines")
def save_lines(request: Request, document_id: str, page_id: str, payload: PageEdit) -> dict:
    edits = [line.model_dump() for line in payload.lines]
    return editing.save_page_edit(request.app.state.db, document_id, page_id, payload.revision, edits)


@router.post("/documents/{document_id}/pages/{page_id}/restore")
def restore_page(request: Request, document_id: str, page_id: str, payload: RestoreRequest) -> dict:
    return editing.restore_page(request.app.state.db, document_id, page_id,
                                payload.revision, payload.target_revision)


@router.post("/documents/{document_id}/jobs", status_code=202)
def start_job(request: Request, document_id: str, payload: JobRequest) -> dict:
    state = request.app.state
    with state.db.transaction() as conn:
        document = repository.get_document(conn, document_id)
    plan = plan_job(document, payload.model_dump(), state.models)
    return state.runner.submit(document_id, plan)


@router.get("/documents/{document_id}/jobs")
def list_jobs(request: Request, document_id: str) -> list:
    with request.app.state.db.transaction() as conn:
        return repository.list_jobs(conn, document_id)


@router.get("/jobs/{job_id}")
def get_job(request: Request, job_id: str) -> dict:
    with request.app.state.db.transaction() as conn:
        return repository.get_job(conn, job_id)


EXPORTS = {
    "txt": (export.plain_text, "text/plain; charset=utf-8", "ocr-result.txt"),
    "layout": (export.layout_text, "text/plain; charset=utf-8", "ocr-result-layout.txt"),
    "json": (export.json_export, "application/json", "ocr-result.json"),
}


@router.get("/documents/{document_id}/export")
def export_document(request: Request, document_id: str,
                    format: Literal["txt", "layout", "json"] = "txt") -> Response:
    with request.app.state.db.transaction() as conn:
        document = repository.get_document(conn, document_id)
    render, media_type, filename = EXPORTS[format]
    return Response(render(document).encode("utf-8"), media_type=media_type,
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/documents/{document_id}/pages/{page_id}/image")
def page_image(request: Request, document_id: str, page_id: str) -> FileResponse:
    with request.app.state.db.transaction() as conn:
        repository.get_page(conn, document_id, page_id)  # 404 for unknown ids
    path = documents.page_image_path(request.app.state.settings.data_dir, document_id, page_id)
    return FileResponse(path, media_type="image/png")


# --- stage preview -----------------------------------------------------------

def _load_page(request: Request, document_id: str, page_id: str):
    """The document and one of its pages; 404 if either does not exist."""
    with request.app.state.db.transaction() as conn:
        document = repository.get_document(conn, document_id)
        page = repository.get_page(conn, document_id, page_id)
    return document, page


def _png(image: Image.Image) -> Response:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return Response(buffer.getvalue(), media_type="image/png")


# Declared before stages/{stage}, so that "crops" is not read as a stage name.
@router.get("/documents/{document_id}/pages/{page_id}/stages/crops")
def stage_crops(request: Request, document_id: str, page_id: str) -> list:
    document, page = _load_page(request, document_id, page_id)  # also answers 404 for unknown ids
    return stages.crop_list(page)


@router.get("/documents/{document_id}/pages/{page_id}/stages/{stage}")
async def stage_image(request: Request, document_id: str, page_id: str,
                      stage: Literal["original", "prepared", "detector_input", "boxes"],
                      detector_id: Optional[str] = None, photometric: bool = True) -> Response:
    document, page = _load_page(request, document_id, page_id)
    data_dir = request.app.state.settings.data_dir

    # Rendering and preprocessing take time, so they run in a worker thread
    # (run_in_threadpool) and the server can answer other requests meanwhile.
    if stage == "original":
        image = await run_in_threadpool(stages.original_image, data_dir, document, page)
    elif stage == "prepared":
        image = await run_in_threadpool(stages.prepared_image, data_dir, document, page)
    elif stage == "boxes":
        image = await run_in_threadpool(stages.boxes_image, data_dir, document, page)
    else:
        if detector_id is None:
            raise HTTPException(422, "Wybierz detektor, którego wejście chcesz zobaczyć.")
        profile = request.app.state.models.profile(detector_id, "detector")
        image = await run_in_threadpool(stages.detector_input_image, data_dir, document, page, profile,
                                        photometric)
    return _png(image)


@router.get("/documents/{document_id}/pages/{page_id}/lines/{line_id}/crop")
def line_crop(request: Request, document_id: str, page_id: str, line_id: str) -> Response:
    document, page = _load_page(request, document_id, page_id)
    image = stages.line_crop(request.app.state.settings.data_dir, document, page, line_id)
    return _png(image)
