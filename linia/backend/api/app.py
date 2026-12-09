"""Application factory: wires settings, database, security and routes.

Run: uvicorn linia.backend.api.app:create_app --factory --port 8787
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import List, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..db import repository
from ..db.database import Database
from ..jobs.runner import JobRunner
from ..errors import Conflict, Invalid, LiniaError, NeedsConfirmation, NotFound, QueueFull
from ..models.catalog import load_catalog
from ..models.client import ModelClient
from ..settings import Settings
from .routes import router

STATUS_CODES = {NotFound: 404, Conflict: 409, Invalid: 422, QueueFull: 429}
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def create_app(settings: Optional[Settings] = None, catalog: Optional[List[dict]] = None,
               transport: Optional[httpx.BaseTransport] = None) -> FastAPI:
    settings = settings or Settings.from_env()
    db = Database(settings.data_dir / "linia.sqlite3")
    with db.transaction() as conn:
        repository.interrupt_unfinished_jobs(conn)  # their worker died with the last process
    if catalog is None:
        catalog = load_catalog(settings)
    models = ModelClient(catalog, transport, settings.local_model_hosts, settings.corrector_url)
    runner = JobRunner(db, settings.data_dir, models)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        runner.close()
        models.close()
        db.close()

    app = FastAPI(title="Linia", lifespan=lifespan)
    app.state.settings = settings
    app.state.db = db
    app.state.models = models
    app.state.runner = runner

    @app.middleware("http")
    async def block_foreign_writes(request: Request, call_next):
        """A page from another site must not be able to change data here."""
        origin = request.headers.get("origin")
        if request.method not in SAFE_METHODS and origin and origin not in settings.allowed_origins:
            return JSONResponse({"detail": "Zapis z obcej strony jest zablokowany."}, status_code=403)
        return await call_next(request)

    @app.exception_handler(LiniaError)
    async def domain_error(request: Request, error: LiniaError):
        body = {"detail": str(error)}
        if isinstance(error, NeedsConfirmation):
            body["confirm"] = error.flag
        status = 400
        for error_class, code in STATUS_CODES.items():
            if isinstance(error, error_class):
                status = code
                break
        return JSONResponse(body, status_code=status)

    app.include_router(router)

    # The built frontend (npm run build), served from the same address as the API.
    # Mounted after the API routes, so /api/... always wins.
    if (settings.frontend_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=settings.frontend_dir, html=True), name="frontend")
    # Added last, so it runs first: reject requests for unknown host names.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    return app
