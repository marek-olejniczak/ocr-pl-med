"""Application factory: wires settings, database, security and routes.

Run: uvicorn linia.backend.api.app:create_app --factory --port 8787
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import List, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..db import repository
from ..db.database import Database
from ..jobs.runner import JobRunner
from ..errors import Conflict, Invalid, LiniaError, NotFound, QueueFull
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
    models = ModelClient(catalog if catalog is not None else load_catalog(settings),
                         transport, settings.local_model_hosts)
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
        return JSONResponse({"detail": str(error)}, status_code=STATUS_CODES.get(type(error), 400))

    app.include_router(router)
    # Added last, so it runs first: reject requests for unknown host names.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    return app
