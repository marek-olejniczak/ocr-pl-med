from __future__ import annotations

from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from linia.backend.api.app import create_app
from linia.backend.db.database import Database
from linia.backend.settings import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", compose_path=tmp_path / "missing-compose.yml",
                    frontend_dir=tmp_path / "no-frontend")  # not the real build in linia/frontend/dist


@pytest.fixture
def model_responses():
    """Tests put handlers here: {"/detect": callable(request) -> httpx.Response}."""
    return {}


@pytest.fixture
def transport(model_responses):
    def respond(request: httpx.Request) -> httpx.Response:
        handler = model_responses.get(request.url.path)
        if handler is None:
            return httpx.Response(404)
        return handler(request)

    return httpx.MockTransport(respond)


@pytest.fixture
def catalog():
    return []


@pytest.fixture
def client(settings, catalog, transport):
    with TestClient(create_app(settings, catalog=catalog, transport=transport)) as test_client:
        yield test_client


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "test.sqlite3")
    yield database
    database.close()


@pytest.fixture
def make_document():
    """Builds a document dict in the shape the repository stores."""

    def build(pages: int = 2, name: str = "notatki.png") -> dict:
        return {
            "id": uuid4().hex,
            "name": name,
            "created_at": "2026-11-26T12:00:00+00:00",
            "pages": [
                {"id": uuid4().hex, "number": number, "width": 200, "height": 300,
                 "revision": 0, "has_pdf_text": None, "lines": []}
                for number in range(1, pages + 1)
            ],
        }

    return build
