from __future__ import annotations

from uuid import uuid4

import pytest

from linia.backend.db.database import Database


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
