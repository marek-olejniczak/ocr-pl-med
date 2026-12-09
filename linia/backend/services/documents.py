"""Importing and deleting documents.

On disk a document is a directory <data_dir>/<document_id>/ holding the
uploaded file (`original`) and one prepared PNG per page.
"""

from __future__ import annotations

import io
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import List
from uuid import uuid4

from PIL import Image, ImageOps, UnidentifiedImageError

from ..db import repository
from ..db.database import Database
from ..errors import Invalid
from ..imaging.preprocess import geometric

MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_PAGES = 100
MAX_PAGE_PIXELS = 30_000_000
MAX_DOCUMENT_PIXELS = 100_000_000
MIN_SIDE = 16

UNREADABLE = "Nie można odczytać obrazu lub PDF."


class PageLimits:
    """Counts pages and pixels while a document is being imported."""

    def __init__(self):
        self.pages = 0
        self.pixels = 0

    def check(self, width: int, height: int) -> None:
        if min(width, height) < MIN_SIDE:
            raise Invalid(f"Obraz musi mieć co najmniej {MIN_SIDE} pikseli szerokości i wysokości.")
        if width * height > MAX_PAGE_PIXELS:
            raise Invalid("Strona jest zbyt duża (maks. 30 mln pikseli).")
        self.pages += 1
        self.pixels += width * height
        if self.pages > MAX_PAGES or self.pixels > MAX_DOCUMENT_PIXELS:
            raise Invalid("Dokument przekracza limit 100 stron / 100 mln pikseli.")


def import_document(db: Database, data_dir: Path, filename: str, content: bytes) -> dict:
    """Prepare and store every page; on any error nothing is left behind."""
    document_id = uuid4().hex
    directory = Path(data_dir) / document_id
    directory.mkdir(parents=True)
    try:
        if Path(filename).suffix.lower() == ".pdf":
            pages = _import_pdf(directory, content, PageLimits())
        else:
            pages = _import_image(directory, content, PageLimits())
        (directory / "original").write_bytes(content)
        document = {
            "id": document_id,
            "name": Path(filename).name or "dokument",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "pages": pages,
        }
        with db.transaction() as conn:
            repository.insert_document(conn, document)
            return repository.get_document(conn, document_id)
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise


def delete_document(db: Database, data_dir: Path, document_id: str) -> None:
    with db.transaction() as conn:
        repository.delete_document(conn, document_id)
    shutil.rmtree(Path(data_dir) / document_id, ignore_errors=True)


def page_image_path(data_dir: Path, document_id: str, page_id: str) -> Path:
    return Path(data_dir) / document_id / f"{page_id}.png"


def load_pdf_items(data_dir: Path, document_id: str, page_id: str) -> List[dict]:
    """Text lines and checkboxes read from the PDF; empty for image uploads."""
    path = Path(data_dir) / document_id / f"{page_id}.pdf-items.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _import_pdf(directory: Path, content: bytes, limits: PageLimits) -> List[dict]:
    from ..imaging.pdf import extract_page_items, render_pages

    pages = []
    for image, pdf_page in render_pages(content):
        limits.check(image.width, image.height)
        has_text, items = extract_page_items(pdf_page, image.width, image.height)
        # Deskewing would move the page away from the PDF's own coordinates.
        prepared = image if items else geometric(image)
        page = _save_page(directory, prepared, number=len(pages) + 1, has_pdf_text=has_text)
        (directory / f"{page['id']}.pdf-items.json").write_text(
            json.dumps(items, ensure_ascii=False), encoding="utf-8")
        pages.append(page)
    return pages


def _import_image(directory: Path, content: bytes, limits: PageLimits) -> List[dict]:
    try:
        with Image.open(io.BytesIO(content)) as source:
            limits.check(source.width, source.height)  # before decoding the pixels
            # Phones often store the rotation only in EXIF; apply it to the pixels.
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise Invalid(UNREADABLE) from error
    return [_save_page(directory, geometric(image), number=1, has_pdf_text=None)]


def _save_page(directory: Path, image: Image.Image, number: int, has_pdf_text) -> dict:
    page_id = uuid4().hex
    image.save(directory / f"{page_id}.png")
    return {"id": page_id, "number": number, "width": image.width, "height": image.height,
            "revision": 0, "has_pdf_text": has_pdf_text, "lines": []}
