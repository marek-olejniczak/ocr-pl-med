"""Processing stages of a page, as images, for the "Etapy" preview.

Every image is built on request from data the app already stores: the
uploaded file, the prepared page and the page's current lines. Nothing is
saved. The preprocessing is deterministic, so the detector input built here
is the same image the detector received.

Stages, in order:
  original        the page as uploaded, before straightening
  prepared        the page after straightening (everything else works on it)
  detector_input  the prepared page after photometric preprocessing
  boxes           the prepared page with the line boxes drawn on it
  crops           one image per line, as sent to OCR
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import List

from PIL import Image, ImageDraw, ImageOps

from ..errors import Invalid, NotFound
from ..imaging.crops import crop_line
from ..imaging.pdf import render_page
from ..imaging.preprocess import photometric
from .documents import page_image_path

BOX_COLOR = (220, 38, 38)  # red
DELETED = "Dokument został usunięty."


def original_image(data_dir: Path, document: dict, page: dict) -> Image.Image:
    original_path = Path(data_dir) / document["id"] / "original"
    if not original_path.exists():  # the document was deleted a moment ago
        raise NotFound(DELETED)
    content = original_path.read_bytes()

    if document["name"].lower().endswith(".pdf"):
        return render_page(content, page["number"])

    with Image.open(io.BytesIO(content)) as source:
        # the same EXIF rotation as on import, so both stages point the same way
        image = ImageOps.exif_transpose(source)
        return image.convert("RGB")


def prepared_image(data_dir: Path, document: dict, page: dict) -> Image.Image:
    path = page_image_path(data_dir, document["id"], page["id"])
    if not path.exists():  # the document was deleted a moment ago
        raise NotFound(DELETED)
    with Image.open(path) as source:
        return source.convert("RGB")


def detector_input_image(data_dir: Path, document: dict, page: dict, profile: dict,
                         use_photometric: bool = True) -> Image.Image:
    if not profile.get("photometric"):
        raise NotFound("Ten detektor nie używa preprocessingu.")
    if not use_photometric:
        raise NotFound("Przeróbka obrazu wyłączona – detektor dostaje stronę z etapu 2.")
    image = prepared_image(data_dir, document, page)
    try:
        return photometric(image)
    except ValueError:
        # the ink separation fails when the page has no ink at all
        raise Invalid("Na stronie nie znaleziono pisma do wzmocnienia.")


def boxes_image(data_dir: Path, document: dict, page: dict) -> Image.Image:
    image = prepared_image(data_dir, document, page)
    draw = ImageDraw.Draw(image)
    line_width = max(2, page["width"] // 400)

    for line in page["lines"]:
        x, y, w, h = line["bbox"]
        draw.rectangle([x, y, x + w, y + h], outline=BOX_COLOR, width=line_width)

    return image


def line_crop(data_dir: Path, document: dict, page: dict, line_id: str) -> Image.Image:
    for line in page["lines"]:
        if line["id"] == line_id:
            image = prepared_image(data_dir, document, page)
            return crop_line(image, line["bbox"])
    raise NotFound("Linia nie istnieje.")


def crop_list(page: dict) -> List[dict]:
    """The lines of the page in reading order, with their text."""
    items = []
    for line in page["lines"]:
        items.append({"line_id": line["id"], "text": line["text"]})
    return items
