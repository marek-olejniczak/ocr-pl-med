"""Stage images: what the page looks like at each step of processing."""

from __future__ import annotations

import io
import shutil

import fitz
import pytest
from PIL import Image, ImageDraw

from linia.backend.db import repository
from linia.backend.errors import Invalid, NotFound
from linia.backend.imaging.pdf import render_page
from linia.backend.services import documents, editing
from linia.backend.services.stages import (boxes_image, crop_list, detector_input_image, line_crop,
                                           original_image, prepared_image)
from linia.backend.tests.helpers import png_bytes


@pytest.fixture
def data_dir(tmp_path):
    return tmp_path / "data"


def a4_pdf() -> bytes:
    pdf = fitz.open()
    pdf.new_page()  # A4: 595 x 842 points
    content = pdf.tobytes()
    pdf.close()
    return content


def page_with_ink() -> bytes:
    """A white page with a dark stroke; the ink separation needs some ink to find."""
    image = Image.new("RGB", (200, 300), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([20, 40, 180, 60], fill=(30, 30, 120))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def import_file(db, data_dir, name, content):
    document = documents.import_document(db, data_dir, name, content)
    return document, document["pages"][0]


def add_lines(db, document, page, boxes):
    """Save lines with the given boxes and return the updated document and page."""
    edits = []
    for number, bbox in enumerate(boxes):
        edits.append({"bbox": bbox, "text": f"linia {number + 1}"})
    editing.save_page_edit(db, document["id"], page["id"], page["revision"], edits)
    with db.transaction() as conn:
        document = repository.get_document(conn, document["id"])
    return document, document["pages"][0]


def test_original_of_image_has_uploaded_size(db, data_dir):
    document, page = import_file(db, data_dir, "notatki.png", png_bytes(200, 300))

    assert original_image(data_dir, document, page).size == (200, 300)


def test_original_of_pdf_page_is_rendered_at_pdf_dpi(db, data_dir):
    document, page = import_file(db, data_dir, "skan.pdf", a4_pdf())

    assert original_image(data_dir, document, page).size == (1653, 2339)


def test_render_page_out_of_range_raises_not_found():
    with pytest.raises(NotFound):
        render_page(a4_pdf(), 2)


def test_prepared_matches_page_size(db, data_dir):
    document, page = import_file(db, data_dir, "notatki.png", png_bytes(200, 300))

    assert prepared_image(data_dir, document, page).size == (page["width"], page["height"])


def test_detector_input_keeps_page_size(db, data_dir):
    document, page = import_file(db, data_dir, "notatki.png", page_with_ink())

    image = detector_input_image(data_dir, document, page, {"photometric": True})

    assert image.size == (page["width"], page["height"])


def test_detector_input_of_blank_page_is_invalid(db, data_dir):
    document, page = import_file(db, data_dir, "notatki.png", png_bytes(200, 300))

    with pytest.raises(Invalid):
        detector_input_image(data_dir, document, page, {"photometric": True})


def test_detector_input_without_photometric_raises_not_found(db, data_dir):
    document, page = import_file(db, data_dir, "notatki.png", png_bytes(200, 300))

    with pytest.raises(NotFound):
        detector_input_image(data_dir, document, page, {"photometric": False})


def test_boxes_draws_on_page_with_lines(db, data_dir):
    document, page = import_file(db, data_dir, "notatki.png", png_bytes(200, 300))
    document, page = add_lines(db, document, page, [[10, 10, 50, 20]])

    image = boxes_image(data_dir, document, page)

    assert image.size == (page["width"], page["height"])
    assert image.getpixel((10, 15)) != (255, 255, 255)  # the left edge of the box is drawn


def test_boxes_without_lines_is_plain_page(db, data_dir):
    document, page = import_file(db, data_dir, "notatki.png", png_bytes(200, 300))

    boxes = boxes_image(data_dir, document, page)
    plain = prepared_image(data_dir, document, page)

    assert list(boxes.getdata()) == list(plain.getdata())


def test_line_crop_edge_box_is_clipped(db, data_dir):
    document, page = import_file(db, data_dir, "notatki.png", png_bytes(200, 300))
    document, page = add_lines(db, document, page, [[190, 290, 10, 10]])
    line_id = page["lines"][0]["id"]

    crop = line_crop(data_dir, document, page, line_id)

    # 4 px of padding on the left and top, nothing on the right and bottom (page edge)
    assert crop.size == (14, 14)


def test_line_crop_unknown_line_raises_not_found(db, data_dir):
    document, page = import_file(db, data_dir, "notatki.png", png_bytes(200, 300))

    with pytest.raises(NotFound):
        line_crop(data_dir, document, page, "missing")


def test_crop_list_follows_reading_order(db, data_dir):
    document, page = import_file(db, data_dir, "notatki.png", png_bytes(200, 300))
    document, page = add_lines(db, document, page, [[10, 100, 50, 20], [10, 10, 50, 20]])

    items = crop_list(page)

    assert [item["line_id"] for item in items] == [line["id"] for line in page["lines"]]
    assert [item["text"] for item in items] == ["linia 2", "linia 1"]


def test_files_deleted_meanwhile_raise_not_found(db, data_dir):
    """The document can be deleted between the database check and reading its files."""
    document, page = import_file(db, data_dir, "notatki.png", png_bytes(200, 300))
    shutil.rmtree(data_dir / document["id"])

    with pytest.raises(NotFound):
        prepared_image(data_dir, document, page)
    with pytest.raises(NotFound):
        original_image(data_dir, document, page)
