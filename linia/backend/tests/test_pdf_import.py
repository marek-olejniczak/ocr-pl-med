from __future__ import annotations

import fitz

from linia.backend.services.documents import load_pdf_items
from linia.backend.tests.helpers import png_bytes, upload


def pdf_upload(client, content: bytes, filename: str = "skan.pdf"):
    return client.post("/api/documents", files={"file": (filename, content, "application/pdf")})


def text_pdf(pages: int = 2) -> bytes:
    with fitz.open() as pdf:
        for _ in range(pages):
            pdf.new_page(width=72, height=108).insert_text((10, 25), "Formularz", fontsize=9)
        return pdf.tobytes()


def test_pdf_with_text_layer(client, settings):
    response = pdf_upload(client, text_pdf(pages=2))

    assert response.status_code == 201, response.text
    document = response.json()
    assert len(document["pages"]) == 2
    page = document["pages"][0]
    # 72 x 108 pt rendered at 200 DPI
    assert (page["width"], page["height"]) == (200, 300)
    assert page["has_pdf_text"] is True
    assert page["lines"] == []

    items = load_pdf_items(settings.data_dir, document["id"], page["id"])
    assert [item["text"] for item in items] == ["Formularz"]
    item = items[0]
    assert item["source"] == "pdf"
    assert item["original_text"] == "Formularz" and item["corrected"] is False
    x, y, w, h = item["bbox"]
    assert 0 <= x and 0 <= y and x + w <= 200 and y + h <= 300


def test_scanned_pdf_has_no_text(client, settings):
    with fitz.open() as pdf:
        pdf.new_page(width=72, height=108).insert_image(fitz.Rect(0, 0, 72, 108), stream=png_bytes())
        content = pdf.tobytes()

    document = pdf_upload(client, content).json()

    page = document["pages"][0]
    assert page["has_pdf_text"] is False
    assert load_pdf_items(settings.data_dir, document["id"], page["id"]) == []


def test_checkbox_extracted_on_rotated_page(client, settings):
    with fitz.open() as pdf:
        page = pdf.new_page(width=72, height=108)
        page.insert_text((12, 24), "Formularz", fontsize=9)
        widget = fitz.Widget()
        widget.field_name = "zgoda"
        widget.field_type = fitz.PDF_WIDGET_TYPE_CHECKBOX
        widget.rect = fitz.Rect(12, 40, 22, 50)
        page.add_widget(widget)
        widget = next(page.widgets())
        widget.field_value = widget.on_state()
        widget.update()
        page.set_rotation(90)
        content = pdf.tobytes()

    document = pdf_upload(client, content).json()

    page = document["pages"][0]
    items = load_pdf_items(settings.data_dir, document["id"], page["id"])
    assert {(item["text"], item["source"]) for item in items} == {("Formularz", "pdf"), ("[x]", "pdf-checkbox")}
    text = next(item for item in items if item["text"] == "Formularz")
    # after a 90° rotation the text sits near the top right of the rendered page
    assert 220 <= text["bbox"][0] <= 230 and 30 <= text["bbox"][1] <= 35


def test_encrypted_pdf_rejected(client):
    with fitz.open() as pdf:
        pdf.new_page(width=72, height=108)
        content = pdf.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")

    response = pdf_upload(client, content)

    assert response.status_code == 422
    assert response.json()["detail"] == "PDF jest zaszyfrowany, pusty lub ma ponad 100 stron."


def test_image_upload_has_no_pdf_items(client, settings):
    document = upload(client, png_bytes()).json()

    page = document["pages"][0]
    assert load_pdf_items(settings.data_dir, document["id"], page["id"]) == []
