from __future__ import annotations

import json

import fitz

from linia.backend.tests.helpers import png_bytes, upload
from linia.backend.tests.test_pdf_import import pdf_upload


def write_lines(client, document, page_index, lines):
    page = document["pages"][page_index]
    url = f"/api/documents/{document['id']}/pages/{page['id']}/lines"
    response = client.put(url, json={"revision": page["revision"], "lines": lines})
    assert response.status_code == 200, response.text


def export(client, document, fmt):
    return client.get(f"/api/documents/{document['id']}/export", params={"format": fmt})


def two_page_document(client):
    with fitz.open() as pdf:
        for _ in range(2):
            pdf.new_page(width=72, height=108)
        return pdf_upload(client, pdf.tobytes()).json()


def test_plain_text_export(client):
    document = two_page_document(client)
    write_lines(client, document, 0, [{"bbox": [10, 10, 50, 20], "text": "a"},
                                      {"bbox": [10, 50, 50, 20], "text": "b"}])
    write_lines(client, document, 1, [{"bbox": [10, 10, 50, 20], "text": "c"},
                                      {"bbox": [10, 50, 50, 20], "text": "d"}])

    response = export(client, document, "txt")

    assert response.status_code == 200
    assert response.text == "a\nb\n\nc\nd"
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    assert response.headers["content-disposition"] == 'attachment; filename="ocr-result.txt"'


def test_layout_keeps_columns_and_maps_checkboxes(client):
    document = upload(client, png_bytes()).json()
    write_lines(client, document, 0, [
        {"bbox": [10, 20, 35, 10], "text": "Zgoda"},
        {"bbox": [120, 21, 45, 10], "text": "☑ Tak"},
        {"bbox": [10, 70, 35, 10], "text": "Druk"},
        {"bbox": [120, 70, 45, 10], "text": "☐ Nie"},
    ])

    response = export(client, document, "layout")

    assert response.headers["content-disposition"] == 'attachment; filename="ocr-result-layout.txt"'
    first, *gap, last = response.text.splitlines()
    assert first.lstrip().startswith("Zgoda") and last.lstrip().startswith("Druk")
    assert first.index("[x] Tak") == last.index("[ ] Nie") > 10
    assert gap and all(not row for row in gap)
    assert "☑ Tak" in export(client, document, "txt").text  # plain text keeps the symbols


def test_layout_separates_pages_with_form_feed(client):
    document = two_page_document(client)
    write_lines(client, document, 0, [{"bbox": [10, 10, 50, 20], "text": "jeden"}])
    write_lines(client, document, 1, [{"bbox": [10, 10, 50, 20], "text": "dwa"}])

    first, second = export(client, document, "layout").text.split("\n\f\n")
    assert (first.strip(), second.strip()) == ("jeden", "dwa")


def test_json_export_polish_text(client):
    document = upload(client, png_bytes()).json()
    write_lines(client, document, 0, [{"bbox": [10, 10, 50, 20], "text": "żółć"}])

    response = export(client, document, "json")

    assert response.headers["content-type"] == "application/json"
    assert "żółć".encode("utf-8") in response.content  # not escaped as ż
    exported = json.loads(response.content.decode("utf-8"))
    assert exported["pages"][0]["lines"][0]["text"] == "żółć"
    assert exported["id"] == document["id"]


def test_unknown_format(client):
    document = upload(client, png_bytes()).json()

    assert export(client, document, "docx").status_code == 422


def test_export_missing_document(client):
    assert client.get("/api/documents/nope/export").status_code == 404
