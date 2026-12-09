from __future__ import annotations

import dataclasses
import io

from fastapi.testclient import TestClient
from PIL import Image

from linia.backend.api.app import create_app
from linia.backend.tests.helpers import png_bytes, upload


def test_upload_png_creates_one_page(client):
    response = upload(client, png_bytes(200, 300))

    assert response.status_code == 201
    document = response.json()
    assert len(document["pages"]) == 1
    page = document["pages"][0]
    assert (page["number"], page["width"], page["height"]) == (1, 200, 300)
    assert page["has_pdf_text"] is None
    assert page["lines"] == []
    assert page["revision"] == 0

    image = client.get(f"/api/documents/{document['id']}/pages/{page['id']}/image")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"


def test_documents_persist_across_app_instances(client, settings, catalog, transport):
    document = upload(client, png_bytes()).json()

    with TestClient(create_app(settings, catalog=catalog, transport=transport)) as second:
        listed = second.get("/api/documents").json()

    assert [item["id"] for item in listed] == [document["id"]]
    assert listed[0]["page_count"] == 1


def test_polish_filename_kept(client):
    document = upload(client, png_bytes(), filename="Notatki – żółć.png").json()

    assert document["name"] == "Notatki – żółć.png"
    assert client.get(f"/api/documents/{document['id']}").json()["name"] == "Notatki – żółć.png"


def test_rejects_oversize_file(client):
    response = upload(client, b"0" * (25 * 1024 * 1024 + 1))

    assert response.status_code == 413
    assert response.json()["detail"] == "Maksymalny rozmiar pliku to 25 MB."


def test_rejects_unreadable_file(client, settings):
    response = upload(client, b"not an image")

    assert response.status_code == 422
    assert response.json()["detail"] == "Nie można odczytać obrazu lub PDF."
    assert [path for path in settings.data_dir.iterdir() if path.is_dir()] == []


def test_rejects_tiny_image(client):
    response = upload(client, png_bytes(10, 10))

    assert response.status_code == 422


def test_delete_document(client, settings):
    document = upload(client, png_bytes()).json()

    assert client.delete(f"/api/documents/{document['id']}").status_code == 204
    assert client.get(f"/api/documents/{document['id']}").status_code == 404
    assert not (settings.data_dir / document["id"]).exists()


def test_cross_origin_write_blocked(client):
    response = upload(client, png_bytes(), headers={"Origin": "http://evil.example"})

    assert response.status_code == 403
    assert client.get("/api/documents").json() == []


def test_untrusted_host_rejected(client):
    response = client.get("/api/health", headers={"Host": "evil.example"})

    assert response.status_code == 400


def test_phone_photo_is_turned_upright(client):
    """Phones often store the rotation only in EXIF (orientation 6 = turn 90 degrees clockwise)."""
    buffer = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (300, 200), "white").save(buffer, format="JPEG", exif=exif)

    page = upload(client, buffer.getvalue(), filename="zdjecie.jpg").json()["pages"][0]

    assert (page["width"], page["height"]) == (200, 300)


def test_built_frontend_is_served(tmp_path, settings, catalog, transport):
    frontend = tmp_path / "dist"
    frontend.mkdir()
    (frontend / "index.html").write_text("<html>linia</html>", encoding="utf-8")
    settings = dataclasses.replace(settings, frontend_dir=frontend)

    with TestClient(create_app(settings, catalog=catalog, transport=transport)) as client:
        assert client.get("/").text == "<html>linia</html>"
        assert client.get("/api/health").json() == {"status": "ok"}  # the API still comes first


def test_app_starts_without_built_frontend(client):
    assert client.get("/").status_code == 404
