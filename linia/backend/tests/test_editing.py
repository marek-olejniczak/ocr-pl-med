from __future__ import annotations

import pytest

from linia.backend.db import repository
from linia.backend.services.lines import new_line
from linia.backend.tests.helpers import png_bytes, upload


@pytest.fixture
def page(client):
    """A 200 x 300 page whose first line was read by OCR ("tekst z OCR") and second is empty."""
    document = upload(client, png_bytes(200, 300)).json()
    read = new_line([10, 20, 120, 25], source="auto")
    read.update(text="tekst z OCR", original_text="tekst z OCR", corrected=False, ocr_model="ocr")
    empty = new_line([10, 70, 120, 25], source="auto")
    page_id = document["pages"][0]["id"]
    with client.app.state.db.transaction() as conn:
        stored = repository.replace_page_lines(conn, document["id"], page_id, 0, [read, empty])
    return {"document_id": document["id"], **stored}


def lines_url(page):
    return f"/api/documents/{page['document_id']}/pages/{page['id']}/lines"


def as_edits(lines):
    return [{"id": line["id"], "bbox": line["bbox"], "text": line["text"]} for line in lines]


def save(client, page, edits, revision=None):
    return client.put(lines_url(page), json={"revision": page["revision"] if revision is None else revision,
                                             "lines": edits})


def test_edit_text_marks_corrected(client, page):
    edits = as_edits(page["lines"])
    edits[0]["text"] = "tekst poprawiony"
    saved = save(client, page, edits).json()

    assert saved["revision"] == 2
    assert saved["lines"][0]["text"] == "tekst poprawiony"
    assert saved["lines"][0]["corrected"] is True
    assert saved["lines"][0]["original_text"] == "tekst z OCR"

    edits[0]["text"] = "tekst z OCR"
    restored = save(client, saved | {"document_id": page["document_id"]}, edits).json()
    assert restored["lines"][0]["corrected"] is False


def test_moving_box_with_text_marks_stale(client, page):
    edits = as_edits(page["lines"])
    edits[0]["bbox"] = [12, 20, 120, 25]
    edits[1]["bbox"] = [12, 70, 120, 25]

    first, second = save(client, page, edits).json()["lines"]

    assert first["stale"] is True
    assert second["stale"] is False


def test_add_and_delete_lines(client, page):
    edits = as_edits(page["lines"])[:1] + [{"bbox": [10, 200, 50, 20], "text": "dopisane"}]

    lines = save(client, page, edits).json()["lines"]

    assert [line["text"] for line in lines] == ["tekst z OCR", "dopisane"]
    added = lines[1]
    assert (added["source"], added["corrected"], added["original_text"]) == ("manual", True, "")


def test_lines_sorted_by_reading_order(client, page):
    edits = list(reversed(as_edits(page["lines"])))

    lines = save(client, page, edits).json()["lines"]

    assert [line["bbox"][1] for line in lines] == [20.0, 70.0]


def test_invalid_bbox_rejected(client, page):
    edits = as_edits(page["lines"])
    edits[0]["bbox"] = [150, 20, 120, 25]  # ends at x = 270 on a 200 px page

    response = save(client, page, edits)

    assert response.status_code == 422
    assert response.json()["detail"] == "Ramka wykracza poza stronę lub jest pusta."
    current = client.get(f"/api/documents/{page['document_id']}").json()["pages"][0]
    assert current["revision"] == page["revision"]


def test_duplicate_line_id_rejected(client, page):
    edits = as_edits(page["lines"])
    edits[1]["id"] = edits[0]["id"]

    response = save(client, page, edits)

    assert response.status_code == 422
    assert response.json()["detail"] == "Nieznana lub powtórzona linia."


def test_unknown_line_id_rejected(client, page):
    edits = as_edits(page["lines"]) + [{"id": "obca", "bbox": [0, 0, 10, 10], "text": ""}]

    assert save(client, page, edits).status_code == 422


def test_stale_revision_conflict(client, page):
    save(client, page, as_edits(page["lines"]))

    response = save(client, page, as_edits(page["lines"]))  # still based on the old revision

    assert response.status_code == 409
    assert "confirm" not in response.json()  # nothing to confirm, the page must be reloaded


def test_undo_redo_via_restore(client, page):
    restore_url = f"/api/documents/{page['document_id']}/pages/{page['id']}/restore"
    edits = as_edits(page["lines"])
    edits[0]["text"] = "druga wersja"
    second = save(client, page, edits).json()  # revision 2

    undone = client.post(restore_url, json={"revision": 2, "target_revision": 1}).json()
    assert undone["revision"] == 3
    assert undone["lines"][0]["text"] == "tekst z OCR"
    assert undone["lines"][0]["corrected"] is False

    redone = client.post(restore_url, json={"revision": 3, "target_revision": 2}).json()
    assert redone["revision"] == 4
    assert redone["lines"] == second["lines"]


def test_restore_missing_snapshot(client, page):
    restore_url = f"/api/documents/{page['document_id']}/pages/{page['id']}/restore"

    response = client.post(restore_url, json={"revision": page["revision"], "target_revision": 99})

    assert response.status_code == 404


def test_too_long_text_rejected(client, page):
    edits = as_edits(page["lines"])
    edits[0]["text"] = "a" * 10_001

    assert save(client, page, edits).status_code == 422


def test_typing_into_moved_empty_box_is_not_stale(client, page):
    edits = as_edits(page["lines"])
    edits[1]["bbox"] = [12, 70, 120, 25]
    edits[1]["text"] = "wpisane do nowej ramki"

    second = save(client, page, edits).json()["lines"][1]

    assert second["stale"] is False
    assert second["corrected"] is True
