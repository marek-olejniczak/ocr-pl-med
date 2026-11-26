"""Manual editing of a page's lines, and undo/redo.

The frontend always sends the page's complete list of lines together with the
revision it started from. Lines missing from the list are deleted; lines
without an id are new.
"""

from __future__ import annotations

from typing import List

from ..db import repository
from ..db.database import Database
from ..errors import Invalid
from ..models.validation import validate_bbox
from .lines import new_line, sort_reading_order


def apply_page_edit(page: dict, edits: List[dict]) -> List[dict]:
    """The page's new lines after a person's edit. Pure function, no I/O.

    corrected: the text differs from what the model (or PDF) produced.
    stale:     a box that already had text was moved, so the text may no
               longer match the box; it stays stale until the line is re-read.
    """
    previous = {line["id"]: line for line in page["lines"]}
    seen = set()
    result = []
    for edit in edits:
        bbox = validate_bbox(edit["bbox"], page["width"], page["height"])
        line_id = edit.get("id")
        if line_id is None:
            result.append(new_line(bbox, edit["text"]))
            continue
        if line_id not in previous or line_id in seen:
            raise Invalid("Nieznana lub powtórzona linia.")
        seen.add(line_id)
        line = dict(previous[line_id])
        moved = bbox != line["bbox"]
        # Stale only if the box already had text: text typed together with the
        # move was written for the new box.
        had_text = line["text"] != ""
        line.update(bbox=bbox, text=edit["text"],
                    corrected=edit["text"] != line["original_text"],
                    stale=line["stale"] or (moved and had_text))
        result.append(line)
    return sort_reading_order(result)


def save_page_edit(db: Database, document_id: str, page_id: str, revision: int,
                   edits: List[dict]) -> dict:
    with db.transaction() as conn:
        page = repository.get_page(conn, document_id, page_id)
        lines = apply_page_edit(page, edits)
        return repository.replace_page_lines(conn, document_id, page_id, revision, lines)


def restore_page(db: Database, document_id: str, page_id: str, revision: int,
                 target_revision: int) -> dict:
    """Bring back the lines of an earlier (undo) or later (redo) revision.

    The restored state is saved as a new revision, so history only grows and
    an undo can itself be undone.
    """
    with db.transaction() as conn:
        repository.get_page(conn, document_id, page_id)  # 404 for a foreign page id
        lines = repository.get_snapshot(conn, page_id, target_revision)
        return repository.replace_page_lines(conn, document_id, page_id, revision, lines)
