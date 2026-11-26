"""Exporting a document as plain text, layout-preserving text or JSON."""

from __future__ import annotations

import json
from statistics import median

CHECKBOXES = str.maketrans({"☑": "[x]", "☒": "[x]", "☐": "[ ]", "✓": "[x]", "✔": "[x]"})


def plain_text(document: dict) -> str:
    """Lines in reading order; pages separated by an empty line."""
    return "\n\n".join("\n".join(line["text"] for line in page["lines"]) for page in document["pages"])


def json_export(document: dict) -> str:
    return json.dumps(document, ensure_ascii=False, indent=2)


def layout_text(document: dict) -> str:
    """Monospace text that keeps the page's columns; pages separated by a form feed."""
    return "\n\f\n".join(layout_page(page) for page in document["pages"])


def layout_page(page: dict) -> str:
    """Place every text fragment on a character grid derived from the page.

    1. Each line (or each row of a multi-row line) becomes a fragment with its
       vertical centre y, left edge x and height.
    2. Cell width = median pixel width of one character (at least page/160),
       row height = median fragment height.
    3. Fragments are grouped into rows: a fragment more than 0.45 row heights
       below the row's anchor starts a new row; big vertical gaps become up
       to 12 empty rows.
    4. Within a row, each fragment starts at column round(x / cell width),
       with at least one space after the previous fragment.
    """
    fragments = []
    for line in page["lines"]:
        x, y, width, height = line["bbox"]
        rows = line["text"].splitlines()
        if not rows:
            continue
        row_height = height / len(rows)
        for index, row in enumerate(rows):
            text = row.strip().expandtabs(4)
            if text:
                fragments.append((y + (index + 0.5) * row_height, x, width, row_height, text))
    if not fragments:
        return ""

    cell_width = max(page["width"] / 160, median(width / len(text) for _, _, width, _, text in fragments))
    row_height = median(height for _, _, _, height, _ in fragments)
    fragments.sort()

    rows = []
    anchor = None
    for y, x, _, _, text in fragments:
        if anchor is None or y - anchor > row_height * 0.45:
            gap = 0 if anchor is None else min(12, max(0, round((y - anchor) / row_height) - 1))
            rows.extend([] for _ in range(gap + 1))
            anchor = y
        rows[-1].append((x, text.translate(CHECKBOXES)))

    rendered = []
    for row in rows:
        output = ""
        for x, text in sorted(row):
            column = round(x / cell_width)
            output += " " * max(1 if output else 0, column - len(output)) + text
        rendered.append(output)
    return "\n".join(rendered)
