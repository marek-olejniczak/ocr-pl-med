"""Exporting a document as plain text, layout-preserving text or JSON."""

from __future__ import annotations

import json
from statistics import median

CHECKBOXES = str.maketrans({"☑": "[x]", "☒": "[x]", "☐": "[ ]", "✓": "[x]", "✔": "[x]"})


def plain_text(document: dict) -> str:
    """Lines in reading order; pages separated by an empty line."""
    page_texts = []
    for page in document["pages"]:
        texts = []
        for line in page["lines"]:
            texts.append(line["text"])
        page_texts.append("\n".join(texts))
    return "\n\n".join(page_texts)


def json_export(document: dict) -> str:
    return json.dumps(document, ensure_ascii=False, indent=2)


def layout_text(document: dict) -> str:
    """Monospace text that keeps the page's columns; pages separated by a form feed."""
    page_texts = []
    for page in document["pages"]:
        page_texts.append(layout_page(page))
    return "\n\f\n".join(page_texts)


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
                centre_y = y + (index + 0.5) * row_height
                fragments.append({"y": centre_y, "x": x, "width": width, "height": row_height, "text": text})
    if not fragments:
        return ""

    char_widths = []
    heights = []
    for fragment in fragments:
        char_widths.append(fragment["width"] / len(fragment["text"]))
        heights.append(fragment["height"])
    cell_width = max(page["width"] / 160, median(char_widths))
    row_height = median(heights)
    fragments.sort(key=_top_then_left)

    rows = []  # each row: a list of (x, text)
    anchor = None  # centre y of the fragment that started the current row
    for fragment in fragments:
        starts_new_row = anchor is None or fragment["y"] - anchor > row_height * 0.45
        if starts_new_row:
            empty_rows = 0
            if anchor is not None:
                empty_rows = round((fragment["y"] - anchor) / row_height) - 1
                empty_rows = min(12, max(0, empty_rows))
            for _ in range(empty_rows + 1):
                rows.append([])
            anchor = fragment["y"]
        rows[-1].append((fragment["x"], fragment["text"].translate(CHECKBOXES)))

    rendered = []
    for row in rows:
        row.sort()  # left to right
        output = ""
        for x, text in row:
            column = round(x / cell_width)
            spaces = column - len(output)
            if output:
                spaces = max(1, spaces)  # always at least one space between fragments
            output += " " * max(0, spaces) + text
        rendered.append(output)
    return "\n".join(rendered)


def _top_then_left(fragment: dict):
    return (fragment["y"], fragment["x"])
