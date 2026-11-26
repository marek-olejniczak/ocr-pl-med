"""Monospace approximation of the edited page geometry."""

from statistics import median

CHECKBOXES = str.maketrans({"☑": "[x]", "☒": "[x]", "☐": "[ ]", "✓": "[x]", "✔": "[x]"})


def layout_page(page: dict) -> str:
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


def layout_text(document: dict) -> str:
    return "\n\f\n".join(layout_page(page) for page in document["pages"])
