"""Extract PDF text and form fields in the rendered page's pixel coordinates."""

import fitz

from .store import new_line

PDF_DPI = 200


def extract_page_items(page: fitz.Page, width: int, height: int) -> tuple[bool, list[dict]]:
    scale = PDF_DPI / 72
    bounds = fitz.Rect(0, 0, width, height)
    rotation = page.rotation_matrix

    def item(rect, text, source):
        box = (fitz.Rect(rect) * scale) & bounds
        if box.is_empty or not box.is_valid:
            return None
        line = new_line([box.x0, box.y0, box.width, box.height], text, source=source)
        line.update(original_text=text, corrected=False)
        return line

    items = []
    # Widget appearance streams may contain font glyphs that look like unrelated text.
    flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
    text_page = fitz.TextPage(page.get_displaylist(annots=False).get_textpage(flags))
    for block in text_page.extractDICT()["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text and (entry := item(line["bbox"], text, "pdf")):
                items.append(entry)
    has_text = any(char.isalnum() for entry in items for char in entry["text"])
    if not has_text:
        items.clear()

    for widget in page.widgets(types=(fitz.PDF_WIDGET_TYPE_CHECKBOX,)):
        state = widget.on_state()
        rect = widget.rect * rotation
        if state is not None and (entry := item(rect, "[x]" if widget.field_value == state else "[ ]", "pdf-checkbox")):
            items.append(entry)
    return has_text, items
