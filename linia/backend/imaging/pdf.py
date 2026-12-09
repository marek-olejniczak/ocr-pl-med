"""PDF pages: rendering, and reading the text layer and checkboxes.

PDF coordinates are points (1/72 inch). Pages are rendered at PDF_DPI, so a
point maps to PDF_DPI / 72 pixels of the page image.
"""

from __future__ import annotations

from typing import Iterator, List, Tuple

import fitz
from PIL import Image

from ..errors import Invalid, NotFound
from ..services.lines import new_line

PDF_DPI = 200


def render_pages(content: bytes) -> Iterator[Tuple[Image.Image, fitz.Page]]:
    """Yield (rendered image, page) for every page of the PDF."""
    from ..services.documents import MAX_PAGE_PIXELS, MAX_PAGES, UNREADABLE

    try:
        pdf = fitz.open(stream=content, filetype="pdf")
    except (fitz.FileDataError, RuntimeError) as error:
        raise Invalid(UNREADABLE) from error
    with pdf:
        if pdf.is_encrypted or not 0 < len(pdf) <= MAX_PAGES:
            raise Invalid("PDF jest zaszyfrowany, pusty lub ma ponad 100 stron.")
        scale = PDF_DPI / 72
        for page in pdf:
            # check the size before rendering, rendering is the expensive part
            if page.rect.width * page.rect.height * scale ** 2 > MAX_PAGE_PIXELS:
                raise Invalid("Strona PDF jest zbyt duża.")
            pixmap = page.get_pixmap(dpi=PDF_DPI, alpha=False, colorspace=fitz.csRGB)
            yield Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples), page


def render_page(content: bytes, number: int) -> Image.Image:
    """Render one page of the PDF. `number` counts from 1, like page numbers in the app."""
    pdf = fitz.open(stream=content, filetype="pdf")
    try:
        if number < 1 or number > len(pdf):
            raise NotFound("Strona nie istnieje.")
        page = pdf[number - 1]
        pixmap = page.get_pixmap(dpi=PDF_DPI, alpha=False, colorspace=fitz.csRGB)
        return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    finally:
        pdf.close()


def extract_page_items(page: fitz.Page, width: int, height: int) -> Tuple[bool, List[dict]]:
    """Text lines and checkboxes of a page, as lines in rendered-pixel coordinates.

    Returns (has_text, items). A page without letters or digits counts as a
    scan: its text items are dropped (stray glyphs) but checkboxes are kept.
    """
    scale = PDF_DPI / 72
    bounds = fitz.Rect(0, 0, width, height)

    def item(rect, text: str, source: str):
        box = (fitz.Rect(rect) * scale) & bounds  # clip to the page
        if box.is_empty or not box.is_valid:
            return None
        line = new_line([box.x0, box.y0, box.width, box.height], text, source=source)
        line.update(original_text=text, corrected=False)
        return line

    items = []
    # Widget appearance streams may contain glyphs that look like unrelated
    # text, so annotations are left out of the text layer.
    flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
    text_page = fitz.TextPage(page.get_displaylist(annots=False).get_textpage(flags))
    for block in text_page.extractDICT()["blocks"]:
        for pdf_line in block.get("lines", []):
            text = "".join(span["text"] for span in pdf_line["spans"]).strip()
            if text and (entry := item(pdf_line["bbox"], text, "pdf")):
                items.append(entry)
    has_text = any(char.isalnum() for entry in items for char in entry["text"])
    if not has_text:
        items.clear()

    # Widget rectangles are in unrotated page space; text above is already rotated.
    for widget in page.widgets(types=(fitz.PDF_WIDGET_TYPE_CHECKBOX,)):
        on_state = widget.on_state()
        if on_state is None:
            continue
        checked = widget.field_value == on_state
        if entry := item(widget.rect * page.rotation_matrix, "[x]" if checked else "[ ]", "pdf-checkbox"):
            items.append(entry)
    return has_text, items
