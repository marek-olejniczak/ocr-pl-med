"""What a processing job does to a page.

Actions:
  detect     find line boxes (replaces the page's lines)
  recognize  read the text of existing lines
  pipeline   detect, then recognize
  auto       per page: PDF text if the PDF has a text layer, otherwise pipeline
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List

from PIL import Image

from ..errors import Conflict, Invalid
from ..imaging.crops import crop_batches
from ..models.client import ModelClient
from .lines import new_line, sort_reading_order


def page_action(action: str, page: dict) -> str:
    if action == "auto":
        return "pdf" if page["has_pdf_text"] else "pipeline"
    return action


def plan_job(document: dict, request: dict, models: ModelClient) -> dict:
    """Validate a job request against the document before it is queued.

    The plan remembers each page's revision: if a page changes before the job
    reaches it, the job stops instead of overwriting the newer version.
    """
    wanted = set(request.get("page_ids") or [])
    pages = [page for page in document["pages"] if not wanted or page["id"] in wanted]
    if wanted and len(pages) != len(wanted):
        raise Invalid("Wybrana strona nie istnieje.")

    action = request["action"]
    actions = {page_action(action, page) for page in pages}
    used = []
    if actions & {"detect", "pipeline"}:
        used.append(models.profile(request.get("detector_id"), "detector"))
    if action != "recognize" and not request.get("replace_existing") and any(page["lines"] for page in pages):
        raise Conflict("Przetwarzanie zastąpi istniejące ramki i tekst. Potwierdź operację.")
    if actions & {"recognize", "pipeline"}:
        used.append(models.profile(request.get("ocr_id"), "ocr"))
    for profile in used:
        if models.is_remote(profile) and not request.get("allow_remote"):
            raise Conflict(f"Obraz zostanie wysłany do zdalnego modelu {profile['name']}. Potwierdź operację.")

    line_ids = set(request.get("line_ids") or [])
    # Detection replaces every line of a page, so a selection only makes sense
    # for reading text again.
    if line_ids and action != "recognize":
        raise Invalid("Dla wybranych linii można tylko ponownie rozpoznać tekst.")
    if not line_ids <= {line["id"] for page in pages for line in page["lines"]}:
        raise Invalid("Wybrana linia nie istnieje.")

    return {**request, "page_ids": [page["id"] for page in pages],
            "revisions": {page["id"]: page["revision"] for page in pages}}


def process_page(page: dict, image_path: Path, pdf_items: List[dict], plan: dict,
                 models: ModelClient, on_stage: Callable[[str], None]) -> List[dict]:
    """The page's new list of lines. Nothing is saved here."""
    action = page_action(plan["action"], page)
    if action == "pdf":
        on_stage("reading_pdf")
        return sort_reading_order(pdf_items)

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    lines = [dict(line) for line in page["lines"]]

    if action in {"detect", "pipeline"}:
        on_stage("detecting")
        lines = []
        for found in models.detect(plan["detector_id"], image):
            lines.append(new_line(found["bbox"], score=found["score"], source="auto"))
        lines = sort_reading_order(lines)
    if action in {"recognize", "pipeline"}:
        on_stage("recognizing")
        _recognize(image, lines, plan, models)

    if plan["action"] == "auto" and pdf_items:
        # a scanned PDF page can still have form checkboxes
        return sort_reading_order(lines + pdf_items)
    return lines


def _recognize(image: Image.Image, lines: List[dict], plan: dict, models: ModelClient) -> None:
    """Read text into the selected lines, in place. Corrections made by a person
    are kept unless the user explicitly asked to overwrite them."""
    only = set(plan.get("line_ids") or [])
    selected = [line for line in lines
                if (not only or line["id"] in only)
                and (not line["corrected"] or plan.get("overwrite_corrected"))]
    texts = [text for batch in crop_batches(image, selected)
             for text in models.recognize(plan["ocr_id"], batch)]
    for line, text in zip(selected, texts):
        line.update(text=text, original_text=text, corrected=False, stale=False, ocr_model=plan["ocr_id"])
