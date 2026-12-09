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

import httpx
from PIL import Image

from ..errors import Invalid, NeedsConfirmation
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
    reaches it, the job skips that page instead of overwriting the newer version.
    """
    # Which pages: the chosen ones, or all of them when none were chosen.
    wanted = set(request.get("page_ids") or [])
    pages = []
    for page in document["pages"]:
        if not wanted or page["id"] in wanted:
            pages.append(page)
    if len(pages) < len(wanted):
        raise Invalid("Wybrana strona nie istnieje.")

    action = request["action"]
    actions = set()  # what really happens to the pages ("auto" becomes "pdf" or "pipeline")
    for page in pages:
        actions.add(page_action(action, page))

    used = []  # model profiles the job will call
    if "detect" in actions or "pipeline" in actions:
        used.append(models.profile(request.get("detector_id"), "detector"))
    if "recognize" in actions or "pipeline" in actions:
        used.append(models.profile(request.get("ocr_id"), "ocr"))

    if action != "recognize" and not request.get("replace_existing"):
        for page in pages:
            if page["lines"]:
                raise NeedsConfirmation("Przetwarzanie zastąpi istniejące ramki i tekst. Potwierdź operację.",
                                        "replace_existing")
    for profile in used:
        if models.is_remote(profile) and not request.get("allow_remote"):
            raise NeedsConfirmation(
                f"Obraz zostanie wysłany do zdalnego modelu {profile['name']}. Potwierdź operację.",
                "allow_remote")

    line_ids = set(request.get("line_ids") or [])
    # Detection replaces every line of a page, so a selection only makes sense
    # for reading text again.
    if line_ids and action != "recognize":
        raise Invalid("Dla wybranych linii można tylko ponownie rozpoznać tekst.")
    known_line_ids = set()
    for page in pages:
        for line in page["lines"]:
            known_line_ids.add(line["id"])
    if not line_ids.issubset(known_line_ids):
        raise Invalid("Wybrana linia nie istnieje.")

    plan = dict(request)
    plan["page_ids"] = []
    plan["revisions"] = {}
    for page in pages:
        plan["page_ids"].append(page["id"])
        plan["revisions"][page["id"]] = page["revision"]
    return plan


CORRECTION_FAILED = "Korekta po OCR niedostępna – zapisano tekst prosto z OCR."


def process_page(page: dict, image_path: Path, pdf_items: List[dict], plan: dict,
                 models: ModelClient, on_stage: Callable[[str], None], notes: List[str]) -> List[dict]:
    """The page's new list of lines. Nothing is saved here.

    `notes` collects messages for the user that do not stop the job
    (e.g. the corrector was not available)."""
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
        for found in models.detect(plan["detector_id"], image, plan.get("photometric", True)):
            lines.append(new_line(found["bbox"], score=found["score"], source="auto"))
        lines = sort_reading_order(lines)
    if action in {"recognize", "pipeline"}:
        on_stage("recognizing")
        _recognize(image, lines, plan, models, notes)

    if plan["action"] == "auto" and pdf_items:
        # a scanned PDF page can still have form checkboxes
        return sort_reading_order(lines + pdf_items)
    return lines


def _recognize(image: Image.Image, lines: List[dict], plan: dict, models: ModelClient,
               notes: List[str]) -> None:
    """Read text into the selected lines, in place. Corrections made by a person
    are kept unless the user explicitly asked to overwrite them."""
    only = set(plan.get("line_ids") or [])
    selected = []
    for line in lines:
        if only and line["id"] not in only:
            continue
        if line["corrected"] and not plan.get("overwrite_corrected"):
            continue
        selected.append(line)

    texts = []
    for batch in crop_batches(image, selected):
        texts.extend(models.recognize(plan["ocr_id"], batch))

    corrected_texts = None
    if plan.get("postprocess") and texts:
        corrected_texts = _correct(texts, models, notes)

    for index, line in enumerate(selected):
        text = texts[index]
        line["ocr_text"] = None
        if corrected_texts is not None:
            line["ocr_text"] = text  # kept so the user can see what OCR read
            text = corrected_texts[index]
        # original_text is what a person's correction is compared with, so it is
        # the text after the corrector: only a person's edit counts as "corrected"
        line.update(text=text, original_text=text, corrected=False, stale=False, ocr_model=plan["ocr_id"])


def _correct(texts: List[str], models: ModelClient, notes: List[str]):
    """The corrector's texts, or None when it failed: then the OCR text stays.
    A failed correction must never stop the OCR result from being saved."""
    try:
        return models.correct_texts(texts)
    except (httpx.HTTPError, ValueError, Invalid):
        if CORRECTION_FAILED not in notes:
            notes.append(CORRECTION_FAILED)
        return None
