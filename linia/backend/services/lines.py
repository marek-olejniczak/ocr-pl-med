"""The line record shared by every layer, and the reading order of lines."""

from __future__ import annotations

from typing import List, Optional
from uuid import uuid4


def new_line(bbox: List[float], text: str = "", score: Optional[float] = None,
             source: str = "manual") -> dict:
    """A new line. Text typed by a person counts as a correction from the start."""
    return {
        "id": uuid4().hex,
        "bbox": [float(value) for value in bbox],
        "text": text,
        "original_text": "",
        "ocr_text": None,
        "score": score,
        "source": source,
        "ocr_model": None,
        "corrected": bool(text),
        "stale": False,
    }


def sort_reading_order(lines: List[dict]) -> List[dict]:
    """Top to bottom by the vertical centre of the box, then left to right."""
    return sorted(lines, key=_reading_position)


def _reading_position(line: dict):
    x, y, width, height = line["bbox"]
    centre_y = y + height / 2
    return (centre_y, x)
