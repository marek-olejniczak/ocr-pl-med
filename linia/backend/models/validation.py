"""Checks on boxes and scores, whether they come from a model or a person."""

from __future__ import annotations

import math
from typing import List, Optional

from ..errors import Invalid


def _is_number(value) -> bool:
    # bool is a subclass of int in Python, but True is not a coordinate
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_bbox(bbox, width: int, height: int) -> List[float]:
    """[x, y, w, h] inside a width x height page, at least 1 px each way."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise Invalid("Ramka musi zawierać x, y, szerokość i wysokość.")
    if not all(_is_number(value) for value in bbox):
        raise Invalid("Współrzędne ramki muszą być skończonymi liczbami.")
    x, y, w, h = bbox
    if x < 0 or y < 0 or w < 1 or h < 1 or x + w > width or y + h > height:
        raise Invalid("Ramka wykracza poza stronę lub jest pusta.")
    return [float(value) for value in bbox]


def validate_score(score) -> Optional[float]:
    if score is None:
        return None
    if not _is_number(score) or not 0 <= score <= 1:
        raise Invalid("Nieprawidłowa pewność detekcji.")
    return float(score)
