"""Request bodies. Pydantic rejects malformed input with 422 before any code runs."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel


class JobRequest(BaseModel):
    action: Literal["detect", "recognize", "pipeline", "auto"]
    detector_id: Optional[str] = None
    ocr_id: Optional[str] = None
    page_ids: List[str] = []  # empty: whole document
    line_ids: List[str] = []  # empty: all lines of the pages
    overwrite_corrected: bool = False
    replace_existing: bool = False
