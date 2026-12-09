"""Request bodies. Pydantic rejects malformed input with 422 before any code runs."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

MAX_LINES_PER_PAGE = 2000
MAX_TEXT_LENGTH = 10_000


class LineEdit(BaseModel):
    id: Optional[str] = None  # None: a new line drawn by the user
    bbox: List[float]
    text: str = Field(default="", max_length=MAX_TEXT_LENGTH)


class PageEdit(BaseModel):
    revision: int = Field(ge=0)  # the revision this edit is based on
    lines: List[LineEdit] = Field(max_length=MAX_LINES_PER_PAGE)


class RestoreRequest(BaseModel):
    revision: int = Field(ge=0)
    target_revision: int = Field(ge=0)


class JobRequest(BaseModel):
    action: Literal["detect", "recognize", "pipeline", "auto"]
    detector_id: Optional[str] = None
    ocr_id: Optional[str] = None
    page_ids: List[str] = []  # empty: whole document
    line_ids: List[str] = []  # empty: all lines of the pages
    overwrite_corrected: bool = False
    replace_existing: bool = False
    allow_remote: bool = False  # the user confirmed sending images to a remote model
    postprocess: bool = False  # correct the OCR text with the post-OCR corrector
    photometric: bool = True  # False: the detector gets the plain page, without the team's preprocessing
