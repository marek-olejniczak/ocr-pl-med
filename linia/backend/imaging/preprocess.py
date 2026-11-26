"""Image preprocessing, both PIL -> PIL. The algorithms live in the team's
`ocr-app/preprocessing.py`; this module only adapts them.

- geometric (deskew) is GLOBAL: its output is the page image used for
  display, detection and OCR crops.
- photometric (CLAHE, grid removal, ink separation) is for the DETECTOR INPUT
  only. The detector was trained mostly on black ink, so blue handwriting
  needs it. It never changes geometry, so boxes found on its output are valid
  on the page image.
"""

from __future__ import annotations

import sys

from PIL import Image

from ..settings import REPO_DIR

# preprocessing.py is a top-level module of the repo, not a package.
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

# keep in sync with line_benchmark/data_prep/preprocess_dataset.py
PHOTOMETRIC_CONFIG = {"deskew": False, "border_px": 0, "alpha_crop": False}


def geometric(image: Image.Image) -> Image.Image:
    """Deskew the page; the canvas keeps its size."""
    from preprocessing import DocumentPreprocessor

    return _to_pil(DocumentPreprocessor().geometric(_to_bgr(image)))


def photometric(image: Image.Image) -> Image.Image:
    """Pixel-value operations only; result has exactly the input size."""
    from preprocessing import DocumentPreprocessor

    result = _to_pil(DocumentPreprocessor(PHOTOMETRIC_CONFIG).photometric(_to_bgr(image)))
    if result.size != image.size:
        raise RuntimeError(f"photometric stage changed geometry: {image.size} -> {result.size}")
    return result


def _to_bgr(image: Image.Image):
    import cv2
    import numpy as np

    return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def _to_pil(bgr) -> Image.Image:
    import cv2

    if bgr.ndim == 3:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(bgr).convert("RGB")
