"""Cutting line images out of a page for OCR."""

from __future__ import annotations

from typing import Iterator, List

from PIL import Image

CROP_PADDING = 4  # px around each line, so ascenders and descenders survive


def crop_line(image: Image.Image, bbox: List[float]) -> Image.Image:
    x, y, w, h = bbox
    left = max(0, int(x) - CROP_PADDING)
    top = max(0, int(y) - CROP_PADDING)
    right = min(image.width, int(x + w) + CROP_PADDING)
    bottom = min(image.height, int(y + h) + CROP_PADDING)
    return image.crop((left, top, right, bottom))


def crop_batches(image: Image.Image, lines: List[dict], max_count: int = 16,
                 max_pixels: int = 8_000_000) -> Iterator[List[Image.Image]]:
    """Crops in batches small enough for one request to an OCR service."""
    batch: List[Image.Image] = []
    pixels = 0
    for line in lines:
        area = line["bbox"][2] * line["bbox"][3]
        if batch and (len(batch) == max_count or pixels + area > max_pixels):
            yield batch
            batch, pixels = [], 0
        batch.append(crop_line(image, line["bbox"]))
        pixels += area
    if batch:
        yield batch
