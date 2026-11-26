from __future__ import annotations

import io

from PIL import Image


def png_bytes(width: int = 200, height: int = 300) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def upload(client, content: bytes, filename: str = "notatki.png", **kwargs):
    return client.post("/api/documents", files={"file": (filename, content)}, **kwargs)
