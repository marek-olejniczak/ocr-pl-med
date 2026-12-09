"""HTTP client for the model services (detectors and OCR).

Status of a model:
  offline   the service does not answer /health
  unloaded  the service answers, but the model is not confirmed to be loaded
  loading   a /load request is in progress
  ready     loaded (detectors: /ready says so; OCR: our last /load succeeded)
  error     the last call failed; the next use loads the model again

A service answering /health only proves the process is alive, not that the
model is in memory, which is why "unloaded" is the default.
"""

from __future__ import annotations

import base64
import io
import threading
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterator, List, Optional, Set
from urllib.parse import urlparse

import httpx
from PIL import Image

from ..errors import Invalid, NotFound
from .validation import validate_bbox, validate_score

MAX_LINES = 2000
OCR_BATCH = 16


class ModelClient:
    def __init__(self, catalog: List[dict], transport: Optional[httpx.BaseTransport] = None,
                 local_hosts: Optional[Set[str]] = None, corrector_url: str = ""):
        self.catalog: Dict[str, dict] = {profile["id"]: profile for profile in catalog}
        self.local_hosts = local_hosts or {"localhost", "127.0.0.1", "::1"}
        self.corrector_url = corrector_url.rstrip("/")
        # trust_env=False: never send page images through a system proxy
        self.http = httpx.Client(timeout=300, transport=transport, trust_env=False)
        self._states: Dict[str, str] = {}
        # one lock per model: a second caller waits for the load in progress
        self._load_locks = {model_id: threading.Lock() for model_id in self.catalog}

    # --- catalog -------------------------------------------------------------

    def profile(self, model_id: Optional[str], kind: str) -> dict:
        profile = self.catalog.get(model_id or "")
        if profile is None or profile["kind"] != kind:
            raise Invalid("Wybierz prawidłowy model detekcji / OCR.")
        return profile

    def is_remote(self, profile: dict) -> bool:
        """True when the service runs on another machine, so page images leave this one."""
        return urlparse(profile["url"]).hostname not in self.local_hosts

    def state(self, model_id: str) -> str:
        return self._states.get(model_id, "unloaded")

    # --- status --------------------------------------------------------------

    def status(self, model_id: str) -> dict:
        profile = self._get(model_id)
        state = self.state(model_id)
        message = "Serwer odpowiada; gotowość modelu niepotwierdzona."
        try:
            self._call(profile, "GET", "/health", timeout=1)
            if profile["kind"] == "detector" and state != "loading":
                # /ready answers 503 while the model is not loaded: that is
                # "unloaded", not "offline", so no raise_for_status here
                response = self.http.get(profile["url"].rstrip("/") + "/ready", timeout=1)
                ready = response.json()
                if isinstance(ready, dict) and ready.get("ready") is True:
                    state = "ready"
                else:
                    state = "unloaded"
        except (httpx.HTTPError, ValueError):
            state = "offline"
            message = "Usługa niedostępna. Uruchom odpowiedni kontener."
            self._states.pop(model_id, None)
        if state == "ready":
            message = "Model gotowy."
        return {
            "id": profile["id"], "name": profile["name"], "kind": profile["kind"], "url": profile["url"],
            "status": state, "message": message,
            "remote": self.is_remote(profile),
            # the detector gets the team's preprocessing (the user can switch it off)
            "photometric": bool(profile.get("photometric")),
        }

    def statuses(self) -> List[dict]:
        """All models at once; each check waits up to 1 s, so run them in parallel."""
        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(self.status, self.catalog))

    # --- actions -------------------------------------------------------------

    def load(self, model_id: str) -> dict:
        self._ensure_loaded(self._get(model_id))
        return self.status(model_id)

    def detect(self, model_id: str, image: Image.Image, photometric: bool = True) -> List[dict]:
        """Line boxes on the page: [{"bbox": [x, y, w, h], "score": float}], in the service's order.
        photometric=False skips the preprocessing even if the model's profile asks for it."""
        profile = self.profile(model_id, "detector")
        self._ensure_loaded(profile)
        with self._marking_errors(model_id):
            source = image
            if profile.get("photometric") and photometric:
                from ..imaging.preprocess import photometric
                source = photometric(image)
            result = self._call(profile, "POST", "/detect", json={
                "image_base64": _encode(source), "options": profile.get("options", {})})
            raw = None
            if isinstance(result, dict):
                raw = result.get("lines")
            if not isinstance(raw, list) or len(raw) > MAX_LINES:
                raise Invalid("Nieprawidłowa liczba wykrytych linii.")
            lines = []
            for found in raw:
                bbox = validate_bbox(found.get("bbox"), image.width, image.height)
                score = validate_score(found.get("score"))
                lines.append({"bbox": bbox, "score": score})
        return lines

    def recognize(self, model_id: str, crops: List[Image.Image]) -> List[str]:
        """One text per crop, in the same order."""
        profile = self.profile(model_id, "ocr")
        self._ensure_loaded(profile)
        texts: List[str] = []
        with self._marking_errors(model_id):
            for start in range(0, len(crops), OCR_BATCH):
                batch = crops[start:start + OCR_BATCH]
                result = self._call(profile, "POST", "/predict_batch", json={
                    "images_base64": [_encode(crop) for crop in batch],
                    "options": profile.get("options", {})})
                returned = None
                if isinstance(result, dict):
                    returned = result.get("texts")
                if not isinstance(returned, list) or len(returned) != len(batch):
                    raise Invalid("OCR zwrócił inną liczbę tekstów niż wysłanych linii.")
                for text in returned:
                    if not isinstance(text, str):
                        raise Invalid("OCR zwrócił inną liczbę tekstów niż wysłanych linii.")
                texts.extend(returned)
        return texts

    # --- correction after OCR ----------------------------------------------------
    # Marek's ocr-postprocess service (`ocr-postprocess serve`). It only sees
    # text: it swaps a word missing from the dictionary for a dictionary word
    # when its model of Surya's typical mistakes clearly points to it.

    def corrector_status(self) -> dict:
        if not self.corrector_url:
            return {"available": False, "message": "Korektor nie jest skonfigurowany."}
        try:
            response = self.http.get(self.corrector_url + "/health", timeout=1)
            response.raise_for_status()
        except httpx.HTTPError:
            return {"available": False,
                    "message": "Korektor niedostępny – usługa korekty nie odpowiada."}
        return {"available": True, "message": "Korektor gotowy."}

    def correct_texts(self, texts: List[str]) -> List[str]:
        """Corrected texts, one per input text, in the same order.
        Raises httpx.HTTPError or Invalid when the corrector fails."""
        if not self.corrector_url:
            raise Invalid("Korektor nie jest skonfigurowany.")
        # the whole page in one request: the corrector is fast only in batches
        response = self.http.post(self.corrector_url + "/correct", json={"lines": texts, "detailed": False})
        response.raise_for_status()
        result = response.json()
        corrected = None
        if isinstance(result, dict):
            corrected = result.get("lines")
        if not isinstance(corrected, list) or len(corrected) != len(texts):
            raise Invalid("Korektor zwrócił inną liczbę linii niż dostał.")
        for text in corrected:
            if not isinstance(text, str):
                raise Invalid("Korektor zwrócił nieprawidłowy tekst.")
        return corrected

    def close(self) -> None:
        self.http.close()

    # --- internals -----------------------------------------------------------

    def _get(self, model_id: str) -> dict:
        if model_id not in self.catalog:
            raise NotFound("Model nie istnieje.")
        return self.catalog[model_id]

    def _ensure_loaded(self, profile: dict) -> None:
        model_id = profile["id"]
        with self._load_locks[model_id]:
            if self._states.get(model_id) == "ready":
                return
            self._states[model_id] = "loading"
            with self._marking_errors(model_id):
                self._call(profile, "POST", "/load", json={"options": profile.get("options", {})})
            self._states[model_id] = "ready"

    @contextmanager
    def _marking_errors(self, model_id: str) -> Iterator[None]:
        """Any exception inside the block marks the model as 'error' and propagates."""
        try:
            yield
        except BaseException:
            self._states[model_id] = "error"
            raise

    def _call(self, profile: dict, method: str, path: str, **kwargs):
        response = self.http.request(method, profile["url"].rstrip("/") + path, **kwargs)
        response.raise_for_status()
        return response.json()


def _encode(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")
