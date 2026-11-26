from __future__ import annotations

import base64
import io
import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import httpx
import yaml

from .services import load_registry


def load_catalog():
    path = Path(os.environ.get("OCR_MODELS_CONFIG", Path(__file__).with_name("models.yaml")))
    profiles = yaml.safe_load(path.read_text(encoding="utf-8"))["models"]
    host = os.environ.get("OCR_SERVICE_HOST", "127.0.0.1")
    for profile in profiles:
        if host != "127.0.0.1" and urlparse(profile["url"]).hostname in {"localhost", "127.0.0.1"}:
            parsed = urlparse(profile["url"])
            profile["url"] = f"{parsed.scheme}://{host}:{parsed.port}"
    existing = {profile["id"] for profile in profiles}
    for name, url in load_registry().items():
        if name not in existing:
            profiles.append({"id": name, "name": name, "kind": "ocr",
                             "url": url.replace("localhost", host), "options": {}})
    return profiles


def encode(image):
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def validate_bbox(bbox, width, height):
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("Ramka musi zawierac x, y, szerokosc i wysokosc.")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in bbox):
        raise ValueError("Wspolrzedne ramki musza byc skonczonymi liczbami.")
    left, top, box_width, box_height = bbox
    if left < 0 or top < 0 or box_width < 1 or box_height < 1 or left + box_width > width or top + box_height > height:
        raise ValueError("Ramka wykracza poza strone lub jest pusta.")
    return [float(value) for value in bbox]


class ModelServices:
    def __init__(self, catalog, transport=None):
        self.catalog = {profile["id"]: profile for profile in catalog}
        if len(self.catalog) != len(catalog):
            raise ValueError("Identyfikatory modeli musza byc unikalne.")
        endpoints = {}
        for profile in catalog:
            if profile["kind"] != "ocr":
                continue
            endpoint = profile["url"].rstrip("/")
            options = json.dumps(profile.get("options", {}), sort_keys=True)
            if endpoint in endpoints and endpoints[endpoint] != options:
                raise ValueError("Rozne profile OCR musza miec osobny endpoint; uslugi zachowuja pierwszy zaladowany model.")
            endpoints[endpoint] = options
        self.client = httpx.Client(timeout=300, transport=transport, trust_env=False)
        self.states = {}
        self.lock = threading.RLock()

    def profile(self, identity, kind):
        profile = self.catalog.get(identity)
        if profile is None or profile["kind"] != kind:
            raise ValueError("Wybierz prawidlowy model detekcji / OCR.")
        return profile

    def request(self, profile, method, path, **kwargs):
        response = self.client.request(method, profile["url"].rstrip("/") + path, **kwargs)
        response.raise_for_status()
        return response.json()

    def status(self, profile):
        identity = profile["id"]
        state = self.states.get(identity, "unloaded")
        message = "Serwer odpowiada; gotowosc modelu niepotwierdzona."
        try:
            self.request(profile, "GET", "/health", timeout=1)
            if profile["kind"] == "detector" and state != "loading":
                ready = self.client.get(profile["url"].rstrip("/") + "/ready", timeout=1)
                state = "ready" if ready.status_code == 200 and ready.json().get("ready") is True else "unloaded"
        except (httpx.HTTPError, ValueError):
            state = "offline"
            self.states.pop(identity, None)
            message = "Usluga niedostepna. Uruchom odpowiedni kontener."
        local_hosts = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}
        local_hosts.update(os.environ.get("OCR_LOCAL_MODEL_HOSTS", "").split(","))
        local = urlparse(profile["url"]).hostname in local_hosts
        return {key: profile[key] for key in ("id", "name", "kind", "url")} | {
            "status": state, "message": message, "remote": not local,
        }

    def statuses(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(self.status, self.catalog.values()))

    def load(self, profile):
        identity = profile["id"]
        with self.lock:
            if self.states.get(identity) == "ready":
                return
            self.states[identity] = "loading"
        try:
            self.request(profile, "POST", "/load", json={"options": profile.get("options", {})})
        except Exception:
            self.states[identity] = "error"
            raise
        self.states[identity] = "ready"

    def detect(self, identity, image):
        profile = self.profile(identity, "detector")
        self.load(profile)
        source = image
        if profile.get("photometric"):
            from .preprocess import photometric
            source = photometric(image)
        try:
            result = self.request(profile, "POST", "/detect", json={
                "image_base64": encode(source), "options": profile.get("options", {}),
            })
            lines = result["lines"]
            if not isinstance(lines, list) or len(lines) > 2000:
                raise ValueError("Nieprawidlowa liczba wykrytych linii.")
            for line in lines:
                line["bbox"] = validate_bbox(line["bbox"], image.width, image.height)
                score = line.get("score")
                if score is not None and (not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1):
                    raise ValueError("Nieprawidlowa pewnosc detekcji.")
            return sorted(lines, key=lambda line: line["bbox"][1] + line["bbox"][3] / 2)
        except Exception:
            self.states[identity] = "error"
            raise

    def recognize(self, identity, crops):
        profile = self.profile(identity, "ocr")
        self.load(profile)
        texts = []
        try:
            for offset in range(0, len(crops), 16):
                batch = crops[offset:offset + 16]
                result = self.request(profile, "POST", "/predict_batch", json={
                    "images_base64": [encode(crop) for crop in batch], "options": profile.get("options", {}),
                })
                returned = result["texts"]
                if not isinstance(returned, list) or len(returned) != len(batch) or any(not isinstance(text, str) for text in returned):
                    raise ValueError("OCR zwrocil inna liczbe tekstow niz wyslanych linii.")
                texts.extend(returned)
            return texts
        except Exception:
            self.states[identity] = "error"
            raise