"""Which model services exist and where.

Detectors (and optional OCR profiles) come from models.yaml. Every service in
the benchmark's docker-compose file is added as an OCR model, so new models of
the team appear in the app without extra configuration.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List
from urllib.parse import urlparse

import yaml

from ..errors import Invalid
from ..settings import Settings

LOCALHOST = {"localhost", "127.0.0.1"}


def load_catalog(settings: Settings) -> List[dict]:
    profiles = yaml.safe_load(settings.models_config.read_text(encoding="utf-8"))["models"]
    for profile in profiles:
        profile.setdefault("options", {})
        profile["url"] = _with_host(profile["url"], settings.service_host)
    known = {profile["id"] for profile in profiles}
    for name, url in discover_compose_services(settings.compose_path).items():
        if name not in known:
            profiles.append({"id": name, "name": name, "kind": "ocr",
                             "url": _with_host(url, settings.service_host), "options": {}})
    validate_catalog(profiles)
    return profiles


def discover_compose_services(compose_path: Path) -> Dict[str, str]:
    """{service name: URL of its first published port}; empty if no file."""
    if not Path(compose_path).exists():
        return {}
    compose = yaml.safe_load(Path(compose_path).read_text(encoding="utf-8")) or {}
    services = {}
    for name, service in (compose.get("services") or {}).items():
        ports = service.get("ports") or []
        if ports:
            host_port = str(ports[0]).split(":")[0]
            services[name] = f"http://127.0.0.1:{host_port}"
    return services


def validate_catalog(profiles: List[dict]) -> None:
    ids = [profile["id"] for profile in profiles]
    if len(ids) != len(set(ids)):
        raise Invalid("Identyfikatory modeli muszą być unikalne.")
    # An OCR service keeps the first model it loaded, so two profiles with
    # different options on one endpoint would silently use the same model.
    options_by_url: Dict[str, str] = {}
    for profile in profiles:
        if profile["kind"] != "ocr":
            continue
        url = profile["url"].rstrip("/")
        options = json.dumps(profile.get("options", {}), sort_keys=True)
        if options_by_url.setdefault(url, options) != options:
            raise Invalid("Różne profile OCR muszą mieć osobny endpoint.")


def _with_host(url: str, host: str) -> str:
    """Inside Docker, 127.0.0.1 is the container itself; point to the real host."""
    parsed = urlparse(url)
    if host == "127.0.0.1" or parsed.hostname not in LOCALHOST:
        return url
    return f"{parsed.scheme}://{host}:{parsed.port}"
