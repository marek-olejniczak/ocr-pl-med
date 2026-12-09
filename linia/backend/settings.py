"""Application settings, read once from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Set

LINIA_DIR = Path(__file__).resolve().parents[1]  # ocr-app/linia
REPO_DIR = LINIA_DIR.parent  # ocr-app

DEFAULT_ORIGINS = ("http://127.0.0.1:8787,http://localhost:8787,"
                   "http://127.0.0.1:5173,http://localhost:5173,http://testserver")
DEFAULT_HOSTS = "127.0.0.1,localhost,[::1],testserver"
LOCAL_MODEL_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


def _split(value: str) -> List[str]:
    """"a, b,,c" -> ["a", "b", "c"]"""
    items = []
    for item in value.split(","):
        item = item.strip()
        if item:
            items.append(item)
    return items


def _default_origins() -> List[str]:
    return _split(DEFAULT_ORIGINS)


def _default_hosts() -> List[str]:
    return _split(DEFAULT_HOSTS)


def _default_model_hosts() -> Set[str]:
    return set(LOCAL_MODEL_HOSTS)


@dataclass(frozen=True)
class Settings:
    data_dir: Path = LINIA_DIR / "data"
    models_config: Path = LINIA_DIR / "models.yaml"
    compose_path: Path = REPO_DIR / "benchmark" / "docker-compose.yml"
    service_host: str = "127.0.0.1"
    # Lists and sets need default_factory: a function that builds a fresh copy for every Settings.
    allowed_origins: List[str] = field(default_factory=_default_origins)
    allowed_hosts: List[str] = field(default_factory=_default_hosts)
    local_model_hosts: Set[str] = field(default_factory=_default_model_hosts)
    frontend_dir: Path = LINIA_DIR / "frontend" / "dist"
    corrector_url: str = "http://127.0.0.1:5056"  # ocr-postprocess serve; empty: no correction

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        defaults = cls()
        return cls(
            data_dir=Path(env.get("OCR_DATA_DIR", defaults.data_dir)),
            models_config=Path(env.get("OCR_MODELS_CONFIG", defaults.models_config)),
            compose_path=Path(env.get("OCR_COMPOSE_PATH", defaults.compose_path)),
            service_host=env.get("OCR_SERVICE_HOST", defaults.service_host),
            allowed_origins=_split(env.get("OCR_ALLOWED_ORIGINS", DEFAULT_ORIGINS)),
            allowed_hosts=_split(env.get("OCR_ALLOWED_HOSTS", DEFAULT_HOSTS)),
            local_model_hosts=LOCAL_MODEL_HOSTS | set(_split(env.get("OCR_LOCAL_MODEL_HOSTS", ""))),
            frontend_dir=Path(env.get("OCR_FRONTEND_DIR", defaults.frontend_dir)),
            corrector_url=env.get("OCR_CORRECTOR_URL", defaults.corrector_url),
        )
