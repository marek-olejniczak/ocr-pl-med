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
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    data_dir: Path = LINIA_DIR / "data"
    models_config: Path = LINIA_DIR / "models.yaml"
    compose_path: Path = REPO_DIR / "benchmark" / "docker-compose.yml"
    service_host: str = "127.0.0.1"
    allowed_origins: List[str] = field(default_factory=lambda: _split(DEFAULT_ORIGINS))
    allowed_hosts: List[str] = field(default_factory=lambda: _split(DEFAULT_HOSTS))
    local_model_hosts: Set[str] = field(default_factory=lambda: set(LOCAL_MODEL_HOSTS))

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
        )
