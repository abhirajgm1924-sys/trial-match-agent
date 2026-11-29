"""Tiny on-disk cache for model answers: never pay (or wait) twice for the same question.

Key = hash of everything that shapes the answer (model + prompt + schema name), so changing
the prompt or the model automatically gives fresh answers, while re-runs are instant.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from trialmatch.config import CACHE_DIR


class JsonCache:
    def __init__(self, directory: Path = CACHE_DIR / "llm") -> None:
        self.directory = directory

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> Any | None:
        path = self._path(key)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def set(self, key: str, value: Any) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
