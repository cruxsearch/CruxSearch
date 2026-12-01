"""Small on-disk cache keyed by a hash of the request."""

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from .config import settings


class DiskCache:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _key(namespace: str, value: str) -> str:
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
        return f"{namespace}-{digest}.json"

    def get(self, namespace: str, value: str) -> Optional[Any]:
        if not settings.cache_enabled:
            return None
        path = self.root / self._key(namespace, value)
        if not path.is_file():
            return None
        try:
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, json.JSONDecodeError):
            return None

    def set(self, namespace: str, value: str, payload: Any) -> None:
        if not settings.cache_enabled:
            return
        path = self.root / self._key(namespace, value)
        tmp = path.with_suffix(".tmp")
        try:
            with tmp.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
            tmp.replace(path)
        except OSError:
            pass


cache = DiskCache(settings.storage_dir / "cache")