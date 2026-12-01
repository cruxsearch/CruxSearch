"""Runtime configuration for the reference tool services."""

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass
class Settings:
    # Public base URL used to build URLs for uploaded/cropped images.
    public_base_url: str = field(default_factory=lambda: _env("PUBLIC_BASE_URL", "http://localhost:8080").rstrip("/"))
    storage_dir: Path = field(default_factory=lambda: Path(_env("STORAGE_DIR", "./_storage")))

    # Search / image providers. Serper mirrors the original deployment
    # (Google web + Google Images + Google Lens); without a key the service
    # falls back to keyless Wikipedia/Wikimedia search.
    serper_api_key: str = field(default_factory=lambda: _env("SERPER_API_KEY"))
    serper_base_url: str = field(default_factory=lambda: _env("SERPER_BASE_URL", "https://google.serper.dev").rstrip("/"))

    # Jina Reader converts HTML to Markdown and is the primary page fetcher.
    jina_reader_url: str = field(default_factory=lambda: _env("JINA_READER_URL", "https://r.jina.ai/"))
    jina_api_key: str = field(default_factory=lambda: _env("JINA_API_KEY"))

    # OpenAI-compatible endpoint used for goal-oriented page summaries.
    summary_base_url: str = field(default_factory=lambda: _env("SUMMARY_BASE_URL") or _env("LITELLM_URL") or _env("OPENAI_BASE_URL"))
    summary_api_key: str = field(default_factory=lambda: _env("SUMMARY_API_KEY") or _env("OPENAI_API_KEY"))
    summary_model: str = field(default_factory=lambda: _env("SUMMARY_MODEL") or _env("JUDGE_MODEL", "gpt-4o-mini"))

    request_timeout: float = field(default_factory=lambda: float(_env("REQUEST_TIMEOUT", "60")))
    max_image_bytes: int = field(default_factory=lambda: int(_env("MAX_IMAGE_BYTES", str(20 * 1024 * 1024))))
    cache_enabled: bool = field(default_factory=lambda: _env("CACHE_ENABLED", "true").lower() not in ("0", "false", "no"))


settings = Settings()
settings.storage_dir.mkdir(parents=True, exist_ok=True)
(settings.storage_dir / "cache").mkdir(parents=True, exist_ok=True)
(settings.storage_dir / "files").mkdir(parents=True, exist_ok=True)