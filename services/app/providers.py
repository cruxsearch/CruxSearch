"""Upstream providers used by the reference services.

The original deployment wrapped Serper (Google web / Images / Lens) for search
and Jina Reader for page cleaning. Those are the primary providers here.
When no Serper key is configured the service degrades to keyless
Wikipedia/Wikimedia APIs so the pipeline still runs end to end.
"""

from __future__ import annotations

import hashlib
import html
import logging
import re
from typing import Any, Dict, List, Optional
from urllib.parse import quote, quote_plus

import httpx

try:
    from bs4 import BeautifulSoup
except ImportError:  # optional dependency; direct extraction falls back to a regex
    BeautifulSoup = None

from .config import settings

logger = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36 CruxSearchReference/1.0"
)


class UpstreamError(RuntimeError):
    """Raised when an upstream provider fails."""


async def _post_json(url: str, payload: dict, headers: Optional[dict] = None) -> dict:
    merged = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if headers:
        merged.update(headers)
    async with httpx.AsyncClient(timeout=settings.request_timeout) as client:
        response = await client.post(url, json=payload, headers=merged)
    if response.status_code >= 400:
        raise UpstreamError(f"POST {url} failed: HTTP {response.status_code} {response.text[:300]}")
    try:
        return response.json()
    except ValueError as exc:
        raise UpstreamError(f"POST {url} returned non-JSON body") from exc


async def _get(url: str, headers: Optional[dict] = None) -> httpx.Response:
    merged = {"User-Agent": USER_AGENT}
    if headers:
        merged.update(headers)
    async with httpx.AsyncClient(timeout=settings.request_timeout, follow_redirects=True) as client:
        return await client.get(url, headers=merged)


# --------------------------------------------------------------------------- #
# Web search
# --------------------------------------------------------------------------- #

class SerperProvider:
    def __init__(self, api_key: str, base_url: str):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> dict:
        return {"X-API-KEY": self.api_key}

    async def search(self, query: str, num: int) -> List[Dict[str, Any]]:
        data = await _post_json(
            f"{self.base_url}/search",
            {"q": query, "num": max(1, min(num, 100))},
            self._headers(),
        )
        results = []
        for item in data.get("organic", []) or []:
            link = item.get("link") or item.get("url")
            if not link:
                continue
            entry = {
                "title": item.get("title", ""),
                "url": link,
                "snippet": item.get("snippet", ""),
            }
            if item.get("date"):
                entry["date"] = item["date"]
            results.append(entry)
        return results

    async def images(self, query: str, num: int) -> List[Dict[str, Any]]:
        data = await _post_json(
            f"{self.base_url}/images",
            {"q": query, "num": max(1, min(num, 100))},
            self._headers(),
        )
        return [_map_image(item) for item in data.get("images", []) or [] if _map_image(item)]

    async def lens(self, image_url: str) -> List[Dict[str, Any]]:
        """Reverse image search through Serper's Google Lens endpoint."""
        data = await _post_json(f"{self.base_url}/lens", {"url": image_url}, self._headers())
        results: List[Dict[str, Any]] = []
        for key in ("images", "visual_matches", "organic"):
            for item in data.get(key, []) or []:
                mapped = _map_image(item, fallback_image=image_url)
                if mapped:
                    results.append(mapped)
            if results:
                break
        return results


class KeylessProvider:
    """Fallback provider: Wikipedia for text, Wikimedia Commons for images."""

    async def search(self, query: str, num: int) -> List[Dict[str, Any]]:
        params = (
            "action=query&list=search&format=json&utf8=1"
            f"&srsearch={quote_plus(query)}&srlimit={max(1, min(num, 50))}"
        )
        response = await _get(f"https://en.wikipedia.org/w/api.php?{params}")
        if response.status_code >= 400:
            raise UpstreamError(f"Wikipedia search failed: HTTP {response.status_code}")
        data = response.json()
        results = []
        for item in data.get("query", {}).get("search", []) or []:
            title = item.get("title", "")
            snippet = html.unescape(re.sub(r"<[^>]+>", "", item.get("snippet", "")))
            results.append(
                {
                    "title": title,
                    "url": f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
                    "snippet": snippet,
                    "date": item.get("timestamp"),
                }
            )
        return results

    async def images(self, query: str, num: int) -> List[Dict[str, Any]]:
        params = (
            "action=query&generator=search&format=json&utf8=1&gsrnamespace=6"
            f"&gsrsearch={quote_plus(query)}&gsrlimit={max(1, min(num, 50))}"
            "&prop=imageinfo&iiprop=url&iiurlwidth=640"
        )
        response = await _get(f"https://commons.wikimedia.org/w/api.php?{params}")
        if response.status_code >= 400:
            raise UpstreamError(f"Wikimedia search failed: HTTP {response.status_code}")
        data = response.json()
        results = []
        for page in (data.get("query", {}).get("pages", {}) or {}).values():
            info = (page.get("imageinfo") or [{}])[0]
            image_url = info.get("url")
            if not image_url:
                continue
            results.append(
                {
                    "title": page.get("title", ""),
                    "url": info.get("descriptionurl", image_url),
                    "imageUrl": image_url,
                    "thumbnailUrl": info.get("thumburl", image_url),
                    "snippet": page.get("title", ""),
                    "source": "commons.wikimedia.org",
                    "domain": "commons.wikimedia.org",
                }
            )
        return results


def _map_image(item: dict, fallback_image: str = "") -> Dict[str, Any]:
    image_url = item.get("imageUrl") or item.get("thumbnailUrl") or item.get("image") or fallback_image
    page_url = item.get("link") or item.get("url") or item.get("source_url") or item.get("source") or image_url
    if not image_url:
        return {}
    return {
        "title": item.get("title", ""),
        "url": page_url,
        "imageUrl": image_url,
        "thumbnailUrl": item.get("thumbnailUrl") or image_url,
        "snippet": item.get("snippet", ""),
        "source": item.get("source", ""),
        "domain": item.get("domain", ""),
        "googleUrl": item.get("googleUrl", ""),
    }


serper = SerperProvider(settings.serper_api_key, settings.serper_base_url)
keyless = KeylessProvider()


async def web_search(query: str, num: int) -> tuple[List[Dict[str, Any]], str]:
    if serper.enabled:
        return await serper.search(query, num), "serper"
    return await keyless.search(query, num), "wikipedia"


async def text_image_search(query: str, num: int) -> tuple[List[Dict[str, Any]], str]:
    if serper.enabled:
        return await serper.images(query, num), "serper"
    return await keyless.images(query, num), "wikimedia"


async def image_to_image_search(image_url: str) -> tuple[List[Dict[str, Any]], str]:
    if serper.enabled:
        return await serper.lens(image_url), "serper-lens"
    return [], "unavailable"


# --------------------------------------------------------------------------- #
# Page fetching
# --------------------------------------------------------------------------- #

async def jina_read(url: str) -> str:
    headers = {"Accept": "text/plain", "User-Agent": USER_AGENT}
    if settings.jina_api_key:
        headers["Authorization"] = f"Bearer {settings.jina_api_key}"
    response = await _get(f"{settings.jina_reader_url}{url}", headers=headers)
    if response.status_code >= 400:
        raise UpstreamError(f"Jina Reader failed: HTTP {response.status_code}")
    return _strip_jina_header(response.text)


def _strip_jina_header(text: str) -> str:
    marker = "Markdown Content:"
    if marker in text:
        return text.split(marker, 1)[1].lstrip()
    return text


async def direct_read(url: str) -> str:
    response = await _get(url)
    if response.status_code >= 400:
        raise UpstreamError(f"Fetch failed: HTTP {response.status_code}")
    if BeautifulSoup is not None:
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "iframe", "svg", "form"]):
            tag.decompose()
        text = soup.get_text("\n")
    else:
        cleaned = re.sub(r"(?is)<(script|style|noscript|iframe|svg|form)[^>]*>.*?</\1>", " ", response.text)
        text = re.sub(r"(?s)<[^>]+>", "\n", cleaned)
        text = html.unescape(text)
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


async def fetch_content(url: str) -> tuple[str, str]:
    try:
        return await jina_read(url), "jina"
    except Exception as exc:  # noqa: BLE001 - fall back on any upstream failure
        logger.warning("Jina Reader failed for %s (%s), falling back to direct extraction", url, exc)
        return await direct_read(url), "direct"


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #

async def fetch_image_bytes(url: str) -> bytes:
    async with httpx.AsyncClient(timeout=settings.request_timeout, follow_redirects=True) as client:
        async with client.stream("GET", url, headers={"User-Agent": USER_AGENT}) as response:
            if response.status_code >= 400:
                raise UpstreamError(f"Image fetch failed: HTTP {response.status_code}")
            chunks = []
            total = 0
            async for chunk in response.aiter_bytes():
                total += len(chunk)
                if total > settings.max_image_bytes:
                    raise UpstreamError("Image exceeds size limit")
                chunks.append(chunk)
    if not chunks:
        raise UpstreamError("Empty image body")
    return b"".join(chunks)


def content_hash(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()