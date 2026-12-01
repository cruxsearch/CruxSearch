"""Reference implementation of the tool services used by CruxSearch.

Endpoints mirror the HTTP contracts in ``base/tools``:

  POST /search               {query, num, use_cache}  -> {results: [...]}
  POST /fetch                {url, use_cache}         -> {content}
  POST /fetch_and_summary    {url, goal, use_cache}   -> {summary}
  POST /text_to_image_search {query, num, use_cache}  -> {searched_results: [...]}
  POST /image_to_image_search{image_url, use_cache}   -> {searched_results: [...]}
  POST /image_crop           {image_url, bbox, label} -> {image_url}
  POST /upload               multipart "file" or {image_base64} -> {image_url}
  POST /download             {url, use_cache}         -> {base64_data, metadata}

Compatibility aliases for the original deployment are also exposed:
/text_search, /fetch_webpage, /image_search, /fetch_image, /upload_image.
"""

from __future__ import annotations

import base64
import binascii
import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from .cache import cache
from .config import settings
from .providers import (
    UpstreamError,
    content_hash,
    fetch_content,
    fetch_image_bytes,
    image_to_image_search,
    text_image_search,
    web_search,
)
from .summarize import summarize

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("cruxsearch-services")

app = FastAPI(title="CruxSearch reference tools", version="1.0.0")
FILES_DIR = settings.storage_dir / "files"
app.mount("/files", StaticFiles(directory=str(FILES_DIR)), name="files")


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #

class SearchRequest(BaseModel):
    query: str
    num: int = 10
    use_cache: bool = True


class FetchRequest(BaseModel):
    url: str
    use_cache: bool = True


class FetchSummaryRequest(BaseModel):
    url: str
    goal: str
    use_cache: bool = True


class ImageSearchRequest(BaseModel):
    query: str
    num: int = 10
    use_cache: bool = True


class ReverseImageSearchRequest(BaseModel):
    image_url: str
    use_cache: bool = True


class CropRequest(BaseModel):
    image_url: str
    bbox: List[float] = Field(..., min_length=4, max_length=4)
    label: Optional[str] = ""


class DownloadRequest(BaseModel):
    url: str
    use_cache: bool = True


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _public_url(filename: str) -> str:
    return f"{settings.public_base_url}/files/{filename}"


def _save_bytes(data: bytes, suffix: str, prefix: str = "img") -> str:
    digest = content_hash(data)
    filename = f"{prefix}_{digest}{suffix}"
    path = FILES_DIR / filename
    if not path.is_file():
        path.write_bytes(data)
    return filename


def _guess_extension(fmt: str) -> str:
    fmt = (fmt or "").upper()
    return {"JPEG": ".jpg", "JPG": ".jpg", "PNG": ".png", "WEBP": ".webp", "GIF": ".gif"}.get(fmt, ".bin")


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #

@app.post("/search")
async def search(body: SearchRequest) -> Dict[str, Any]:
    key = f"{body.query}|{body.num}"
    cached = cache.get("search", key)
    if body.use_cache and cached is not None:
        return cached
    try:
        results, provider = await web_search(body.query, body.num)
    except UpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    payload = {"results": results, "provider": provider}
    cache.set("search", key, payload)
    return payload


@app.post("/text_search")
async def text_search_alias(body: SearchRequest) -> Dict[str, Any]:
    return await search(body)


# --------------------------------------------------------------------------- #
# Page fetching
# --------------------------------------------------------------------------- #

@app.post("/fetch")
async def fetch(body: FetchRequest) -> Dict[str, Any]:
    cached = cache.get("fetch", body.url)
    if body.use_cache and cached is not None:
        return cached
    try:
        content, provider = await fetch_content(body.url)
    except UpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    payload = {"content": content, "provider": provider}
    cache.set("fetch", body.url, payload)
    return payload


@app.post("/fetch_webpage")
async def fetch_webpage_alias(body: FetchRequest) -> Dict[str, Any]:
    return await fetch(body)


@app.post("/fetch_and_summary")
async def fetch_and_summary(body: FetchSummaryRequest) -> Dict[str, Any]:
    key = f"{body.url}|{body.goal}"
    cached = cache.get("summary", key)
    if body.use_cache and cached is not None:
        return cached
    try:
        content, provider = await fetch_content(body.url)
    except UpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    summary = await summarize(content, body.goal)
    payload = {"summary": summary, "provider": provider}
    cache.set("summary", key, payload)
    return payload


# --------------------------------------------------------------------------- #
# Image search
# --------------------------------------------------------------------------- #

@app.post("/text_to_image_search")
async def text_to_image(body: ImageSearchRequest) -> Dict[str, Any]:
    key = f"{body.query}|{body.num}"
    cached = cache.get("t2i", key)
    if body.use_cache and cached is not None:
        return cached
    try:
        results, provider = await text_image_search(body.query, body.num)
    except UpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    payload = {"searched_results": results, "provider": provider}
    cache.set("t2i", key, payload)
    return payload


@app.post("/image_to_image_search")
async def image_to_image(body: ReverseImageSearchRequest) -> Dict[str, Any]:
    cached = cache.get("i2i", body.image_url)
    if body.use_cache and cached is not None:
        return cached
    try:
        results, provider = await image_to_image_search(body.image_url)
    except UpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    payload = {"searched_results": results, "provider": provider}
    cache.set("i2i", body.image_url, payload)
    return payload


@app.post("/image_search")
async def image_search_alias(body: ReverseImageSearchRequest) -> Dict[str, Any]:
    return await image_to_image(body)


# --------------------------------------------------------------------------- #
# Image operations
# --------------------------------------------------------------------------- #

@app.post("/image_crop")
async def image_crop(body: CropRequest) -> Dict[str, Any]:
    try:
        data = await fetch_image_bytes(body.image_url)
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except UpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - unreadable image
        raise HTTPException(status_code=422, detail=f"Cannot decode image: {exc}") from exc

    width, height = image.size
    ymin, xmin, ymax, xmax = [min(max(v, 0.0), 1.0) for v in body.bbox]
    left = int(round(xmin * width))
    top = int(round(ymin * height))
    right = int(round(xmax * width))
    bottom = int(round(ymax * height))
    if right <= left or bottom <= top:
        raise HTTPException(status_code=422, detail="Empty crop region; check bbox order [ymin, xmin, ymax, xmax]")

    cropped = image.crop((left, top, right, bottom))
    buffer = io.BytesIO()
    cropped.save(buffer, format="PNG")
    filename = _save_bytes(buffer.getvalue(), ".png", prefix="crop")
    return {"image_url": _public_url(filename), "label": body.label or ""}


@app.post("/upload")
@app.post("/upload_image")
async def upload(request: Request) -> Dict[str, Any]:
    data: bytes
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" in content_type:
        form = await request.form()
        upload_file = form.get("file")
        if upload_file is None or not hasattr(upload_file, "read"):
            raise HTTPException(status_code=422, detail="multipart request must contain a 'file' field")
        data = await upload_file.read()
    elif "application/json" in content_type:
        payload = await request.json()
        encoded = payload.get("image_base64") or ""
        if encoded.startswith("data:"):
            encoded = encoded.split(",", 1)[-1]
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid image_base64: {exc}") from exc
    else:
        raise HTTPException(status_code=415, detail="Use multipart/form-data or application/json")

    if not data:
        raise HTTPException(status_code=422, detail="Empty image payload")
    if len(data) > settings.max_image_bytes:
        raise HTTPException(status_code=413, detail="Image exceeds size limit")

    try:
        fmt = Image.open(io.BytesIO(data)).format or "PNG"
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=422, detail=f"Cannot decode image: {exc}") from exc
    filename = _save_bytes(data, _guess_extension(fmt), prefix="up")
    return {"image_url": _public_url(filename)}


@app.post("/download")
@app.post("/fetch_image")
async def download(body: DownloadRequest) -> Dict[str, Any]:
    if body.use_cache:
        cached = cache.get("image-meta", body.url)
        if cached is not None:
            return cached
    try:
        data = await fetch_image_bytes(body.url)
    except UpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    try:
        image = Image.open(io.BytesIO(data))
        fmt = image.format or "JPEG"
        width, height = image.size
        mode = image.mode
    except Exception:  # noqa: BLE001 - still return the bytes
        fmt, width, height, mode = "JPEG", 0, 0, "RGB"

    metadata = {
        "format": fmt,
        "width": width,
        "height": height,
        "size_bytes": len(data),
        "aspect_ratio": round(width / height, 4) if height else 0,
        "mode": mode,
    }
    payload = {"base64_data": base64.b64encode(data).decode("ascii"), "metadata": metadata}
    cache.set("image-meta", body.url, payload)
    return payload


# --------------------------------------------------------------------------- #
# Health
# --------------------------------------------------------------------------- #

@app.get("/healthz")
async def healthz() -> Dict[str, Any]:
    return {
        "status": "ok",
        "serper": bool(settings.serper_api_key),
        "summary_model": settings.summary_model if settings.summary_api_key else None,
        "cache": settings.cache_enabled,
    }