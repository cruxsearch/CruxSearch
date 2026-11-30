import asyncio
from typing import List, Dict, Any, Optional, Tuple

import httpx
import logging
import json

import requests
from pydantic import BaseModel, Field

from base.tools.tool_registry import tool

MAX_CONNECTIONS = 1200
Timeout = 60

# ---- 模块级共享 Semaphore，所有 VLWebSearcherAndFetchTool 实例共用 ----
_shared_t2i_sem: Optional[asyncio.Semaphore] = None
_shared_i2i_sem: Optional[asyncio.Semaphore] = None
_shared_crop_sem: Optional[asyncio.Semaphore] = None
_shared_upload_sem: Optional[asyncio.Semaphore] = None
_shared_download_sem: Optional[asyncio.Semaphore] = None


class ImageResult(BaseModel):
    """
    Represents an image search result with URL, title, and metadata.
    """
    title: str = Field(..., description='Title or caption of the image')
    imgurl: str = Field(..., description='Direct URL to the image')
    url: str = Field(..., description='Source page URL where the image was found')
    content: str = Field(default='', description='Additional content or description')
    query: str = Field(default='', description='Search query that returned this result')
    base64: str = Field(default='', description='Base64 encoded image data')

    def __str__(self):
        result = {}
        if self.title:
            result['title'] = self.title
        if self.imgurl:
            result['imgurl'] = self.imgurl
        if self.content:
            result['description'] = self.content
        if self.query:
            result['query'] = self.query
        if self.base64:
            result['base64'] = self.base64

        return json.dumps(result, ensure_ascii=False)

    def __getitem__(self, item):
        return getattr(self, item)

    def __setitem__(self, key, value):
        setattr(self, key, value)


def check_image_url_accessibility(url: str, logger: logging.Logger, timeout: int = 10, ) -> Tuple[str, bool]:
    """
    Check if an image URL is accessible (synchronous version)

    Args:
        url: Image URL to check
        timeout: Request timeout in seconds

    Returns:
        Tuple[str, bool]: A tuple containing the URL and a boolean indicating if it's accessible (True if status is 200)
    """
    try:
        response = requests.head(url, timeout=timeout, allow_redirects=True)
        return url, response.status_code == 200
    except Exception as e:
        logger.debug(f"Image URL not accessible: {url}, error: {e}")
        return url, False


class VLWebSearcherAndFetchTool:
    def __init__(self,
                 text_to_image_web_search_url: str,
                 image_to_image_web_search_url: str,
                 image_crop_url: str,
                 upload_image_url: str,
                 download_image_url: str,
                 max_retry: int,
                 max_concurrency: int,
                 logger: logging.Logger,
                 use_cache: bool = False,
                 check_accessibility: bool = False,
                 retry_interval: float = 3.0):
        global _shared_t2i_sem, _shared_i2i_sem, _shared_crop_sem, _shared_upload_sem, _shared_download_sem
        if _shared_t2i_sem is None:
            _shared_t2i_sem = asyncio.Semaphore(max_concurrency)
            _shared_i2i_sem = asyncio.Semaphore(max_concurrency)
            _shared_crop_sem = asyncio.Semaphore(max_concurrency)
            _shared_upload_sem = asyncio.Semaphore(max_concurrency)
            _shared_download_sem = asyncio.Semaphore(max_concurrency)
            logger.info(f"[ToolRateLimit] VLWebSearchTool 全局并发控制初始化: max_concurrency={max_concurrency}")
        self.use_cache = use_cache
        self.max_retry = max_retry
        self.retry_interval = retry_interval

        self._client: Optional[httpx.AsyncClient] = None
        self.text_to_image_web_search_url = text_to_image_web_search_url
        self.image_to_image_web_search_url = image_to_image_web_search_url
        self.image_crop_url = image_crop_url
        self.upload_image_url = upload_image_url
        self.download_image_url = download_image_url

        self.logger = logger

        self.check_accessibility = check_accessibility

    async def _get_http_client(self) -> httpx.AsyncClient:
        """获取或懒加载 httpx 异步客户端"""
        if self._client is None:
            self._client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=MAX_CONNECTIONS,
                                    max_keepalive_connections=min(MAX_CONNECTIONS, 200)),
                timeout=httpx.Timeout(timeout=Timeout, connect=60.0)
            )
        return self._client

    async def close(self):
        """关闭 httpx 客户端，释放连接池资源"""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def _post_with_retry(self, url: str, payload: dict = None, files=None) -> httpx.Response:
        """POST + raise_for_status，对 5xx / 连接断开(Server disconnected) / 超时重试。

        最多重试 self.max_retries 次（默认 3，共最多 4 次尝试），每次间隔
        self.retry_interval 秒（默认 3s）。4xx 不重试（重试也修不好）。
        """
        client = await self._get_http_client()
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retry + 1):
            try:
                if files is not None:
                    resp = await client.post(url, files=files)
                elif payload is not None:
                    resp = await client.post(url, json=payload)
                else:
                    raise ValueError("Either payload or files should be provided")
                resp.raise_for_status()
                return resp
            except httpx.HTTPStatusError as e:
                # 仅对 5xx 重试；4xx（如参数错误）直接抛出
                if e.response is not None and e.response.status_code < 500:
                    raise
                last_exc = e
            except (httpx.TransportError, httpx.TimeoutException) as e:
                # 连接重置/断开、读写超时、连接池超时等
                last_exc = e
            if attempt < self.max_retry:
                self.logger.warning(
                    "POST %s failed (attempt %d/%d): %r; retrying in %.1fs",
                    url, attempt + 1, self.max_retry + 1, last_exc, self.retry_interval,
                )
                await asyncio.sleep(self.retry_interval)
        assert last_exc is not None
        raise last_exc

    @tool(name="text_to_image_web_search",
          description="A web image search tool that returns information "
                      "such as images and corresponding original webpage URLs "
                      "based on input queries. Queries should be concise and clear."
                      "Break down complex questions into multiple steps. "
                      "If no useful results are found, adjust the query by reducing qualifiers or changing the search approach. "
                      "For better results, use Chinese queries for Chinese resources and English for non-Chinese resources.",
          timeout=60.0)
    async def text_to_image_web_search(self, queries: List[str], k: int = 10):
        """
        Use text queries to search for images on the web and return aggregated results.

        :param queries: A list of text queries for image search. Each query should be a short and descriptive string.
        :param k: The maximum number of image results to return per query.
        :return: A list of image search results containing titles, URLs, and snippets.
        """
        if isinstance(queries, str):
            queries = [queries]
        if not isinstance(queries, list):
            raise TypeError("queries must be a string or a list of strings, but got {}".format(type(queries)))

        search_results = await asyncio.gather(*[self._text_to_image_web_search_single_task(query, k) for query in queries],
                                              return_exceptions=False)
        search_results = [top_docs for top_docs in search_results if top_docs is not None]

        # 将多个query的结果拼接为一个列表里
        search_results_all = []
        for search_result in search_results:
            search_results_all.extend(search_result)
        return search_results_all

    async def _text_to_image_web_search_single_task(self, query: str, k: int = 10):
        """

        :param query:
        :param k:
        :return:
        """
        payload = {
            "query": query,
            "num": k,
            "use_cache": self.use_cache
        }
        url = self.text_to_image_web_search_url
        try:
            async with _shared_t2i_sem:
                response = await self._post_with_retry(url=url, payload=payload)
                data = response.json()

            results: Dict[str, ImageResult] = {}
            for item in data.get("searched_results", []) or []:
                url = item.get("url") or item.get("link")
                image_url = item.get("thumbnailUrl", '') or item.get("imageUrl", '')
                if not image_url:
                    continue

                image_fetch_result = await self.download_image(image_url)
                image_base64 = image_fetch_result.get("base64_data", "")
                image = ImageResult(
                    title=item.get("title", ""),
                    imgurl=image_url,
                    url=url,
                    content=item.get("snippet", ''),
                    base64=image_base64
                )
                if image.imgurl in results and len(results[image.imgurl].title) > len(image.title):
                    self.logger.debug(f"Duplicate image found: {image.imgurl}, skipping")
                else:
                    if self.check_accessibility:
                        _, is_accessible = check_image_url_accessibility(image.imgurl,
                                                                         self.logger)
                        if is_accessible:
                            results[image.imgurl] = image
                    else:
                        results[image.imgurl] = image
                if len(results.values()) == k:
                    break
            return [x.dict() for x in results.values()]
        except Exception as E:
            self.logger.error(f"web_search error: {E}")
            return [f"Failed to Search for query:{query} due to an error:{E}"]

    @tool(name="image_to_image_web_search",
          description="This is a visual search tool used to search the entire web for image results similar to the input image. It performs searches based on images and returns relevant images, videos, and product information.",
          timeout=60.0)
    async def image_to_image_web_search(self, image_urls: List[str]):
        """
        Use image URLs to perform reverse image search and return aggregated results of visually similar images and their web pages.

        :param image_urls: A list of image URLs to search by. Each URL must be a valid and accessible image link.
        :return: A list of search results containing titles, URLs, and snippets for each matched image.
        """
        if isinstance(image_urls, str):
            image_urls = [image_urls]
        if not isinstance(image_urls, list):
            raise TypeError("queries must be a string or a list of strings, but got {}".format(type(image_urls)))

        search_results = await asyncio.gather(*[self._image_to_image_web_search_single_task(query_image_url) for query_image_url in image_urls],
                                              return_exceptions=False)
        search_results = [top_docs for top_docs in search_results if top_docs is not None]

        # 将多个query的结果拼接为一个列表里
        search_results_all = []
        for search_result in search_results:
            search_results_all.extend(search_result)
        return search_results_all

    async def _image_to_image_web_search_single_task(self, query_image_url: str, k: int = 10):
        """

        :param query:
        :param k:
        :return:
        """
        payload = {
            "image_url": query_image_url,
            "use_cache": self.use_cache
        }
        url = self.image_to_image_web_search_url
        try:
            # 有时候图搜图会返回空列表，但实际上是有结果的，所以这里多试几次
            for _ in range(4):
                async with _shared_i2i_sem:
                    response = await self._post_with_retry(url=url, payload=payload)
                    data = response.json()

                results: Dict[str, ImageResult] = {}
                self.logger.debug(f"len searched_results:{len(data.get('searched_results', []))}")
                if data.get('searched_results', []):
                    break
                else:
                    self.logger.warning(f"image2image search returns empty results, retrying {_} times")
                    await asyncio.sleep(self.retry_interval)

            for item in data.get("searched_results", []) or []:
                url = item.get("url") or item.get("link")
                image_url = item.get("thumbnailUrl", "") or item.get("imageUrl", "")
                if not image_url:
                    continue

                image_fetch_result = await self.download_image(image_url)
                image_base64 = image_fetch_result.get("base64_data", "")
                image = ImageResult(
                    title=item.get("title", ""),
                    imgurl=image_url,
                    url=url,
                    content=item.get("snippet", ""),
                    query=query_image_url,
                    base64=image_base64,
                )
                if image.imgurl in results and len(results[image.imgurl].title) > len(image.title):
                    self.logger.debug(f"Duplicate image found: {image.imgurl}, skipping")
                else:
                    if self.check_accessibility:
                        _, is_accessible = check_image_url_accessibility(image.imgurl,
                                                                         self.logger)
                        if is_accessible:
                            results[image.imgurl] = image
                    else:
                        results[image.imgurl] = image

                if len(results.values()) == k:
                    break
            return [x.dict() for x in results.values()]
        except Exception as E:
            self.logger.error(f"image_to_image_web_search error: {E}")
            return [f"Failed to image search image for image_url:{query_image_url} due to an error:{E}"]

    @tool(name="image_crop", description="Crop a region of interest from an image using a normalized bounding box. "
                                         "Returns the cropped image URL.", timeout=60.0)
    async def image_crop(self, image_url: str, bbox: List[float], label: Optional[str] = ''):
        """
        Crop a specific region from the source image based on the given bounding box and return the cropped image URL.

        :param image_url: The URL of the source image to crop from.
        :param bbox: Normalized bounding box [ymin, xmin, ymax, xmax], each value in range 0~1.
        :param label: Optional entity category label for the cropped region.
        :return: A dict containing the cropped image URL.
        """
        payload = {
            "image_url": image_url,
            "bbox": bbox,
            'label': label
        }
        try:
            async with _shared_crop_sem:
                response = await self._post_with_retry(url=self.image_crop_url, payload=payload)
                data = response.json()
                crop_image_url = data.get("image_url", '')
                if crop_image_url:
                    fetch_image_result = await self.download_image(image_url=crop_image_url)
                    image_base_64 = fetch_image_result.get("base64_data", "")
                else:
                    image_base_64 = None
                return {
                    "image_url": crop_image_url,
                    "image_base_64": image_base_64
                }
        except Exception as E:
            self.logger.error(f"image_crop error: {E}")
            return {
                "image_url": None,
                "error": f"image_crop error: {E}"
            }

    async def upload_image(self, local_image_file_path: str = None, image_base64: str = None):
        """
        Crop a specific region from the source image based on the given bounding box and return the cropped image URL.

        :param image_url: The URL of the source image to crop from.
        :param bbox: Normalized bounding box [ymin, xmin, ymax, xmax], each value in range 0~1.
        :param label: Optional entity category label for the cropped region.
        :return: A dict containing the cropped image URL.
        """
        if local_image_file_path is None and image_base64 is None:
            raise ValueError("Either image_path or image_base64 should be provided")
        if local_image_file_path:
            files = {"file": open(local_image_file_path, "rb")}
        else:
            files = None
        if image_base64:
            payload = {"image_base64": image_base64}
        else:
            payload = None
        try:
            async with _shared_upload_sem:
                response = await self._post_with_retry(url=self.upload_image_url, files=files, payload=payload)
                data = response.json()
                upload_image_url = data.get("image_url", '')
                return {
                    "image_url": upload_image_url,
                }
        except Exception as E:
            self.logger.error(f"upload_image error: {E}")
            return {
                "image_url": None,
                "error": f"upload_image error: {E}"
            }

    async def download_image(self, image_url: str):
        """

        :param image_url: The URL of the source image to crop from.
        """
        payload = {"url": image_url}
        try:
            async with _shared_download_sem:
                response = await self._post_with_retry(url=self.download_image_url, payload=payload)
                data = response.json()
                img_format = data.get("metadata", {"format": "jpeg"}).get("format", "jpeg").lower()
                if img_format not in ["png", "jpeg", "webp"]:
                    img_format = "jpeg"
                base64_data = data.get("base64_data", '')
                return {
                    "image_url": image_url,
                    "base64_data": f"data:image/{img_format};base64,{base64_data}",
                }
        except Exception as E:
            self.logger.error(f"download_image error: {E}")
            return {
                "image_url": image_url,
                "error": f"download_image error: {E}"
            }
