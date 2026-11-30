import asyncio
from typing import List, Dict, Any, Optional

import httpx
import logging

from base.tools.tool_registry import tool
from base.exception_type import InsufficientBalanceError

MAX_CONNECTIONS = 1200
Timeout = 600

# ---- 模块级共享 Semaphore，所有 WebSearcherAndFetchTool 实例共用 ----
_shared_search_sem: Optional[asyncio.Semaphore] = None
_shared_fetch_sem: Optional[asyncio.Semaphore] = None
_shared_fetch_summary_sem: Optional[asyncio.Semaphore] = None


class WebSearcherAndFetchTool:
    def __init__(self,
                 web_search_url: str,
                 web_fetch_url: str,
                 web_fetch_and_summary_url: str,
                 max_retry: int,
                 max_concurrency: int,
                 logger: logging.Logger,
                 use_cache: bool = False,
                 retry_interval: float = 3.0):
        global _shared_search_sem, _shared_fetch_sem, _shared_fetch_summary_sem
        if _shared_search_sem is None:
            _shared_search_sem = asyncio.Semaphore(max_concurrency)
            _shared_fetch_sem = asyncio.Semaphore(max_concurrency)
            _shared_fetch_summary_sem = asyncio.Semaphore(max_concurrency)
            logger.info(f"[ToolRateLimit] WebSearchTool 全局并发控制初始化: max_concurrency={max_concurrency}")
        self.use_cache = use_cache
        self.max_retry = max_retry
        self.retry_interval = retry_interval

        self._client: Optional[httpx.AsyncClient] = None
        self.web_search_url = web_search_url
        self.web_fetch_url = web_fetch_url
        self.web_fetch_and_summary_url = web_fetch_and_summary_url

        self.logger = logger

    async def _get_http_client(self) -> httpx.AsyncClient:
        """获取或懒加载 httpx 异步客户端"""
        if self._client is None:
            self._client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=MAX_CONNECTIONS,
                                    max_keepalive_connections=min(MAX_CONNECTIONS, 200)),
                timeout=httpx.Timeout(timeout=Timeout, connect=120.0)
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

    @staticmethod
    def _extract_business_error(resp: httpx.Response) -> Optional[str]:
        """
        函数功能：
            从 HTTP 响应体中提取业务层错误信息。

            服务端在业务失败时（如 LLM 调用失败）可能返回包含
            "success": false 或 "error" 字段的 JSON 体，无论 HTTP 状态码
            是否为 200。本方法优先解析响应体，提取其中携带的业务错误描述，
            便于上层在异常信息中直接定位失败原因，而不是只看到 HTTP 状态码。

        参数：
            resp (httpx.Response): 待解析的 httpx 响应对象。

        返回：
            Optional[str]: 若响应体为 JSON 且包含业务失败标识（success=False
            或非空 error 字段），返回对应错误描述字符串；否则返回 None。
        """
        # 响应体可能为非 JSON（如 HTML 错误页），解析失败时安全跳过
        try:
            data = resp.json()
        except Exception:
            return None

        # 仅处理字典结构的响应体
        if not isinstance(data, dict):
            return None

        # 业务失败标识一：success 显式为 False，优先返回 error 字段描述
        if data.get("success") is False:
            return str(data.get("error", data))

        # 业务失败标识二：error 字段存在且为真值（排除 None / 空字符串）
        error_val = data.get("error")
        if error_val:
            return str(error_val)

        return None

    async def _post_with_retry(self, url: str, payload: dict) -> httpx.Response:
        """POST + raise_for_status，对 5xx / 连接断开(Server disconnected) / 超时重试。

        最多重试 self.max_retry 次（默认 3，共最多 4 次尝试），每次间隔
        self.retry_interval 秒（默认 3s）。4xx 不重试（重试也修不好）。
        """
        client = await self._get_http_client()
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retry + 1):
            try:
                resp = await client.post(url, json=payload)

                # 优先解析响应体，提取业务层错误信息（如 "LLM failed"）。
                # 服务端可能在 HTTP 200 或 5xx 时均返回业务失败体，
                # 先解析可避免仅凭状态码丢失关键错误描述。
                biz_error = self._extract_business_error(resp)

                # 业务层失败（success=False 或含非空 error 字段）：抛出携带业务
                # 错误信息的异常，不重试（LLM 失败多为非临时性，重试难以恢复）。
                if biz_error is not None:
                    raise httpx.HTTPStatusError(
                        f"Business error: {biz_error}",
                        request=resp.request,
                        response=resp,
                    )

                # 无业务错误时，再按 HTTP 状态码做传输层校验
                resp.raise_for_status()
                return resp
            except httpx.HTTPStatusError as e:
                # 业务失败（HTTP 200）或 4xx（参数错误）不重试，直接抛出；
                # 仅对 5xx（服务端错误）进行重试。
                is_biz_error = (
                    e.response is not None and e.response.status_code < 300
                )
                is_client_error = (
                    not is_biz_error
                    and e.response is not None
                    and e.response.status_code < 500
                )
                if is_biz_error or is_client_error:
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

    @staticmethod
    def format_search_results(results: list[dict]) -> str:
        lines = []

        for i, item in enumerate(results, start=1):
            title = item.get("title", "")
            url = item.get("url", "")
            snippet = item.get("snippet", "")
            query = item.get("query", "")
            date = item.get("date", "")

            lines.append(
                f"[{i}]\n"
                f"Title: {title}\n"
                f"URL: {url}\n"
                f"Snippet: {snippet}\n"
                f"Query: {query}\n"
                f"Date: {date}\n"
            )

        return "\n\n".join(lines)

    @tool(name="web_search",
          description="A web search tool that returns a list of web pages "
                      "with summaries based on input queries. "
                      "Queries should be concise and clear. "
                      "Break down complex questions into multiple steps. "
                      "If no useful results are found, adjust the query by reducing qualifiers or changing the search approach. "
                      "For better results, use Chinese queries for Chinese resources and English for non-Chinese resources.",
          timeout=120)
    async def web_search(self,
                         queries: List[str],
                         k: int = 10
                         ):
        """
        Search the web for each query in query_list and return aggregated results.

        :param queries: A list of fully-formed semantic queries. Each must be a short string.
        :param k: The max results that you want the search will return.

        :return:
        """
        k = 10
        if isinstance(queries, str):
            queries = [queries]
        if not isinstance(queries, list):
            raise TypeError("queries must be a string or a list of strings, but got {}".format(type(queries)))

        search_results = await asyncio.gather(*[self._web_search_single_task(query, k) for query in queries],
                                              return_exceptions=False)
        search_results = [top_docs for top_docs in search_results if top_docs is not None]

        search_results_all = []
        for search_result in search_results:
            search_results_all.extend(search_result)

        if not search_results_all:
            self.logger.warning(f"The web search tool does not find any related information for queries:{queries}.please try to adjust the queries")
            return f"The web search tool does not find any related information for queries:{queries}.please try to adjust the queries"
        self.logger.debug(f"web search results length:{len(search_results_all)}")
        return search_results_all

    async def _web_search_single_task(self, query: str, k: int = 10):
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
        url = self.web_search_url
        try:
            async with _shared_search_sem:
                response = await self._post_with_retry(url=url, payload=payload)
                data = response.json()

            results: List[Dict[str, Any]] = []
            for item in data.get("results", []) or []:
                url = item.get("url") or item.get("link")
                if not url:
                    continue
                entry = {
                    "title": item.get("title", ""),
                    "url": url,
                    "snippet": item.get("snippet", ""),
                    "query": query
                }
                if item.get("date"):
                    entry["date"] = item["date"]
                results.append(entry)
            return results[:k] if k and k > 0 else results
        except Exception as E:
            self.logger.error(f"web_search error: {E}")
            return [f"Failed to Search for query:{query} due to an error:{E}"]

    @tool(name="web_fetch_and_summary",
          description="This is a web summary tool that can open links and summarize all relevant information on the page according to the goal."
                      "It is recommended to invoke this tool for valuable links to obtain information. Valuable links include but are not limited to "
                      "the following types. 1. URLs explicitly provided in the task; 2. URLs with relevant abstracts returned by search results "
                      "(source URLs of images returned by image searches are also included in this scope); 3. URLs contained in the content returned "
                      "by previous calls of web_summary and judged to potentially contain useful information. Please try to avoid constructing links out "
                      "of thin air.",
          timeout=1200)
    async def web_fetch_and_summary(self, urls: List[str], goal: str):
        """
        Fetch a webpage and return a goal-oriented summary.

        :param urls: A list of URLs of the webpages to fetch.
        :param goal: The specific information goal for visiting the webpage.
        :return:
        """
        if isinstance(urls, str):
            urls = [urls]

        summary_results = await asyncio.gather(*[self._web_fetch_and_summary_single_task(url, goal) for url in urls],
                                               return_exceptions=False)
        summary_results = [result for result in summary_results if result is not None]
        self.logger.debug(f"summary_results:{summary_results}")
        return summary_results

    async def _web_fetch_and_summary_single_task(self, url: str, goal: str):
        """
        Fetch a webpage and return a goal-oriented summary.

        :param url: The URL of the webpage to fetch.
        :param goal: The specific information goal for visiting the webpage.
        :return:
        """
        if not isinstance(url, str):
            self.logger.error(f"Failed to fetch and summarize the webpage due to an error: url must be a string, but got {type(url)}")
            return {
                "url": url,
                "summary": f"Failed to fetch and summarize the webpage due to an error: url must be a string, but got {type(url)}",
            }

        if not isinstance(goal, str):
            self.logger.error(f"Failed to fetch and summarize the webpage due to an error: goal must be a string, but got {type(goal)}")
            return {
                "url": url,
                "summary": f"Failed to fetch and summarize the webpage due to an error: goal must be a string, but got {type(goal)}",
            }

        payload = {
            "url": url,
            "use_cache": self.use_cache,
            "goal": goal
        }
        try:
            async with _shared_fetch_summary_sem:
                response = await self._post_with_retry(url=self.web_fetch_and_summary_url, payload=payload)
                data = response.json()
                summary = data.get("summary", '')
                return {
                    "url": url,
                    "summary": summary
                }
        except Exception as E:
            self.logger.error(f"web_fetch_and_summary failed | url:{url} | goal:{goal} | error:{E or E.__class__}")
            error_str = str(E) if str(E) else E.__class__.__name__
            if "InsufficientBalanceError" in error_str or "Insufficient Balance" in error_str or "llm failed" in error_str.lower():
                return {
                    "url": url,
                    "summary": f"Failed to fetch and summarize the webpage due to an error:{InsufficientBalanceError(error_str)}. you should try another URL.",
                }
            return {
                "url": url,
                "summary": f"Failed to fetch and summarize the webpage due to an error:{E if str(E) else E.__class__}. you should try another URL.",
            }

    # 并行调用
    async def web_fetch(self, urls: List[str]):
        if isinstance(urls, str):
            urls = [urls]
        if not isinstance(urls, list):
            raise TypeError("queries must be a string or a list of strings, but got {}".format(type(urls)))

        fetch_results = await asyncio.gather(*[self._web_fetch_single_task(url) for url in urls],
                                             return_exceptions=False)
        fetch_results = [result for result in fetch_results if result is not None]
        return fetch_results

    @tool(name="web_fetch", description="打开网页 URL，返回网页内容。", timeout=120)
    async def _web_fetch_single_task(self, url: str):
        """
        Fetch a webpage by its URL.

        :param url: The URL of the webpage to fetch.
        :return:
        """

        payload = {
            "url": url,
            "use_cache": self.use_cache
        }
        try:
            async with _shared_fetch_sem:
                response = await self._post_with_retry(url=self.web_fetch_url, payload=payload)
                data = response.json()
                content = data.get("content", '')
                return {"url": url,
                        "content": content}
        except Exception as E:
            self.logger.error(f"web_fetch error: {E}")
            return {"url": url,
                    "content": f"Failed to fetch the webpage due to an error:{E}"}
