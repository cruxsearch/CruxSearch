import os
import time
import random

from openai import AsyncOpenAI, OpenAI
from typing import Any, AsyncGenerator, Dict, Optional, List
import asyncio
import logging

from openai.types.chat import ChatCompletionFunctionToolParam

from base.exception_type import ContextExhaustedError

_CONTEXT_OVERFLOW_KEYWORDS = (
    "maximum context length",
    "context length",
    "context window",
    "reduce the length of the input",
    "input is too long",
    "exceeds the maximum",
)

# ---- 模块级全局限流控制（所有 OpenAIClient 实例共享） ----
_shared_semaphore: Optional[asyncio.Semaphore] = None
_rate_limit_lock = asyncio.Lock()
_last_request_time: float = 0.0

# 任意两次 LLM 请求之间的最小间隔（秒），用于削峰填谷
_MIN_REQUEST_INTERVAL = 0.5


def _is_rate_limit_error(exc: Exception) -> bool:
    """判断异常是否为 LLM 限流错误（HTTP 429 或包含限流关键词）。"""
    try:
        from openai import RateLimitError
    except ImportError:
        RateLimitError = None  # type: ignore
    if RateLimitError is not None and isinstance(exc, RateLimitError):
        return True
    msg = str(exc).lower()
    return any(k in msg for k in ("rate limit", "rate_limit", "too many requests", "429"))


def _is_context_overflow(exc: Exception) -> bool:
    try:
        from openai import BadRequestError
    except ImportError:
        BadRequestError = None  # type: ignore
    if BadRequestError is not None and isinstance(exc, BadRequestError):
        msg = str(exc).lower()
        return any(k in msg for k in _CONTEXT_OVERFLOW_KEYWORDS)
    return False


async def _wait_for_rate_slot() -> None:
    """
    模块级请求间隔控制：确保任意两次 LLM 请求之间有至少 _MIN_REQUEST_INTERVAL 秒的间隔。
    所有 OpenAIClient 实例共享同一个时钟和锁。
    """
    global _last_request_time
    async with _rate_limit_lock:
        elapsed = time.monotonic() - _last_request_time
        if elapsed < _MIN_REQUEST_INTERVAL:
            await asyncio.sleep(_MIN_REQUEST_INTERVAL - elapsed)
        _last_request_time = time.monotonic()


class BaseLLMClient:
    def __init__(self,
                 model,
                 api_key,
                 base_url,
                 logger: logging.Logger,
                 temperature: Optional[float] = None,
                 top_p: Optional[float] = None,
                 presence_penalty: Optional[float] = None,
                 max_completion_tokens: Optional[int] = None,
                 timeout: Optional[int] = None,
                 max_parallel: int = 1,
                 max_retries: int = 3,
                 isolated: bool = False):
        global _shared_semaphore

        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.presence_penalty = presence_penalty
        self.max_completion_tokens = max_completion_tokens
        self.timeout = timeout

        self.client = self._create_client(api_key, base_url)

        if isolated:
            # 独立并发池：不参与进程级全局 semaphore，也不受全局请求间隔约束。
            # 用于 judge 这类与采样不共享配额的旁路模型。
            self._semaphore = asyncio.Semaphore(max_parallel)
            logger.info(f"[GlobalRateLimit] 使用独立并发控制（isolated）: max_parallel={max_parallel}")
        else:
            if _shared_semaphore is None:
                _shared_semaphore = asyncio.Semaphore(max_parallel)
                logger.info(f"[GlobalRateLimit] 初始化全局 LLM 并发控制: max_parallel={max_parallel}")
            else:
                logger.info(f"[GlobalRateLimit] 复用已有全局 LLM 并发控制 (当前 max_parallel={max_parallel} 被忽略，"
                            f"已由首个实例设定)")
            self._semaphore = _shared_semaphore

        self.isolated = isolated
        self.max_retries = max_retries
        self.logger = logger
        self.stream_flag = True

        self.llm_global_params = {
            "model": model,
            "temperature": temperature,
            "top_p": top_p,
            "presence_penalty": presence_penalty,
            "max_completion_tokens": max_completion_tokens,
            "tool_choice": "auto",
        }
        logger.info(f"llm global config is {self.llm_global_params}")

    def _create_client(self, api_key, base_url):
        return AsyncOpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"),
                           base_url=base_url or os.getenv("LITELLM_URL") or None,
                           timeout=self.timeout)

    # ------------------------------------------------------------------
    # 子类须实现的两个底层调用钩子：
    #   _call_llm        —— 非流式，返回标准 ChatCompletion（Pydantic 对象）
    #   _call_llm_stream —— 流式，聚合后 yield 标准 ChatCompletion（通常只 yield 一次）
    # 由 BaseLLMClient.invoke() 统一负责：并发槽位 / 请求间隔 / 重试退避。
    # 子类按各自底层 API（chat.completions / responses / 原生 SDK）分别实现，
    # 避免把特定 API 的流式实现强加给所有 client。
    # ------------------------------------------------------------------
    async def _call_llm(self, messages, tools=None, **kwargs):
        """非流式调用钩子，子类实现。返回 ChatCompletion。"""
        raise NotImplementedError

    async def _call_llm_stream(self, messages, tools=None, **kwargs):
        """流式调用钩子，子类实现。yield 聚合后的 ChatCompletion。"""
        raise NotImplementedError
        yield  # noqa: E704 —— 标记为 async generator，避免被识别为普通协程

    async def invoke(self,
                     messages,
                     tools: Optional[List[ChatCompletionFunctionToolParam] | Dict[str, Any]] = None,
                     stream=False,
                     **kwargs):
        """
        LLM 调用统一入口：负责全局并发槽位 + 请求间隔削峰 + 重试退避。

        调用策略（优先流式，失败降级非流式）：
            1. 默认走流式：_call_llm_stream 逐 chunk 聚合，最终得到与非流式
               完全一致的 ChatCompletion 对象返回给上层；
            2. 流式在重试次数耗尽后仍失败（含流内 error 事件、聚合结果缺失），
               自动降级调用一次非流式 _call_llm，返回其原始 ChatCompletion。
        因此上层拿到的永远是完整的、非流式语义的最终结果，与是否流式无关。

        所有 client 实例共享一个全局 Semaphore（控制并发数）
        和请求间隔控制（削峰填谷），避免瞬时集中请求触发 LLM 限流。

        重试策略：
        - 限流错误（429）：指数退避，base=5s, max=120s, 带随机抖动
        - 其他错误：固定随机延迟 3~12s

        参数：
            messages: 消息列表（子类可自行做格式转换）。
            tools: 工具 schema（OpenAI function 格式或 None）。
            stream: 显式流式开关；None 时回退到 self.stream_flag。
            **kwargs: 透传给底层调用钩子的额外参数（如 extra_body）。

        返回：
            ChatCompletion（非流式 / 流式聚合后统一为此类型）。
        """
        use_stream = stream if stream is not None else self.stream_flag
        if "reasoning_effort" in kwargs.get("extra_body",{}):
            reasoning_effort = kwargs.get("extra_body")["reasoning_effort"]
            if reasoning_effort.lower()=="none":
                kwargs["extra_body"]["enable_thinking"]=False
            else:
                kwargs["reasoning_effort"] =reasoning_effort

        self.logger.info(f"llm chat:{kwargs}")
        if not use_stream:
            return await self._invoke_with_retry(messages, tools=tools, use_stream=False, **kwargs)

        try:
            return await self._invoke_with_retry(messages, tools=tools, use_stream=True, **kwargs)
        except ContextExhaustedError:
            # 上下文超限重试无意义，降级非流式同样会失败，直接抛出
            raise
        except Exception as E:
            self.logger.error(
                f"流式调用重试 {self.max_retries} 次后仍失败，降级为非流式调用: "
                f"{type(E).__name__}: {E}"
            )
            # 非流式调用内部仍带完整重试；若它再失败则抛出其自身异常
            return await self._invoke_with_retry(messages, tools=tools, use_stream=False, **kwargs)

    async def _wait_rate_slot(self) -> None:
        """
        请求间隔控制。isolated 实例完全跳过间隔（并发上限由它自己的
        semaphore 负责），否则 0.5s 的节流会让 judge 的并发形同虚设。
        非 isolated 实例走模块级共享时钟，保持原有削峰填谷行为。
        """
        if self.isolated:
            return
        await _wait_for_rate_slot()

    async def _invoke_with_retry(self, messages, tools, use_stream: bool, **kwargs):
        """按 use_stream 分派到底层钩子，并执行并发控制 / 间隔 / 重试退避。"""
        final_exception = ValueError("LLM max retries exceeded")
        for retry_idx in range(self.max_retries):
            try:
                async with self._semaphore:
                    await self._wait_rate_slot()
                    if use_stream:
                        self.logger.info("使用流式调用接口")
                        response = await self._collect_stream(
                            self._call_llm_stream(messages, tools=tools, **kwargs))
                    else:
                        self.logger.info("使用非流式调用接口")
                        response = await self._call_llm(
                            messages, tools=tools, **kwargs)
                return response
            except Exception as E:
                if _is_context_overflow(E):
                    self.logger.error(f"上下文长度超限，不可重试: {E}")
                    raise ContextExhaustedError(str(E)) from E

                is_rate_limited = _is_rate_limit_error(E)
                if is_rate_limited:
                    # 指数退避：5s * 2^retry，上限 120s，加 ±25% 随机抖动
                    base = 5.0 * (2 ** retry_idx)
                    wait_s = min(base, 120.0) * (0.75 + random.random() * 0.5)
                    self.logger.warning(
                        f"[RateLimit] 限流错误, 指数退避 {wait_s:.1f}s | "
                        f"retry {retry_idx + 1}/{self.max_retries}"
                    )
                else:
                    wait_s = 2 + random.uniform(1, 10)
                    self.logger.error(
                        f"llm invoke error: {E}, {wait_s:.1f}s后重试 | "
                        f"retry {retry_idx + 1}/{self.max_retries} | "
                        f"stream:{use_stream} | Timeout:{self.client.timeout}"
                    )
                await asyncio.sleep(wait_s)
                final_exception = E
        raise final_exception

    @staticmethod
    async def _collect_stream(agen):
        """
        消费 _call_llm_stream 的 async generator：
        - 跳过增量事件 dict（reasoning_delta/answer_delta/tool_call_delta/usage）；
        - 遇到 error 事件立即抛异常（聚合器内部吞掉了异常并以事件形式返回，
          这里必须显式抛出，否则上层会拿到 None 而误以为成功）；
        - 返回最后一条聚合结果（ChatCompletion），保证与非流式返回类型一致。
        """
        last = None
        async for item in agen:
            if isinstance(item, dict):
                if item.get("type") == "error":
                    raise RuntimeError(f"流式调用出错: {item.get('message')}")
                continue
            last = item
        if last is None:
            raise RuntimeError("流式调用未返回聚合结果")
        return last