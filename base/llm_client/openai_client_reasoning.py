import os
import random

import httpx
from openai import AsyncOpenAI, OpenAI
from typing import Any, AsyncGenerator, Dict, Optional, List
import asyncio
import logging

import json
import time
from collections.abc import Mapping, Sequence
from typing import Any

from openai.types.chat import ChatCompletion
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


class OpenAIClient:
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
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        base_url = base_url or os.getenv("LITELLM_URL") or None
        global _shared_semaphore

        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.presence_penalty = presence_penalty
        self.max_completion_tokens = max_completion_tokens
        self.timeout = timeout

        http_client = httpx.AsyncClient(
            headers={
                # 要求服务端返回未压缩内容
                "Accept-Encoding": "identity",
            },
        )
        self.client = AsyncOpenAI(api_key=api_key,
                                  base_url=base_url,
                                  timeout=timeout,
                                  http_client=http_client)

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

        self.llm_global_params = {
            "model": model,
            "temperature": temperature,
            "top_p": top_p,
            "presence_penalty": presence_penalty,
            "max_completion_tokens": max_completion_tokens,
            "tool_choice": "auto"
        }
        logger.info(f"llm global config is {self.llm_global_params}")

    async def _wait_rate_slot(self) -> None:
        """请求间隔控制。isolated 实例跳过间隔（并发由自己的 semaphore 负责）。"""
        if self.isolated:
            return
        await _wait_for_rate_slot()

    async def invoke(self,
                     messages,
                     tools: Optional[List[ChatCompletionFunctionToolParam] | Dict[str, Any]] = None,
                     stream=False,
                     **kwargs):
        """
        非流式调用LLM

        所有 OpenAIClient 实例共享一个全局 Semaphore（控制并发数）
        和请求间隔控制（削峰填谷），避免瞬时集中请求触发 LLM 限流。

        重试策略：
        - 限流错误（429）：指数退避，base=5s, max=120s, 带随机抖动
        - 其他错误：固定随机延迟 3~12s
        """
        final_exception = ValueError("LLM max retries exceeded")
        for retry_idx in range(self.max_retries):
            try:
                # 先获取并发槽位，再等待请求间隔
                async with self._semaphore:
                    await self._wait_rate_slot()
                    response = await self.chat(
                        messages=messages,
                        tools=tools,
                        **kwargs,
                    )
                return response
            except Exception as E:
                # context超限则不可重试
                if _is_context_overflow(E):
                    self.logger.error(f"上下文长度超限，不可重试: {E}")
                    raise ContextExhaustedError(str(E)) from E

                # 区分限流错误，使用不同的退避策略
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
                        f"retry {retry_idx + 1}/{self.max_retries} | Timeout:{self.client.timeout}"
                    )
                await asyncio.sleep(wait_s)
                final_exception = E
        raise final_exception

    async def chat(self,
                   messages,
                   tools: Optional[List[ChatCompletionFunctionToolParam] | Dict[str, Any]] = None,
                   **kwargs):
        _eb = kwargs.pop("extra_body", None)
        # Request options are shared across agent turns.
        extra_body = dict(_to_dict(_eb)) if _eb is not None else {}
        reasoning = {
            "effort": extra_body.pop("reasoning_effort", None) or "high",
            "summary": extra_body.pop(
                "reasoning_summary", None) or "detailed",
            "context": "all_turns"
        }
        if "reasoning_effort" in kwargs:
            reasoning["effort"] = kwargs.pop("reasoning_effort")
        if "reasoning_summary" in kwargs:
            reasoning["summary"] = kwargs.pop("reasoning_summary")
        # thinking_budget: caller kwarg 优先，其次 extra_body
        thinking_budget = kwargs.pop("thinking_budget", None)
        if thinking_budget is None:
            thinking_budget = extra_body.pop("thinking_budget", None)
        if thinking_budget is not None:
            reasoning["budget_tokens"] = thinking_budget
        kwargs.pop("stream", None)
        kwargs.update(**dict(
                reasoning=reasoning,
                prompt_cache_key="search-agent:v1",
                prompt_cache_options={"mode": "implicit", "ttl": "30m"},
                stream=False,
                store=False,
            ))
        self.logger.debug(f"openai kwargs:{kwargs}")
        params = {
            **self.llm_global_params,
            **kwargs
        }

        # 非 reasoning 模型可以显式传 capture_reasoning=False
        capture_reasoning = params.pop(
            "capture_reasoning",
            True,
        )

        request = chat_params_to_responses_params(
            params,
            capture_reasoning=capture_reasoning,
        )

        # reasoning item 要能跨轮回放，必须拿到 encrypted_content。
        # 官方 OpenAI 需要显式 include 才会返回该字段。
        if capture_reasoning:
            include = list(request.get("include") or [])
            if "reasoning.encrypted_content" not in include:
                include.append("reasoning.encrypted_content")
            request["include"] = include

        request["input"] = (
            chat_messages_to_responses_input(messages)
        )

        converted_tools = chat_tools_to_responses_tools(tools)

        if converted_tools:
            request["tools"] = converted_tools
        self.logger.debug(f"openai request:{request}")
        responses_response = await self.client.responses.create(**request)

        chat_response = responses_to_chat_completion(responses_response)
        self.logger.debug(f"openai responses_response:{responses_response}")
        self.logger.debug(f"openai chat_response:{chat_response}")
        return chat_response


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """同时读取 dict 和 OpenAI Pydantic 对象。"""
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_dict(obj: Any) -> dict[str, Any]:
    """将 dict 或 Pydantic 对象转换为普通字典。"""
    if obj is None:
        return {}

    if isinstance(obj, Mapping):
        return dict(obj)

    if hasattr(obj, "model_dump"):
        return obj.model_dump(exclude_none=True)

    if hasattr(obj, "dict"):
        return obj.dict(exclude_none=True)

    raise TypeError(f"无法转换为 dict: {type(obj)!r}")


def _json_arguments(value: Any) -> str:
    """确保工具参数始终是 JSON 字符串。"""
    if isinstance(value, str):
        return value

    return json.dumps(value or {}, ensure_ascii=False)


# ----------------------------------------------------------------------
# Chat messages -> Responses input
# ----------------------------------------------------------------------

def _convert_chat_content(content: Any) -> Any:
    """转换 Chat 文本、图片和文件 content。"""
    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if not isinstance(content, Sequence) or isinstance(
            content,
            (bytes, bytearray),
    ):
        return str(content)

    converted: list[dict[str, Any]] = []

    for raw_part in content:
        part = _to_dict(raw_part)
        part_type = part.get("type")

        if part_type in {"text", "input_text", "output_text"}:
            converted.append(
                {
                    "type": "input_text",
                    "text": part.get("text", ""),
                }
            )

        elif part_type in {"image_url", "input_image"}:
            image = part.get("image_url", "")

            if isinstance(image, Mapping):
                image_url = image.get("url", "")
                detail = image.get("detail")
            else:
                image_url = image
                detail = part.get("detail")

            image_part: dict[str, Any] = {
                "type": "input_image",
                "image_url": image_url,
            }

            if detail:
                image_part["detail"] = detail

            converted.append(image_part)

        elif part_type in {"file", "input_file"}:
            file_info = part.get("file", part)

            file_part: dict[str, Any] = {
                "type": "input_file",
            }

            for key in ("file_id", "file_data", "file_url", "filename"):
                if file_info.get(key) is not None:
                    file_part[key] = file_info[key]

            converted.append(file_part)

        elif part_type == "refusal":
            # 历史 assistant refusal 作为普通文本传回
            converted.append(
                {
                    "type": "input_text",
                    "text": part.get("refusal", ""),
                }
            )

        else:
            raise ValueError(
                f"暂不支持的 Chat content part: {part_type!r}"
            )

    return converted


import json
from copy import deepcopy
from typing import Any


# tool result 文本中残留图片的占位符，避免 base64 被序列化进文本
_IMAGE_PLACEHOLDER = "[image omitted]"


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(
            content,
            (bytes, bytearray),
    ):
        # 多模态 content 列表：拼接文本部分，图片替换为占位符
        text_parts = []
        for part in content:
            part = _to_dict(part)
            if part.get("type") in {"text", "input_text", "output_text"}:
                text_parts.append(part.get("text", ""))
            elif part.get("type") in {"image_url", "input_image"}:
                text_parts.append(_IMAGE_PLACEHOLDER)
            else:
                text_parts.append(
                    json.dumps(part, ensure_ascii=False,
                               separators=(",", ":"))
                )
        return "\n".join(text_parts)
    return json.dumps(content, ensure_ascii=False, separators=(",", ":"))


def normalize_chat_tool_messages(messages: list[dict]) -> list[dict]:
    """
    Group tool results with their assistant tool call and preserve intervening
    user messages, including images, as separate messages in their original order.
    """

    normalized: list[dict] = []
    pending_tool_call_ids: set[str] = set()

    # 本轮工具调用尚未全部返回期间插入的 user 消息，待本轮结束后发出
    deferred_user_messages: list[dict] = []

    for index, original_message in enumerate(messages):
        message = deepcopy(original_message)
        role = message.get("role")

        # 当前没有未完成的工具调用
        if not pending_tool_call_ids:
            if role == "tool":
                raise ValueError(
                    f"messages[{index}] 是孤立的 tool 消息，"
                    f"tool_call_id={message.get('tool_call_id')!r}"
                )

            normalized.append(message)

            if role == "assistant" and message.get("tool_calls"):
                tool_call_ids = [
                    tool_call.get("id")
                    for tool_call in message["tool_calls"]
                ]

                if (
                        None in tool_call_ids
                        or len(tool_call_ids) != len(set(tool_call_ids))
                ):
                    raise ValueError(
                        f"messages[{index}] 的 tool_call id 缺失或重复"
                    )

                pending_tool_call_ids = set(tool_call_ids)

            continue

        # 当前存在尚未返回结果的工具调用
        if role == "tool":
            tool_call_id = message.get("tool_call_id")

            if tool_call_id not in pending_tool_call_ids:
                raise ValueError(
                    f"messages[{index}] 的 tool_call_id={tool_call_id!r} "
                    f"无法匹配待处理调用："
                    f"{sorted(pending_tool_call_ids)}"
                )

            normalized.append(message)

            pending_tool_call_ids.remove(tool_call_id)

            if not pending_tool_call_ids:
                # 本轮工具结果已全部就位，插入期间暂存的 user 消息
                normalized.extend(deferred_user_messages)
                deferred_user_messages.clear()

            continue

        if role == "user":
            # 无论位于首个 tool result 之前还是两个 tool result 之间，
            # 都暂存到本轮全部 tool result 之后
            deferred_user_messages.append(message)
            continue

        raise ValueError(
            f"messages[{index}] 在工具调用尚未完成时插入了 "
            f"role={role!r}，待处理调用："
            f"{sorted(pending_tool_call_ids)}"
        )

    if pending_tool_call_ids:
        raise ValueError(
            "消息历史缺少以下工具结果："
            f"{sorted(pending_tool_call_ids)}"
        )

    return normalized


def chat_messages_to_responses_input(
        messages: Sequence[Any],
) -> list[dict[str, Any]]:
    """将完整 Chat 历史转换成 Responses input items。"""
    items: list[dict[str, Any]] = []
    messages = normalize_chat_tool_messages(messages)

    for raw_message in messages:
        message = _to_dict(raw_message)
        role = message.get("role")

        if role in {"system", "developer", "user"}:
            items.append(
                {
                    "type": "message",
                    "role": role,
                    "content": _convert_chat_content(
                        message.get("content")
                    ),
                }
            )
            continue

        if role == "assistant":
            content = message.get("content")
            raw_tool_calls = message.get("tool_calls") or []

            # 有 output_items 就直接原样回放，不再根据 content / tool_calls
            # 重建：响应保存的是什么，下一轮就原封不动地拼回去。否则同一条
            # assistant 输出会被拼两次（content 一次、output_items 一次）。
            output_items = message.get("output_items")
            if output_items:
                for raw_item in output_items:
                    items.append(_to_dict(raw_item))
                continue

            # 兼容旧记录：只有 reasoning_items，没有完整 output 序列
            for raw_item in message.get("reasoning_items") or []:
                items.append(_to_dict(raw_item))

            # assistant 可能只有 tool_calls，没有文本
            if content not in (None, "", []):
                items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": _convert_chat_content(content),
                    }
                )

            for raw_tool_call in raw_tool_calls:
                tool_call = _to_dict(raw_tool_call)
                function = _to_dict(tool_call.get("function"))

                call_id = tool_call.get("id")
                if not call_id:
                    raise ValueError(
                        "assistant.tool_calls 中缺少 id，"
                        "无法与后续 tool message 对应"
                    )

                items.append(
                    {
                        "type": "function_call",
                        "call_id": call_id,
                        "name": function["name"],
                        "arguments": _json_arguments(
                            function.get("arguments")
                        ),
                    }
                )

            continue

        if role == "tool":
            # tool content 可能是纯文本，也可能是 embed 模式下的
            # 多模态列表（文本 + 图片）。Responses API 的
            # function_call_output 只接受字符串，因此将图片提取为
            # 紧随其后的独立 user 消息（input_image 通道），
            # 避免 base64 被序列化进文本导致 token 数量级膨胀
            content = message.get("content")
            converted_output = _convert_chat_content(content)
            text_parts = [
                part.get("text", "")
                for part in converted_output
                if isinstance(part, dict)
                and part.get("type") == "input_text"
            ]
            image_parts = [
                part
                for part in converted_output
                if isinstance(part, dict)
                and part.get("type") == "input_image"
            ]

            output_text = (
                _content_to_text(content)
                if isinstance(content, str) or content is None
                else "\n".join(text_parts)
            )

            items.append({
                "type": "function_call_output",
                "call_id": message["tool_call_id"],
                "output": output_text,
            })

            if image_parts:
                items.append({
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "Below are the images returned by the tool, "
                                    "please continue analysis based on the image content.",
                        },
                        *image_parts,
                    ],
                })

            continue

        raise ValueError(f"暂不支持的 Chat role: {role!r}")

    return items


# ----------------------------------------------------------------------
# Chat tools -> Responses tools
# ----------------------------------------------------------------------

def chat_tools_to_responses_tools(
        tools: Sequence[Any] | None,
) -> list[dict[str, Any]]:
    """
    Chat:
    {
        "type": "function",
        "function": {
            "name": "...",
            "description": "...",
            "parameters": {...},
            "strict": True
        }
    }

    Responses:
    {
        "type": "function",
        "name": "...",
        "description": "...",
        "parameters": {...},
        "strict": True
    }
    """
    converted: list[dict[str, Any]] = []

    for raw_tool in tools or []:
        tool = _to_dict(raw_tool)

        if tool.get("type") == "function" and "function" in tool:
            function = _to_dict(tool["function"])
            converted.append(
                {
                    "type": "function",
                    **function,
                }
            )
        else:
            # 已经是 Responses 内置工具格式
            converted.append(tool)

    return converted


def _convert_tool_choice(tool_choice: Any) -> Any:
    """转换指定函数调用格式。"""
    if not isinstance(tool_choice, Mapping):
        return tool_choice

    tool_choice = dict(tool_choice)

    if (
            tool_choice.get("type") == "function"
            and "function" in tool_choice
    ):
        function = _to_dict(tool_choice["function"])

        return {
            "type": "function",
            "name": function["name"],
        }

    return tool_choice


# ----------------------------------------------------------------------
# Chat params -> Responses params
# ----------------------------------------------------------------------

def _convert_response_format(
        response_format: Any,
) -> dict[str, Any]:
    """response_format -> text.format。"""
    response_format = _to_dict(response_format)

    if response_format.get("type") != "json_schema":
        return response_format

    json_schema = _to_dict(
        response_format.get("json_schema")
    )

    return {
        "type": "json_schema",
        **json_schema,
    }


def chat_params_to_responses_params(
        params: Mapping[str, Any],
        *,
        capture_reasoning: bool,
) -> dict[str, Any]:
    """转换 Chat Completions 参数。"""
    result = dict(params)

    if result.get("stream"):
        raise ValueError(
            "当前适配器是非流式版本；"
            "stream=True 需要按 Responses 事件单独聚合。"
        )

    # Responses 不支持一次返回 n 个候选
    n = result.pop("n", 1)
    if n != 1:
        raise ValueError(
            "Responses API 不支持 n；"
            "如需多个候选，请分别发起请求。"
        )

    # 最大输出 token
    if "max_completion_tokens" in result:
        result["max_output_tokens"] = result.pop(
            "max_completion_tokens"
        )
        result.pop("max_tokens", None)

    elif "max_tokens" in result:
        result["max_output_tokens"] = result.pop(
            "max_tokens"
        )

    # reasoning_effort -> reasoning.effort
    reasoning = _to_dict(result.pop("reasoning", None))

    if "reasoning_effort" in result:
        reasoning["effort"] = result.pop(
            "reasoning_effort"
        )

    # 要获取 reasoning_content，必须要求返回 reasoning summary
    if capture_reasoning:
        reasoning.setdefault("summary", "auto")

    if reasoning:
        result["reasoning"] = reasoning

    # response_format / verbosity -> text
    text_config = _to_dict(result.pop("text", None))

    if "response_format" in result:
        text_config["format"] = _convert_response_format(
            result.pop("response_format")
        )

    if "verbosity" in result:
        text_config["verbosity"] = result.pop("verbosity")

    if text_config:
        result["text"] = text_config

    if "tool_choice" in result:
        result["tool_choice"] = _convert_tool_choice(
            result["tool_choice"]
        )

    # Responses API 没有等价语义的 Chat 参数
    unsupported = {
        "stop": (None, [], ""),
        "frequency_penalty": (None, 0, 0.0),
        "presence_penalty": (None, 0, 0.0),
        "logit_bias": (None, {}),
        "seed": (None,),
    }

    for name, neutral_values in unsupported.items():
        if name not in result:
            continue

        value = result.pop(name)

        if value not in neutral_values:
            raise ValueError(
                f"Responses API 不兼容 Chat 参数 "
                f"{name}={value!r}"
            )

    # Responses 直接使用 top_logprobs
    logprobs = result.pop("logprobs", None)

    if logprobs is True and "top_logprobs" not in result:
        result["top_logprobs"] = 0

    return result


# ----------------------------------------------------------------------
# Responses output -> ChatCompletion
# ----------------------------------------------------------------------



def responses_to_chat_completion(
        response: Any,
) -> ChatCompletion:
    """将 Responses 输出转换为 ChatCompletion。"""
    text_parts: list[str] = []
    refusal_parts: list[str] = []
    reasoning_parts: list[str] = []
    output_items: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []

    for item in _get(response, "output", []) or []:
        item_type = _get(item, "type")

        # 响应原样保存，下一轮原样拼回 input，不做任何字段重建。
        output_items.append(_to_dict(item))

        if item_type == "reasoning":
            # 少数兼容服务可能直接返回 reasoning_text
            reasoning_text = [
                _get(part, "text", "")
                for part in (_get(item, "content", []) or [])
                if _get(part, "text")
            ]

            # OpenAI 官方模型通常返回 reasoning summary
            reasoning_summary = [
                _get(part, "text", "")
                for part in (_get(item, "summary", []) or [])
                if _get(part, "text")
            ]

            reasoning_parts.extend(
                reasoning_text or reasoning_summary
            )

        elif item_type == "message":
            content = _get(item, "content", []) or []

            if isinstance(content, str):
                text_parts.append(content)
                continue

            for part in content:
                part_type = _get(part, "type")

                if part_type == "output_text":
                    text_parts.append(
                        _get(part, "text", "")
                    )

                elif part_type == "refusal":
                    refusal_parts.append(
                        _get(part, "refusal", "")
                    )

        elif item_type == "function_call":
            tool_calls.append(
                {
                    # Chat 的 tool_call.id 对应 Responses call_id
                    "id": (
                            _get(item, "call_id")
                            or _get(item, "id")
                    ),
                    "type": "function",
                    "function": {
                        "name": _get(item, "name", ""),
                        "arguments": _json_arguments(
                            _get(item, "arguments", "{}")
                        ),
                    },
                }
            )

    # 纯文本响应的兜底处理
    if not text_parts:
        output_text = _get(response, "output_text", "")

        if output_text:
            text_parts.append(output_text)

    message: dict[str, Any] = {
        "role": "assistant",
        "content": (
            "\n".join(text_parts)
            if text_parts
            else None
        ),
        # 自定义 Chat 扩展字段
        "reasoning_content": (
            "\n".join(reasoning_parts)
            if reasoning_parts
            else None
        ),
    }

    if refusal_parts:
        message["refusal"] = "\n".join(refusal_parts)

    # 完整且有序的 output items，供下一轮 chat_messages_to_responses_input 原序回放
    if output_items:
        message["output_items"] = output_items

    if tool_calls:
        message["tool_calls"] = tool_calls

    status = _get(response, "status")
    incomplete_details = _get(
        response,
        "incomplete_details",
    )
    incomplete_reason = _get(
        incomplete_details,
        "reason",
    )

    if tool_calls:
        finish_reason = "tool_calls"
    elif (
            status == "incomplete"
            and incomplete_reason == "max_output_tokens"
    ):
        finish_reason = "length"
    elif (
            status == "incomplete"
            and incomplete_reason == "content_filter"
    ):
        finish_reason = "content_filter"
    else:
        finish_reason = "stop"

    payload: dict[str, Any] = {
        "id": _get(response, "id", ""),
        "object": "chat.completion",
        "created": int(
            _get(response, "created_at", time.time())
        ),
        "model": _get(response, "model", ""),
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
                "logprobs": None,
            }
        ],
    }

    # Responses usage -> ChatCompletion usage
    usage = _get(response, "usage")

    if usage is not None:
        input_details = _to_dict(
            _get(usage, "input_tokens_details")
        )
        output_details = _to_dict(
            _get(usage, "output_tokens_details")
        )

        token_usage = {
            "prompt_tokens": _get(
                usage,
                "input_tokens",
                0,
            ),
            "completion_tokens": _get(
                usage,
                "output_tokens",
                0,
            ),
            "total_tokens": _get(
                usage,
                "total_tokens",
                0,
            ),
            # 包含 cached_tokens
            "prompt_tokens_details": (
                    input_details or None
            ),
            # 包含 reasoning_tokens
            "completion_tokens_details": (
                    output_details or None
            ),
        }

        # 标准 ChatCompletion 字段
        payload["usage"] = token_usage

        # Expose usage under both response field names.
        payload["token_usage"] = token_usage

    return ChatCompletion(**payload)
