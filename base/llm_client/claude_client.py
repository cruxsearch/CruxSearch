import json
import os
import re
import time
import random

from openai import AsyncOpenAI, OpenAI
from typing import Any, AsyncGenerator, Dict, Optional, List
import asyncio
import logging

from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletion
from anthropic import AsyncAnthropic, Anthropic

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


class ClaudeClient:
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
        if os.getenv("ANTHROPIC_API_KEY"):
            api_key = os.environ["ANTHROPIC_API_KEY"]
            base_url = os.getenv("ANTHROPIC_BASE_URL") or None
        else:
            base_url = base_url or os.getenv("LITELLM_URL")
            if not base_url:
                raise ValueError("Set ANTHROPIC_API_KEY for Anthropic, or configure a Messages-compatible endpoint with LITELLM_URL and OPENAI_API_KEY.")
            api_key = api_key or os.getenv("OPENAI_API_KEY")

        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.presence_penalty = presence_penalty
        self.max_completion_tokens = max_completion_tokens
        self.timeout = timeout

        self.client = AsyncAnthropic(api_key=api_key,
                                     base_url=base_url,
                                     timeout=timeout,
                                     default_headers={"Accept-Encoding": "identity"})

        if isolated:
            # 独立并发池：不参与进程级全局 semaphore，也不受全局请求间隔约束。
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
        # kwargs 覆盖全局参数；extra_body（AgentConfig.extra_body）里的
        # thinking_budget / reasoning_effort 等透传键优先级最高。
        kwargs.setdefault("output_config", {"effort": "high"})
        _eb = kwargs.pop("extra_body", None)
        # Request options are shared across agent turns.
        extra_body = dict(_to_dict(_eb)) if _eb is not None else {}
        reasoning_effort = kwargs.pop("reasoning_effort", None)
        if reasoning_effort is None:
            reasoning_effort = extra_body.pop("reasoning_effort", None)
        thinking_budget = kwargs.pop("thinking_budget", None)
        if thinking_budget is None:
            thinking_budget = extra_body.pop("thinking_budget", None)

        thinking = _to_dict(kwargs.pop("thinking", None)) if kwargs.get("thinking") is not None else None
        if reasoning_effort:
            output_config = dict(kwargs.pop("output_config", None) or {})
            output_config["effort"]=reasoning_effort
            kwargs["output_config"] = output_config
            kwargs["reasoning_effort"] = reasoning_effort
        if thinking is None:
            thinking = {"type": "adaptive", "display": "summarized"}
        if thinking_budget is not None:
            thinking.setdefault("budget_tokens", thinking_budget)
        kwargs["thinking"] = thinking

        kwargs["max_tokens"] = 64000
        kwargs.pop("stream", None)

        openai_params = {
            **self.llm_global_params,
            **kwargs,
        }

        system, anthropic_messages = openai_messages_to_anthropic(
            messages
        )

        anthropic_tools = openai_tools_to_anthropic(
            tools
        )
        self.logger.debug("openai request params is {params}".format(params=openai_params))
        anthropic_params = openai_params_to_anthropic(
            openai_params
        )
        self.logger.debug("anthropic request params is {params}".format(params=anthropic_params))
        request_params = {
            **anthropic_params,
            "messages": anthropic_messages,
            "cache_control":{"type": "ephemeral"},
        }

        if system:
            request_params["system"] = system

        if anthropic_tools:
            request_params["tools"] = anthropic_tools
        self.logger.debug(f"openai request:{messages}")
        self.logger.debug(f"anthropic request:{request_params}")
        anthropic_response = await self.client.messages.create(
            **request_params
        )
        self.logger.debug(f"anthropic response:{anthropic_response}")

        # 转回 OpenAI ChatCompletion
        response = anthropic_response_to_openai(
            anthropic_response
        )
        self.logger.debug(f"openai response:{response}")
        return response


def _to_dict(value: Any) -> dict:
    """同时兼容普通 dict 和 OpenAI/Anthropic 的 Pydantic 对象。"""
    if isinstance(value, dict):
        return value

    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)

    if hasattr(value, "dict"):
        return value.dict(exclude_none=True)

    raise TypeError(f"无法转换为 dict: {type(value)!r}")


def _stringify(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, str):
        return value

    return json.dumps(value, ensure_ascii=False)


# ============================================================
# OpenAI content -> Anthropic content blocks
# ============================================================

def _openai_content_to_anthropic(content: Any) -> list[dict]:
    if content is None:
        return []

    if isinstance(content, str):
        if not content:
            return []
        return [{"type": "text", "text": content}]

    if not isinstance(content, list):
        return [{"type": "text", "text": _stringify(content)}]

    blocks: list[dict] = []

    for raw_part in content:
        part = _to_dict(raw_part)
        part_type = part.get("type")

        # OpenAI Chat Completions 文本格式
        if part_type in {"text", "input_text"}:
            text = part.get("text", "")
            if text:
                blocks.append({
                    "type": "text",
                    "text": text,
                })
            continue

        # OpenAI Chat Completions 图片格式
        if part_type in {"image_url", "input_image"}:
            image_url = part.get("image_url")

            if isinstance(image_url, dict):
                url = image_url.get("url")
            else:
                url = image_url

            if not url:
                raise ValueError(f"image_url 缺少 url: {part}")

            # data:image/jpeg;base64,...
            match = re.match(
                r"^data:(?P<media_type>[^;]+);base64,(?P<data>.*)$",
                url,
                flags=re.DOTALL,
            )

            if match:
                blocks.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": match.group("media_type"),
                        "data": match.group("data"),
                    },
                })
            else:
                # Anthropic 目前支持 URL image source
                blocks.append({
                    "type": "image",
                    "source": {
                        "type": "url",
                        "url": url,
                    },
                })

            continue

        raise ValueError(
            f"暂未适配的 OpenAI content 类型: {part_type!r}"
        )

    return blocks


def _system_content_to_text(content: Any) -> str:
    """Anthropic 顶层 system 这里只保留文本内容。"""
    blocks = _openai_content_to_anthropic(content)

    texts = [
        block["text"]
        for block in blocks
        if block.get("type") == "text"
    ]

    return "\n".join(texts)


# ============================================================
# OpenAI messages -> Anthropic messages
# ============================================================

def openai_messages_to_anthropic(
        messages: list[Any],
) -> tuple[str | None, list[dict]]:
    """
    转换规则：

    OpenAI system/developer
        -> Anthropic 顶层 system

    OpenAI assistant.tool_calls
        -> Anthropic assistant.content[].tool_use

    OpenAI role=tool
        -> Anthropic user.content[].tool_result

    anthropic_content 是本适配器添加的扩展字段，用于原样保存
    thinking/signature/tool_use 等 Anthropic content blocks。
    """
    system_parts: list[str] = []
    anthropic_messages: list[dict] = []

    def append_message(role: str, content_blocks: list[dict]) -> None:
        if not content_blocks:
            return

        # 将连续的同角色消息合并。
        # 多个 role=tool 会因此合并成一个 user 消息中的多个 tool_result。
        if (
                anthropic_messages
                and anthropic_messages[-1]["role"] == role
        ):
            anthropic_messages[-1]["content"].extend(content_blocks)
        else:
            anthropic_messages.append({
                "role": role,
                "content": content_blocks,
            })

    for raw_message in messages:
        message = _to_dict(raw_message)
        role = message.get("role")

        if role in {"system", "developer"}:
            text = _system_content_to_text(message.get("content"))
            if text:
                system_parts.append(text)
            continue

        if role == "user":
            user_content_blocks = _openai_content_to_anthropic(
                message.get("content")
            )

            # Anthropic 要求 tool_result 位于 user 消息中。
            # 紧跟在 role=tool（已转成 user/tool_result）后面的普通 user 消息，
            # 会被 append_message 合并进同一条 user 消息：
            # tool_result 块在前、text/image 块在后，这是 API 允许的合法结构，
            # 不会触发 "tool_use ids were found without tool_result blocks
            # immediately after" 报错。
            append_message(
                role="user",
                content_blocks=user_content_blocks,
            )

            continue

        if role == "assistant":
            # 如果是本适配器之前返回的 Claude 消息，
            # 优先恢复完整的原始 Anthropic blocks。
            #
            # 这对 thinking signature 尤其重要，不能重新构造或修改。
            raw_anthropic_content = message.get("anthropic_content")

            if raw_anthropic_content:
                content_blocks = [
                    _to_dict(block)
                    for block in raw_anthropic_content
                ]

                append_message(
                    role="assistant",
                    content_blocks=content_blocks,
                )
                continue

            # 普通 OpenAI assistant message
            content_blocks = _openai_content_to_anthropic(
                message.get("content")
            )

            for raw_tool_call in message.get("tool_calls") or []:
                tool_call = _to_dict(raw_tool_call)

                if tool_call.get("type") != "function":
                    raise ValueError(
                        f"不支持的 tool_call 类型: {tool_call}"
                    )

                function = _to_dict(tool_call["function"])
                arguments = function.get("arguments") or "{}"

                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"工具 {function.get('name')} 的 arguments "
                            f"不是合法 JSON: {arguments}"
                        ) from exc

                if not isinstance(arguments, dict):
                    raise ValueError(
                        "Anthropic tool_use.input 必须是 JSON object，"
                        f"当前得到: {type(arguments)!r}"
                    )

                content_blocks.append({
                    "type": "tool_use",
                    "id": tool_call["id"],
                    "name": function["name"],
                    "input": arguments,
                })

            append_message(
                role="assistant",
                content_blocks=content_blocks,
            )
            continue

        if role == "tool":
            tool_content = message.get("content")

            if isinstance(tool_content, list):
                converted_content: str | list[dict] = (
                    _openai_content_to_anthropic(tool_content)
                )
            else:
                converted_content = _stringify(tool_content)

            tool_result = {
                "type": "tool_result",
                "tool_use_id": message["tool_call_id"],
                "content": converted_content,
            }

            # 非标准 OpenAI 扩展字段，可用于标记工具执行错误
            if message.get("is_error") is not None:
                tool_result["is_error"] = bool(message["is_error"])

            # Anthropic 的 tool_result 属于 user 消息
            append_message(
                role="user",
                content_blocks=[tool_result],
            )
            continue

        if role == "function":
            raise ValueError(
                "不建议继续使用旧版 role=function，请改成 "
                "role=tool + tool_call_id。"
            )

        raise ValueError(f"不支持的 message role: {role!r}")

    system = "\n\n".join(system_parts) if system_parts else None
    return system, anthropic_messages


# ============================================================
# OpenAI tools -> Anthropic tools
# ============================================================

def openai_tools_to_anthropic(
        tools: list[Any] | None,
) -> list[dict]:
    if not tools:
        return []

    anthropic_tools: list[dict] = []

    for raw_tool in tools:
        tool = _to_dict(raw_tool)

        if tool.get("type") != "function":
            raise ValueError(
                "目前只适配 OpenAI function tools，"
                f"得到: {tool.get('type')!r}"
            )

        function = _to_dict(tool["function"])

        anthropic_tool = {
            "name": function["name"],
            "description": function.get("description", ""),
            "input_schema": function.get("parameters") or {
                "type": "object",
                "properties": {},
            },
        }

        # Anthropic 原生 API 支持 strict tool use
        if function.get("strict") is not None:
            anthropic_tool["strict"] = bool(function["strict"])

        anthropic_tools.append(anthropic_tool)

    return anthropic_tools


# ============================================================
# OpenAI 参数 -> Anthropic 参数
# ============================================================

def openai_params_to_anthropic(
        params: dict[str, Any],
) -> dict[str, Any]:
    params = dict(params)
    result: dict[str, Any] = {}

    result["model"] = params.pop("model")

    # OpenAI 两种 max token 参数统一转成 Anthropic max_tokens
    max_tokens = params.pop("max_completion_tokens", None)

    if max_tokens is None:
        max_tokens = params.pop("max_tokens", None)

    result["max_tokens"] = max_tokens

    # 当前函数只处理非流式 response
    stream = params.pop("stream", False)
    params.pop("stream_options", None)

    if stream:
        raise ValueError(
            "当前转换函数是非流式版本；stream=True 需要单独转换 SSE 事件。"
        )

    n = params.pop("n", 1)
    if n != 1:
        raise ValueError("Anthropic Messages API 不支持 n != 1")

    # Opus 4.8 原生接口不接受非默认 sampling 参数
    params.pop("temperature", None)
    params.pop("top_p", None)
    params.pop("top_k", None)

    # OpenAI stop -> Anthropic stop_sequences
    stop = params.pop("stop", None)

    if stop:
        result["stop_sequences"] = (
            [stop] if isinstance(stop, str) else list(stop)
        )

    # tool_choice 转换
    openai_tool_choice = params.pop("tool_choice", None)
    parallel_tool_calls = params.pop("parallel_tool_calls", None)

    anthropic_tool_choice: dict | None = None

    if openai_tool_choice == "auto":
        anthropic_tool_choice = {"type": "auto"}

    elif openai_tool_choice == "required":
        anthropic_tool_choice = {"type": "any"}

    elif openai_tool_choice == "none":
        anthropic_tool_choice = {"type": "none"}

    elif isinstance(openai_tool_choice, dict):
        choice = _to_dict(openai_tool_choice)

        if choice.get("type") == "function":
            function = _to_dict(choice["function"])
            anthropic_tool_choice = {
                "type": "tool",
                "name": function["name"],
            }
        else:
            raise ValueError(
                f"暂未适配的 tool_choice: {choice}"
            )

    if parallel_tool_calls is False:
        if anthropic_tool_choice is None:
            anthropic_tool_choice = {"type": "auto"}

        anthropic_tool_choice["disable_parallel_tool_use"] = True

    if anthropic_tool_choice is not None:
        result["tool_choice"] = anthropic_tool_choice

    # OpenAI reasoning_effort -> Claude adaptive thinking
    reasoning_effort = params.pop("reasoning_effort", None)

    # 允许调用方直接传 Anthropic 原生参数
    thinking = params.pop("thinking", None)
    output_config = params.pop("output_config", None)

    if thinking is not None:
        result["thinking"] = thinking

    if output_config is not None:
        result["output_config"] = dict(output_config)

    if reasoning_effort not in {None, "none"}:
        result.setdefault(
            "thinking",
            {
                "type": "adaptive",
                "display": "omitted",
            },
        )

        result.setdefault("output_config", {})
        result["output_config"]["effort"]=reasoning_effort

    # OpenAI json_schema -> Anthropic structured output
    response_format = params.pop("response_format", None)

    if response_format:
        response_format = _to_dict(response_format)
        response_type = response_format.get("type")

        if response_type == "json_schema":
            json_schema = _to_dict(
                response_format["json_schema"]
            )

            result.setdefault("output_config", {})
            result["output_config"]["format"] = {
                "type": "json_schema",
                "schema": json_schema["schema"],
            }

        elif response_type not in {"text", None}:
            raise ValueError(
                f"暂未适配 response_format={response_type!r}"
            )

    # Anthropic 原生可直接透传的参数
    passthrough_fields = {
        "metadata",
        "service_tier",
        "speed",
        "cache_control",
        "inference_geo",
        "context_management",
        "container",
        "mcp_servers",
        "timeout",
        "extra_headers",
        "extra_query",
        "extra_body",
    }

    for field in passthrough_fields:
        if field in params:
            result[field] = params.pop(field)

    # OpenAI 有、Anthropic 没有或者这里没有对应语义的字段
    ignored_fields = {
        "frequency_penalty",
        "presence_penalty",
        "logit_bias",
        "logprobs",
        "top_logprobs",
        "seed",
        "user",
        "store",
        "prediction",
        "modalities",
        "audio",
    }

    for field in ignored_fields:
        params.pop(field, None)

    if params:
        raise TypeError(
            "以下调用参数尚未适配到 Anthropic API："
            f"{sorted(params.keys())}"
        )

    return result


# ============================================================
# Anthropic response -> OpenAI ChatCompletion
# ============================================================

def anthropic_response_to_openai(
        response: Any,
) -> ChatCompletion:
    response_dict = _to_dict(response)
    anthropic_content = response_dict.get("content") or []

    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[dict] = []

    for block in anthropic_content:
        block = _to_dict(block)
        block_type = block.get("type")

        if block_type == "text":
            text_parts.append(block.get("text", ""))

        elif block_type == "thinking":
            # display=omitted 时 thinking 是空字符串，
            # 但 signature 仍然保存在 anthropic_content 中。
            thinking = block.get("thinking")
            if thinking:
                thinking_parts.append(thinking)

        elif block_type == "tool_use":
            tool_calls.append({
                "id": block["id"],
                "type": "function",
                "function": {
                    "name": block["name"],
                    "arguments": json.dumps(
                        block.get("input") or {},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                },
            })

        # redacted_thinking 不展示，但会通过 anthropic_content 原样保留

    text = "".join(text_parts)
    reasoning_content = "\n".join(thinking_parts)

    stop_reason_mapping = {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
        "model_context_window_exceeded": "length",
        "tool_use": "tool_calls",
        "pause_turn": "stop",
        "refusal": "content_filter",
    }

    stop_reason = response_dict.get("stop_reason")
    finish_reason = stop_reason_mapping.get(
        stop_reason,
        "stop",
    )

    message: dict[str, Any] = {
        "role": "assistant",
        "content": text or None,

        # 这是 OpenAI 格式上的扩展字段。
        # 下一轮必须保留它，才能无损恢复 Claude thinking/signature。
        "anthropic_content": anthropic_content,
    }

    if tool_calls:
        message["tool_calls"] = tool_calls

    if reasoning_content:
        # reasoning_content 也是兼容常见推理模型的扩展字段
        message["reasoning_content"] = reasoning_content

    if stop_reason == "refusal":
        stop_details = response_dict.get("stop_details") or {}
        message["refusal"] = (
                stop_details.get("explanation")
                or text
                or "Request refused"
        )

    usage = response_dict.get("usage") or {}

    # Anthropic 将缓存 token 单独统计，因此这里需要相加
    input_tokens = (
            usage.get("input_tokens", 0)
            + usage.get("cache_creation_input_tokens", 0)
            + usage.get("cache_read_input_tokens", 0)
    )

    output_tokens = usage.get("output_tokens", 0)

    openai_usage: dict[str, Any] = {
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }

    cache_read_tokens = usage.get(
        "cache_read_input_tokens",
        0,
    )

    if cache_read_tokens:
        openai_usage["prompt_tokens_details"] = {
            "cached_tokens": cache_read_tokens,
        }

    thinking_tokens = (
            usage.get("output_tokens_details") or {}
    ).get("thinking_tokens", 0)

    if thinking_tokens:
        openai_usage["completion_tokens_details"] = {
            "reasoning_tokens": thinking_tokens,
        }

    completion_dict = {
        "id": response_dict["id"],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": response_dict["model"],
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
                "logprobs": None,
            }
        ],
        "usage": openai_usage,
    }

    return ChatCompletion.model_validate(completion_dict)
