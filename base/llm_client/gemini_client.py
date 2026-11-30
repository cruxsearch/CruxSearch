"""Convert Chat Completions messages and tools to Gemini generateContent requests."""

from __future__ import annotations

import base64
import binascii
import json
import mimetypes
import os
import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple, Union

import time
import random
from typing import Any, Dict, Optional, List
import asyncio
import logging

import httpx
from google import genai
from google.genai import types
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
    Function,
)
from openai.types.completion_usage import CompletionUsage

from base.exception_type import ContextExhaustedError, LLMResponseException
from .base_client import BaseLLMClient, _is_context_overflow, _is_rate_limit_error


# Gemini 的 400 是 google.genai.errors.ClientError，不是 openai.BadRequestError，
# 基类的 _is_context_overflow 认不出来，这里按状态码 + 关键词双重判断。
_GEMINI_CONTEXT_OVERFLOW_KEYWORDS = (
    "input is too long",
    "input token count",
    "exceeds the maximum",
    "context length",
    "context window",
    "too many tokens",
    "maximum number of tokens",
)

# 没有真实 signature 时用来跳过服务端校验的占位符。
# 必须是 bytes（见 _make_gemini_function_call_part 的注释）。
_DUMMY_THOUGHT_SIGNATURE = b"skip_thought_signature_validator"


def _gemini_error_code(exc: Exception) -> Optional[int]:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    return None


def _is_gemini_context_overflow(exc: Exception) -> bool:
    if _gemini_error_code(exc) != 400:
        return False
    msg = str(exc).lower()
    return any(k in msg for k in _GEMINI_CONTEXT_OVERFLOW_KEYWORDS)


def _is_gemini_rate_limit_error(exc: Exception) -> bool:
    code = _gemini_error_code(exc)
    if code == 429:
        return True
    if code == 503:
        # 服务端过载，同样适合指数退避
        return True
    return False


class GeminiClient(BaseLLMClient):
    def _create_client(self, api_key, base_url):
        gemini_key = os.getenv("GEMINI_API_KEY")
        if not gemini_key:
            raise ValueError("Set GEMINI_API_KEY for the Gemini API.")
        total_timeout_s = float(self.timeout) if self.timeout else 1800.0
        http_timeout = httpx.Timeout(timeout=total_timeout_s, connect=30.0)
        async_http_client = httpx.AsyncClient(
            headers={"Accept-Encoding": "identity"},
            trust_env=False,
            timeout=http_timeout,
        )
        return genai.Client(
            api_key=gemini_key,
            http_options=types.HttpOptions(
                base_url=os.getenv("GEMINI_BASE_URL") or "https://generativelanguage.googleapis.com",
                headers={
                    "Accept-Encoding": "identity",
                },
                # HttpOptions.timeout 单位是毫秒，作为单请求的整体超时上限
                timeout=int(total_timeout_s * 1000),
                client_args={
                    "trust_env": False,
                    "timeout": http_timeout,
                },
                httpx_async_client=async_http_client,
            )
        )

    async def invoke(self,
                     messages,
                     tools=None,
                     stream: bool = False,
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
                if _is_context_overflow(E) or _is_gemini_context_overflow(E):
                    self.logger.error(f"上下文长度超限，不可重试: {E}")
                    raise ContextExhaustedError(str(E)) from E

                # 区分限流错误，使用不同的退避策略
                is_rate_limited = _is_rate_limit_error(E) or _is_gemini_rate_limit_error(E)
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
                        f"retry {retry_idx + 1}/{self.max_retries} | Timeout:{self.timeout}"
                    )
                await asyncio.sleep(wait_s)
                final_exception = E
        raise final_exception

    async def chat(self,
                   messages,
                   tools=None,
                   **kwargs):
        gemini_input = openai_messages_to_gemini_contents(messages=messages,
                                                          allow_remote_image_uri=False,
                                                          tool_response_role="tool"
                                                          )
        gemini_tools = openai_tools_to_gemini_tools(tools)
        config = build_gemini_config_from_openai_kwargs(
            system_instruction=gemini_input.system_instruction,
            tools=gemini_tools,
            tool_choice="auto",
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_completion_tokens,
            stop=None,
            seed=None,
            response_format=None,
            extra_config={"thinking_config": types.ThinkingConfig(include_thoughts=True)},
        )
        # 必须走 aio 客户端：这里是 async 方法，调用同步 generate_content 会把
        # 整个事件循环阻塞住，并发请求被串行化，工具调用也一起卡死。
        gemini_response = await self.client.aio.models.generate_content(
            model=self.model,
            contents=gemini_input.contents,
            config=config,
        )

        # 被安全策略拦截 / 无候选时 candidates 为空，直接取 [0] 会 IndexError，
        # 那样会被当成可重试错误白白消耗配额，这里显式转成明确异常。
        candidates = getattr(gemini_response, "candidates", None) or []
        if not candidates:
            feedback = getattr(gemini_response, "prompt_feedback", None)
            raise LLMResponseException(
                f"Gemini 未返回候选结果（可能被安全策略拦截）: prompt_feedback={feedback}"
            )

        candidate = candidates[0]
        content_obj = getattr(candidate, "content", None)
        for part in (getattr(content_obj, "parts", None) or []):
            if not getattr(part, "text", None):
                continue
            if getattr(part, "thought", False):
                self.logger.debug("Thought summary:")
                self.logger.debug(part.text)
            else:
                self.logger.debug("Answer:")
                self.logger.debug(part.text)

        openai_response = gemini_response_to_chat_completion(gemini_response, model=self.model)
        return openai_response


OpenAIMessage = Dict[str, Any]
OpenAITool = Dict[str, Any]

# -----------------------------
# 基础工具函数
# -----------------------------

_DATA_URL_RE = re.compile(r"^data:(?P<mime>[^;]+);base64,(?P<data>.+)$", re.DOTALL)


def _safe_json_loads(value: Any) -> Any:
    """
    OpenAI tool_calls[].function.arguments 通常是 JSON 字符串。
    这里做容错：如果已经是 dict/list，直接返回；如果不是合法 JSON，则返回原字符串。
    """
    if value is None:
        return {}

    if isinstance(value, (dict, list)):
        return value

    if not isinstance(value, str):
        return value

    text = value.strip()
    if not text:
        return {}

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _content_to_text(content: Any) -> str:
    """
    把 OpenAI content 简单转成纯文本。
    用于 system/developer、assistant 文本、tool 文本结果等。
    """
    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        chunks: List[str] = []
        for item in content:
            if not isinstance(item, dict):
                chunks.append(str(item))
                continue

            item_type = item.get("type")

            if item_type == "text":
                # OpenAI 新格式：{"type": "text", "text": "..."}
                chunks.append(str(item.get("text", "")))

            elif item_type == "input_text":
                # Responses API 风格也顺手兼容
                chunks.append(str(item.get("text", "")))

            elif item_type == "image_url":
                # 文本降级，不在这里直接拉取远程图片
                image_url = item.get("image_url", {})
                if isinstance(image_url, dict):
                    chunks.append(f"[image_url: {image_url.get('url', '')}]")
                else:
                    chunks.append(f"[image_url: {image_url}]")

            else:
                chunks.append(json.dumps(item, ensure_ascii=False))

        return "\n".join(chunk for chunk in chunks if chunk)

    if isinstance(content, (dict, list)):
        return json.dumps(content, ensure_ascii=False)

    return str(content)


def _looks_like_json_object_or_array(text: str) -> bool:
    text = text.strip()
    return (text.startswith("{") and text.endswith("}")) or (
            text.startswith("[") and text.endswith("]")
    )


def _tool_content_to_response_obj(content: Any) -> Dict[str, Any]:
    """
    Gemini FunctionResponse.response 需要是 dict。
    OpenAI tool message 的 content 通常是字符串，这里尽量转成结构化对象。
    """
    if content is None:
        return {"result": None}

    if isinstance(content, dict):
        return content

    if isinstance(content, list):
        return {"result": content}

    if isinstance(content, str):
        text = content.strip()
        if _looks_like_json_object_or_array(text):
            try:
                loaded = json.loads(text)
                if isinstance(loaded, dict):
                    return loaded
                return {"result": loaded}
            except json.JSONDecodeError:
                pass
        return {"result": text}

    return {"result": content}


def _guess_mime_from_url(url: str) -> str:
    mime, _ = mimetypes.guess_type(url)
    return mime or "application/octet-stream"


# -----------------------------
# OpenAI content -> Gemini parts
# -----------------------------

def _guess_mime_from_bytes(data: bytes) -> str:
    """
    根据文件头判断 mime_type。
    """
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"

    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "image/gif"

    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"

    # PDF 也可以顺手支持
    if data.startswith(b"%PDF"):
        return "application/pdf"

    return "application/octet-stream"


def _decode_base64_image(value: str) -> Tuple[bytes, str]:
    """
    支持两种输入：

    1. data URL:
       data:image/jpeg;base64,/9j/4AAQSk...

    2. 纯 base64:
       /9j/4AAQSk...

    返回：
       image_bytes, mime_type

    注意：http(s) 远程 URL 不在这里处理，调用方需要先决定是否允许远端 URI。
    """
    value = value.strip()

    if value.startswith(("http://", "https://")):
        raise ValueError(
            f"_decode_base64_image 只接受 data URL 或纯 base64，收到远程 URL: {value[:120]}"
        )

    mime_type: Optional[str] = None
    base64_data = value

    data_url_match = _DATA_URL_RE.match(value)
    if data_url_match:
        mime_type = data_url_match.group("mime")
        base64_data = data_url_match.group("data")

    # 去掉换行、空格
    base64_data = re.sub(r"\s+", "", base64_data)

    # 注意：这里只做 base64 decode，不要 zlib.decompress / gzip.decompress
    try:
        raw_bytes = base64.b64decode(base64_data, validate=True)
    except (binascii.Error, ValueError):
        # 有些 base64 会缺 padding，做一次容错
        padding = "=" * (-len(base64_data) % 4)
        try:
            raw_bytes = base64.b64decode(base64_data + padding, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(
                f"无法解码图片 base64（长度 {len(base64_data)}，前缀 {value[:40]!r}）"
            ) from exc

    if not mime_type:
        mime_type = _guess_mime_from_bytes(raw_bytes)

    if mime_type == "application/octet-stream":
        raise ValueError(
            "Cannot infer image mime_type from base64 data. "
            "Please provide data URL like data:image/jpeg;base64,..."
        )

    return raw_bytes, mime_type


def _openai_image_part_to_gemini_part(
    item: dict,
    allow_remote_image_uri: bool = False,
) -> types.Part:
    """
    兼容 OpenAI Chat Completions / Responses API 常见图片格式。

    allow_remote_image_uri=True 时，http(s) 图片不做下载解码，直接以
    Part.from_uri 形式交给 Gemini；否则拒绝远程 URL。
    """
    item_type = item.get("type")

    # Chat Completions 风格：
    # {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
    if item_type == "image_url":
        image_url = item.get("image_url", "")

        if isinstance(image_url, dict):
            url = image_url.get("url", "")
        else:
            url = str(image_url)

    # Responses API 风格：
    # {"type": "input_image", "image_url": "data:image/jpeg;base64,..."}
    elif item_type == "input_image":
        url = item.get("image_url") or item.get("image") or ""

        if isinstance(url, dict):
            url = url.get("url", "")

        url = str(url)

    else:
        raise ValueError(f"Unsupported image part type: {item_type}")

    url = url.strip()
    if not url:
        raise ValueError(f"image part 的 url 为空: {item!r}")

    if url.startswith(("http://", "https://")):
        if not allow_remote_image_uri:
            raise ValueError(
                "收到远程图片 URL，但 allow_remote_image_uri=False。"
                "请传入 base64 data URL，或显式开启 allow_remote_image_uri。"
                f" url={url[:200]}"
            )
        return types.Part.from_uri(file_uri=url, mime_type=_guess_mime_from_url(url))

    image_bytes, mime_type = _decode_base64_image(url)

    return types.Part.from_bytes(
        data=image_bytes,
        mime_type=mime_type,
    )


def openai_content_to_gemini_parts(
    content: Any,
    allow_remote_image_uri: bool = False,
) -> List[types.Part]:
    """
    OpenAI message.content -> Gemini parts。

    支持：
    - str
    - [{"type": "text", "text": "..."}]
    - [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}]
    - [{"type": "input_image", "image_url": "data:image/jpeg;base64,..."}]
    """
    if content is None:
        return []

    if isinstance(content, str):
        return [types.Part.from_text(text=content)] if content else []

    if not isinstance(content, list):
        return [
            types.Part.from_text(
                text=json.dumps(content, ensure_ascii=False)
                if isinstance(content, (dict, list))
                else str(content)
            )
        ]

    parts: List[types.Part] = []

    for item in content:
        if not isinstance(item, dict):
            parts.append(types.Part.from_text(text=str(item)))
            continue

        item_type = item.get("type")

        if item_type in {"text", "input_text"}:
            text = item.get("text", "")
            if text:
                parts.append(types.Part.from_text(text=str(text)))

        elif item_type in {"image_url", "input_image"}:
            parts.append(
                _openai_image_part_to_gemini_part(
                    item,
                    allow_remote_image_uri=allow_remote_image_uri,
                )
            )

        else:
            # 不认识的 part 先降级成文本
            parts.append(
                types.Part.from_text(
                    text=json.dumps(item, ensure_ascii=False)
                )
            )

    return parts


# -----------------------------
# OpenAI tools -> Gemini tools
# -----------------------------

def openai_tools_to_gemini_tools(
        openai_tools: Optional[List[OpenAITool]],
) -> Optional[List[types.Tool]]:
    """
    OpenAI:
        tools=[
          {
            "type": "function",
            "function": {
              "name": "web_search",
              "description": "...",
              "parameters": {... JSON Schema ...}
            }
          }
        ]

    Gemini:
        tools=[
          types.Tool(
            function_declarations=[
              types.FunctionDeclaration(
                name="web_search",
                description="...",
                parameters_json_schema={...}
              )
            ]
          )
        ]
    """
    if not openai_tools:
        return None

    declarations: List[types.FunctionDeclaration] = []

    for tool in openai_tools:
        if tool.get("type") != "function":
            # OpenAI 还有其他 tool 类型时，这里先跳过
            continue

        fn = tool.get("function", {})
        name = fn.get("name")
        if not name:
            continue

        declarations.append(
            types.FunctionDeclaration(
                name=name,
                description=fn.get("description", ""),
                parameters_json_schema=fn.get("parameters", {"type": "object", "properties": {}}),
            )
        )

    if not declarations:
        return None

    return [types.Tool(function_declarations=declarations)]


# -----------------------------
# OpenAI tool_choice -> Gemini tool_config
# -----------------------------

def openai_tool_choice_to_gemini_tool_config(
        tool_choice: Optional[Union[str, Dict[str, Any]]],
) -> Optional[types.ToolConfig]:
    """
    简单映射：
      OpenAI tool_choice=None/"auto" -> 不设置，Gemini 默认 AUTO
      OpenAI tool_choice="none"      -> mode NONE
      OpenAI tool_choice={"type":"function","function":{"name":"xxx"}}
                                    -> mode ANY + allowed_function_names=["xxx"]

    注意：Gemini 的函数调用模式和 OpenAI 不完全等价。
    """
    if tool_choice is None or tool_choice == "auto":
        return None

    if tool_choice == "none":
        return types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode="NONE",
            )
        )

    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function":
            fn_name = tool_choice.get("function", {}).get("name")
            if fn_name:
                return types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode="ANY",
                        allowed_function_names=[fn_name],
                    )
                )

    return None


# -----------------------------
# OpenAI messages -> Gemini contents
# -----------------------------
def _extract_google_thought_signature_from_openai_tool_call(
    tool_call: dict,
) -> Any:
    """
    从 OpenAI-compatible tool_call 中取出 Gemini thought_signature。

    兼容格式：
    {
        "extra_content": {
            "google": {
                "thought_signature": "..."
            }
        }
    }
    """
    extra_content = tool_call.get("extra_content") or {}
    google_extra = extra_content.get("google") or {}
    return google_extra.get("thought_signature")


def _make_gemini_function_call_part(
    *,
    call_id: str | None,
    name: str,
    args: dict,
    thought_signature: Any = None,
    allow_dummy_thought_signature: bool = False,
) -> types.Part:
    """
    构造 Gemini function_call part。

    关键：
    - 如果有 thought_signature，必须放在 Part 上，不是 FunctionCall 上。
    - thought_signature 必须尽量原样回传。
    """
    function_call = types.FunctionCall(
        id=call_id,
        name=name,
        args=args,
    )

    part_kwargs = {
        "function_call": function_call,
    }

    if thought_signature is not None:
        part_kwargs["thought_signature"] = thought_signature

    elif allow_dummy_thought_signature:
        # 仅用于历史来自 OpenAI/其他模型、没有真实 Gemini signature 的兼容场景。
        # Google 文档提到可用该 dummy signature 跳过校验，但不建议常规依赖。
        # 必须传 bytes：SDK 对 str 会做 urlsafe base64 解码，传 str 会变成
        # 一串无关字节，服务端就不认这个占位符了。
        part_kwargs["thought_signature"] = _DUMMY_THOUGHT_SIGNATURE

    return types.Part(**part_kwargs)

def _coerce_thought_signature(value: Any) -> Optional[bytes | str]:
    """
    把历史里可能出现的几种 thought_signature 表示统一成 SDK 可接受的形式。

    - {"encoding": "base64"/"string", "data": ...}  -> decode_thought_signature
    - str（来自 tool_call 的 _jsonable，原始 bytes 的 base64） -> 解码成 bytes
    - bytes/bytearray -> 原样
    解不出来时原样返回字符串，交给服务端判定。
    """
    if value is None:
        return None

    if isinstance(value, dict):
        return decode_thought_signature(value)

    if isinstance(value, bytearray):
        return bytes(value)

    if isinstance(value, bytes):
        return value

    if isinstance(value, str):
        try:
            return base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError):
            return value

    return value


def _build_assistant_parts_from_openai_message(
    msg: Dict[str, Any],
    *,
    allow_remote_image_uri: bool = False,
) -> List[types.Part]:
    """
    当 assistant 消息里没有 extra_content.google.parts 时（历史来自其他模型、
    经过重新序列化、或从 trace 重放），用 OpenAI 字段重建 model parts。

    Tool-call IDs preserve the association between calls and results.
    """
    parts: List[types.Part] = []

    # 1) 思考文本。Gemini 2.5 要求带 thought 的历史尽可能保留，但没有真实
    #    signature 时用官方提供的跳过校验占位符，避免 INVALID_ARGUMENT。
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        parts.append(
            types.Part(
                text=reasoning,
                thought=True,
                thought_signature=_DUMMY_THOUGHT_SIGNATURE,
            )
        )

    # 2) 可见回答文本
    answer_text = _content_to_text(msg.get("content"))
    if answer_text.strip():
        if isinstance(msg.get("content"), list):
            parts.extend(
                openai_content_to_gemini_parts(
                    msg.get("content"),
                    allow_remote_image_uri=allow_remote_image_uri,
                )
            )
        else:
            parts.append(types.Part.from_text(text=answer_text))

    # 3) 工具调用
    have_signature = False
    for tool_call in msg.get("tool_calls") or []:
        fn = tool_call.get("function") or {}
        name = fn.get("name")
        if not name:
            continue

        args = _safe_json_loads(fn.get("arguments"))
        if not isinstance(args, dict):
            args = {"result": args} if args is not None else {}

        signature = _coerce_thought_signature(
            _extract_google_thought_signature_from_openai_tool_call(tool_call)
        )
        if signature is not None:
            have_signature = True

        parts.append(
            _make_gemini_function_call_part(
                call_id=tool_call.get("id"),
                name=name,
                args=args,
                thought_signature=signature,
            )
        )

    # 有 function_call 但整条消息都没有真实 signature 时，第一个调用补占位符，
    # 否则服务端会以 "missing thought_signature" 拒绝。
    if parts and not have_signature:
        for idx, part in enumerate(parts):
            if part.function_call is not None:
                parts[idx] = _make_gemini_function_call_part(
                    call_id=part.function_call.id,
                    name=part.function_call.name,
                    args=part.function_call.args or {},
                    allow_dummy_thought_signature=True,
                )
                break

    return parts


@dataclass
class GeminiConvertedInput:
    system_instruction: Optional[str]
    contents: List[types.Content]
    tool_call_id_to_name: Dict[str, str]


def _restore_gemini_part_from_google_part_dict(part_data: Dict[str, Any]) -> types.Part:
    """
    从 message.extra_content.google.parts 还原 Gemini Part。
    """
    kwargs: Dict[str, Any] = {}

    if "text" in part_data:
        kwargs["text"] = part_data["text"]

    if "thought" in part_data:
        kwargs["thought"] = bool(part_data["thought"])

    if "thought_signature" in part_data:
        kwargs["thought_signature"] = decode_thought_signature(part_data["thought_signature"])

    if "function_call" in part_data:
        fc = part_data["function_call"] or {}
        kwargs["function_call"] = types.FunctionCall(
            id=fc.get("id"),
            name=fc.get("name"),
            args=fc.get("args") or {},
        )

    return types.Part(**kwargs)


def _try_restore_gemini_model_content_from_openai_message(
    msg: Dict[str, Any],
) -> Optional[types.Content]:
    """
    如果 assistant message 里有 Gemini 原始 parts，则直接还原。
    这是最稳的方式：不会丢 thought blocks / thought_signature / part 顺序。
    """
    extra_content = msg.get("extra_content") or {}
    google_extra = extra_content.get("google") or {}
    google_parts = google_extra.get("parts")

    if not google_parts:
        return None

    parts = [
        _restore_gemini_part_from_google_part_dict(p)
        for p in google_parts
    ]

    return types.Content(
        role="model",
        parts=parts,
    )

def _is_pending_function_response_turn(contents: List[types.Content]) -> bool:
    """
    判断最后一个 turn 是否就是一个只装 function_response 的 turn。

    若是，新的 function_response 应该并入其中，而不是新开一个 turn：
    Gemini 要求一个 model turn 里的 N 个并行 function_call，
    对应同一个 user turn 里的 N 个 function_response。
    """
    if not contents:
        return False

    last_parts = contents[-1].parts or []
    if not last_parts:
        return False

    return all(part.function_response is not None for part in last_parts)


def openai_messages_to_gemini_contents(
        messages: List[OpenAIMessage],
        *,
        allow_remote_image_uri: bool = False,
        tool_response_role: Literal["tool", "user"] = "tool",
) -> GeminiConvertedInput:
    """
    核心转换函数。

    - system/developer 不进入 contents，而是合并成 system_instruction。
    - assistant -> role="model"。
    - assistant.tool_calls -> function_call parts。
    - tool -> function_response part。
    """
    system_parts: List[str] = []
    contents: List[types.Content] = []

    # 用于把 OpenAI tool_call_id 找回 function name
    tool_call_id_to_name: Dict[str, str] = {}

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")

        if role in {"system", "developer"}:
            text = _content_to_text(content).strip()
            if text:
                label = "System" if role == "system" else "Developer"
                system_parts.append(f"[{label}]\n{text}")
            continue

        if role == "user":
            parts = openai_content_to_gemini_parts(
                content,
                allow_remote_image_uri=allow_remote_image_uri,
            )
            if parts:
                contents.append(types.Content(role="user", parts=parts))
            continue

        if role == "assistant":
            restored = _try_restore_gemini_model_content_from_openai_message(msg)
            if restored is not None:
                model_content = restored
            else:
                # 没有 Gemini 原始 parts 时，用 OpenAI 字段重建，而不是丢弃整条消息。
                model_parts = _build_assistant_parts_from_openai_message(
                    msg,
                    allow_remote_image_uri=allow_remote_image_uri,
                )
                model_content = (
                    types.Content(role="model", parts=model_parts)
                    if model_parts else None
                )

            if model_content is not None:
                contents.append(model_content)

            # 无论 parts 是否可还原，都要记录 tool_call_id -> name，
            # 供后面的 tool message 回填函数名。
            for tool_call in msg.get("tool_calls") or []:
                call_id = tool_call.get("id")
                name = (tool_call.get("function") or {}).get("name")
                if call_id and name:
                    tool_call_id_to_name[call_id] = name

            continue

        if role == "tool":
            call_id = msg.get("tool_call_id")
            name = msg.get("name") or tool_call_id_to_name.get(call_id)

            if not name:
                # Gemini function_response 必须知道 name；
                # OpenAI tool 消息有时只给 tool_call_id，所以前面 assistant.tool_calls 必须保留。
                raise ValueError(
                    f"Cannot resolve function name for tool message with tool_call_id={call_id!r}. "
                    "Make sure the previous assistant message contains tool_calls with the same id, "
                    "or provide msg['name']."
                )

            response_obj = _tool_content_to_response_obj(content)

            function_response = types.FunctionResponse(
                name=name,
                response=response_obj,
            )

            response_part = types.Part(function_response=function_response)

            # 关键：同一个 model turn 里的多个并行 function_call，其 function_response
            # 必须合并进同一个 user turn。拆成多条 Content(user) 会被服务端拒绝
            # （number of function response parts must equal number of function call parts）。
            if _is_pending_function_response_turn(contents):
                contents[-1].parts.append(response_part)
            else:
                contents.append(
                    types.Content(
                        role="user",
                        parts=[response_part],
                    )
                )
            continue

        if role == "function":
            # 兼容 OpenAI 旧 function calling 格式：
            # {"role": "function", "name": "...", "content": "..."}
            name = msg.get("name")
            if not name:
                raise ValueError("OpenAI role='function' message requires name.")

            function_response = types.FunctionResponse(
                name=name,
                response=_tool_content_to_response_obj(content),
            )

            response_part = types.Part(function_response=function_response)

            if _is_pending_function_response_turn(contents):
                contents[-1].parts.append(response_part)
            else:
                contents.append(
                    types.Content(
                        role=tool_response_role,
                        parts=[response_part],
                    )
                )
            continue

        # 未知 role：保底当 user 文本处理
        fallback_text = _content_to_text(content).strip()
        if fallback_text:
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=f"[{role or 'unknown'}]\n{fallback_text}"
                        )
                    ],
                )
            )

    system_instruction = "\n\n".join(system_parts).strip() or None

    return GeminiConvertedInput(
        system_instruction=system_instruction,
        contents=contents,
        tool_call_id_to_name=tool_call_id_to_name,
    )


# -----------------------------
# OpenAI generation params -> Gemini config
# -----------------------------

def build_gemini_config_from_openai_kwargs(
        *,
        system_instruction: Optional[str],
        tools: Optional[List[types.Tool]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[Union[str, List[str]]] = None,
        seed: Optional[int] = None,
        response_format: Optional[Dict[str, Any]] = None,
        extra_config: Optional[Dict[str, Any]] = None,
) -> types.GenerateContentConfig:
    """
    把常见 OpenAI 参数转到 Gemini GenerateContentConfig。
    """
    kwargs: Dict[str, Any] = {}

    if system_instruction:
        kwargs["system_instruction"] = system_instruction

    if tools:
        kwargs["tools"] = tools
        # The agent executes tool calls.
        kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
            disable=True
        )

    tool_config = openai_tool_choice_to_gemini_tool_config(tool_choice)
    if tool_config:
        kwargs["tool_config"] = tool_config

    if temperature is not None:
        kwargs["temperature"] = temperature

    if top_p is not None:
        kwargs["top_p"] = top_p

    if max_tokens is not None:
        # OpenAI max_tokens -> Gemini max_output_tokens
        kwargs["max_output_tokens"] = max_tokens

    if stop is not None:
        kwargs["stop_sequences"] = [stop] if isinstance(stop, str) else stop

    if seed is not None:
        kwargs["seed"] = seed

    # 简单兼容 OpenAI response_format
    # {"type": "json_object"} 或 {"type": "json_schema", "json_schema": {...}}
    if response_format:
        rf_type = response_format.get("type")

        if rf_type in {"json_object", "json_schema"}:
            kwargs["response_mime_type"] = "application/json"

        if rf_type == "json_schema":
            json_schema_obj = response_format.get("json_schema", {})
            schema = json_schema_obj.get("schema") if isinstance(json_schema_obj, dict) else None
            if schema:
                kwargs["response_schema"] = schema

    if extra_config:
        kwargs.update(extra_config)

    return types.GenerateContentConfig(**kwargs)


# -----------------------------
# Gemini response -> OpenAI-like response
# -----------------------------

def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    """
    同时兼容 pydantic 对象 / 普通 dict。
    """
    if obj is None:
        return default

    if isinstance(obj, dict):
        return obj.get(name, default)

    return getattr(obj, name, default)


def _map_gemini_finish_reason(response: Any, has_tool_calls: bool) -> str:
    if has_tool_calls:
        return "tool_calls"

    try:
        candidate = response.candidates[0]
        reason = _get_attr(candidate, "finish_reason")
    except Exception:
        reason = None

    if reason is None:
        return "stop"

    # FinishReason 是枚举：str() 会得到 "FinishReason.MAX_TOKENS"，
    # 优先用 .name / .value，避免依赖 str() 的具体格式。
    reason_name = getattr(reason, "name", None) or getattr(reason, "value", None) or str(reason)
    reason_str = str(reason_name).upper()

    if "MAX_TOKENS" in reason_str:
        # 上层据此判定输出被截断，而不是当成完整答案
        return "length"

    if "SAFETY" in reason_str or "RECITATION" in reason_str or "BLOCKLIST" in reason_str:
        return "content_filter"

    # MALFORMED_FUNCTION_CALL / UNEXPECTED_TOOL_CALL 说明模型想调工具但参数不合法，
    # 此时并没有可执行的 tool_calls，不能映射成 "tool_calls"（上层会去执行空列表），
    # 需要用 stop 让上层拿到错误并走失败分支。
    if "MALFORMED_FUNCTION_CALL" in reason_str or "UNEXPECTED_TOOL_CALL" in reason_str:
        return "stop"

    return "stop"


def _to_int(value, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except Exception:
        return default

def _convert_gemini_usage_to_openai_usage(response, *, include_reasoning_in_completion: bool = True):
    """
    Gemini usage_metadata -> OpenAI-compatible usage dict。

    include_reasoning_in_completion=True:
        completion_tokens = candidates_token_count + thoughts_token_count

    include_reasoning_in_completion=False:
        completion_tokens = candidates_token_count
        reasoning_tokens 只放到 completion_tokens_details.reasoning_tokens

    推荐 True，因为很多 OpenAI-compatible 框架会用 completion_tokens 计算输出侧总消耗。
    """
    usage_metadata = _get_attr(response, "usage_metadata")
    if not usage_metadata:
        return None

    prompt_tokens = _to_int(_get_attr(usage_metadata, "prompt_token_count", 0))
    visible_output_tokens = _to_int(_get_attr(usage_metadata, "candidates_token_count", 0))
    reasoning_tokens = _to_int(_get_attr(usage_metadata, "thoughts_token_count", 0))
    cached_tokens = _to_int(_get_attr(usage_metadata, "cached_content_token_count", 0))
    tool_use_prompt_tokens = _to_int(_get_attr(usage_metadata, "tool_use_prompt_token_count", 0))

    if include_reasoning_in_completion:
        completion_tokens = visible_output_tokens + reasoning_tokens
    else:
        completion_tokens = visible_output_tokens

    gemini_total_tokens = _get_attr(usage_metadata, "total_token_count", None)

    # 优先使用 Gemini 返回的 total_token_count；
    # 如果没有，就自己兜底计算。
    if gemini_total_tokens is not None:
        total_tokens = _to_int(gemini_total_tokens)
    else:
        total_tokens = prompt_tokens + visible_output_tokens + reasoning_tokens

    return {
        # OpenAI 标准字段
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,

        # OpenAI 新 usage 风格兼容字段
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens,
        },
        "completion_tokens_details": {
            # 关键：把 Gemini thoughts_token_count 记录到 reasoning_tokens
            "reasoning_tokens": reasoning_tokens,
            # 非标准但很有用：记录可见输出 token
            "visible_output_tokens": visible_output_tokens,
        },

        # Preserve native usage fields for cost reporting.
        "extra": {
            "google": {
                "prompt_token_count": prompt_tokens,
                "candidates_token_count": visible_output_tokens,
                "thoughts_token_count": reasoning_tokens,
                "cached_content_token_count": cached_tokens,
                "tool_use_prompt_token_count": tool_use_prompt_tokens,
                "total_token_count": total_tokens,
            }
        },
    }


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("utf-8")
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump(mode="python", exclude_none=True))
    return value

def encode_thought_signature(value: Any) -> Any:
    """
    把 Gemini thought_signature 转成可 JSON 存储的格式。

    重点：
    - bytes 必须 base64 保存
    - str 原样保存，不要再 base64
    """
    if value is None:
        return None

    if isinstance(value, bytes):
        return {
            "encoding": "base64",
            "data": base64.b64encode(value).decode("ascii"),
        }

    if isinstance(value, str):
        return {
            "encoding": "string",
            "data": value,
        }

    # 某些 SDK 类型可能是 bytearray
    if isinstance(value, bytearray):
        return {
            "encoding": "base64",
            "data": base64.b64encode(bytes(value)).decode("ascii"),
        }

    # 兜底：不要 str(value)，那可能会改坏内容
    raise TypeError(f"Unsupported thought_signature type: {type(value)}")


def decode_thought_signature(value: Any) -> Any:
    """
    从 JSON 存储格式恢复 thought_signature。

    重点：
    - encoding=base64 时恢复成 bytes
    - encoding=string 时恢复成 str
    """
    if value is None:
        return None

    if isinstance(value, dict):
        encoding = value.get("encoding")
        data = value.get("data")

        if encoding == "base64":
            return base64.b64decode(data)

        if encoding == "string":
            return data

        raise ValueError(f"Unknown thought_signature encoding: {encoding}")

    return value

def _gemini_part_to_google_part_dict(part: Any) -> Dict[str, Any]:
    """
    把 Gemini Part 压成可存储的 dict。
    重点保留：
    - text
    - thought
    - thought_signature
    - function_call
    """
    out: Dict[str, Any] = {}

    text = _get_attr(part, "text")
    if text is not None:
        out["text"] = text

    thought = _get_attr(part, "thought", None)
    if thought is not None:
        out["thought"] = bool(thought)

    thought_signature = _get_attr(part, "thought_signature", None)
    if thought_signature is not None:
        out["thought_signature"] =  encode_thought_signature(thought_signature)

    fc = _get_attr(part, "function_call", None)
    if fc is not None:
        out["function_call"] = {
            "id": _get_attr(fc, "id", None),
            "name": _get_attr(fc, "name", None),
            "args": _jsonable(_get_attr(fc, "args", {}) or {}),
        }

    return {k: v for k, v in out.items() if v is not None}


def _extract_gemini_message_payload(
    response: Any,
    *,
    call_id_prefix: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    返回：
    - content: 普通最终回答
    - reasoning_content: Gemini thought summary
    - tool_calls: OpenAI-compatible tool_calls
    - google_parts: Gemini 原始 parts 的可存储表示

    call_id_prefix: Gemini 通常不返回 function_call.id，需要用前缀保证生成的
    id 在整个对话里唯一。
    """
    if not _get_attr(response, "candidates"):
        text = _get_attr(response, "text", None)
        return text, None, [], []

    candidate = response.candidates[0]
    content_obj = _get_attr(candidate, "content")
    parts = _get_attr(content_obj, "parts", []) or []

    answer_parts: List[str] = []
    reasoning_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    google_parts: List[Dict[str, Any]] = []

    for i, part in enumerate(parts):
        google_parts.append(_gemini_part_to_google_part_dict(part))

        text = _get_attr(part, "text")
        is_thought = bool(_get_attr(part, "thought", False))

        if text:
            if is_thought:
                reasoning_parts.append(text)
            else:
                answer_parts.append(text)

        function_call = _get_attr(part, "function_call")
        if function_call:
            name = _get_attr(function_call, "name")
            args = _get_attr(function_call, "args", {}) or {}
            call_id = _get_attr(function_call, "id")
            if not call_id:
                call_id = (
                    f"{call_id_prefix}_{i}" if call_id_prefix else f"call_{uuid.uuid4().hex[:12]}"
                )

            tool_call_payload: Dict[str, Any] = {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }

            # 兼容 Google OpenAI-style 方案：tool_call 里也保留 signature，
            # 编码方式与 parts 里保持一致（dict），避免两套格式互不兼容。
            thought_signature = _get_attr(part, "thought_signature", None)
            if thought_signature is not None:
                tool_call_payload["extra_content"] = {
                    "google": {
                        "thought_signature": encode_thought_signature(thought_signature)
                    }
                }

            tool_calls.append(tool_call_payload)

    content = "\n".join(answer_parts).strip() or None
    reasoning_content = "\n".join(reasoning_parts).strip() or None

    return content, reasoning_content, tool_calls, google_parts


def gemini_response_to_chat_completion(
    response: Any,
    *,
    model: str,
    completion_id: Optional[str] = None,
) -> ChatCompletion:
    completion_id = completion_id or f"chatcmpl-gemini-{uuid.uuid4().hex[:16]}"

    content, reasoning_content, tool_calls, google_parts = _extract_gemini_message_payload(
        response,
        call_id_prefix=completion_id,
    )

    message_payload: Dict[str, Any] = {
        "role": "assistant",
        "content": content,
        "extra_content": {
            "google": {
                # 下一轮还原 Gemini 历史时优先使用这个
                "parts": google_parts,
            }
        },
    }

    if reasoning_content:
        # 给上层 agent / UI / 日志用
        message_payload["reasoning_content"] = reasoning_content

    if tool_calls:
        message_payload["tool_calls"] = tool_calls

    payload: Dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message_payload,
                # 不能再写死 stop：MAX_TOKENS 截断会被上层当成完整答案采用，
                # SAFETY/RECITATION 被拦截也会被当成正常结束。
                "finish_reason": _map_gemini_finish_reason(response, bool(tool_calls)),
                "logprobs": None,
            }
        ],
    }

    usage = _convert_gemini_usage_to_openai_usage(response)
    if usage is not None:
        # 上层用它做计费和上下文 token 基线，缺了会导致
        # usage 统计恒为 0、context_manager 每轮都走全量 tokenizer。
        payload["usage"] = usage

    return ChatCompletion.model_validate(payload)

# -----------------------------
# 对外主入口：OpenAI 格式调用 Gemini generate_content
# -----------------------------

def gemini_generate_content_from_openai_chat(
        *,
        client: genai.Client,
        model: str,
        messages: List[OpenAIMessage],
        tools: Optional[List[OpenAITool]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[Union[str, List[str]]] = None,
        seed: Optional[int] = None,
        response_format: Optional[Dict[str, Any]] = None,
        allow_remote_image_uri: bool = False,
        tool_response_role: Literal["tool", "user"] = "tool",
        extra_config: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    直接用 OpenAI chat.completions.create 风格的输入调用 Gemini。

    返回值是 Gemini 原生 GenerateContentResponse。
    上层可以用：
        response.text
        response.function_calls
        response.candidates[0].content
    """
    converted = openai_messages_to_gemini_contents(
        messages,
        allow_remote_image_uri=allow_remote_image_uri,
        tool_response_role=tool_response_role,
    )

    gemini_tools = openai_tools_to_gemini_tools(tools)

    config = build_gemini_config_from_openai_kwargs(
        system_instruction=converted.system_instruction,
        tools=gemini_tools,
        tool_choice=tool_choice,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        stop=stop,
        seed=seed,
        response_format=response_format,
        extra_config=extra_config,
    )

    return client.models.generate_content(
        model=model,
        contents=converted.contents,
        config=config,
    )
