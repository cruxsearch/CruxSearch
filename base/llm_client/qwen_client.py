import time
import json
from openai import AsyncOpenAI
from typing import Any, Dict, Optional, List

from openai.types.chat import ChatCompletion, ChatCompletionMessage, ChatCompletionMessageToolCall
from openai.types.chat.chat_completion import Choice
from openai.types.chat import ChatCompletionFunctionToolParam

from base.llm_client.base_client import BaseLLMClient
from base.llm_client.stream_aggregator import async_stream_with_aggregation


def _to_chat_completion(result: Dict[str, Any]) -> ChatCompletion:
    """
    Convert a streamed response to the same ChatCompletion type as a non-streaming call.

    参数：
        result (dict): 聚合器 build() 的输出，形如
            {"id","object","created","model","choices":[{"index","message",
             "finish_reason","logprobs"}],"usage"}。

    返回：
        ChatCompletion: 与非流式路径返回类型一致的 Pydantic 对象。

    注意：
        - 聚合器输出的 tool_calls 每个 item 带 "index" 字段，而
          ChatCompletionMessageToolCall 不接受 index，这里剥离以免校验报错。
        - finish_reason / logprobs / usage 缺失时给 None，符合 ChatCompletion 语义。
    """
    choices: List[Choice] = []
    for raw_choice in result.get("choices") or []:
        raw_msg = raw_choice.get("message") or {}

        # 归一化 tool_calls：剥离聚合器塞入的 index 字段
        tool_calls: List[ChatCompletionMessageToolCall] = []
        for tc in raw_msg.get("tool_calls") or []:
            tc = dict(tc)
            tc.pop("index", None)
            # function 字段下的 arguments 须为字符串
            func = tc.get("function") or {}
            if "arguments" in func and not isinstance(func["arguments"], str):
                func = {**func, "arguments": json.dumps(func["arguments"], ensure_ascii=False)}
                tc["function"] = func
            tool_calls.append(ChatCompletionMessageToolCall(**tc))

        # 原始字段全部透传：聚合器保留的是服务端下发的字段名（reasoning /
        # reasoning_content / thinking 等），这里不能只挑 reasoning_content，
        # 否则 glm 这类用 reasoning 下发的服务，思维链会在转换时被丢掉。
        # ChatCompletionMessage 允许额外字段（落在 model_extra），
        # 上层 model_dump() 后仍能拿到原始键。
        message_fields = dict(raw_msg)
        message_fields.pop("tool_calls", None)
        message_fields["role"] = raw_msg.get("role") or "assistant"
        message_fields["content"] = raw_msg.get("content")

        message = ChatCompletionMessage(
            tool_calls=tool_calls or None,
            **message_fields,
        )

        choices.append(Choice(
            index=raw_choice.get("index", 0),
            message=message,
            finish_reason=raw_choice.get("finish_reason"),
            logprobs=raw_choice.get("logprobs"),
        ))

    return ChatCompletion(
        id=result.get("id") or "",
        object=result.get("object") or "chat.completion",
        created=result.get("created") or int(time.time()),
        model=result.get("model") or "",
        choices=choices,
        usage=result.get("usage"),
    )


def _to_plain_dict(value: Any) -> Dict[str, Any]:
    """
    函数功能：
        将任意对象转换为普通 dict，兼容原生 dict 以及 Pydantic v1/v2 模型对象，
        避免后续处理时直接修改原始对象造成副作用。

    参数：
        value (Any): 待转换的对象，可为 dict 或 Pydantic 模型实例。

    返回：
        Dict[str, Any]: 转换后的普通字典（浅拷贝）。

    异常：
        TypeError: 当对象既非 dict 也不具备 model_dump/dict 方法时抛出。
    """
    # 原生 dict 直接浅拷贝，避免修改原始消息对象
    if isinstance(value, dict):
        return dict(value)
    # Pydantic v2 模型对象
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)
    # Pydantic v1 模型对象
    if hasattr(value, "dict"):
        return value.dict(exclude_none=True)
    raise TypeError(f"无法转换为 dict: {type(value)!r}")


def _apply_cache_control_to_messages(messages: List[Any]) -> List[Dict[str, Any]]:
    """
    函数功能：
        为所有 messages 的 content 统一添加 cache_control ephemeral 标记，
        将字符串形式 content 转换为结构化 content blocks 格式，例如：
        [{"role": "system", "content": [{"type": "text", "text": "...", "cache_control": {"type": "ephemeral"}}]}]

    参数：
        messages (List[Any]): 原始 OpenAI 格式的消息列表，content 可为字符串、列表或 None。

    返回：
        List[Dict[str, Any]]: 转换后的消息列表，所有文本 content 均带 cache_control 标记。
    """
    converted_messages: List[Dict[str, Any]] = []

    for raw_message in messages:
        # 统一转换为普通 dict，兼容 Pydantic 等对象，且不修改原始消息
        message = _to_plain_dict(raw_message)
        content = message.get("content")

        # content 为 None 时（如纯 tool_calls 的 assistant 消息）无需添加缓存标记
        if content is None:
            converted_messages.append(message)
            continue

        # 字符串 content 转为带 cache_control 的单个 text block
        if isinstance(content, str):
            message["content"] = [
                {
                    "type": "text",
                    "text": content,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
            converted_messages.append(message)
            continue

        # 列表 content：为每个文本 block 追加 cache_control，已有则跳过保持幂等
        if isinstance(content, list):
            new_blocks: List[Dict[str, Any]] = []
            for block in content:
                block_dict = _to_plain_dict(block)
                block_type = block_dict.get("type")
                # 仅对文本类 block 添加 cache_control，图片等其它类型 block 保持原样
                if block_type in {"text", "input_text"} and "cache_control" not in block_dict:
                    block_dict["cache_control"] = {"type": "ephemeral"}
                new_blocks.append(block_dict)
            message["content"] = new_blocks
            converted_messages.append(message)
            continue

        # 其它类型 content（如数字、布尔）统一字符串化后按文本 block 处理
        message["content"] = [
            {
                "type": "text",
                "text": str(content),
                "cache_control": {"type": "ephemeral"},
            }
        ]
        converted_messages.append(message)

    return converted_messages


class QwenClient(BaseLLMClient):
    async def _call_llm(self,
                        messages,
                        tools: Optional[List[ChatCompletionFunctionToolParam] | Dict[str, Any]] = None,
                        **kwargs):
        """
        非流式底层调用钩子（由 BaseLLMClient.invoke 调度）。
        为 messages 加 cache_control 标记后调 chat.completions.create，
        返回标准 ChatCompletion。
        """
        messages = _apply_cache_control_to_messages(messages)
        if "reasoning_effort" in kwargs.get("extra_body",{}):
            kwargs["reasoning_effort"] = kwargs.get("extra_body")["reasoning_effort"]

        return await self.client.chat.completions.create(
            messages=messages,
            tools=tools,
            **self.llm_global_params,
            **kwargs,
        )

    async def _call_llm_stream(self,
                               messages,
                               tools: Optional[List[ChatCompletionFunctionToolParam] | Dict[str, Any]] = None,
                               **kwargs):
        """
        流式底层调用钩子（由 BaseLLMClient.invoke 调度）。
        为 messages 加 cache_control 标记后以 stream=True 请求，
        用 async_stream_with_aggregation 聚合，最终 yield 标准 ChatCompletion
        （与非流式路径返回类型一致，上层按 .choices[0].message.* 访问）。

        """
        messages = _apply_cache_control_to_messages(messages)
        # 流式模式下 usage 只会在最后一个 chunk 返回，必须显式开启 include_usage，
        # 否则聚合结果没有 usage，上层的 token 统计会丢失。调用方显式传入时以调用方为准。
        stream_options = kwargs.pop("stream_options", None) or {"include_usage": True}
        create_kwargs = dict(
            messages=messages,
            tools=tools,
            stream=True,
            stream_options=stream_options,
            **self.llm_global_params,
            **kwargs,
        )
        try:
            response = await self.client.chat.completions.create(**create_kwargs)
        except Exception as E:
            # 兼容不支持 stream_options 的第三方/中转端点：去掉该参数重试一次
            if "stream_options" not in str(E):
                raise
            self.logger.warning(f"当前端点不支持 stream_options，去掉该参数重试: {E}")
            create_kwargs.pop("stream_options", None)
            response = await self.client.chat.completions.create(**create_kwargs)
        async for event in async_stream_with_aggregation(response):
            etype = event.get("type")
            if etype == "done":
                yield _to_chat_completion(event["result"])
            else:
                yield event
