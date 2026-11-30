from __future__ import annotations

import copy
from typing import Any, Dict, AsyncIterable, List, Optional


def to_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    raise TypeError(f"Unsupported chunk type: {type(obj)}")


# Concatenate streamed text, reasoning, and argument fragments.
# Replace repeated metadata fields such as role, type, and ID.
_ACCUMULATE_KEY_PATTERNS = ("content", "text", "argument", "reason", "think", "summary")


def _is_accumulating_field(key: str) -> bool:
    lowered = key.lower()
    return any(pattern in lowered for pattern in _ACCUMULATE_KEY_PATTERNS)


def _is_reasoning_field(key: str) -> bool:
    """
    判断增量字段是否属于思考/推理通道，用于给增量事件分类
    （前端要区分"思考中"和"正文"两种态），与合并逻辑无关。
    """
    lowered = key.lower()
    return "reason" in lowered or "think" in lowered


def _merge_value(existing: Any, new: Any, key: Optional[str] = None) -> Any:
    if new is None:
        return existing
    if existing is None:
        return copy.deepcopy(new)
    if isinstance(existing, str) and isinstance(new, str):
        if key is None or _is_accumulating_field(key):
            return existing + new
        return new
    if isinstance(existing, dict) and isinstance(new, dict):
        return _merge_dict(existing, new)
    if isinstance(existing, list) and isinstance(new, list):
        return _merge_list(existing, new)
    return copy.deepcopy(new)


def _merge_dict(existing: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(existing)
    for key, value in new.items():
        # 不引入 None 占位：Pydantic 的 model_dump() 会把未使用的字段全带上，
        # 照单全收会让 message 里出现 role=None / tool_calls=None 这类噪声，
        # 也会干扰 build() 里对 role/content 的兜底。
        if value is None and key not in result:
            continue
        result[key] = _merge_value(result.get(key), value, key)
    return result


def _merge_list(existing: List[Any], new: List[Any]) -> List[Any]:
    if new and all(isinstance(item, dict) and "index" in item for item in new):
        result = list(existing)
        positions = {
            item["index"]: pos
            for pos, item in enumerate(result)
            if isinstance(item, dict) and "index" in item
        }
        for item in new:
            if item["index"] in positions:
                pos = positions[item["index"]]
                result[pos] = _merge_dict(result[pos], item)
            else:
                positions[item["index"]] = len(result)
                result.append(copy.deepcopy(item))
        return result
    return list(existing) + copy.deepcopy(new)


def _extract_text(value: Any) -> Optional[str]:
    """
    函数功能：
        从任意形状的增量值里取出文本，非文本结构返回 None。

    说明：
        字符串直接返回；字典取常见文本键；列表逐项提取后拼接。
        用于 content / reasoning 这类既可能是纯字符串、
        也可能是 {"content": ...} / [{"text": ...}] 结构化对象的字段。
    """
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("content", "text", "reasoning", "reasoning_content", "summary"):
            found = _extract_text(value.get(key))
            if found:
                return found
        return None
    if isinstance(value, list):
        parts = [text for text in (_extract_text(item) for item in value) if text]
        return "".join(parts) if parts else None
    return None


class ChatStreamAggregator:
    def __init__(self):
        self.id: Optional[str] = None
        self.created: Optional[int] = None
        self.model: Optional[str] = None
        self.usage: Optional[Dict[str, Any]] = None

        self._choices: Dict[int, Dict[str, Any]] = {}
        self._extra_top: Dict[str, Any] = {}

    def _get_choice_state(self, index: int) -> Dict[str, Any]:
        if index not in self._choices:
            self._choices[index] = {
                "index": index,
                "role": None,
                "merged": {},
                "finish_reason": None,
                "logprobs": None,
                "extra": {},
            }
        return self._choices[index]

    def add_chunk_and_get_events(self, chunk: Any) -> List[Dict[str, Any]]:
        """
        关键函数：
        1. 把当前 chunk 通用地合并进完整结果（不感知字段名）
        2. 同时返回当前 chunk 对应的增量事件，方便前端实时渲染
           - 已知语义的字段产出具名事件（answer_delta / reasoning_delta /
             tool_call_delta / function_call_delta）
           - 其余未知字段产出通用 delta 事件（带 field 名），不丢数据
        """
        chunk_dict = to_dict(chunk)

        self.id = self.id or chunk_dict.get("id")
        self.created = self.created or chunk_dict.get("created")
        self.model = self.model or chunk_dict.get("model")

        events: List[Dict[str, Any]] = []

        if chunk_dict.get("usage") is not None:
            self.usage = chunk_dict["usage"]

        for key, value in chunk_dict.items():
            if key in _CHUNK_RESERVED_KEYS or value is None:
                continue
            self._extra_top[key] = _merge_value(self._extra_top.get(key), value, key)

        choices = chunk_dict.get("choices") or []

        # 注意：include_usage=True 时，最后一个 chunk 可能是 choices=[]，只有 usage。
        if not choices:
            if chunk_dict.get("usage") is not None:
                events.append({
                    "type": "usage",
                    "usage": chunk_dict["usage"],
                })
            return events

        for choice in choices:
            index = choice.get("index", 0)
            state = self._get_choice_state(index)

            if choice.get("finish_reason") is not None:
                state["finish_reason"] = choice.get("finish_reason")

            if choice.get("logprobs") is not None:
                state["logprobs"] = choice.get("logprobs")

            # choice 层级的未知字段（如 token_ids）同样透传，避免聚合时丢失
            for key, value in choice.items():
                if key in _CHOICE_RESERVED_KEYS or value is None:
                    continue
                state["extra"][key] = _merge_value(state["extra"].get(key), value, key)

            delta = choice.get("delta") or {}
            if not delta:
                continue

            state["merged"] = _merge_dict(state["merged"], delta)

            role = delta.get("role")
            if role:
                state["role"] = role

            for key, value in delta.items():
                if value is None:
                    continue
                events.extend(self._events_for_delta(index, key, value))

        return events

    def _events_for_delta(self, index: int, key: str, value: Any) -> List[Dict[str, Any]]:
        """
        把单个 delta 字段翻译成增量事件。只做分类，不做字段枚举式的合并。
        """
        if key == "role":
            return []

        if key == "content":
            text = _extract_text(value)
            if not text:
                return []
            return [{
                "type": "answer_delta",
                "index": index,
                "content": text,
            }]

        if _is_reasoning_field(key):
            text = _extract_text(value)
            if not text:
                return []
            return [{
                "type": "reasoning_delta",
                "index": index,
                "field": key,
                "content": text,
            }]

        if key == "tool_calls":
            return [
                {
                    "type": "tool_call_delta",
                    "index": index,
                    "delta": tool_call_delta,
                }
                for tool_call_delta in (value or [])
            ]

        if key == "function_call":
            return [{
                "type": "function_call_delta",
                "index": index,
                "delta": value,
            }]

        # 未知字段：不丢弃，原样透传，由上层决定怎么用
        return [{
            "type": "delta",
            "index": index,
            "field": key,
            "value": value,
        }]

    def build(self) -> Dict[str, Any]:
        final_choices = []

        for index in sorted(self._choices.keys()):
            state = self._choices[index]

            # 合并结果即消息本体：服务端下发什么字段，就原样保留什么字段，
            # 不做键名归一（reasoning 就是 reasoning，不会改写成 reasoning_content）。
            message = copy.deepcopy(state["merged"])
            message.setdefault("role", state["role"] or "assistant")
            if message.get("content") is None:
                message["content"] = ""

            final_choice = {
                "index": index,
                "message": message,
                "finish_reason": state["finish_reason"],
                "logprobs": state["logprobs"],
            }
            for key, value in state["extra"].items():
                final_choice.setdefault(key, value)

            final_choices.append(final_choice)

        result = {
            "id": self.id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model,
            "choices": final_choices,
            "usage": self.usage,
        }
        for key, value in self._extra_top.items():
            result.setdefault(key, value)
        return result


# 这些键已在聚合逻辑中显式处理，不再进入 extra 透传
_CHUNK_RESERVED_KEYS = {"id", "object", "created", "model", "choices", "usage"}
_CHOICE_RESERVED_KEYS = {"index", "delta", "message", "finish_reason", "logprobs"}


async def async_stream_with_aggregation(
    stream: AsyncIterable[Any],
):
    """
    一边读取 LLM stream，一边 yield 增量事件。
    最后 yield done，并携带完整聚合后的非流式结构。
    """
    aggregator = ChatStreamAggregator()

    try:
        async for chunk in stream:
            events = aggregator.add_chunk_and_get_events(chunk)

            for event in events:
                yield event

        final_result = aggregator.build()

        yield {
            "type": "done",
            "result": final_result,
        }

    except Exception as e:
        yield {
            "type": "error",
            "message": str(e),
        }
