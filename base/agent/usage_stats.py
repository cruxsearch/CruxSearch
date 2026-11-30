"""
LLM 调用 token 用量的累计统计工具。

提供跨轮次的 usage 累加能力，覆盖 prompt_tokens / completion_tokens 的细粒度分类：
- prompt_tokens_details: audio_tokens / cached_tokens / text_tokens / image_tokens /
  video_tokens / cache_creation(cache_creation_input_tokens, cache_type)
- completion_tokens_details: audio_tokens / reasoning_tokens / text_tokens

供 MMSearchAgent 系列的 react_loop 统一调用，避免在多个 agent 文件中重复实现。
"""

from typing import Any, Dict, Optional


# prompt_tokens_details 中需要累加的数值字段（不含 cache_creation 子对象）
_PROMPT_DETAIL_FIELDS = (
    "audio_tokens",
    "cached_tokens",
    "text_tokens",
    "image_tokens",
    "video_tokens",
)

# completion_tokens_details 中需要累加的数值字段
_COMPLETION_DETAIL_FIELDS = (
    "audio_tokens",
    "reasoning_tokens",
    "text_tokens",
)


def _safe_get(obj: Any, name: str, default: Any = 0) -> Any:
    """
    安全获取属性值，兼容 pydantic 模型对象与 dict。

    参数:
        obj: 待取值的对象，可为 None。
        name: 属性 / 键名。
        default: 取值失败时的默认返回值。

    返回:
        取到的值，或 default。
    """
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def init_total_usage() -> Dict[str, Any]:
    """
    初始化跨轮累计的 usage 字典。

    返回:
        dict: 包含 prompt_tokens / completion_tokens / total_tokens 三个总量，
        以及 prompt_tokens_details / completion_tokens_details 两个细粒度分类，
        各分类字段初始值为 0。
    """
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "prompt_tokens_details": {
            "audio_tokens": 0,
            "cached_tokens": 0,
            "text_tokens": 0,
            "image_tokens": 0,
            "video_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
        "completion_tokens_details": {
            "audio_tokens": 0,
            "reasoning_tokens": 0,
            "text_tokens": 0,
        },
    }


def _details_snapshot(details: Any) -> Dict[str, Any]:
    """
    将单次调用的 tokens_details 对象转为轻量 dict 快照，仅保留存在且非 None 的字段。

    参数:
        details: prompt_tokens_details 或 completion_tokens_details 对象，可为 None。

    返回:
        dict: 扁平化的字段快照，cache_creation 子对象单独规整为 dict。
    """
    snapshot: Dict[str, Any] = {}
    for name in _PROMPT_DETAIL_FIELDS + _COMPLETION_DETAIL_FIELDS:
        val = _safe_get(details, name, None)
        if val is not None:
            snapshot[name] = val

    cache_creation = _safe_get(details, "cache_creation", None)
    if cache_creation is not None:
        cc_input = _safe_get(cache_creation, "cache_creation_input_tokens", None)
        cc_type = _safe_get(cache_creation, "cache_type", None)
        cc: Dict[str, Any] = {}
        if cc_input is not None:
            cc["cache_creation_input_tokens"] = cc_input
        if cc_type is not None:
            cc["cache_type"] = cc_type
        if cc:
            snapshot["cache_creation"] = cc
    return snapshot


def accumulate_usage(total_usage: Dict[str, Any],
                     usage: Any,
                     last_ctx_status: Optional[Dict[str, Any]] = None) -> None:
    """
    将单次 LLM 调用的 usage 累加到 total_usage，并可选地把本轮快照写入 last_ctx_status。

    参数:
        total_usage: 跨轮累计的 usage 字典（由 init_total_usage 创建，原地修改）。
        usage: OpenAI CompletionUsage 对象（或兼容的 dict / 对象），为 None 时直接返回。
        last_ctx_status: 当前轮上下文状态字典；传入时原地写入本轮 token 数与
            细粒度分类快照（prompt_token / completion_tokens /
            prompt_tokens_details / completion_tokens_details / cache_type），可为 None。
    """
    if usage is None:
        return

    # 累加三个总量
    total_usage["prompt_tokens"] += _safe_get(usage, "prompt_tokens", 0) or 0
    total_usage["completion_tokens"] += _safe_get(usage, "completion_tokens", 0) or 0
    total_usage["total_tokens"] += _safe_get(usage, "total_tokens", 0) or 0

    if last_ctx_status is not None:
        last_ctx_status["prompt_token"] = _safe_get(usage, "prompt_tokens", 0) or 0
        last_ctx_status["completion_tokens"] = _safe_get(usage, "completion_tokens", 0) or 0

    # 累加 prompt_tokens_details（含 cache_creation）
    ptd = _safe_get(usage, "prompt_tokens_details", None)
    if ptd:
        ptd_acc = total_usage["prompt_tokens_details"]
        for field_name in _PROMPT_DETAIL_FIELDS:
            ptd_acc[field_name] += _safe_get(ptd, field_name, 0) or 0

        cache_creation = _safe_get(ptd, "cache_creation", None)
        if cache_creation:
            ptd_acc["cache_creation_input_tokens"] += _safe_get(cache_creation, "cache_creation_input_tokens", 0) or 0
            cache_type = _safe_get(cache_creation, "cache_type", None)
            if cache_type and last_ctx_status is not None:
                last_ctx_status["cache_type"] = cache_type

        if last_ctx_status is not None:
            last_ctx_status["prompt_tokens_details"] = _details_snapshot(ptd)

    # 累加 completion_tokens_details
    ctd = _safe_get(usage, "completion_tokens_details", None)
    if ctd:
        ctd_acc = total_usage["completion_tokens_details"]
        for field_name in _COMPLETION_DETAIL_FIELDS:
            ctd_acc[field_name] += _safe_get(ctd, field_name, 0) or 0

        if last_ctx_status is not None:
            last_ctx_status["completion_tokens_details"] = _details_snapshot(ctd)
