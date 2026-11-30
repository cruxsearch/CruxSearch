
class LLMResponseException(Exception):
    pass


class ContextExhaustedError(Exception):
    """LLM 返回 context length 超限错误时抛出，携带已累计的部分轨迹。"""


class InsufficientBalanceError(Exception):
    """LLM 余额不足时抛出，属于致命错误，应使整条轨迹标记为 failed。"""


# ---- Judge / LLM 致命错误识别 ----
# 这类错误（鉴权失败、欠费、额度耗尽、参数非法）重试没有意义，
# 继续重试只会把评测卡在无意义的退避上，应立刻放弃当前样本。

_FATAL_STATUS_CODES = {400, 401, 402, 403}

_FATAL_KEYWORDS = (
    "insufficient balance",
    "insufficient_quota",
    "insufficient quota",
    "exceeded your current quota",
    "quota exceeded",
    "invalid api key",
    "invalid_api_key",
    "incorrect api key",
    "unauthorized",
    "authentication",
    "permission denied",
    "billing",
    "not enough balance",
    "arrears",
    "欠费",
    "余额不足",
)


def _status_code_of(exc: Exception):
    """兼容多种客户端封装，尽力取出 HTTP 状态码；取不到返回 None。"""
    for obj in (exc, getattr(exc, "response", None)):
        code = getattr(obj, "status_code", None)
        if isinstance(code, int):
            return code
        code = getattr(obj, "status", None)
        if isinstance(code, int):
            return code
    return None


def is_fatal_llm_error(exc: Exception) -> bool:
    """
    函数功能：
        判断异常是否为不可重试的致命错误（鉴权失败 / 欠费 / 额度耗尽 / 请求非法）。
        调用方据此跳过重试，直接放弃当前样本。

    参数：
        exc (Exception): 底层 LLM 客户端抛出的异常。

    返回：
        bool: True 表示致命错误，不应重试。
    """
    if isinstance(exc, InsufficientBalanceError):
        return True
    code = _status_code_of(exc)
    if code in _FATAL_STATUS_CODES:
        return True
    # 部分封装（如 ContextExhaustedError 包装）会把原始错误名写进 message
    if "insufficientbalanceerror" in type(exc).__name__.lower():
        return True
    msg = str(exc).lower()
    return any(k in msg for k in _FATAL_KEYWORDS)