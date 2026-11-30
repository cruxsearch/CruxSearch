"""
react_loop 工具调用累计失败检测器。

按工具返回顺序累计失败次数：遇到 ok 为 True 的结果不重置计数，
遇到失败结果（None 或 ok=False）则计数 +1，达到阈值即触发中断。
用于在工具反复失败、疑似陷入错误死循环时提前终止 react_loop。
"""

from typing import Any, List, Tuple

# 默认累计失败阈值：累计 3 次工具调用失败即终止
DEFAULT_TOOL_ERROR_THRESHOLD = 3


def update_tool_error_count(
    tool_results: List[Any],
    count: int,
    threshold: int = DEFAULT_TOOL_ERROR_THRESHOLD,
) -> Tuple[int, bool]:
    """
    按返回顺序累计失败次数，并判断是否达到中断阈值。

    判定规则：
    - 单个结果为 None（execute_tool 捕获异常时返回）或 ok 不为 True，计为一次失败，计数 +1；
    - 遇到成功结果（ok 为 True）不重置计数；
    - 一旦累计失败计数达到 threshold，提前返回 triggered=True，不再处理后续结果。

    参数:
        tool_results: execute_tools 返回的结果列表，元素为 ToolResult 或 None。
        count: 进入本轮前的累计失败计数值。
        threshold: 触发中断的累计失败次数阈值，默认 3。

    返回:
        (new_count, triggered):
        - new_count: 更新后的累计失败计数；
        - triggered: 是否已达到阈值（True 表示应终止 react_loop）。
    """
    for tr in tool_results:
        if tr is None or not getattr(tr, "ok", False):
            count += 1
            if count >= threshold:
                return count, True
    return count, False
