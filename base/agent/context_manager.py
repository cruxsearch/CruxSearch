"""
模块说明：
    多模态对话上下文管理器，用于计算和跟踪对话历史中的 token 用量。

主要功能：
    1. 基于 qwen3.5-27B tokenizer 计算文本内容的 token 数量
    2. 基于 base64 图片解析宽高，按 像素数 // 1024 计算图像 token 数量
    3. 对整体对话历史进行 token 总量统计
"""

import base64
import io
import logging
import re
from typing import Any, Dict, List, Optional

from PIL import Image

from base.exception_type import ContextExhaustedError

try:
    from transformers import AutoTokenizer
except ImportError:
    AutoTokenizer = None

# 全局 tokenizer 缓存，避免每次创建 ContextManager 实例时重复加载
_tokenizer_cache: Dict[str, Any] = {}


def _get_or_load_tokenizer(tokenizer_id: str, logger: logging.Logger) -> Optional[Any]:
    """
    函数功能：
        获取或加载全局缓存的 tokenizer 实例，同一 tokenizer_id 仅加载一次。

    参数：
        tokenizer_id (str): tokenizer 模型名称或路径。
        logger (logging.Logger): 日志记录器。

    返回：
        Optional[Any]: 成功时返回 tokenizer 实例，失败返回 None。
    """
    if tokenizer_id in _tokenizer_cache:
        logger.info(f"tokenizer 命中全局缓存: {tokenizer_id}")
        return _tokenizer_cache[tokenizer_id]

    if AutoTokenizer is None:
        logger.warning("transformers 未安装，将使用字符数近似估算文本 token")
        return None

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_id, trust_remote_code=True
        )
        _tokenizer_cache[tokenizer_id] = tokenizer
        logger.info(f"tokenizer 加载成功并写入全局缓存: {tokenizer_id}")
        return tokenizer
    except Exception as e:
        logger.warning(
            f"tokenizer 加载失败 ({tokenizer_id}): {e}，"
            "将使用字符数近似估算文本 token"
        )
        return None


def _get_image_dimensions_from_base64(b64_str: str) -> Optional[tuple]:
    """
    函数功能：
        从 base64 编码的图片数据中解析出图片的宽高。

    参数：
        b64_str (str): base64 编码的图片字符串，支持带 data:image/... 前缀的格式。

    返回：
        Optional[tuple]: 成功时返回 (宽, 高)，解析失败返回 None。
    """
    raw = b64_str.strip()

    # 去除 data:image/xxx;base64, 前缀
    if raw.startswith("data:"):
        match = re.match(r"^data:image/[^;]+;base64,", raw)
        if match:
            raw = raw[match.end():]

    try:
        img_bytes = base64.b64decode(raw)
        img = Image.open(io.BytesIO(img_bytes))
        return img.size  # (width, height)
    except Exception:
        return None


def _calculate_image_tokens(width: int, height: int) -> int:
    """
    函数功能：
        根据图片的宽高像素数计算图像 token 数量。

    参数：
        width (int): 图片宽度（像素）。
        height (int): 图片高度（像素）。

    返回：
        int: 图像占用的 token 数量，按 像素总数 // 1024 计算，最小为 1。
    """
    pixels = width * height
    return max(pixels // 1024, 1)


class ContextManager:
    """
    多模态对话上下文管理器：
        跟踪对话历史中的 token 用量，支持文本和图像两种模态的 token 计算。

    属性：
        tokenizer: qwen3.5-27B 模型的 tokenizer 实例，用于文本 token 计数。
        max_context_tokens (int): 上下文窗口的最大 token 限制。
        total_tokens (int): 当前对话历史已累计的 token 总数。
    """

    # qwen3.5-27B 对应的模型路径或名称
    DEFAULT_TOKENIZER_NAME = "Qwen/Qwen3.5-27B"

    def __init__(
            self,
            max_context_tokens: int = 131072,
            compact_threshold: int = 0,
            interval_compact_threshold: int = 40,
            tokenizer_name: Optional[str] = None,
            logger: Optional[logging.Logger] = None,
    ):
        """
        函数功能：
            初始化上下文管理器，加载 tokenizer 并设置上下文窗口上限。

        参数：
            max_context_tokens (int): 上下文窗口最大 token 数，默认 131072。
            compact_threshold (int): token 超限截断阈值，仅当大于 0 时生效。
                当对话历史 token 数超过此阈值时，截断历史仅保留 system prompt 和
                首条 user 消息。默认 0 表示不启用该截断策略。
            interval_compact_threshold (int): 轮次间隔压缩阈值，仅当大于 0 时生效。
                当当前轮次距离上一次压缩的轮次超过此阈值时，执行轮次间隔压缩策略，
                保留所有 assistant 输出和 web_search_and_summary 工具结果。
                默认 0 表示不启用该压缩策略。
            tokenizer_name (Optional[str]): tokenizer 模型名称或路径，
                                            默认使用 Qwen/Qwen3.5-27B。
            logger (Optional[logging.Logger]): 日志记录器。
        """
        self.max_context_tokens = max_context_tokens
        self.compact_threshold = compact_threshold
        self.interval_compact_threshold = interval_compact_threshold
        self.total_tokens = 0
        # 最近一次 LLM 调用返回的 prompt_tokens（服务端真实统计），用于复用 usage 估算上下文 token
        self._last_prompt_tokens: Optional[int] = None
        # usage 快照对应的对话历史消息条数，作为增量计算的基线，
        # 仅对在此之后新增的消息做 tokenizer 统计
        self._usage_base_msg_count: int = 0
        # 记录上一次执行轮次间隔压缩时的轮次编号，初始为 0
        self._last_compact_step: int = 0
        self.logger = logger or logging.getLogger(self.__class__.__name__)

        # 通过全局缓存加载 tokenizer，同一 tokenizer_id 仅加载一次
        tokenizer_id = tokenizer_name or self.DEFAULT_TOKENIZER_NAME
        self.tokenizer = _get_or_load_tokenizer(tokenizer_id, self.logger)

    def reset(self) -> None:
        """Clear per-conversation token counts before starting a new attempt."""
        self.total_tokens = 0
        self._last_prompt_tokens = None
        self._usage_base_msg_count = 0
        self._last_compact_step = 0

    def count_text_tokens(self, text: str) -> int:
        """
        函数功能：
            计算文本内容的 token 数量。

        参数：
            text (str): 待计算 token 数的文本内容。

        返回：
            int: 文本占用的 token 数量。
        """
        if not text:
            return 0

        if self.tokenizer is not None:
            try:
                return len(self.tokenizer.encode(text))
            except Exception:
                # tokenizer 编码失败时降级为字符数近似
                pass

        # 降级方案：中文约 1 字符 ≈ 1 token，英文约 4 字符 ≈ 1 token
        # 取 len(text) * 0.75 作为近似值，向上取整
        return max(int(len(text) * 0.75), 1)

    def count_image_tokens(self, b64_str: str) -> int:
        """
        函数功能：
            根据 base64 编码的图片数据计算图像 token 数量。

        参数：
            b64_str (str): base64 编码的图片字符串。

        返回：
            int: 图像占用的 token 数量。若无法解析图片尺寸，返回默认值 1024。
        """
        dims = _get_image_dimensions_from_base64(b64_str)
        if dims is None:
            self.logger.warning("无法解析 base64 图片尺寸，使用默认 token 数 1024")
            return 1024

        width, height = dims
        tokens = _calculate_image_tokens(width, height)
        return tokens

    def count_message_tokens(self, message: Dict[str, Any]) -> int:
        """
        函数功能：
            计算单条对话消息的 token 数量，自动识别文本和图像内容。

        参数：
            message (Dict[str, Any]): 符合 OpenAI Chat 格式的消息字典，
                                      content 可以是字符串或多模态内容数组。

        返回：
            int: 该条消息占用的 token 总数。
        """
        total = 0
        content = message.get("content")

        if content is None:
            return 0

        # content 为纯文本字符串
        if isinstance(content, str):
            return self.count_text_tokens(content)

        # content 为多模态内容列表
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                part_type = part.get("type")

                if part_type == "text":
                    total += self.count_text_tokens(part.get("text", ""))
                elif part_type == "image_url":
                    # image_url 字段可能是字符串或 {"url": "..."} 字典
                    image_url_data = part.get("image_url", "")
                    if isinstance(image_url_data, dict):
                        url = image_url_data.get("url", "")
                    else:
                        url = str(image_url_data)

                    # 仅对 base64 格式的图片计算 token
                    if url and ("base64," in url or not url.startswith(("http://", "https://"))):
                        total += self.count_image_tokens(url)
                    else:
                        # 非 base64 的 HTTP URL 图片，使用默认估算值
                        total += 1024

        # 消息中 role/tool_call_id 等元数据的开销估算
        total += 4
        return total

    def count_conversation_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """
        函数功能：
            计算完整对话历史的 token 总数。

        参数：
            messages (List[Dict[str, Any]]): 对话历史消息列表。

        返回：
            int: 对话历史的 token 总数。
        """
        total = 0
        for msg in messages:
            total += self.count_message_tokens(msg)
        self.total_tokens = total
        return total

    def update_usage_tokens(self, usage: Any, message_count: int) -> None:
        """
        函数功能：
            记录最近一次 LLM 调用返回的 usage 信息，供后续上下文 token 统计复用。
            优先使用服务端真实统计的 prompt_tokens，避免每次循环全量重新计算历史 token。

        参数：
            usage (Any): OpenAI CompletionUsage 对象或兼容的 dict，为 None 或缺少
                prompt_tokens 时会使 usage 基线失效，后续回退到 tokenizer 计算。
            message_count (int): 本次 LLM 调用时对话历史的消息条数，
                作为增量计算的基线，统计在此之后新增消息的 token。
        """
        if isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens")
        else:
            prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None

        if prompt_tokens and prompt_tokens > 0:
            self._last_prompt_tokens = int(prompt_tokens)
            self._usage_base_msg_count = max(int(message_count), 0)
        else:
            # usage 缺失或无效时，令基线失效，回退到 tokenizer 计算
            self._last_prompt_tokens = None
            self._usage_base_msg_count = 0

    def _count_context_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """
        函数功能：
            计算对话历史的上下文 token 总数，优先复用最近一次 LLM 调用返回的
            usage.prompt_tokens 作为基线，仅对基线之后新增的消息做增量计算，
            避免对包含大量图片的完整历史反复全量统计。
            当不存在有效 usage 基线时（首次调用前、截断后、基线对应的消息条数
            超过当前历史即历史已被重建时），回退到 tokenizer 全量计算。

        参数：
            messages (List[Dict[str, Any]]): 对话历史消息列表。

        返回：
            int: 对话历史的 token 总数。
        """
        if self._last_prompt_tokens is None:
            return self.count_conversation_tokens(messages)

        # 基线对应的消息条数超过了当前历史，说明历史已被整体重建（例如复用 agent
        # 开启新一轮对话、或历史被截断重写），旧基线不再适用于这段历史。
        # 此时必须回退到全量统计：否则 messages[base:] 取到空列表，增量恒为 0，
        # 会把旧基线当成当前历史的真实 token 数，得出错误结论。
        if self._usage_base_msg_count > len(messages):
            self.logger.warning(
                f"usage 基线失效，回退全量统计 | 基线消息数: {self._usage_base_msg_count} | "
                f"当前消息数: {len(messages)}"
            )
            self._last_prompt_tokens = None
            self._usage_base_msg_count = 0
            return self.count_conversation_tokens(messages)

        base = self._last_prompt_tokens
        # usage 基线之后新增的消息（含本轮追加的提示消息、assistant 回复与工具结果）
        delta = sum(
            self.count_message_tokens(msg)
            for msg in messages[self._usage_base_msg_count:]
        )
        return base + delta

    def is_context_exhausted(self, messages: List[Dict[str, Any]]) -> bool:
        """
        函数功能：
            判断对话历史是否已超出上下文窗口限制。

        参数：
            messages (List[Dict[str, Any]]): 对话历史消息列表。

        返回：
            bool: 若 token 总数超过 max_context_tokens 则返回 True。
        """
        return self.count_conversation_tokens(messages) > self.max_context_tokens

    def get_remaining_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """
        函数功能：
            获取当前对话历史中剩余可用的 token 数量。

        参数：
            messages (List[Dict[str, Any]]): 对话历史消息列表。

        返回：
            int: 剩余可用 token 数，最小为 0。
        """
        used = self.count_conversation_tokens(messages)
        return max(self.max_context_tokens - used, 0)

    def _group_rounds(self, messages: List[Dict[str, Any]]) -> List[List[int]]:
        """
        函数功能：
            将对话历史按"轮次"分组。每轮以一条含 tool_calls 的 assistant 消息为起点，
            紧接其后所有 role=tool 的消息归入同一轮，直到下一条含 tool_calls 的
            assistant 消息标志新一轮开始。

        参数：
            messages (List[Dict[str, Any]]): 对话历史消息列表。

        返回：
            List[List[int]]: 每个元素为一轮中所有消息的索引列表（包含 assistant + tool）。
        """
        rounds: List[List[int]] = []
        current_round: List[int] = []

        for idx, msg in enumerate(messages):
            role = msg.get("role")

            # assistant 消息且包含 tool_calls，标志新一轮开始
            if role == "assistant" and msg.get("tool_calls"):
                # 上一轮有内容则保存
                if current_round:
                    rounds.append(current_round)
                current_round = [idx]
            elif current_round and role == "tool":
                # 属于当前轮的 tool 响应
                current_round.append(idx)

        # 保存最后一轮
        if current_round:
            rounds.append(current_round)

        return rounds

    @staticmethod
    def _round_tool_calls_key(message: Dict[str, Any]) -> str:
        """
        函数功能：
            从 assistant 消息中提取 tool_calls 的指纹，用于判断多轮工具输入是否一致。
            指纹由每个 tool_call 的 (name, arguments) 拼接而成。

        参数：
            message (Dict[str, Any]): 含 tool_calls 的 assistant 消息。

        返回：
            str: tool_calls 的拼接指纹。
        """
        tool_calls = message.get("tool_calls") or []
        parts = []
        for tc in tool_calls:
            func = tc.get("function", {}) if isinstance(tc, dict) else {}
            name = func.get("name", "")
            arguments = func.get("arguments", "")
            parts.append(f"{name}({arguments})")
        return "||".join(parts)

    @staticmethod
    def _round_llm_output_key(message: Dict[str, Any]) -> str:
        """
        函数功能：
            从 assistant 消息中提取 LLM 输出的指纹，用于判断多轮 LLM 输出是否一致。
            指纹由 content 字段和 tool_calls 的 name 列表拼接而成。

        参数：
            message (Dict[str, Any]: assistant 消息。

        返回：
            str: LLM 输出的拼接指纹。
        """
        content = message.get("content", "") or ""
        # reasoning 字段名随服务不同（reasoning_content / reasoning），只做读取兼容
        reasoning = message.get("reasoning_content", "") or message.get("reasoning", "") or ""
        if reasoning:
            content = content + reasoning
        tool_calls = message.get("tool_calls") or []
        tc_parts = []
        for tc in tool_calls:
            func = tc.get("function", {}) if isinstance(tc, dict) else {}
            name = func.get("name", "")
            arguments = func.get("arguments", "")
            tc_parts.append(f"{name}({arguments})")
        return f"{content}||{'||'.join(tc_parts)}"

    def detect_repeated_tool_calls(
            self,
            messages: List[Dict[str, Any]],
            n: int = 3,
    ) -> Dict[str, Any]:
        """
        函数功能：
            检测对话历史中是否存在连续 n 轮 LLM 输出完全相同的死循环。
            判断条件为：连续 n 轮的 LLM 输出 (content + tool_call names) 完全一致。
            本方法是纯检测 —— 不会修改传入的 messages。

        参数：
            messages (List[Dict[str, Any]]): 对话历史消息列表（只读）。
            n (int): 判定为重复所需的连续轮次数，默认 3。

        返回：
            Dict[str, Any]: 包含以下字段：
                - detected (bool): 是否检测到连续 n 轮重复
                - repeat_start_round (int): 重复起始轮编号（detected=False 时为 -1）
                - llm_output_fingerprint (str): 重复的 LLM 输出指纹（detected=False 时为空）
                - truncated_messages (List[Dict] | None): 截断后的消息列表（detected=False 时为 None），
                  仅保留 system prompt + 第一条用户消息
        """
        if n < 2 or len(messages) < 2:
            return {"detected": False, "repeat_start_round": -1,
                    "llm_output_fingerprint": "", "truncated_messages": None}

        rounds = self._group_rounds(messages)

        # 轮次不足 n 轮，不可能出现 n 轮重复
        if len(rounds) < n:
            return {"detected": False, "repeat_start_round": -1,
                    "llm_output_fingerprint": "", "truncated_messages": None}

        # 计算每轮的 LLM 输出指纹
        llm_output_keys: List[str] = []
        for round_indices in rounds:
            # 每轮的第一条是 assistant 消息
            assistant_idx = round_indices[0]
            assistant_msg = messages[assistant_idx]
            llm_output_keys.append(self._round_llm_output_key(assistant_msg))

        # 滑动窗口检测连续 n 轮 LLM 输出完全相同
        repeat_start = -1
        for i in range(len(llm_output_keys) - n + 1):
            llm_window = llm_output_keys[i: i + n]
            # 空指纹不参与重复判定
            if not llm_window[0]:
                continue
            if len(set(llm_window)) == 1:
                repeat_start = i
                break

        if repeat_start == -1:
            return {"detected": False, "repeat_start_round": -1,
                    "llm_output_fingerprint": "", "truncated_messages": None}

        fingerprint = llm_output_keys[repeat_start]
        self.logger.warning(
            f"检测到连续 {n} 轮 LLM 输出重复，"
            f"重复起始轮: 第 {repeat_start} 轮，"
            f"LLM 输出指纹: {fingerprint[:200]}"
        )

        # 构建截断后的消息列表：仅保留 system prompt + 第一条 user 消息
        system_msgs = [m for m in messages if m.get("role") == "system"]
        truncated = system_msgs + [messages[1]]

        self.logger.info(
            f"检测到重复，将截断对话历史为 {len(truncated)} 条消息"
            f"（{len(system_msgs)} 条 system + 首条 user）"
        )
        return {
            "detected": True,
            "repeat_start_round": repeat_start,
            "llm_output_fingerprint": fingerprint,
            "truncated_messages": truncated,
        }

    def _extract_interval_compact_messages(
            self,
            messages: List[Dict[str, Any]],
            keep_recent_rounds: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        函数功能：
            执行轮次间隔压缩策略，构建压缩后的消息列表。
            压缩规则：
                1. 始终保留对话前两条消息（通常为 system + 首条 user）
                2. 最近 keep_recent_rounds 轮的所有消息完整保留，不做任何压缩
                3. 最近 keep_recent_rounds 轮之前的消息中：
                   - 保留所有 assistant 消息（含 tool_calls 的完整内容）
                   - 仅保留 web_search_and_summary 工具调用对应的 tool 响应消息
                   - 其余 tool 响应消息移除
                4. 在压缩区域和保留区域之间插入一条提示消息，说明已执行压缩

        参数：
            messages (List[Dict[str, Any]]): 原始对话历史消息列表。
            keep_recent_rounds (int): 保留最近几轮的完整对话，默认 5。

        返回：
            List[Dict[str, Any]]: 压缩后的消息列表。
        """
        # 按轮次分组，获取每轮的消息索引
        rounds = self._group_rounds(messages)

        # 总轮数不足 keep_recent_rounds，无需压缩
        if len(rounds) <= keep_recent_rounds:
            return messages[:]

        # 需要压缩的轮次索引范围：[0, compact_boundary)
        compact_boundary = len(rounds) - keep_recent_rounds

        # 收集压缩区域中 web_search_and_summary 工具对应的 tool_call_id
        web_search_tool_ids: set = set()
        for round_idx in range(compact_boundary):
            for msg_idx in rounds[round_idx]:
                msg = messages[msg_idx]
                if msg.get("role") == "assistant" and msg.get("tool_calls"):
                    for tc in msg["tool_calls"]:
                        func = tc.get("function", {}) if isinstance(tc, dict) else {}
                        if func.get("name") == "web_search_and_summary":
                            tc_id = tc.get("id", "")
                            if tc_id:
                                web_search_tool_ids.add(tc_id)

        # 收集压缩区域和保留区域的消息索引集合
        compact_indices: set = set()
        recent_indices: set = set()
        for round_idx in range(compact_boundary):
            compact_indices.update(rounds[round_idx])
        for round_idx in range(compact_boundary, len(rounds)):
            recent_indices.update(rounds[round_idx])

        # 始终保留前两条消息（system + 首条 user）
        protected_indices: set = set(range(min(2, len(messages))))

        compacted: List[Dict[str, Any]] = []

        # 第一步：添加前两条受保护消息
        for idx in sorted(protected_indices):
            compacted.append(messages[idx])

        for idx in sorted(recent_indices):
            if idx in protected_indices or idx in compact_indices:
                continue
            compacted.append(messages[idx])

        return compacted

    def check_and_compact(
            self,
            messages: List[Dict[str, Any]],
            repeat_threshold: int = 3,
            cur_loop_step: int = None,
    ) -> Dict[str, Any]:
        """
        函数功能：
            上下文管理入口方法，依次执行重复检测、轮次间隔压缩和 token 统计。
            1. 检测对话历史中是否存在连续 repeat_threshold 轮 LLM 输出重复，
               若存在则截断历史（仅保留 system prompt + 首条 user 消息）
            2. 当 interval_compact_threshold > 0 且当前轮次距离上次压缩超过阈值时，
               执行轮次间隔压缩（保留 assistant 输出和 web_search_and_summary 结果）
            3. 计算（截断/压缩后的）对话历史 token 总量，判断是否超限；
               token 统计优先复用最近一次 LLM 调用返回的 usage.prompt_tokens 基线，
               仅对基线之后新增的消息做增量计算，无有效基线时全量 tokenizer 计算
            4. 若 compact_threshold > 0 且 token 总量超限，执行 token 超限截断；
               若 compact_threshold <= 0 且 token 总量超过 max_context_tokens，
               抛出 ContextExhaustedError

        参数：
            messages (List[Dict[str, Any]]): 对话历史消息列表。
                当检测到重复或触发压缩时，本方法会原地修改此列表。
            repeat_threshold (int): 判定连续重复的轮次数，默认 3。
            cur_loop_step (int): 当前轮次编号，用于轮次间隔压缩判断。
                若为 None 则不执行轮次间隔压缩。

        抛出：
            ContextExhaustedError: 未启用 token 超限截断（compact_threshold <= 0）时，
                对话历史 token 总数超过 max_context_tokens 即抛出。

        返回：
            Dict[str, Any]: 包含以下字段：
                - repeated (bool): 是否检测到重复并执行了截断
                - repeated_fingerprint (str): 重复的 LLM 输出指纹（未检测到时为空）
                - interval_compacted (bool): 是否执行了轮次间隔压缩
                - compacted (bool): 是否执行了 token 超限截断
                - total_tokens (int): 当前对话历史的 token 总数
                - remaining_tokens (int): 剩余可用 token 数
                - exhausted (bool): 上下文是否已超限
        """
        # 第一步：纯检测（不修改 messages）
        detection = self.detect_repeated_tool_calls(messages, n=repeat_threshold)
        repeated = detection["detected"]
        repeated_fingerprint = ""

        if repeated:
            # 显式应用截断：用截断后的消息列表替换原列表内容
            truncated = detection["truncated_messages"]
            repeated_fingerprint = detection["llm_output_fingerprint"]
            messages.clear()
            messages.extend(truncated)
            # 历史已被重写，usage 基线失效，后续回退到 tokenizer 计算
            self._last_prompt_tokens = None
            self._usage_base_msg_count = 0

        interval_compacted = False
        total_tokens = self._count_context_tokens(messages)
        remaining_tokens = max(self.max_context_tokens - total_tokens, 0)
        exhausted = total_tokens > self.max_context_tokens

        # 若未启用 token 超限截断策略（compact_threshold <= 0），
        # 上下文超限时直接抛出 ContextExhaustedError，避免将超长上下文发送给 LLM。
        if exhausted and self.compact_threshold <= 0:
            self.logger.error(
                f"上下文超过 max_context_tokens 且未启用 compact_threshold 截断策略 | "
                f"token: {total_tokens}/{self.max_context_tokens} | 当前轮次：{cur_loop_step}"
            )
            raise ContextExhaustedError(
                f"对话历史 token 总数 {total_tokens} 超过 max_context_tokens "
                f"{self.max_context_tokens}，且未启用 compact_threshold "
                f"（当前值 {self.compact_threshold}）"
            )

        # 第四步：若 compact_threshold > 0 且 token 总量超限，截断对话历史
        compacted = False
        if self.compact_threshold > 0 and total_tokens > self.compact_threshold:
            system_msgs = [m for m in messages if m.get("role") == "system"]
            user_msgs = [m for m in messages if m.get("role") == "user"]
            first_user = user_msgs[0] if user_msgs else None
            truncated = system_msgs + ([first_user] if first_user else [])
            self.logger.warning(
                f"上下文 token 超限截断 | 阈值: {self.compact_threshold} | "
                f"截断前: {total_tokens} tokens / {len(messages)} 条消息 | "
                f"截断后: {len(truncated)} 条消息"
                f"（{len(system_msgs)} 条 system + 1 条 user）"
            )
            messages.clear()
            messages.extend(truncated)
            compacted = True
            # 历史已被截断，usage 基线失效，截断后的 token 用量回退到 tokenizer 计算
            self._last_prompt_tokens = None
            self._usage_base_msg_count = 0
            total_tokens = self.count_conversation_tokens(messages)
            remaining_tokens = max(self.max_context_tokens - total_tokens, 0)
            exhausted = total_tokens > self.max_context_tokens
            self._last_compact_step = cur_loop_step

        self.logger.info(
            f"上下文检查 | 重复截断: {repeated} | 轮次间隔压缩: {interval_compacted} | "
            f"token超限截断: {compacted} | "
            f"token: {total_tokens}/{self.max_context_tokens} | "
            f"剩余: {remaining_tokens} | 超限: {exhausted} | 当前轮次：{cur_loop_step}"
        )

        return {
            "repeated": repeated,
            "repeated_fingerprint": repeated_fingerprint,
            "interval_compacted": interval_compacted,
            "compacted": compacted or interval_compacted,
            "total_tokens": total_tokens,
            "remaining_tokens": remaining_tokens,
            "exhausted": exhausted,
        }
