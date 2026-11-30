"""
LLM 调用的费用估算工具。

价格表来自 base/model_price.yaml，结构为：

    model_name:
      - context: 0-272k        # 档位：a-b / xk+ / default
        input: 4               # 每 1M 未缓存输入 token 的美元单价
        cache_input: 0.2       # 每 1M 缓存命中（读）输入 token 的美元单价
        cache_write: 5         # 每 1M 缓存写入输入 token 的美元单价，缺省则并入 input
        output: 20             # 每 1M 输出 token 的美元单价

按 provider 的常见计费口径，prompt_tokens 拆成三部分分别计价：
缓存命中（cached_tokens）按 cache_input，缓存写入（cache_creation_input_tokens）
按 cache_write，其余未命中部分按 input；completion_tokens 按 output。

档位选择：用「单次请求中观测到的最大 prompt_tokens」作为参考上下文长度，
据此挑选价格档位，再把该档单价应用到整个样本累计的 token 上。
这是近似——真实账单是按每次请求各自档位结算的，而 agent 目前只累计了
跨轮次的 token 总量、没有逐轮 usage 明细，无法逐请求拆分。
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, Iterable, Optional, Tuple

# 价格单位：yaml 中的数字表示「每 1M token 的美元数」
PRICE_UNIT_TOKENS = 1_000_000

# 价格表默认路径：base/model_price.yaml
_DEFAULT_PRICE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model_price.yaml")

# 进程内缓存价格表，按 (路径, mtime) 失效，便于调试时改 yaml 不用重启
_PRICE_CACHE: Dict[str, Tuple[float, Dict[str, list]]] = {}


def _parse_boundary(text: str) -> float:
    """
    解析档位边界字符串，支持 k/m 后缀（按十进制：1k=1000，1m=1_000_000）。

    参数:
        text: 形如 "0"、"272k"、"1m" 的边界字符串。

    返回:
        float: 对应的 token 数。
    """
    text = text.strip().lower()
    if text in ("", "inf", "infinity", "+"):
        return math.inf
    multiplier = 1.0
    if text.endswith("k"):
        multiplier, text = 1e3, text[:-1]
    elif text.endswith("m"):
        multiplier, text = 1e6, text[:-1]
    return float(text) * multiplier


def parse_context_label(label: str) -> Tuple[float, float, bool]:
    """
    解析档位标签为 (下界, 上界, 是否为默认档)。

    支持格式：
        "0-272k"  -> (0, 272000, False)
        "272k-1m" -> (272000, 1000000, False)
        "200k+"   -> (200000, inf, False)
        "default" -> (0, inf, True)

    参数:
        label: yaml 中的 context 字段。

    返回:
        tuple: (下界含, 上界不含, 是否 default 档)。
    """
    label = str(label).strip()
    if label.lower() == "default":
        return 0.0, math.inf, True
    if "-" in label and not label.lower().startswith("-"):
        lo_text, hi_text = label.split("-", 1)
        return _parse_boundary(lo_text), _parse_boundary(hi_text), False
    if label.endswith("+"):
        return _parse_boundary(label[:-1]), math.inf, False
    # 单个数字：视作上界
    return 0.0, _parse_boundary(label), False


def load_price_table(price_file: Optional[str] = None) -> Dict[str, list]:
    """
    加载价格表，带 mtime 缓存。

    参数:
        price_file: 价格表路径，默认 base/model_price.yaml。

    返回:
        dict: model_name -> 档位列表，每项包含 context/input/cache_input/output。
    """
    path = price_file or _DEFAULT_PRICE_FILE
    mtime = os.path.getmtime(path)
    cached = _PRICE_CACHE.get(path)
    if cached and cached[0] == mtime:
        return cached[1]

    import yaml

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"价格表格式不合法，顶层应为 model -> 档位列表: {path}")

    table: Dict[str, list] = {}
    for model_name, tiers in raw.items():
        if not isinstance(tiers, list):
            raise ValueError(f"价格表中 {model_name} 的值应为档位列表")
        parsed = []
        for tier in tiers:
            label = tier.get("context", "default")
            lo, hi, is_default = parse_context_label(label)
            parsed.append({
                "context": str(label),
                "lower": lo,
                "upper": hi,
                "is_default": is_default,
                "input": float(tier.get("input") or 0.0),
                "cache_input": float(tier.get("cache_input") or 0.0),
                "cache_write": float(tier.get("cache_write") or 0.0),
                "output": float(tier.get("output") or 0.0),
            })
        table[str(model_name)] = parsed

    _PRICE_CACHE[path] = (mtime, table)
    return table


def _lookup_model(model_name: str, table: Dict[str, list]) -> Optional[str]:
    """
    在价格表中查找模型，先精确匹配，再尝试大小写归一与前缀/包含匹配。

    多个名称匹配时使用最长的模型标识。

    参数:
        model_name: 配置中的模型名，可能带服务商前缀或后缀。
        table: 价格表。

    返回:
        str | None: 命中的价格表 key，未命中返回 None。
    """
    if model_name in table:
        return model_name
    lowered = {k.lower(): k for k in table}
    if model_name.lower() in lowered:
        return lowered[model_name.lower()]
    # Match provider prefixes and model version suffixes.
    name = model_name.lower()
    candidates = [key for key in table if key.lower() in name or name in key.lower()]
    if not candidates:
        return None
    return max(candidates, key=lambda k: len(k))


def resolve_price_tier(model_name: str,
                       reference_tokens: float,
                       table: Optional[Dict[str, list]] = None) -> Optional[dict]:
    """
    根据参考上下文长度选择价格档位。

    参数:
        model_name: 模型名。
        reference_tokens: 参考上下文 token 数（通常是单次请求的最大 prompt_tokens）。
        table: 价格表，缺省时加载默认价格表。

    返回:
        dict | None: 命中的档位；模型不在价格表中时返回 None。
    """
    table = table if table is not None else load_price_table()
    key = _lookup_model(model_name, table)
    if key is None:
        return None

    tiers = table[key]
    ref = float(reference_tokens or 0)
    for tier in tiers:
        if not tier["is_default"] and tier["lower"] <= ref < tier["upper"]:
            return tier
    for tier in tiers:
        if tier["is_default"]:
            return tier
    # 只有区间档且都没命中（例如 ref 超过最后一档上界）时，用最后一档兜底
    return tiers[-1] if tiers else None


def _round(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def compute_cost(model_name: str,
                 total_usage: Optional[Dict[str, Any]],
                 reference_tokens: Optional[float] = None,
                 price_file: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    根据累计 usage 计算单个样本的费用。

    参数:
        model_name: 模型名。
        total_usage: agent 累计的 usage 字典（init_total_usage 的结构）。
        reference_tokens: 选择价格档位用的参考上下文长度，
            为 None 时退化为 total_usage["prompt_tokens"]。
        price_file: 价格表路径，缺省用 base/model_price.yaml。

    返回:
        dict | None: 费用明细；模型不在价格表中或 usage 为空时返回 None。
    """
    if not total_usage:
        return None

    table = load_price_table(price_file)
    prompt_tokens = int(total_usage.get("prompt_tokens") or 0)
    completion_tokens = int(total_usage.get("completion_tokens") or 0)
    details = total_usage.get("prompt_tokens_details") or {}
    cached_tokens = int(details.get("cached_tokens") or 0)
    cache_write_tokens = int(details.get("cache_creation_input_tokens") or 0)
    # 缓存命中/写入数不应超过 prompt 总量，避免脏数据算出负的未缓存 token
    cached_tokens = min(max(cached_tokens, 0), prompt_tokens)
    cache_write_tokens = min(max(cache_write_tokens, 0), prompt_tokens - cached_tokens)
    uncached_tokens = max(prompt_tokens - cached_tokens - cache_write_tokens, 0)

    ref = float(reference_tokens) if reference_tokens else float(prompt_tokens)
    tier = resolve_price_tier(model_name, ref, table)
    if tier is None:
        return None

    # 价格表未配置 cache_write 时，缓存写入 token 退回按普通 input 计价
    cache_write_price = tier["cache_write"] if tier["cache_write"] > 0 else tier["input"]

    input_cost = uncached_tokens / PRICE_UNIT_TOKENS * tier["input"]
    cache_cost = cached_tokens / PRICE_UNIT_TOKENS * tier["cache_input"]
    cache_write_cost = cache_write_tokens / PRICE_UNIT_TOKENS * cache_write_price
    output_cost = completion_tokens / PRICE_UNIT_TOKENS * tier["output"]
    total_cost = input_cost + cache_cost + cache_write_cost + output_cost

    return {
        "model": model_name,
        "price_tier": tier["context"],
        "reference_context_tokens": int(ref),
        "currency": "USD",
        "price_unit": f"per {PRICE_UNIT_TOKENS} tokens",
        "prices": {
            "input": tier["input"],
            "cache_input": tier["cache_input"],
            "cache_write": cache_write_price,
            "output": tier["output"],
        },
        # input = 既未命中缓存、也非缓存写入的 prompt token；
        # cache_input = 缓存命中的 prompt token；cache_write = 缓存写入的 prompt token
        "tokens": {
            "input": uncached_tokens,
            "cache_input": cached_tokens,
            "cache_write": cache_write_tokens,
            "output": completion_tokens,
            "total": uncached_tokens + cached_tokens + cache_write_tokens + completion_tokens,
        },
        "cost": {
            "input": _round(input_cost),
            "cache_input": _round(cache_cost),
            "cache_write": _round(cache_write_cost),
            "output": _round(output_cost),
            "total": _round(total_cost),
        },
    }


def extract_peak_prompt_tokens(ctx_statuses: Iterable[Any]) -> int:
    """
    从多轮 ctx_status 中取单次请求的最大 prompt_token，作为档位参考上下文。

    参数:
        ctx_statuses: 可迭代的 ctx_status 字典集合（可为 None 或缺少字段）。

    返回:
        int: 最大 prompt_token，取不到时为 0。
    """
    peak = 0
    for status in ctx_statuses:
        if not isinstance(status, dict):
            continue
        value = status.get("prompt_token") or status.get("prompt_tokens") or 0
        try:
            peak = max(peak, int(value))
        except (TypeError, ValueError):
            continue
    return peak


def summarize_costs(samples: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """
    汇总多个样本的费用明细。

    参数:
        samples: 每项为 {"status": "success"|"failed", "cost": compute_cost 的返回值}。

    返回:
        dict: 包含样本数、token 合计、费用合计，以及 success/failed 的分组统计。
    """

    def _empty() -> Dict[str, Any]:
        return {
            "num_samples": 0,
            "tokens": {"input": 0, "cache_input": 0, "cache_write": 0, "output": 0, "total": 0},
            "cost": {"input": 0.0, "cache_input": 0.0, "cache_write": 0.0, "output": 0.0, "total": 0.0},
        }

    def _add(bucket: Dict[str, Any], cost_info: Optional[Dict[str, Any]]) -> None:
        bucket["num_samples"] += 1
        if not cost_info:
            return
        # total 单独累加，其余分项按 key 对齐；旧版轨迹没有 cache_write 时按 0 处理
        for key in ("input", "cache_input", "cache_write", "output"):
            bucket["tokens"][key] += cost_info["tokens"].get(key, 0)
            bucket["cost"][key] += cost_info["cost"].get(key, 0.0)
        bucket["tokens"]["total"] += cost_info["tokens"].get("total", 0)
        bucket["cost"]["total"] += cost_info["cost"].get("total", 0.0)

    overall = _empty()
    by_status = {"success": _empty(), "failed": _empty(), "unpriced": _empty()}

    for sample in samples:
        cost_info = sample.get("cost")
        status = sample.get("status", "success")
        if status not in ("success", "failed"):
            status = "success"
        # 模型不在价格表里的样本单独计数，否则总样本数会对不上
        bucket_key = status if cost_info else "unpriced"
        _add(overall, cost_info)
        _add(by_status[bucket_key], cost_info)

    for bucket in [overall, *by_status.values()]:
        for key in bucket["cost"]:
            bucket["cost"][key] = _round(bucket["cost"][key])

    return {
        "currency": "USD",
        "price_unit": f"per {PRICE_UNIT_TOKENS} tokens",
        "num_samples": overall["num_samples"],
        "tokens": overall["tokens"],
        "cost": overall["cost"],
        "by_status": {
            "success": by_status["success"],
            "failed": by_status["failed"],
            "unpriced": by_status["unpriced"],
        },
    }


def dumps_cost(cost_info: Optional[Dict[str, Any]]) -> str:
    """费用明细的紧凑字符串形式，便于写日志。"""
    if not cost_info:
        return "cost=N/A"
    c = cost_info["cost"]
    t = cost_info["tokens"]
    return (f"cost=${c['total']:.6f} (input=${c['input']:.6f}/{t['input']}t, "
            f"cache_read=${c['cache_input']:.6f}/{t['cache_input']}t, "
            f"cache_write=${c.get('cache_write', 0.0):.6f}/{t.get('cache_write', 0)}t, "
            f"output=${c['output']:.6f}/{t['output']}t, tier={cost_info['price_tier']})")


def load_json(path: str) -> Dict[str, Any]:
    """读取 json 文件，供汇总脚本复用。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
