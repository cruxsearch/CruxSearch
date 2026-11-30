import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, get_args, get_origin, Union, List
import inspect
import re
import types
from typing import Any, Literal, Union, get_args, get_origin

from base.exception_type import InsufficientBalanceError

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    """统一的工具调用结果。"""

    name: str
    ok: bool
    data: Any = None
    error: Optional[str] = None
    latency: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


def _is_error_string(s: Any) -> bool:
    """判断字符串是否符合工具内部异常返回的错误特征。

    工具在 except 块中返回的错误字符串统一以 "Failed to" 开头，
    或以 "[" 开头并含 "Error]"（如 "[PythonCodeInterpreter Error]"），
    正常业务文本不会命中此特征。

    参数:
        s: 待判断的值。

    返回:
        bool: True 表示是错误字符串。
    """
    s = str(s)
    if not isinstance(s, str):
        return False
    return s.startswith("Failed to") or (s.startswith("[") and "Error]" in s)


def _detect_failure_dict(d: dict) -> Optional[str]:
    """检测 dict 是否表示调用失败，失败时返回错误描述，成功/无法判断时返回 None。

    覆盖 dict 的两种失败格式：
    1. 含非空 "error" 键（如 image_crop / upload_image / download_image）；
    2. 某个字符串值符合错误特征但不含 error 键
       （如 web_fetch_and_summary 的 summary、find_image_in_page 的 reason）。

    参数:
        d: 待检测的 dict。

    返回:
        Optional[str]: 失败时返回错误描述字符串，成功时返回 None。
    """
    # 优先检测显式 error 键，命中即返回
    err = d.get("error")
    if err:
        return str(err)
    # 退化场景：某个字符串值本身符合错误特征（如 summary 字段）
    for v in d.values():
        if _is_error_string(v):
            return str(v)
    return None


def _detect_failure(data: Any) -> Optional[str]:
    """检测工具返回的 data 是否表示调用失败，失败时返回错误描述，成功/无法判断时返回 None。

    覆盖工具内部 catch 异常后的 4 种返回格式：
    1. dict 含非空 "error" 键（如 image_crop / upload_image / download_image）；
    2. dict 某个字符串值符合错误特征但不含 error 键
       （如 web_fetch_and_summary 的 summary、find_image_in_page 的 reason）；
    3. list 中存在符合错误特征的字符串元素，或元素为 dict 且其内部命中失败特征
       （如 web_search / image_to_image_web_search，以及 web_fetch_and_summary
       返回 list[dict] 时某个元素的 summary 为错误字符串）；
    4. str 本身符合错误特征（如 python_code_interpreter）。

    参数:
        data: 工具返回的原始数据。

    返回:
        Optional[str]: 失败时返回错误描述字符串，成功时返回 None。
    """
    if isinstance(data, dict):
        # dict 复用统一的 dict 检测逻辑，保证单一真相源
        return _detect_failure_dict(data)
    elif isinstance(data, str):
        if _is_error_string(data):
            return data
    elif isinstance(data, list):
        for item in data:
            # list 元素既可能是 str 也可能是 dict，分别走对应检测
            if isinstance(item, dict):
                failure = _detect_failure_dict(item)
                if failure:
                    return failure
            elif _is_error_string(item):
                return str(item)
    return None


@dataclass
class ToolSpec:
    """工具定义。"""

    name: str
    description: str
    func: Callable[..., Any]
    timeout: float = 30.0
    enabled: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


def tool(name: str = None, description: str = "", timeout: float = 30.0, **metadata):
    """标记插件方法的装饰器，只存储元数据，不改变函数行为。"""

    def decorator(func):
        func._tool_meta = {
            "name": name,
            "description": description,
            "timeout": timeout,
            "metadata": metadata,
        }
        return func

    return decorator


class ToolRegistry:
    """工具管理器：负责注册工具、导出 OpenAI tool schema、执行工具。"""

    def __init__(self):
        # 保存工具名到工具定义的映射
        self._tools: Dict[str, ToolSpec] = {}

    def register(
            self,
            name: Optional[str] = None,
            description: str = "",
            timeout: float = 30.0,
            enabled: bool = True,
            **metadata: Any,
    ):
        """注册工具的装饰器。"""

        def decorator(func: Callable[..., Any]):
            # 如果没有手动指定工具名，则默认使用函数名
            tool_name = name or func.__name__

            # OpenAI function name 建议只使用字母、数字、下划线
            if not tool_name.replace("_", "").isalnum():
                raise ValueError(f"工具名不合法: {tool_name}")

            # 防止重复注册
            if tool_name in self._tools:
                raise ValueError(f"工具已存在: {tool_name}")

            # 优先使用用户传入的 description，其次使用函数 docstring
            tool_description = description or inspect.getdoc(func) or ""

            self._tools[tool_name] = ToolSpec(
                name=tool_name,
                description=tool_description,
                func=func,
                timeout=timeout,
                enabled=enabled,
                metadata=metadata,
            )

            return func

        return decorator

    def list_tools(
            self,
            api: str = "chat_completions",
            strict: bool = True,
            include_disabled: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        导出 OpenAI function calling 的 tools 输入格式。

        参数：
        - api="responses"：返回 Responses API 格式
        - api="chat_completions"：返回 Chat Completions API 格式
        - strict=True：启用严格 JSON Schema
        - include_disabled=False：默认不导出已禁用工具
        """

        tools = []

        for spec in self._tools.values():
            # 默认跳过禁用的工具
            if not include_disabled and not spec.enabled:
                continue

            # 从 Python 函数签名自动生成 JSON Schema
            parameters_schema = self._build_parameters_schema(spec.func, strict=strict)

            if api == "responses":
                # Responses API 的 function tool 是扁平结构
                tool_schema = {
                    "type": "function",
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": parameters_schema,
                    "strict": strict,
                }

            elif api == "chat_completions":
                # Chat Completions API 的 function tool 是嵌套在 function 字段里
                tool_schema = {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": parameters_schema,
                        "strict": strict,
                    },
                }

            else:
                raise ValueError(
                    "api 只能是 'responses' 或 'chat_completions'"
                )

            tools.append(tool_schema)

        return tools

    def register_function(self, func: Callable[..., Any]):
        """注册单个带 @tool 装饰器的独立函数。"""

        meta = getattr(func, "_tool_meta", None)
        if meta is None:
            raise ValueError(f"函数 {func.__name__} 未使用 @tool 装饰器")

        tool_name = meta["name"] or func.__name__
        tool_description = meta["description"] or inspect.getdoc(func) or ""

        if tool_name in self._tools:
            raise ValueError(f"工具已存在: {tool_name}")

        self._tools[tool_name] = ToolSpec(
            name=tool_name,
            description=tool_description,
            func=func,
            timeout=meta["timeout"],
            enabled=True,
            metadata=meta["metadata"],
        )

    def register_plugin(self, plugin_instance):
        """扫描插件实例上带 @tool 标记的方法，批量注册。"""

        for attr_name in dir(plugin_instance):
            method = getattr(plugin_instance, attr_name, None)
            if method is None or not callable(method):
                continue
            meta = getattr(method, "_tool_meta", None)
            if meta is None:
                continue

            tool_name = meta["name"] or attr_name
            tool_description = meta["description"] or inspect.getdoc(method) or ""

            if tool_name in self._tools:
                raise ValueError(f"工具已存在: {tool_name}")

            self._tools[tool_name] = ToolSpec(
                name=tool_name,
                description=tool_description,
                func=method,
                timeout=meta["timeout"],
                enabled=True,
                metadata=meta["metadata"],
            )

    async def call(self, name: str, arguments: Dict[str, Any],
                   max_timeout_retries: int = 2) -> ToolResult:
        """根据工具名和参数调用工具，对超时异常自动重试。

        :param name: 工具名
        :param arguments: 工具参数
        :param max_timeout_retries: 超时最大重试次数（不含首次调用），默认2次
        """

        start_time = time.time()
        spec = self._tools[name]

        if not spec.enabled:
            return ToolResult(
                name=name,
                ok=False,
                error=f"工具已禁用: {name}",
                data=f"工具已禁用: {name}",
                latency=time.time() - start_time,
                metadata={"arguments": arguments},
            )

        last_timeout_exc: Optional[asyncio.TimeoutError] = None

        for attempt in range(1 + max_timeout_retries):
            try:
                if inspect.iscoroutinefunction(spec.func):
                    coro = spec.func(**arguments)
                else:
                    coro = asyncio.to_thread(spec.func, **arguments)

                data = await asyncio.wait_for(coro, timeout=spec.timeout*4)

                failure = _detect_failure(data)
                if failure:
                    logger.warning("工具 %s 返回值检测到失败标记: %s", name, failure[:200])
                    return ToolResult(
                        name=name,
                        ok=False,
                        error=failure,
                        data=data,
                        latency=time.time() - start_time,
                        metadata={"arguments": arguments},
                    )

                return ToolResult(
                    name=name,
                    ok=True,
                    data=data,
                    latency=time.time() - start_time,
                    metadata={"arguments": arguments},
                )

            except asyncio.TimeoutError as e:
                last_timeout_exc = e
                if attempt < max_timeout_retries:
                    logger.warning(
                        "工具 %s 超时 (attempt %d/%d, timeout=%.1fs)，正在重试...",
                        name, attempt + 1, 1 + max_timeout_retries, spec.timeout,
                    )
                else:
                    logger.error(
                        "工具 %s 超时重试耗尽 (attempts=%d, timeout=%.1fs)，arguments=%s",
                        name, 1 + max_timeout_retries, spec.timeout, arguments,
                    )

            except InsufficientBalanceError:
                raise
            except Exception as e:
                logger.error("工具 %s 调用异常: %s, arguments=%s", name, repr(e), arguments)
                return ToolResult(
                    name=name,
                    ok=False,
                    error=repr(e),
                    data=repr(e),
                    latency=time.time() - start_time,
                    metadata={"arguments": arguments},
                )

        return ToolResult(
            name=name,
            ok=False,
            error=repr(last_timeout_exc),
            data=repr(last_timeout_exc),
            latency=time.time() - start_time,
            metadata={"arguments": arguments},
        )

    def _build_parameters_schema(
            self,
            func: Callable[..., Any],
            strict: bool = True,
    ) -> Dict[str, Any]:
        """根据函数签名自动生成 JSON Schema。"""
        return to_openai_function(func,
                                  strict=strict)


def _schema(tp: Any) -> dict:
    """将 Python 类型注解转为 JSON Schema。"""
    if tp in (inspect._empty, Any):
        return {"type": "string"}

    origin, args = get_origin(tp), get_args(tp)

    # Optional[T] / Union[T, None] / T | None
    if origin in (Union, types.UnionType):
        schemas = [_schema(a) for a in args if a is not type(None)]
        nullable = any(a is type(None) for a in args)

        if len(schemas) == 1:
            s = dict(schemas[0])
            if nullable and "type" in s:
                s["type"] = [s["type"], "null"] if isinstance(s["type"], str) else [*s["type"], "null"]
            return s

        return {"anyOf": schemas}

    # Literal["a", "b"] -> enum
    if origin is Literal:
        values = list(args)
        return {
            "type": "string",
            "enum": values,
        }

    # list[T]
    if origin is list:
        return {
            "type": "array",
            "items": _schema(args[0] if args else Any),
        }

    # dict[str, T]
    if origin is dict:
        return {
            "type": "object",
            "additionalProperties": _schema(args[1] if len(args) > 1 else Any),
        }

    return {
        str: {"type": "string"},
        int: {"type": "integer"},
        float: {"type": "number"},
        bool: {"type": "boolean"},
        list: {"type": "array"},
        dict: {"type": "object"},
    }.get(tp, {"type": "string"})


def _doc_params(doc: str) -> dict[str, str]:
    """解析 Google / NumPy / reStructuredText 风格参数说明。"""
    result = {}
    lines = inspect.cleandoc(doc or "").splitlines()

    # reStructuredText: :param name: desc / :param type name: desc
    for line in lines:
        m = re.match(r":param(?:\s+\w+)?\s+(\w+)\s*:\s*(.+)", line.strip())
        if m:
            result[m.group(1)] = m.group(2)

    # Google: Args: name: desc / name (type): desc
    in_google = False
    for line in lines:
        s = line.strip()

        if s in {"Args:", "Arguments:", "Parameters:"}:
            in_google = True
            continue

        if in_google:
            m = re.match(r"^(\w+)(?:\s*\(.+?\))?\s*:\s*(.+)", s)
            if m:
                result[m.group(1)] = m.group(2)
            elif s.endswith(":") and not line.startswith((" ", "\t")):
                in_google = False

    # NumPy:
    # Parameters
    # ----------
    # x : int
    #     desc
    for i, line in enumerate(lines):
        if line.strip() == "Parameters" and i + 1 < len(lines) and set(lines[i + 1].strip()) == {"-"}:
            j = i + 2

            while j < len(lines):
                m = re.match(r"^(\w+)\s*:\s*.+", lines[j].strip())
                if not m:
                    j += 1
                    continue

                name = m.group(1)
                desc = []
                j += 1

                while j < len(lines) and (lines[j].startswith(" ") or lines[j].startswith("\t")):
                    if lines[j].strip():
                        desc.append(lines[j].strip())
                    j += 1

                if desc:
                    result[name] = " ".join(desc)

            break

    return result


def to_openai_function(func, *, strict: bool = True) -> dict:
    """将 Python 函数转为 Chat Completions API 的 function calling tool 格式。"""
    sig = inspect.signature(func)
    doc = inspect.getdoc(func) or ""
    param_docs = _doc_params(doc)

    properties = {}
    required = []

    for name, p in sig.parameters.items():
        if name in {"self", "cls"}:
            continue

        item = _schema(p.annotation)

        if name in param_docs:
            item["description"] = param_docs[name]

        properties[name] = item

        # strict=True 时建议所有字段都放入 required
        if strict or p.default is inspect._empty:
            required.append(name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }
