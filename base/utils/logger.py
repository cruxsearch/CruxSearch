import os
import json
import logging
import re
from datetime import datetime
from ast import literal_eval

logging.getLogger("anthropic._base_client").setLevel(logging.INFO)

# --------------------------
# 核心：自动把日志里的 dict/list 字符串变成美化 JSON
# --------------------------
def auto_format_json_msg(msg: str) -> str:
    try:
        # 匹配 { ... } 或 [ ... ] 结构
        pattern = r'(\{.*\}|\[.*\])'
        matches = list(re.finditer(pattern, msg, flags=re.DOTALL))

        # 倒序替换，避免位置错乱
        for match in reversed(matches):
            json_str = match.group(0)
            try:
                # 安全转成 dict/list
                data = literal_eval(json_str.strip())
                if isinstance(data, (dict, list)):
                    pretty_json = json.dumps(data, ensure_ascii=False, indent=2)
                    msg = msg[:match.start()] + pretty_json + msg[match.end():]
            except:
                continue
    except:
        pass
    return msg

# --------------------------
# 日志初始化函数（带目录+日期文件+双输出）
# --------------------------
class ColoredFormatter(logging.Formatter):
    _COLORS = {
        logging.DEBUG: "\033[90m",
        logging.INFO: "\033[32m",
        logging.WARNING: "\033[33m",
        logging.ERROR: "\033[31m",
        logging.CRITICAL: "\033[35m",
    }
    _RESET = "\033[0m"

    def format(self, record):
        color = self._COLORS.get(record.levelno, self._RESET)
        msg = super().format(record)
        return f"{color}{msg}{self._RESET}"

def init_logger(
    log_dir: str = "logs",
    log_file: str = None,
    console_level: int = logging.DEBUG,
    file_level: int = logging.DEBUG,
    logger_name: str | None = None,
):
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    if log_file is None:
        today = datetime.now().strftime("%Y-%m-%d")
        log_file = f"{today}.log"

    log_path = os.path.join(log_dir, log_file)

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(filename)s:%(lineno)d | %(message)s"
    )

    file_handler = logging.FileHandler(log_path, encoding="utf-8", mode="a")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(file_level)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(ColoredFormatter(formatter._fmt))
    console_handler.setLevel(console_level)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # 包装所有日志方法，自动格式化
    def wrap_log(func):
        def wrapped(msg, *args, **kwargs):
            kwargs.setdefault("stacklevel", 3)
            func(auto_format_json_msg(str(msg)), *args, **kwargs)
        return wrapped

    logger.debug = wrap_log(logger.debug)
    logger.info = wrap_log(logger.info)
    logger.warning = wrap_log(logger.warning)
    logger.error = wrap_log(logger.error)
    logger.critical = wrap_log(logger.critical)

    logging.getLogger("openai").setLevel(logging.ERROR)
    logging.getLogger("httpx").setLevel(logging.ERROR)
    logging.getLogger("httpcore").setLevel(logging.ERROR)
    logging.getLogger("httpcore2").setLevel(logging.ERROR)
    logging.getLogger("PIL").setLevel(logging.INFO)
    # 保留警告和错误，关闭 INFO/DEBUG 日志
    for logger_name in ("anthropic"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)


    return logger