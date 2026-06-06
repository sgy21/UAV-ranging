"""统一日志基础设施。

- configure_logging()  一次性配置 root logger（stderr + 按天轮转文件），幂等。
- get_logger(name)     统一入口，等价于 logging.getLogger(name)。
- log_event(...)       结构化事件：event=... k1=v1 k2=v2，便于事后 grep/统计。
- bind_context(**kv)   contextvars 绑定，自动附加到当前线程所有后续日志。
                       适合 worker 线程标记 frame_idx / point_id 等关联字段。
"""
from __future__ import annotations

import logging
import os
import sys
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import Any

_LOG_FORMAT_STDERR = "%(asctime)s [%(levelname)-5s] %(name)s: %(message)s"
_LOG_FORMAT_FILE = "%(asctime)s.%(msecs)03d [%(levelname)-5s] %(name)s:%(lineno)d %(message)s%(ctx)s"
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
_DEFAULT_LOG_DIR = "logs"
_DEFAULT_LEVEL = "INFO"
_NOISY_LOGGERS = ("PIL", "urllib3", "onnxruntime", "matplotlib")

_CONTEXT: ContextVar[dict] = ContextVar("drone_log_context", default={})
_CONFIGURED = False


class _ContextFilter(logging.Filter):
    """把 contextvars 中的字段序列化成字符串，挂到 record.ctx。"""

    def filter(self, record: logging.LogRecord) -> bool:
        ctx = _CONTEXT.get()
        record.ctx = (" " + " ".join(f"{k}={v}" for k, v in ctx.items())) if ctx else ""
        return True


def configure_logging(
    log_dir: str | os.PathLike | None = None,
    level: str | int | None = None,
    file_basename: str = "app",
) -> logging.Logger:
    """配置 root logger。多次调用幂等（重置 handler 后重建）。

    Args:
        log_dir: 日志目录；None 时用环境变量 DRONE_RANGING_LOG_DIR 或 'logs'。
        level: 日志级别；None 时用环境变量 DRONE_RANGING_LOG 或 'INFO'。
        file_basename: 日志文件名前缀；最终文件 logs/YYYY-MM-DD_app.log。
    """
    global _CONFIGURED

    level_str = (level if level is not None
                 else os.environ.get("DRONE_RANGING_LOG", _DEFAULT_LEVEL)).upper()
    if isinstance(level_str, str):
        lvl = getattr(logging, level_str, logging.INFO)
    else:
        lvl = level_str

    log_dir_path = Path(log_dir or os.environ.get("DRONE_RANGING_LOG_DIR", _DEFAULT_LOG_DIR))
    log_dir_path.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # 根 logger 取 DEBUG，由 handler 过滤
    for h in list(root.handlers):
        root.removeHandler(h)

    ctx_filter = _ContextFilter()

    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(lvl)
    sh.setFormatter(logging.Formatter(_LOG_FORMAT_STDERR, datefmt=_LOG_DATEFMT))
    sh.addFilter(ctx_filter)
    root.addHandler(sh)

    today = datetime.now().strftime("%Y-%m-%d")
    fh = logging.FileHandler(
        log_dir_path / f"{today}_{file_basename}.log", encoding="utf-8"
    )
    fh.setLevel(logging.DEBUG)  # 文件始终收 DEBUG，stderr 取用户设定
    fh.setFormatter(logging.Formatter(_LOG_FORMAT_FILE, datefmt=_LOG_DATEFMT))
    fh.addFilter(ctx_filter)
    root.addHandler(fh)

    for noisy in _NOISY_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True
    root.info("logging_configured level=%s dir=%s", level_str, log_dir_path)
    return root


def is_configured() -> bool:
    return _CONFIGURED


def get_logger(name: str) -> logging.Logger:
    """统一入口。等价于 logging.getLogger(name)。"""
    return logging.getLogger(name)


def log_event(
    logger: logging.Logger,
    level: int,
    event: str,
    **fields: Any,
) -> None:
    """结构化事件日志。

    log_event(logger, logging.INFO, "result_calculated",
              point_id="p3", slant=42.31, sigma_total=0.87)

    输出: event=result_calculated point_id=p3 slant=42.310 sigma_total=0.870
    """
    parts = [f"event={event}"]
    for k, v in fields.items():
        if v is None:
            parts.append(f"{k}=null")
        elif isinstance(v, float):
            parts.append(f"{k}={v:.3f}")
        elif isinstance(v, tuple):
            parts.append(f"{k}=({','.join(f'{x:.3f}' if isinstance(x, float) else str(x) for x in v)})")
        else:
            parts.append(f"{k}={v}")
    logger.log(level, " ".join(parts))


def bind_context(**fields: Any) -> None:
    """绑定字段到当前 context。线程内所有后续日志自动附加这些字段。

    worker 线程启动时调用 bind_context(worker="osd", frame_start=0)，
    每条日志就会带 worker=osd frame_start=0。
    """
    ctx = dict(_CONTEXT.get())
    for k, v in fields.items():
        if v is not None:
            ctx[k] = v
    _CONTEXT.set(ctx)


def clear_context() -> None:
    _CONTEXT.set({})
