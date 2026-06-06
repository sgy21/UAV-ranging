"""日志系统单元测试 — 配置、格式化、上下文、事件结构化。"""
import logging
from pathlib import Path

import pytest

from src.utils.logger import (
    configure_logging,
    get_logger,
    log_event,
    bind_context,
    clear_context,
    is_configured,
)


@pytest.fixture
def tmp_log_dir(tmp_path):
    """pytest 原生 tmp_path — Windows 下 FileHandler 句柄释放更可靠"""
    d = tmp_path / "logs"
    d.mkdir()
    yield d


@pytest.fixture(autouse=True)
def reset_logger():
    """每次测试重置 root logger 和 context — 避免 configure_logging 幂等性干扰断言。"""
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.setLevel(logging.WARNING)
    clear_context()
    import src.utils.logger as lm
    lm._CONFIGURED = False
    yield
    # 关键: 关闭所有 handler 并 shutdown, 让 Windows 释放文件句柄
    for h in list(logging.getLogger().handlers):
        try:
            h.close()
        except Exception:
            pass
        logging.getLogger().removeHandler(h)
    logging.shutdown()
    clear_context()


def test_configure_creates_stderr_and_file_handlers(tmp_log_dir, capsys):
    configure_logging(log_dir=tmp_log_dir, level="INFO")
    root = logging.getLogger()
    types = [type(h).__name__ for h in root.handlers]
    assert "StreamHandler" in types
    assert "FileHandler" in types
    log_file = next(tmp_log_dir.glob("*_app.log"))
    assert log_file.exists()
    assert is_configured() is True


def test_configure_is_idempotent(tmp_log_dir):
    configure_logging(log_dir=tmp_log_dir, level="INFO")
    n_first = len(logging.getLogger().handlers)
    configure_logging(log_dir=tmp_log_dir, level="INFO")
    n_second = len(logging.getLogger().handlers)
    assert n_first == n_second, "二次 configure 不应叠加 handler"


def test_log_event_formats_event_kv(tmp_log_dir):
    configure_logging(log_dir=tmp_log_dir, level="INFO")
    log = get_logger("test.format")
    log_event(log, logging.INFO, "evt", point="p1", slant=42.123, sigma=0.876)
    log_file = next(tmp_log_dir.glob("*_app.log"))
    content = log_file.read_text(encoding="utf-8")
    assert "event=evt" in content
    assert "point=p1" in content
    assert "slant=42.123" in content
    assert "sigma=0.876" in content


def test_log_event_handles_null_and_tuple(tmp_log_dir):
    configure_logging(log_dir=tmp_log_dir, level="INFO")
    log = get_logger("test.null")
    log_event(log, logging.WARNING, "evt", missing=None, coords=(1.5, 2.5, 3.0))
    log_file = next(tmp_log_dir.glob("*_app.log"))
    content = log_file.read_text(encoding="utf-8")
    assert "missing=null" in content
    assert "coords=(1.500,2.500,3.000)" in content


def test_bind_context_attached_in_file_log(tmp_log_dir):
    configure_logging(log_dir=tmp_log_dir, level="INFO")
    log = get_logger("test.ctx")
    bind_context(worker="osd", frame_idx=42)
    log.info("hello")
    log_file = next(tmp_log_dir.glob("*_app.log"))
    content = log_file.read_text(encoding="utf-8")
    assert "worker=osd" in content
    assert "frame_idx=42" in content


def test_clear_context_removes_fields(tmp_log_dir):
    configure_logging(log_dir=tmp_log_dir, level="INFO")
    log = get_logger("test.clr")
    bind_context(worker="osd")
    log.info("first")
    clear_context()
    log.info("second")
    log_file = next(tmp_log_dir.glob("*_app.log"))
    content = log_file.read_text(encoding="utf-8")
    first_line, second_line = [ln for ln in content.splitlines() if "first" in ln or "second" in ln]
    assert "worker=osd" in first_line
    assert "worker=osd" not in second_line


def test_get_logger_returns_named_logger():
    log = get_logger("foo.bar")
    assert log.name == "foo.bar"
    assert isinstance(log, logging.Logger)


def test_noisy_loggers_silenced(tmp_log_dir):
    configure_logging(log_dir=tmp_log_dir, level="INFO")
    assert logging.getLogger("PIL").level == logging.WARNING
    assert logging.getLogger("onnxruntime").level == logging.WARNING
    assert logging.getLogger("urllib3").level == logging.WARNING
