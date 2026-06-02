"""无人机选点测距系统 — GUI 启动器"""
import ctypes
import logging
import os
import sys

# 预加载系统 VC++ 运行时，防止 Anaconda/nvidia 库的版本冲突导致 Qt DLL 加载失败
ctypes.CDLL("vcruntime140.dll")
ctypes.CDLL("msvcp140.dll")
ctypes.CDLL("vcruntime140_1.dll")
ctypes.CDLL("msvcp140_1.dll")

_LOG_LEVEL = os.environ.get("DRONE_RANGING_LOG", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, _LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)

from src.gui import launch

if __name__ == "__main__":
    launch()
