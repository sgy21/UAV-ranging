"""无人机选点测距系统 — GUI 启动器"""
import ctypes

# 预加载系统 VC++ 运行时，防止 Anaconda/nvidia 库的版本冲突导致 Qt DLL 加载失败
ctypes.CDLL("vcruntime140.dll")
ctypes.CDLL("msvcp140.dll")
ctypes.CDLL("vcruntime140_1.dll")
ctypes.CDLL("msvcp140_1.dll")

# 在 import 任何项目模块前先配置日志
from src.utils.logger import configure_logging
configure_logging()

from src.gui import launch

if __name__ == "__main__":
    launch()
