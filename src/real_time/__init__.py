"""[Phase 2 预留] 实时检测+测距处理流水线

通过 DetectorProtocol 注入目标检测器（如 YOLO），实现检测→测距→可视化。
当前 Phase 1 使用 main.py 交互选点模式。
"""

from .main_processor import MainProcessor, DetectorProtocol

__all__ = ['MainProcessor', 'DetectorProtocol']
