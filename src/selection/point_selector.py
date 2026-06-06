import cv2
import numpy as np
from typing import Union, Optional, List

from src.utils.logger import get_logger

logger = get_logger(__name__)


class PointSelector:
    """图像/视频选点工具，基于OpenCV鼠标交互"""

    def __init__(self, window_name: str = "Image Selector", is_video: bool = False):
        self.window_name = window_name
        self.selected_point = None  # 存储选中的点 (x, y)
        self.temp_point = None  # 临时点（鼠标移动时）
        self.image = None  # 当前帧图像
        self.annotated_image = None  # 标注后的图像
        self.is_video = is_video  # 是否在视频模式下工作
        self.is_selecting = False  # 是否正在进行选点操作
        self.selected_points_history = []  # 存储历史选点（用于视频）

        # 绑定鼠标事件
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

    def _mouse_callback(self, event, x, y, flags, param):
        """鼠标回调函数"""
        if self.is_video and not self.is_selecting:
            # 在视频模式下，需要先进入选点模式
            return

        if event == cv2.EVENT_MOUSEMOVE:
            self.temp_point = (x, y)
            self._update_annotated_image()
        elif event == cv2.EVENT_LBUTTONDOWN:
            self.selected_point = (x, y)  # 左键选中点
            if self.is_video:
                self.selected_points_history.append(self.selected_point)
            self._update_annotated_image()
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.selected_point = None  # 右键清空选点
            if self.is_video and self.selected_points_history:
                self.selected_points_history.pop()
            self._update_annotated_image()

    def _update_annotated_image(self):
        """更新标注图像（显示选点和临时点）"""
        if self.image is None:
            return
        self.annotated_image = self.image.copy()

        # 在视频模式下，显示选点模式提示
        if self.is_video:
            cv2.putText(
                self.annotated_image,
                f"Video Mode - Press 'S' to select point, 'D' to disable selection",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

        # 绘制临时点（灰色）
        if self.temp_point and (self.is_selecting or not self.is_video):
            cv2.circle(self.annotated_image, self.temp_point, 5, (128, 128, 128), -1)

        # 绘制选中点（红色）
        if self.selected_point:
            cv2.circle(self.annotated_image, self.selected_point, 5, (0, 0, 255), -1)
            cv2.putText(
                self.annotated_image,
                f"Selected: {self.selected_point}",
                (10, 60 if self.is_video else 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        # 在视频模式下，绘制历史选点（蓝色）
        if self.is_video:
            for i, point in enumerate(self.selected_points_history):
                cv2.circle(self.annotated_image, point, 4, (255, 0, 0), -1)
                cv2.putText(
                    self.annotated_image,
                    f"Pt {i+1}: {point}",
                    (point[0] + 10, point[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                    1
                )

    def select_point(self, image: np.ndarray) -> Union[tuple[int, int], None]:
        """显示图像并等待选点，返回选中的坐标"""
        self.image = image
        self._update_annotated_image()

        while True:
            cv2.imshow(self.window_name, self.annotated_image)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):  # 退出
                cv2.destroyWindow(self.window_name)
                return None
            elif key == ord("s"):  # 确认选点
                cv2.destroyWindow(self.window_name)
                return self.selected_point

    def process_video_frame(self, frame: np.ndarray) -> np.ndarray:
        """处理视频帧，显示选点界面并返回标注后的帧"""
        self.image = frame
        self._update_annotated_image()
        return self.annotated_image

    def toggle_selection_mode(self):
        """切换选点模式"""
        self.is_selecting = not self.is_selecting
        if self.is_selecting:
            logger.info("event=selection_mode_entered")
        else:
            logger.info("event=selection_mode_exited")

    def get_selected_point(self) -> Optional[tuple[int, int]]:
        """获取当前选中的点"""
        return self.selected_point

    def get_all_selected_points(self) -> List[tuple[int, int]]:
        """获取所有选中的点（用于视频）"""
        return self.selected_points_history.copy()

    def clear_selected_points(self):
        """清除所有选中的点"""
        self.selected_point = None
        self.selected_points_history.clear()
        self._update_annotated_image()

    def display_window(self):
        """显示窗口（用于视频模式）"""
        if self.annotated_image is not None:
            cv2.imshow(self.window_name, self.annotated_image)