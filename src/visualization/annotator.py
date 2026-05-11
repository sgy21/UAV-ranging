import cv2
import numpy as np
from typing import List


class ImageAnnotator:
    """图像标注与测距信息叠加"""

    # 显示参数
    _FONT = cv2.FONT_HERSHEY_SIMPLEX
    _FONT_SCALE = 0.6
    _LINE_HEIGHT = 25
    _COLOR_PRIMARY = (0, 255, 0)      # 绿色
    _COLOR_HIGHLIGHT = (0, 0, 255)    # 红色
    _COLOR_SECONDARY = (0, 255, 255)  # 黄色
    _COLOR_BLUE = (255, 0, 0)         # 蓝色
    _COLOR_PURPLE = (255, 0, 255)     # 紫色
    _LINE_TYPE = 2
    _LINES_PER_POINT = 10             # 每个结果的显示行数

    # ---------- 标注绘制 ----------

    @classmethod
    def annotate_point(cls, image: np.ndarray, point: tuple[int, int],
                       result: dict) -> np.ndarray:
        """在图像上标注一个测距点"""
        annotated = image.copy()
        cv2.circle(annotated, point, 6, (0, 0, 255), -1)
        cv2.drawMarker(annotated, point, (255, 0, 0), cv2.MARKER_CROSS, 20, 2)

        slant = result.get('slant_distance', 0)
        text = f"{slant:.1f}m"
        (tw, th), _ = cv2.getTextSize(text, cls._FONT, 0.5, 1)
        cv2.rectangle(annotated,
                      (point[0] + 8, point[1] - th - 8),
                      (point[0] + tw + 16, point[1]),
                      (0, 0, 0), -1)
        cv2.putText(annotated, text, (point[0] + 12, point[1] - 8),
                    cls._FONT, 0.5, cls._COLOR_PRIMARY, 1)
        return annotated

    # ---------- 信息面板 ----------

    @classmethod
    def overlay_info_panel(cls, image: np.ndarray,
                           results: List[dict]) -> np.ndarray:
        """在图像左上角叠加可滚动的测距信息面板"""
        out = image.copy()
        h, w = out.shape[:2]

        x = 10
        max_visible = max(1, (h - 430) // (cls._LINES_PER_POINT * cls._LINE_HEIGHT))

        if len(results) <= max_visible:
            start = 0
        else:
            start = len(results) - max_visible

        # 滚动条
        if len(results) > max_visible:
            bar_h = 200
            bar_x, bar_y = 10, 30
            cv2.rectangle(out, (bar_x, bar_y), (bar_x + 6, bar_y + bar_h),
                          (80, 80, 80), -1)
            block_h = max(10, int(bar_h * max_visible / len(results)))
            block_y = bar_y + int(bar_h * start / len(results))
            cv2.rectangle(out, (bar_x, block_y), (bar_x + 6, block_y + block_h),
                          (180, 180, 180), -1)
            x = bar_x + 14

        base_y = 30
        for i, r in enumerate(results[start:], start + 1):
            row = i - start - 1
            y0 = base_y + row * cls._LINES_PER_POINT * cls._LINE_HEIGHT

            cls._put(out, f"point {i}:", (x, y0 + cls._LINE_HEIGHT),
                     cls._COLOR_HIGHLIGHT)
            cls._put(out, f"  pixel: {r['pixel_coords']}",
                     (x, y0 + 2 * cls._LINE_HEIGHT), cls._COLOR_PRIMARY)
            cls._put(out, f"  slant: {r['slant_distance']:.2f} m",
                     (x, y0 + 3 * cls._LINE_HEIGHT), cls._COLOR_PRIMARY)

            line = 4
            for key, color, label in [
                ('geometric_distance', cls._COLOR_SECONDARY, 'geometric'),
                ('motion_distance', cls._COLOR_BLUE, 'motion'),
                ('slam_distance', cls._COLOR_PURPLE, 'slam'),
                ('fused_distance', cls._COLOR_PRIMARY, 'fused'),
            ]:
                if key in r and r[key] > 0:
                    cls._put(out, f"  {label}: {r[key]:.2f} m",
                             (x, y0 + line * cls._LINE_HEIGHT), color)
                    line += 1

            cls._put(out, f"  horizontal: {r['horizontal_distance']:.2f} m",
                     (x, y0 + (line + 0) * cls._LINE_HEIGHT), cls._COLOR_PRIMARY)
            cls._put(out, f"  height_diff: {r['height_diff']:.2f} m",
                     (x, y0 + (line + 1) * cls._LINE_HEIGHT), cls._COLOR_PRIMARY)
            coords = [f"{c:.2f}" for c in r['target_world_coords']]
            cls._put(out, f"  world: ({', '.join(coords)})",
                     (x, y0 + (line + 2) * cls._LINE_HEIGHT), cls._COLOR_PRIMARY)

        return out

    @classmethod
    def _put(cls, img, text, pos, color, scale=None, thickness=None):
        cv2.putText(img, text, pos, cls._FONT,
                    scale or cls._FONT_SCALE, color,
                    thickness or cls._LINE_TYPE)

    # ---------- IO ----------

    @staticmethod
    def save_image(image: np.ndarray, path: str):
        cv2.imwrite(path, image)
