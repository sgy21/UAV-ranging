"""FOV/GSD/覆盖计算 — A7 实时显示依据。

GSD (Ground Sample Distance) = 米/像素
FOV (Field of View) = 镜头视场角
"""
import math


SENSOR_WIDTH_MM_DEFAULT = 6.17  # 1/1.7" 英寸传感器


def compute_fov(fx: float, image_width: int, image_height: int,
                sensor_width_mm: float = SENSOR_WIDTH_MM_DEFAULT) -> tuple[float, float]:
    """计算 (FOV_h_deg, FOV_v_deg)。

    针孔模型: FOV = 2 * atan(dim / (2 * fx))  其中 dim 是像素数。
    物理意义: 1 像素 = 1 / fx 弧度, 半个视场占 W/2 像素。
    """
    if fx <= 0 or image_width <= 0 or image_height <= 0:
        return (0.0, 0.0)
    fov_h = 2.0 * math.degrees(math.atan(image_width / (2.0 * fx)))
    fov_v = 2.0 * math.degrees(math.atan(image_height / (2.0 * fx)))
    return (round(fov_h, 2), round(fov_v, 2))


def compute_gsd(altitude_agl: float, fx: float, image_width: int,
                sensor_width_mm: float = SENSOR_WIDTH_MM_DEFAULT) -> float:
    """计算地面采样距离 (m/px)。

    GSD = altitude_agl / fx * (sensor_width_mm / image_width)
    物理含义: 1 像素在地面投影多少米。

    注: sensor_width_mm 出现在分子, image_width 在分母, mm/px 抵消, 实际单位是 m/px。
    """
    if altitude_agl <= 0 or fx <= 0 or image_width <= 0:
        return 0.0
    return round(altitude_agl * sensor_width_mm / (fx * image_width), 4)


def compute_coverage(fov_h_deg: float, fov_v_deg: float,
                     altitude_agl: float) -> tuple[float, float]:
    """地面覆盖 (width_m, height_m) 在 altitude_agl 高度上。

    width = 2 * altitude_agl * tan(fov_h / 2)
    """
    if altitude_agl <= 0 or fov_h_deg <= 0 or fov_v_deg <= 0:
        return (0.0, 0.0)
    w = 2.0 * altitude_agl * math.tan(math.radians(fov_h_deg / 2.0))
    h = 2.0 * altitude_agl * math.tan(math.radians(fov_v_deg / 2.0))
    return (round(w, 2), round(h, 2))
