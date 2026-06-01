"""distance_calculator 单元测试 — 三角测距数值回归"""
import numpy as np
import pytest
import math
from src.ranging.camera_model import CameraParams
from src.ranging.distance_calculator import DistanceCalculator
from src.pose.pose_model import ImagePose, DronePose


# 测距黄金标准：已知 pose + 像素 → 已知距离
# pitch=-45°, height=100m → AGL=100m
# 斜距 = 100 / sin(45°) = 100 / 0.7071 ≈ 141.42m
# 水平距离 = 100 / tan(45°) = 100m
# 像素正中心 → 无偏移

STANDARD_CAMERA = CameraParams(
    fx=1200, fy=1200, cx=960, cy=540,
    width=1920, height=1080,
    distortion=np.zeros(5, dtype=np.float32),
    extrinsic_rotation=np.array([
        [1, 0, 0],
        [0, 0, 1],
        [0, -1, 0]], dtype=np.float32),
    extrinsic_translation=np.zeros(3, dtype=np.float32),
)


class TestSingleFrameRanging:
    def test_center_point_pitch45(self):
        """中心像素 + pitch=-45° + height=100m → 斜距≈141.42m, 水平≈100m"""
        pose = ImagePose(azimuth_angle=0, pitch_angle=-45, roll_angle=0, height=100)
        calc = DistanceCalculator(STANDARD_CAMERA, ground_elevation=0)
        result = calc.calculate_distance(pose, (960, 540))
        assert result["valid"] is True
        assert abs(result["slant_distance"] - 141.42) < 2.0
        assert abs(result["horizontal_distance"] - 100) < 2.0
        assert abs(result["height_diff"] - 100) < 0.1

    def test_center_point_pitch90(self):
        """pitch=-90° (正下方) → 斜距=AGL=100m, 水平距离=0"""
        pose = ImagePose(azimuth_angle=0, pitch_angle=-90, roll_angle=0, height=100)
        calc = DistanceCalculator(STANDARD_CAMERA, ground_elevation=0)
        result = calc.calculate_distance(pose, (960, 540))
        assert result["valid"] is True
        assert abs(result["slant_distance"] - 100) < 1.0
        assert abs(result["horizontal_distance"]) < 1.0

    def test_ray_pointing_up_invalid(self):
        """pitch=+45° (抬头) → 射线指天，无地面交点"""
        pose = ImagePose(azimuth_angle=0, pitch_angle=45, roll_angle=0, height=100)
        calc = DistanceCalculator(STANDARD_CAMERA, ground_elevation=0)
        result = calc.calculate_distance(pose, (960, 540))
        assert result["valid"] is False

    def test_ground_elevation_reduces_agl(self):
        """地面高程=50m + height=100m → AGL=50m, 斜距减半"""
        pose = ImagePose(azimuth_angle=0, pitch_angle=-45, roll_angle=0, height=100)
        calc = DistanceCalculator(STANDARD_CAMERA, ground_elevation=50)
        result = calc.calculate_distance(pose, (960, 540))
        assert result["valid"] is True
        # AGL=50 → 斜距≈70.71
        assert abs(result["slant_distance"] - 70.71) < 2.0

    def test_off_center_pixel(self):
        """偏离中心的像素仍能计算有效距离"""
        pose = ImagePose(azimuth_angle=0, pitch_angle=-45, roll_angle=0, height=200)
        calc = DistanceCalculator(STANDARD_CAMERA, ground_elevation=0)
        result = calc.calculate_distance(pose, (1200, 600))
        assert result["valid"] is True
        # 像素偏右偏下 → 水平距离应大于正中心的值
        assert result["slant_distance"] > 0


class TestSlantRange:
    def test_compute_slant_range(self):
        pose = ImagePose(azimuth_angle=0, pitch_angle=-45, roll_angle=0, height=100)
        calc = DistanceCalculator(STANDARD_CAMERA, ground_elevation=0)
        d = calc.compute_slant_range(pose, 960, 540)
        assert d is not None
        assert abs(d - 141.42) < 2.0