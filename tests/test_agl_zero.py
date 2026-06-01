"""A4: AGL=0 静默零 — 必须显式返回 None, 不能假报有效距离。"""
import numpy as np
import pytest
from src.ranging.camera_model import CameraParams
from src.ranging.distance_calculator import DistanceCalculator
from src.pose.pose_model import ImagePose


STANDARD_CAMERA = CameraParams(
    fx=1200, fy=1200, cx=960, cy=540,
    width=1920, height=1080,
    distortion=np.zeros(5, dtype=np.float32),
    extrinsic_rotation=np.eye(3, dtype=np.float32),
    extrinsic_translation=np.zeros(3, dtype=np.float32),
)


class TestAGLZeroGuard:
    def test_agl_zero_returns_none(self):
        """height == ground → AGL=0 → compute_slant_range 必须 None, 不能返回 inf/0"""
        pose = ImagePose(azimuth_angle=0, pitch_angle=-45, roll_angle=0, height=0)
        calc = DistanceCalculator(STANDARD_CAMERA, ground_elevation=0)
        assert calc.compute_slant_range(pose, 960, 540) is None

    def test_agl_negative_returns_none(self):
        """height < ground → AGL<0 → None"""
        pose = ImagePose(azimuth_angle=0, pitch_angle=-45, roll_angle=0, height=-10)
        calc = DistanceCalculator(STANDARD_CAMERA, ground_elevation=0)
        assert calc.compute_slant_range(pose, 960, 540) is None

    def test_agl_zero_in_calculate_distance(self):
        """calculate_distance 在 AGL=0 时 valid=False"""
        pose = ImagePose(azimuth_angle=0, pitch_angle=-45, roll_angle=0, height=0)
        calc = DistanceCalculator(STANDARD_CAMERA, ground_elevation=0)
        result = calc.calculate_distance(pose, (960, 540))
        assert result["valid"] is False

    def test_uncertainty_documented_as_1sigma(self):
        """_estimate_uncertainty 文档语义: 1σ 估计, 95% 置信 ≈ ±2σ"""
        import inspect
        src = inspect.getsource(DistanceCalculator._estimate_uncertainty)
        assert "1σ" in src or "1 sigma" in src.lower() or "1-sigma" in src.lower()
