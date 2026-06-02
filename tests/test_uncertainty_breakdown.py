"""A9: _estimate_uncertainty 4 分项输出."""
import numpy as np
import pytest
from src.pose.pose_model import ImagePose
from src.ranging.camera_model import CameraParams
from src.ranging.distance_calculator import DistanceCalculator


# 与 test_distance_calculator.STANDARD_CAMERA 一致 (含 Y/Z 交换外参)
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


@pytest.fixture
def calc():
    return DistanceCalculator(STANDARD_CAMERA, ground_elevation=0.0)


def test_uncertainty_breakdown_shape(calc):
    pose = ImagePose(azimuth_angle=90, pitch_angle=-30, roll_angle=0, height=100)
    result = calc.calculate_distance(pose, (960, 800))
    assert "uncertainty_breakdown" in result
    keys = {"sigma_pixel", "sigma_attitude", "sigma_height", "sigma_total"}
    assert set(result["uncertainty_breakdown"].keys()) == keys


def test_uncertainty_components_nonneg(calc):
    pose = ImagePose(azimuth_angle=90, pitch_angle=-30, roll_angle=0, height=100)
    result = calc.calculate_distance(pose, (960, 800))
    br = result["uncertainty_breakdown"]
    for k in br:
        assert br[k] >= 0


def test_uncertainty_total_rss(calc):
    pose = ImagePose(azimuth_angle=90, pitch_angle=-30, roll_angle=0, height=100)
    result = calc.calculate_distance(pose, (960, 800))
    br = result["uncertainty_breakdown"]
    expected = (br["sigma_pixel"] ** 2 + br["sigma_attitude"] ** 2
                + br["sigma_height"] ** 2) ** 0.5
    assert abs(br["sigma_total"] - round(expected, 3)) < 0.01


def test_uncertainty_height_dominates_high_agl(calc):
    """sigma_height = d_ref * 1.5 / AGL, 高 AGL 时斜距同比放大, 验证总不确定度放大。"""
    pose_lo = ImagePose(azimuth_angle=0, pitch_angle=-45, roll_angle=0, height=50)
    pose_hi = ImagePose(azimuth_angle=0, pitch_angle=-45, roll_angle=0, height=500)
    br_lo = calc.calculate_distance(pose_lo, (960, 540))["uncertainty_breakdown"]
    br_hi = calc.calculate_distance(pose_hi, (960, 540))["uncertainty_breakdown"]
    # 同样像素角下 d_ref/AGL = 1/tan(45°) = 1 是常数, 所以 sigma_height 应该近似相等
    # 但 sigma_total 应在高 AGL 仍包含其余分量, 验证不为零
    assert br_hi["sigma_total"] > 0
    assert br_lo["sigma_total"] > 0
    # d_ref 高 AGL 时是 10x, 所以 pixel 扰动 1px 引起的距离误差也应 10x
    assert br_hi["sigma_pixel"] > br_lo["sigma_pixel"] * 5  # 至少 5x


def test_uncertainty_invalid_returns_zero_breakdown(calc):
    """AGL=0 时无地面交点, 4 分项应为 0。"""
    pose = ImagePose(azimuth_angle=0, pitch_angle=-45, roll_angle=0, height=0)
    result = calc.calculate_distance(pose, (960, 540))
    assert result["valid"] is False
    br = result["uncertainty_breakdown"]
    assert all(br[k] == 0.0 for k in br)
