"""A3: DLT 矩阵归一化 + 共线检查 — 低基线退化为单帧三角化。"""
import numpy as np
import pytest
from src.ranging.camera_model import CameraParams
from src.ranging.triangulator import MultiViewTriangulator
from src.pose.pose_model import DronePose


STANDARD_CAMERA = CameraParams(
    fx=1200, fy=1200, cx=960, cy=540,
    width=1920, height=1080,
    distortion=np.zeros(5, dtype=np.float32),
    extrinsic_rotation=np.eye(3, dtype=np.float32),
    extrinsic_translation=np.zeros(3, dtype=np.float32),
)


def _make_pose(az=0, pitch=-45, roll=0, height=100, x=0, y=0):
    return DronePose(azimuth_angle=az, pitch_angle=pitch, roll_angle=roll,
                     height=height, x_offset=x, y_offset=y,
                     azimuth_rate=0, pitch_rate=0, roll_rate=0)


class TestLowBaselineFallback:
    def test_baseline_under_0_5m_falls_back_to_single_frame(self):
        """基线 < 0.5m → 退化为单帧三角化 (避免 DLT 病态)"""
        tri = MultiViewTriangulator(STANDARD_CAMERA)
        # 同一姿态的 2 帧 → 基线 0
        frames = [
            {"pixel": (960, 540), "pose": _make_pose(), "frame_idx": 0},
            {"pixel": (960, 540), "pose": _make_pose(), "frame_idx": 1},
        ]
        result = tri.solve(frames)
        assert result is not None
        assert result.get("is_single_frame") is True
        assert result["confidence"] < 0.5  # 单帧置信度低

    def test_normal_baseline_returns_multiview(self):
        """足够基线 → 多帧三角化 (is_single_frame 不存在)"""
        tri = MultiViewTriangulator(STANDARD_CAMERA)
        frames = [
            {"pixel": (960, 540), "pose": _make_pose(height=100, pitch=-45), "frame_idx": 0},
            {"pixel": (980, 560), "pose": _make_pose(height=105, pitch=-44), "frame_idx": 1},
            {"pixel": (1000, 580), "pose": _make_pose(height=110, pitch=-43), "frame_idx": 2},
        ]
        result = tri.solve(frames)
        assert result is not None
        assert "is_single_frame" not in result


class TestDLTNormalization:
    def test_solve_does_not_produce_nan_or_inf(self):
        """归一化后 SVD 不应产生 NaN/Inf, 距离合理"""
        tri = MultiViewTriangulator(STANDARD_CAMERA)
        frames = [
            {"pixel": (960, 540), "pose": _make_pose(height=100, pitch=-45), "frame_idx": 0},
            {"pixel": (970, 550), "pose": _make_pose(height=110, pitch=-44), "frame_idx": 1},
        ]
        result = tri.solve(frames)
        assert result is not None
        assert np.isfinite(result["slant_distance"])
        assert 0 < result["slant_distance"] < 1000
