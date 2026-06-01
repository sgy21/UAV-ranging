"""A2: 像素/米单位一致性 — x_offset/y_offset 文档为像素, 须经内参 fx/fy 转为米。"""
import numpy as np
import pytest
from src.ranging.camera_model import CameraParams
from src.ranging.distance_calculator import DistanceCalculator
from src.pose.pose_model import ImagePose


STANDARD_CAMERA = CameraParams(
    fx=1000, fy=1000, cx=960, cy=540,
    width=1920, height=1080,
    distortion=np.zeros(5, dtype=np.float32),
    extrinsic_rotation=np.eye(3, dtype=np.float32),
    extrinsic_translation=np.zeros(3, dtype=np.float32),
)


class TestOffsetConsistency:
    def test_x_offset_pixels_converted_to_meters(self):
        """x_offset=200 px, fx=1000 → 0.2 m 横向偏移 (而非 200 m)。

        通过 _camera_center 验证 t 向量数值合理。
        """
        from src.ranging.triangulator import MultiViewTriangulator
        from src.pose.pose_model import DronePose

        pose = DronePose(azimuth_angle=0, pitch_angle=-45, roll_angle=0,
                         height=100, x_offset=200, y_offset=0,
                         azimuth_rate=0, pitch_rate=0, roll_rate=0)
        tri = MultiViewTriangulator(STANDARD_CAMERA)
        t = tri._camera_center(pose)
        # 200 px 横向偏移 / fx=1000 = 0.2 m, AGL=100
        assert abs(t[0]) < 0.5, f"|t[0]| = {abs(t[0])}, expected ~0.2 m (不是 200 m)"
        assert 99 < t[2] < 101, f"t[2] = {t[2]}, expected ~100 m AGL"

    def test_zero_offset_equals_legacy(self):
        """x_offset=y_offset=0 (无脱靶) → t 与 AGL 一致 (仅 z 分量)"""
        from src.ranging.triangulator import MultiViewTriangulator
        from src.pose.pose_model import DronePose

        pose = DronePose(azimuth_angle=0, pitch_angle=-90, roll_angle=0,
                         height=100, x_offset=0, y_offset=0,
                         azimuth_rate=0, pitch_rate=0, roll_rate=0)
        tri = MultiViewTriangulator(STANDARD_CAMERA)
        t = tri._camera_center(pose)
        # pitch=-90° + 零 offset → 相机中心在 (0, 0, 100)
        assert abs(t[2] - 100) < 0.5
