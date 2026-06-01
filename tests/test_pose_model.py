"""pose_model 单元测试 — DronePose/ImagePose 构造与 from_dict"""
import pytest
from src.pose.pose_model import ImagePose, DronePose


class TestImagePose:
    def test_creation(self):
        pose = ImagePose(azimuth_angle=10, pitch_angle=-45, roll_angle=0, height=200)
        assert pose.azimuth_angle == 10
        assert pose.pitch_angle == -45
        assert pose.roll_angle == 0
        assert pose.height == 200

    def test_from_dict_full(self):
        data = {"azimuth_angle": 15, "pitch_angle": -30, "roll_angle": 5, "height": 150}
        pose = ImagePose.from_dict(data)
        assert pose.azimuth_angle == 15
        assert pose.pitch_angle == -30
        assert pose.roll_angle == 5
        assert pose.height == 150

    def test_from_dict_missing_keys_defaults_zero(self):
        data = {"pitch_angle": -45}
        pose = ImagePose.from_dict(data)
        assert pose.azimuth_angle == 0
        assert pose.pitch_angle == -45
        assert pose.roll_angle == 0
        assert pose.height == 0


class TestDronePose:
    def test_creation(self):
        pose = DronePose(azimuth_angle=10, pitch_angle=-45, roll_angle=0,
                         x_offset=2, y_offset=-3, azimuth_rate=1.5,
                         pitch_rate=0.5, roll_rate=0.1, height=200)
        assert pose.x_offset == 2
        assert pose.y_offset == -3
        assert pose.azimuth_rate == 1.5
        assert pose.pitch_rate == 0.5
        assert pose.roll_rate == 0.1
        assert pose.height == 200

    def test_from_dict_full(self):
        data = {"azimuth_angle": 15, "pitch_angle": -30, "roll_angle": 5,
                "x_offset": 3, "y_offset": -5, "azimuth_rate": 2.0,
                "pitch_rate": 1.0, "roll_rate": 0.3, "height": 150}
        pose = DronePose.from_dict(data)
        assert pose.x_offset == 3
        assert pose.azimuth_rate == 2.0
        assert pose.height == 150

    def test_from_dict_missing_defaults_zero(self):
        data = {"pitch_angle": -45, "height": 100}
        pose = DronePose.from_dict(data)
        assert pose.x_offset == 0
        assert pose.azimuth_rate == 0