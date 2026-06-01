"""camera_model 单元测试 — 内参矩阵、畸变校正、射线投射"""
import numpy as np
import pytest
from src.ranging.camera_model import CameraParams


class TestCameraParamsCreation:
    def test_default_camera(self):
        cam = CameraParams(fx=1000, fy=1000, cx=500, cy=300, width=1000, height=600)
        assert cam.fx == 1000
        assert cam.fy == 1000
        assert cam.cx == 500
        assert cam.cy == 300
        assert cam.width == 1000
        assert cam.height == 600

    def test_camera_matrix(self):
        cam = CameraParams(fx=1200, fy=1200, cx=960, cy=540, width=1920, height=1080)
        K = cam.camera_matrix
        assert K.shape == (3, 3)
        assert K[0, 0] == 1200
        assert K[1, 1] == 1200
        assert K[0, 2] == 960
        assert K[1, 2] == 540
        assert K[2, 2] == 1

    def test_default_distortion_is_zeros(self):
        cam = CameraParams(fx=100, fy=100, cx=50, cy=50, width=100, height=100)
        np.testing.assert_array_equal(cam.distortion, np.zeros(5))

    def test_default_extrinsic_rotation_is_identity(self):
        cam = CameraParams(fx=100, fy=100, cx=50, cy=50, width=100, height=100)
        np.testing.assert_array_equal(cam.extrinsic_rotation, np.eye(3))


class TestScaleTo:
    def test_same_resolution_returns_self(self):
        cam = CameraParams(fx=1200, fy=1200, cx=960, cy=540, width=1920, height=1080)
        scaled = cam.scale_to(1920, 1080)
        assert scaled is cam

    def test_scale_half_resolution(self):
        cam = CameraParams(fx=1200, fy=1200, cx=960, cy=540, width=1920, height=1080)
        scaled = cam.scale_to(960, 540)
        assert scaled.fx == 600
        assert scaled.fy == 600
        assert scaled.cx == 480
        assert scaled.cy == 270
        assert scaled.width == 960
        assert scaled.height == 540

    def test_scale_preserves_distortion(self):
        cam = CameraParams(fx=1200, fy=1200, cx=960, cy=540, width=1920, height=1080,
                           distortion=np.array([0.1, -0.05, 0, 0, 0], dtype=np.float32))
        scaled = cam.scale_to(960, 540)
        np.testing.assert_array_equal(scaled.distortion, cam.distortion)


class TestWithZoom:
    def test_zoom_1_returns_self(self):
        cam = CameraParams(fx=1200, fy=1200, cx=960, cy=540, width=1920, height=1080)
        zoomed = cam.with_zoom(1.0)
        assert zoomed is cam

    def test_zoom_2x_doubles_focal_length(self):
        cam = CameraParams(fx=1200, fy=1200, cx=960, cy=540, width=1920, height=1080)
        zoomed = cam.with_zoom(2.0)
        assert zoomed.fx == 2400
        assert zoomed.fy == 2400
        assert zoomed.cx == 960  # 主点不变
        assert zoomed.cy == 540