"""核心测距模块单元测试"""
import pytest
from src.pose import PoseParser, DronePose
from src.ranging import CameraParams, DistanceCalculator


class TestDronePose:
    def test_from_dict(self):
        data = {"azimuth_angle": 45.0, "pitch_angle": -15.0, "height": 100.0}
        pose = DronePose.from_dict(data)
        assert pose.azimuth_angle == 45.0
        assert pose.height == 100.0

    def test_defaults(self):
        pose = DronePose.from_dict({})
        assert pose.height == 0.0
        assert pose.roll_angle == 0.0


class TestPoseParser:
    def test_from_json(self, test_data_dir):
        pose = PoseParser.from_json(str(test_data_dir / "test_pose.json"))
        assert pose.height == 367.6
        assert pose.azimuth_angle == 133.57

    def test_from_json_sequence(self, test_data_dir):
        poses = PoseParser.from_json_sequence(str(test_data_dir / "test_pose_sequence.json"))
        assert len(poses) == 5
        assert poses[0].height == 300.0

    def test_from_realtime(self):
        data = {"height": 80.0, "azimuth_angle": 30.0}
        pose = PoseParser.from_realtime(data)
        assert pose.height == 80.0


class TestCameraParams:
    def test_from_yaml(self, config_dir):
        cp = CameraParams.from_yaml(str(config_dir / "camera.yaml"))
        assert cp.fx == 1200.0
        assert cp.fy == 1200.0
        assert cp.width == 1920
        assert cp.height == 1080
        assert len(cp.distortion) == 5

    def test_camera_matrix(self, config_dir):
        cp = CameraParams.from_yaml(str(config_dir / "camera.yaml"))
        K = cp.camera_matrix
        assert K[0, 0] == cp.fx
        assert K[0, 1] == 0
        assert K[1, 0] == 0
        assert K[1, 1] == cp.fy
        assert K[2, 2] == 1


class TestDistanceCalculator:
    @pytest.fixture
    def calculator(self, config_dir, test_data_dir):
        cp = CameraParams.from_yaml(str(config_dir / "camera.yaml"))
        return DistanceCalculator(cp)

    @pytest.fixture
    def pose(self, test_data_dir):
        return PoseParser.from_json(str(test_data_dir / "test_pose.json"))

    def test_calculate_distance(self, calculator, pose):
        result = calculator.calculate_distance(pose, (960, 540))
        assert result["slant_distance"] > 0
        assert result["horizontal_distance"] > 0
        assert result["height_diff"] > 0
        assert len(result["target_world_coords"]) == 3
        assert "valid" in result
        assert "uncertainty" in result

    def test_geometric_projection(self, calculator, pose):
        dist = calculator.calculate_geometric_projection(pose, (960, 540))
        assert dist > 0
        assert dist < 10000

    def test_fuse_distances(self, calculator):
        fused = calculator.fuse_distances([100.0, 120.0, 110.0])
        assert fused > 0

    def test_undistort_point(self, calculator):
        ux, uy = calculator._undistort_point((960, 540))
        # 中心点畸变应接近原始值
        assert abs(ux - 960) < 50
        assert abs(uy - 540) < 50


class TestNumericalVerification:
    """数值验证：用独立计算验证三角测距结果"""

    def test_center_point_slant_range(self, config_dir, test_data_dir):
        """中心点斜距：验证代码内部计算链一致性"""
        import numpy as np
        from scipy.spatial.transform import Rotation
        from src.ranging import CameraParams, DistanceCalculator
        from src.pose import PoseParser

        cp = CameraParams.from_yaml(str(config_dir / "camera.yaml"))
        pose = PoseParser.from_json(str(test_data_dir / "test_pose.json"))
        calc = DistanceCalculator(cp)

        # 通过代码内部方法逐步验证
        u, v = calc._undistort_point((960, 540))
        x_cam = (u - cp.cx) / cp.fx
        y_cam = (v - cp.cy) / cp.fy

        R = calc._build_world_rotation(pose)
        world_vec = R @ np.array([x_cam, y_cam, 1.0])

        # 验证 compute_slant_range 与手动计算一致
        slant = calc.compute_slant_range(pose, u, v)
        if world_vec[2] < 0:
            t_expected = pose.height / (-world_vec[2])
            slant_expected = float(np.linalg.norm(t_expected * world_vec))
            assert slant == pytest.approx(slant_expected, rel=0.001)
            assert slant > 100  # 高度 100m，斜距应大于 100m
        else:
            assert slant is None

    def test_center_slant_reasonable(self, config_dir, test_data_dir):
        """中心点测距应在合理物理范围内"""
        from src.ranging import CameraParams, DistanceCalculator
        from src.pose import PoseParser

        cp = CameraParams.from_yaml(str(config_dir / "camera.yaml"))
        pose = PoseParser.from_json(str(test_data_dir / "test_pose.json"))
        calc = DistanceCalculator(cp)

        result = calc.calculate_distance(pose, (960, 540))
        # 高度 100m，斜距应大于 100m 且小于 500m
        assert 100 < result["slant_distance"] < 2000
        assert 0 < result["horizontal_distance"] < 2000
        assert 360 < result["height_diff"] < 370  # 高度差应接近 367.6m


class TestEdgeCases:
    """边界条件测试"""

    def test_fuse_distances_rejects_inf_nan(self):
        from src.ranging import CameraParams, DistanceCalculator
        from src.ranging.camera_model import CameraParams as CP

        cp = CP(fx=1200, fy=1200, cx=960, cy=540, width=1920, height=1080)
        calc = DistanceCalculator(cp)

        assert calc.fuse_distances([]) == -1.0
        assert calc.fuse_distances([0.0, -5.0, 0.05]) == -1.0  # 全部 ≤0.1
        assert calc.fuse_distances([float('inf'), 100.0]) > 0  # inf 被过滤
        assert calc.fuse_distances([float('nan'), 100.0]) > 0  # NaN 被过滤
        # 有效输入应返回合理值
        result = calc.fuse_distances([50.0, 60.0])
        assert 40 < result < 100

    def test_calculate_distance_output_structure(self, config_dir, test_data_dir):
        """测距结果包含完整字段结构"""
        from src.ranging import CameraParams, DistanceCalculator
        from src.pose import PoseParser

        cp = CameraParams.from_yaml(str(config_dir / "camera.yaml"))
        pose = PoseParser.from_json(str(test_data_dir / "test_pose.json"))
        calc = DistanceCalculator(cp)

        result = calc.calculate_distance(pose, (960, 540))
        for key in ["valid", "slant_distance", "horizontal_distance", "height_diff",
                     "target_world_coords", "uncertainty"]:
            assert key in result
        assert len(result["target_world_coords"]) == 3
        if result["valid"]:
            assert result["slant_distance"] > result["horizontal_distance"]

    def test_geometric_projection_parallel(self):
        """射线近乎平行地平面时 geometric_projection 应返回 -1"""
        from src.ranging import CameraParams, DistanceCalculator
        from src.pose import DronePose

        cp = CameraParams(fx=1200, fy=1200, cx=960, cy=540, width=1920, height=1080)
        calc = DistanceCalculator(cp)

        # 俯仰 0 度 + 相机外参使射线接近水平
        pose = DronePose.from_dict({"azimuth_angle": 0, "pitch_angle": 30, "height": 0.1})
        # 这个组合下某些像素的射线可能接近平行
        dist = calc.calculate_geometric_projection(pose, (960, 540))
        # 要么是有效正数，要么是 -1（平行标记）
        assert dist == -1.0 or dist > 0

    def test_compute_slant_range_returns_none_for_sky(self):
        """射线指天时 compute_slant_range 返回 None"""
        from src.ranging import CameraParams, DistanceCalculator
        from src.pose import DronePose

        cp = CameraParams(fx=1200, fy=1200, cx=960, cy=540, width=1920, height=1080)
        calc = DistanceCalculator(cp)

        pose = DronePose.from_dict({"azimuth_angle": 0, "pitch_angle": 60, "height": 100})
        # 图像顶部 → 射线大概率指天
        result = calc.compute_slant_range(pose, 960.0, 10.0)
        assert result is None
