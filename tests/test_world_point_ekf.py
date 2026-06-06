"""WorldPointEKF 单元测试 — 合成 3D 点 + 已知轨迹重建验证。"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from src.tracking.world_point_ekf import WorldPointEKF
from src.ranging.camera_model import CameraParams
from src.ranging.triangulator import MultiViewTriangulator
from src.pose.pose_model import DronePose


def _make_camera_params():
    return CameraParams(
        fx=800.0, fy=800.0, cx=960.0, cy=540.0,
        width=1920, height=1080,
        distortion=np.zeros(5),
        extrinsic_rotation=np.eye(3),
        extrinsic_translation=np.zeros(3),
    )


class TestWorldPointEKF:
    """合成数据端到端测试 — 使用真实 MultiViewTriangulator.build_projection_matrix。"""

    def test_ekf_converges_with_good_init(self):
        """良好初始化 + 无明显相机运动时 EKF 漂移在合理范围内。"""
        cam = _make_camera_params()
        tri = MultiViewTriangulator(cam, ground_elevation=0.0)
        X_true = np.array([0.0, 500.0, 0.0], dtype=np.float64)

        pose0 = DronePose(
            azimuth_angle=0.0, pitch_angle=-30.0, roll_angle=0.0,
            x_offset=0.0, y_offset=0.0,
            azimuth_rate=0.0, pitch_rate=0.0, roll_rate=0.0,
            height=300.0,
        )
        X_init = X_true + np.array([3.0, -5.0, 1.0])
        ekf = WorldPointEKF(cam, X_init, initial_uncertainty_xyz=5.0,
                            process_noise_v=0.01)

        errors = []
        for i in range(5):
            pose = DronePose(
                azimuth_angle=i * 2.0, pitch_angle=-30.0 + i * 3, roll_angle=0.0,
                x_offset=0.0, y_offset=0.0,
                azimuth_rate=0.0, pitch_rate=0.0, roll_rate=0.0,
                height=300.0 - i * 5,
            )
            P = tri.build_projection_matrix(pose)
            Xh = np.append(X_true, 1.0)
            proj = P @ Xh
            uv_true = (float(proj[0] / proj[2]), float(proj[1] / proj[2]))

            ekf.predict(1.0 / 30.0)
            ekf.update(uv_true, pose, P, pixel_noise=0.5)

            X_est = ekf.get_3d_position()
            err = float(np.linalg.norm(X_est - X_true))
            errors.append(err)

        # 无强基线时深度不可观测，允许慢漂
        assert errors[-1] < 20.0, (
            f"Final error {errors[-1]:.2f}m, errors: {[f'{e:.2f}' for e in errors]}"
        )

    def test_ekf_improves_with_moving_camera(self):
        """移动相机提供几何多样性时 EKF 应改善估计。"""
        cam = _make_camera_params()
        tri = MultiViewTriangulator(cam, ground_elevation=0.0)
        X_true = np.array([0.0, 400.0, 0.0], dtype=np.float64)

        X_init = X_true + np.array([10.0, -10.0, 2.0])
        ekf = WorldPointEKF(cam, X_init, initial_uncertainty_xyz=10.0,
                            process_noise_v=0.01)

        err_before = float(np.linalg.norm(ekf.get_3d_position() - X_true))

        # 帧 1: pitch=-30°, 高度300
        pose1 = DronePose(
            azimuth_angle=0.0, pitch_angle=-30.0, roll_angle=0.0,
            x_offset=0.0, y_offset=0.0,
            azimuth_rate=0.0, pitch_rate=0.0, roll_rate=0.0,
            height=300.0,
        )
        P1 = tri.build_projection_matrix(pose1)
        proj1 = P1 @ np.append(X_true, 1.0)
        uv1 = (float(proj1[0] / proj1[2]), float(proj1[1] / proj1[2]))
        ekf.predict(1.0 / 30.0)
        ekf.update(uv1, pose1, P1, pixel_noise=0.5)

        # 帧 2: pitch=-20°, 高度280 (相机有明显位移)
        pose2 = DronePose(
            azimuth_angle=8.0, pitch_angle=-20.0, roll_angle=0.0,
            x_offset=0.0, y_offset=0.0,
            azimuth_rate=0.0, pitch_rate=0.0, roll_rate=0.0,
            height=280.0,
        )
        P2 = tri.build_projection_matrix(pose2)
        proj2 = P2 @ np.append(X_true, 1.0)
        uv2 = (float(proj2[0] / proj2[2]), float(proj2[1] / proj2[2]))
        ekf.predict(1.0 / 30.0)
        ekf.update(uv2, pose2, P2, pixel_noise=0.5)

        # 帧 3: pitch=-15°, 高度260
        pose3 = DronePose(
            azimuth_angle=16.0, pitch_angle=-15.0, roll_angle=0.0,
            x_offset=0.0, y_offset=0.0,
            azimuth_rate=0.0, pitch_rate=0.0, roll_rate=0.0,
            height=260.0,
        )
        P3 = tri.build_projection_matrix(pose3)
        proj3 = P3 @ np.append(X_true, 1.0)
        uv3 = (float(proj3[0] / proj3[2]), float(proj3[1] / proj3[2]))
        ekf.predict(1.0 / 30.0)
        ekf.update(uv3, pose3, P3, pixel_noise=0.5)

        err_after = float(np.linalg.norm(ekf.get_3d_position() - X_true))
        assert err_after < err_before, (
            f"EKF should improve: {err_before:.2f} → {err_after:.2f}"
        )

    def test_ekf_stale_after_10_predict_only(self):
        """连续 10 帧仅预测后标记 is_stale。"""
        cam = _make_camera_params()
        X_init = np.array([0.0, 400.0, 0.0], dtype=np.float64)
        ekf = WorldPointEKF(cam, X_init, initial_uncertainty_xyz=20.0)
        for _ in range(10):
            ekf.predict_only(1.0 / 30.0)
        assert ekf.is_stale

    def test_covariance_shrinks_with_observations(self):
        """多次观测后 3D 位置协方差应减小。"""
        cam = _make_camera_params()
        tri = MultiViewTriangulator(cam, ground_elevation=0.0)
        X_true = np.array([0.0, 300.0, 0.0], dtype=np.float64)

        pose0 = DronePose(
            azimuth_angle=0.0, pitch_angle=-45.0, roll_angle=0.0,
            x_offset=0.0, y_offset=0.0,
            azimuth_rate=0.0, pitch_rate=0.0, roll_rate=0.0,
            height=300.0,
        )
        P0 = tri.build_projection_matrix(pose0)
        Xh0 = np.append(X_true, 1.0)
        proj0 = P0 @ Xh0
        uv0 = (float(proj0[0] / proj0[2]), float(proj0[1] / proj0[2]))
        result0 = tri.solve_single_frame(pose0, uv0)
        X_init = result0["world_coords"]  # v4: 已为绝对世界坐标
        ekf = WorldPointEKF(cam, X_init, initial_uncertainty_xyz=15.0)
        trace_before = float(np.trace(ekf.get_3d_covariance()))

        for i in range(5):
            pose = DronePose(
                azimuth_angle=i * 3.0, pitch_angle=-45.0 + i * 3, roll_angle=0.0,
                x_offset=0.0, y_offset=0.0,
                azimuth_rate=0.0, pitch_rate=0.0, roll_rate=0.0,
                height=300.0 - i * 10,
            )
            P = tri.build_projection_matrix(pose)
            Xh = np.append(X_true, 1.0)
            proj = P @ Xh
            uv = (float(proj[0] / proj[2]), float(proj[1] / proj[2]))
            ekf.predict(1.0 / 30.0)
            ekf.update(uv, pose, P, pixel_noise=0.2)

        trace_after = float(np.trace(ekf.get_3d_covariance()))
        assert trace_after < trace_before * 0.7, (
            f"Covariance trace not shrinking: {trace_before:.1f} → {trace_after:.1f}"
        )
