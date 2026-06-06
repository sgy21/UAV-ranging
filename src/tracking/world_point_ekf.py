"""WorldPointEKF — 3D 目标世界坐标扩展卡尔曼滤波器。

将目标的世界坐标 [X,Y,Z] + 速度 [Vx,Vy,Vz] 作为 6D 状态量，
每帧像素观测通过投影映射参与状态更新。
替代原有的 1D 距离 Kalman 滤波。

观测方程: h(x) = π(P(pose) · [X,Y,Z,1]^T) → (u, v) 像素坐标
"""
import logging
import numpy as np
from typing import Optional, Tuple
from src.pose.pose_model import DronePose
from src.ranging.camera_model import CameraParams
from src.utils.logger import get_logger, log_event

logger = get_logger(__name__)


class WorldPointEKF:
    """3D 目标状态扩展卡尔曼滤波器。

    State: [X, Y, Z, Vx, Vy, Vz] (ENU world coordinates)
    观测: pixel (u, v) on image plane
    """

    def __init__(
        self,
        camera_params: CameraParams,
        initial_world_xyz: np.ndarray,
        initial_uncertainty_xyz: float = 20.0,
        process_noise_v: float = 0.05,
    ):
        """初始化 EKF。

        Args:
            camera_params: 相机标定参数
            initial_world_xyz: 初始 3D 世界坐标 [X, Y, Z]
            initial_uncertainty_xyz: 初始位置不确定度 (m)，用于 P 对角线
            process_noise_v: 过程噪声速度方差 (m²/s²)
        """
        self.camera_params = camera_params
        self.K = camera_params.camera_matrix.astype(np.float64)

        # 状态: [X, Y, Z, Vx, Vy, Vz]
        self.x = np.zeros(6, dtype=np.float64)
        self.x[:3] = initial_world_xyz.astype(np.float64)

        # 协方差
        self.P = np.eye(6, dtype=np.float64)
        s_xyz = initial_uncertainty_xyz ** 2
        s_vel = (process_noise_v * 10.0) ** 2
        np.fill_diagonal(self.P[:3, :3], s_xyz)
        np.fill_diagonal(self.P[3:, 3:], s_vel)

        self._process_noise_v = process_noise_v
        self._last_dt: Optional[float] = None
        self._stale_count: int = 0
        self.is_stale: bool = False

    # ── 状态转移 ────────────────────────────────────────

    def predict(self, dt: float) -> np.ndarray:
        """恒速模型预测一步。"""
        self._last_dt = dt
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt

        dt2 = dt * dt
        q = self._process_noise_v * np.array([
            [dt2 * dt / 3.0, 0.0, 0.0, dt2 / 2.0, 0.0, 0.0],
            [0.0, dt2 * dt / 3.0, 0.0, 0.0, dt2 / 2.0, 0.0],
            [0.0, 0.0, dt2 * dt / 3.0, 0.0, 0.0, dt2 / 2.0],
            [dt2 / 2.0, 0.0, 0.0, dt, 0.0, 0.0],
            [0.0, dt2 / 2.0, 0.0, 0.0, dt, 0.0],
            [0.0, 0.0, dt2 / 2.0, 0.0, 0.0, dt],
        ], dtype=np.float64)

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + q
        return self.x.copy()

    # ── 观测模型 ────────────────────────────────────────

    def _project(self, X: np.ndarray, P_proj: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """投影 3D 世界点到像素平面。返回 (uv, Jac_2x3)。

        Args:
            X: 3D 世界坐标
            P_proj: 3×4 投影矩阵

        Returns:
            (uv 2D pixel, J 2×3 Jacobian ∂uv/∂X)
        """
        Xh = np.append(X, 1.0)
        proj = P_proj @ Xh
        z = float(proj[2])
        if abs(z) < 1e-10:
            z = 1e-10
        inv_z = 1.0 / z
        u = float(proj[0] * inv_z)
        v = float(proj[1] * inv_z)

        J_2x3 = np.array([
            [(P_proj[0, 0] - u * P_proj[2, 0]) * inv_z,
             (P_proj[0, 1] - u * P_proj[2, 1]) * inv_z,
             (P_proj[0, 2] - u * P_proj[2, 2]) * inv_z],
            [(P_proj[1, 0] - v * P_proj[2, 0]) * inv_z,
             (P_proj[1, 1] - v * P_proj[2, 1]) * inv_z,
             (P_proj[1, 2] - v * P_proj[2, 2]) * inv_z],
        ], dtype=np.float64)

        return np.array([u, v], dtype=np.float64), J_2x3

    # ── EKF 更新 ────────────────────────────────────────

    def update(
        self,
        pixel_uv: Tuple[float, float],
        pose: DronePose,
        projection_matrix: np.ndarray,
        pixel_noise: Optional[float] = None,
        pose_cov: Optional[np.ndarray] = None,
    ) -> dict:
        """用像素观测更新 3D 状态。

        Args:
            pixel_uv: 观测像素 (u, v)
            pose: 当前帧 DronePose
            projection_matrix: 3×4 投影矩阵 P = K [R|t]
            pixel_noise: 像素观测噪声 (px²)，默认 1.0
            pose_cov: 姿态不确定度协方差 (来自 RTS 平滑)

        Returns:
            dict with innovation, innovation_cov, state, covariance
        """
        X_pred = self.x.copy()
        uv_pred, J_23 = self._project(X_pred[:3], projection_matrix)

        # 观测 Jacobian H: 2×6
        H = np.zeros((2, 6), dtype=np.float64)
        H[:, :3] = J_23

        # 观测噪声 R: 2×2
        sigma_pix = max(0.1, pixel_noise if pixel_noise is not None else 1.0)
        R = np.eye(2, dtype=np.float64) * sigma_pix * sigma_pix

        # 若提供 pose_cov，将角度不确定度投影到像素空间
        if pose_cov is not None:
            R += self._pose_cov_to_pixel_noise(pose, projection_matrix, pose_cov)

        # EKF update
        innovation = np.array([float(pixel_uv[0] - uv_pred[0]),
                                float(pixel_uv[1] - uv_pred[1])], dtype=np.float64)

        S = H @ self.P @ H.T + R
        S_inv = np.linalg.inv(S)
        K = self.P @ H.T @ S_inv

        self.x = self.x + K @ innovation
        I6 = np.eye(6, dtype=np.float64)
        self.P = (I6 - K @ H) @ self.P

        # 对称化（数值稳定）
        self.P = 0.5 * (self.P + self.P.T)

        self._stale_count = 0
        self.is_stale = False

        return {
            "innovation": (float(innovation[0]), float(innovation[1])),
            "innovation_norm": float(np.linalg.norm(innovation)),
            "innovation_cov": S.tolist(),
            "state": self.x.copy(),
            "covariance": self.P.copy(),
        }

    def predict_only(self, dt: float) -> np.ndarray:
        """仅预测（无观测更新时使用）。连续调用累加 stale_count。"""
        self._stale_count += 1
        if self._stale_count >= 10:
            self.is_stale = True
        return self.predict(dt)

    # ── 辅助方法 ────────────────────────────────────────

    def _pose_cov_to_pixel_noise(
        self, pose: DronePose, P_proj: np.ndarray, pose_cov: np.ndarray
    ) -> np.ndarray:
        """将姿态不确定度 (pitch/roll 方差) 投影到像素观测噪声。

        R_pixel_extra = J_proj @ diag(σ²_pitch, σ²_roll) @ J_proj^T
        """
        sigma_pitch = float(np.sqrt(max(0.0, pose_cov[0])))
        sigma_roll = float(np.sqrt(max(0.0, pose_cov[1])))
        if sigma_pitch < 1e-8 and sigma_roll < 1e-8:
            return np.zeros((2, 2), dtype=np.float64)

        X_pred = self.x[:3]
        uv_pred, J_23 = self._project(X_pred, P_proj)

        pitch_rad = np.radians(sigma_pitch)
        roll_rad = np.radians(sigma_roll)

        delta_uv_pitch = np.array([pitch_rad * self.camera_params.fx,
                                    pitch_rad * self.camera_params.fy])
        delta_uv_roll = np.array([roll_rad * self.camera_params.fx,
                                   roll_rad * self.camera_params.fy])

        R_extra = np.outer(delta_uv_pitch, delta_uv_pitch) + \
                  np.outer(delta_uv_roll, delta_uv_roll)
        return R_extra

    def project(self, projection_matrix: np.ndarray) -> Tuple[float, float]:
        """将当前估计的 3D 位置投影到像素平面。"""
        uv, _ = self._project(self.x[:3], projection_matrix)
        return (float(uv[0]), float(uv[1]))

    def get_3d_position(self) -> np.ndarray:
        """返回当前 3D 世界坐标估计。"""
        return self.x[:3].copy()

    def get_3d_covariance(self) -> np.ndarray:
        """返回 3D 位置协方差矩阵 (3×3)。"""
        return self.P[:3, :3].copy()

    def get_slant_distance(self, camera_center: np.ndarray) -> float:
        """计算当前估计的 3D 点到相机中心的斜距。"""
        return float(np.linalg.norm(self.x[:3] - camera_center))
