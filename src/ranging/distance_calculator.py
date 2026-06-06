"""吊舱单目测距计算器

坐标系定义 (右手系, ENU):
  X — 东 (右)
  Y — 北 (前)
  Z — 天 (上)
  相机位于 (0, 0, agl), agl = 海拔高度 - 地面高程
  地面平面 Z = 0 即实际地面

姿态假设:
  假设无人机飞行时保持水平: R_world_drone = I
  输入的 az/pitch/roll 为吊舱云台相对于机体的姿态角 (R_gimbal)
  叠加固定坐标轴对齐外参 (R_mount) 后得到相机→世界旋转:
    R_world_camera = R_gimbal(az, pitch, roll) @ R_mount

角度定义:
  azimuth  — 绕机体 Z 轴, 0=前, 正=右偏
  pitch    — 绕机体 X 轴, 0=水平, 负=低头(下看)
  roll     — 绕机体 Y 轴, 0=水平, 正=右倾

旋转顺序 (ZXY 内旋): Rz(azimuth) @ Rx(pitch) @ Ry(roll)
"""

from src.pose.pose_model import ImagePose, DronePose
from src.ranging.camera_model import CameraParams
from src.distance.kalman_filter import KalmanFilter
from src.utils.logger import get_logger, log_event
from typing import List
import logging
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

logger = get_logger(__name__)


class DistanceCalculator:
    """基于吊舱云台角度和相机参数的测距计算器（假设无人机水平）"""

    def __init__(self, camera_params: CameraParams, ground_elevation: float = 0.0):
        self.camera_params = camera_params
        self.ground_elevation = ground_elevation
        self.kalman_filter = KalmanFilter()
        self.prev_frame = None
        self.prev_pose = None
        self.prev_features = None
        self.K = np.array([
            [camera_params.fx, 0, camera_params.cx],
            [0, camera_params.fy, camera_params.cy],
            [0, 0, 1]
        ], dtype=np.float32)

    def _agl(self, pose: ImagePose) -> float:
        """海拔高度 → 离地高度 (AGL)"""
        return pose.height - self.ground_elevation

    # ── 内部工具 ──────────────────────────────────────────

    def _undistort_point(self, point: tuple[int, int]) -> tuple[float, float]:
        pts = np.array([[point]], dtype=np.float32)
        u = cv2.undistortPoints(pts, self.K, self.camera_params.distortion, P=self.K)
        return float(u[0][0][0]), float(u[0][0][1])

    def _build_world_rotation(self, pose: ImagePose) -> np.ndarray:
        """R_world_camera = R_gimbal @ R_mount (假设 R_world_drone = I)"""
        R_gimbal = Rotation.from_euler(
            'ZXY',
            [pose.azimuth_angle, pose.pitch_angle, pose.roll_angle],
            degrees=True,
        ).as_matrix()
        return R_gimbal @ self.camera_params.extrinsic_rotation

    def _world_ray(self, pose: ImagePose, u: float, v: float,
                   x_offset: float = 0.0, y_offset: float = 0.0) -> tuple[np.ndarray, float, bool]:
        """世界坐标系射线-地平面求交。返回 (world_vec, t, valid)。valid=False 表示无地面交点。

        x_offset/y_offset: 像素脱靶量，修正相机中心位置（与 triangulator._camera_center 一致）。
        """
        # A4: AGL=0 显式无效, 避免 t=0 静默假阳
        agl = self._agl(pose)
        if agl <= 0:
            return np.zeros(3), -1.0, False
        x_cam = (u - self.camera_params.cx) / self.camera_params.fx
        y_cam = (v - self.camera_params.cy) / self.camera_params.fy
        R = self._build_world_rotation(pose)
        # 光轴 = +Z (pinhole: 前方点 Z>0, u=fx*X/Z+cx)
        world_vec = R @ np.array([x_cam, y_cam, 1.0])
        if world_vec[2] >= -1e-6:
            return world_vec, -1.0, False
        # 脱靶量使相机光心在世界系下平移 (与 triangulator._camera_center 一致)
        offset_m = R @ np.array([x_offset / self.camera_params.fx,
                                  y_offset / self.camera_params.fy, 0.0])
        t = -(offset_m[2] + agl) / world_vec[2]
        return world_vec, t, True

    def _estimate_uncertainty(self, pose: ImagePose, u: float, v: float) -> dict:
        """像素扰动 + 姿态扰动 + 高度误差传播，估算距离不确定度分项 (m, 1σ)。

        Returns:
            {sigma_pixel, sigma_attitude, sigma_height, sigma_total}
            95% 置信区间约 ±2σ_total（假设各分量独立近似正态）。

        物理意义:
          sigma_pixel  — 像素定位误差 1px 引起的距离误差
          sigma_attitude — 俯仰角 0.1° 抖动引起的距离误差
          sigma_height — 测高 1.5m 误差按 d/h 比例传播
          sigma_total  — RSS 合成（独立性假设下）
        """
        d_ref = self.compute_slant_range(pose, u, v)
        if d_ref is None:
            return {"sigma_pixel": 0.0, "sigma_attitude": 0.0,
                    "sigma_height": 0.0, "sigma_total": 0.0}
        # 8 方向像素扰动 (1px)
        eps = 1.0
        directions = [(eps, 0), (-eps, 0), (0, eps), (0, -eps),
                      (eps, eps), (eps, -eps), (-eps, eps), (-eps, -eps)]
        ds = []
        for du, dv in directions:
            d = self.compute_slant_range(pose, u + du, v + dv)
            if d is not None:
                ds.append(abs(d - d_ref))
        sigma_pixel = float(np.mean(ds)) if ds else 0.0
        # 姿态扰动: pitch 抖动 0.1° 引起的距离变化
        perturbed = ImagePose(
            azimuth_angle=pose.azimuth_angle,
            pitch_angle=pose.pitch_angle + 0.1,
            roll_angle=pose.roll_angle,
            height=pose.height,
        )
        d_att = self.compute_slant_range(perturbed, u, v)
        sigma_attitude = abs(d_att - d_ref) if d_att is not None else 0.0
        # 高度误差 1.5m 按 d/h 比例传播
        agl = self._agl(pose)
        sigma_height = d_ref / agl * 1.5 if agl > 0 else 0.0
        sigma_total = float(np.sqrt(sigma_pixel ** 2 + sigma_attitude ** 2 + sigma_height ** 2))
        return {
            "sigma_pixel": round(sigma_pixel, 3),
            "sigma_attitude": round(sigma_attitude, 3),
            "sigma_height": round(sigma_height, 3),
            "sigma_total": round(sigma_total, 3),
        }

    def compute_slant_range(self, pose: ImagePose, u: float, v: float,
                            x_offset: float = 0.0, y_offset: float = 0.0) -> float | None:
        """核心方法 — 计算从相机到射线-地平面交点的斜距。

        AGL <= 0 (无地面交点) 或射线指天时返回 None。
        """
        # A4: AGL 必须为正, 否则退化无解
        if self._agl(pose) <= 0:
            return None
        world_vec, t, valid = self._world_ray(pose, u, v, x_offset, y_offset)
        if not valid:
            return None
        return float(np.linalg.norm(t * world_vec))

    # ── 公开测距方法 ──────────────────────────────────────

    def calculate_distance(self, pose, point: tuple[int, int]) -> dict:
        """三角测距 — 畸变校正 + 世界射线 + 地平面交点。

        pose: ImagePose 或 DronePose。DronePose 时自动应用脱靶量修正。
        """
        u, v = self._undistort_point(point)
        x_off = getattr(pose, 'x_offset', 0.0) or 0.0
        y_off = getattr(pose, 'y_offset', 0.0) or 0.0
        world_vec, t, valid = self._world_ray(pose, u, v, x_off, y_off)
        if not valid:
            log_event(logger, logging.WARNING, "result_invalid",
                      point=f"({point[0]},{point[1]})",
                      reason="no_ground_intersection",
                      agl=pose.height)
            return {"valid": False, "slant_distance": -1.0, "horizontal_distance": -1.0,
                    "height_diff": round(self._agl(pose), 2),
                    "target_world_coords": (0.0, 0.0, 0.0), "uncertainty": 0.0,
                    "uncertainty_breakdown": {"sigma_pixel": 0.0, "sigma_attitude": 0.0,
                                              "sigma_height": 0.0, "sigma_total": 0.0},
                    "pose_offset_applied": False}

        agl = self._agl(pose)
        # 脱靶量修正: 相机光心在世界系下平移 (与 triangulator._camera_center 一致)
        R = self._build_world_rotation(pose)
        offset_m = R @ np.array([x_off / self.camera_params.fx,
                                  y_off / self.camera_params.fy, 0.0])
        camera_center = offset_m + np.array([0.0, 0.0, agl])
        target_world = camera_center + t * world_vec
        tw = target_world - camera_center  # 从相机到目标的向量
        sd = float(np.linalg.norm(tw))
        hd = float(np.linalg.norm(tw[:2]))
        uncertainty = self._estimate_uncertainty(pose, u, v)

        log_event(logger, logging.INFO, "result_calculated",
                  point=f"({point[0]},{point[1]})",
                  slant=sd,
                  horizontal=hd,
                  sigma_pixel=uncertainty["sigma_pixel"],
                  sigma_attitude=uncertainty["sigma_attitude"],
                  sigma_height=uncertainty["sigma_height"],
                  sigma_total=uncertainty["sigma_total"])

        return {
            "valid": True,
            "slant_distance": round(sd, 2),
            "horizontal_distance": round(hd, 2),
            "height_diff": round(agl, 2),
            "target_world_coords": (round(target_world[0], 2),
                                     round(target_world[1], 2),
                                     round(target_world[2], 2)),
            "uncertainty": round(uncertainty["sigma_total"], 2),
            "uncertainty_breakdown": uncertainty,
            "pose_offset_applied": bool(x_off or y_off),
        }

    def calculate_geometric_projection(self, pose: ImagePose, point: tuple[int, int]) -> float:
        """几何投影 — 世界射线与地平面交点的水平距离。无交点返回 -1。"""
        u, v = self._undistort_point(point)
        world_vec, t, valid = self._world_ray(pose, u, v)
        if not valid:
            return -1.0
        return float(np.linalg.norm(t * world_vec[:2]))

    def calculate_motion_parallax(self, current_frame: np.ndarray, current_pose: ImagePose,
                                point: tuple[int, int], dt: float = 0.033) -> float:
        """
        [实验性] 基于尺度变化的运动视差法（用于视频）。

        A5: 修正物理公式 — 速度 v = h × ω_yaw (仅 yaw 产生水平位移),
        distance = v × dt × f / Δp。其他姿态轴不产生水平视差, 不参与速度合成。
        """
        if self.prev_frame is None or self.prev_pose is None:
            self.prev_frame = current_frame.copy()
            self.prev_pose = current_pose
            return -1.0

        h = self._agl(current_pose)
        delta_yaw = np.radians(current_pose.azimuth_angle - self.prev_pose.azimuth_angle)
        omega_yaw = delta_yaw / dt
        v = h * abs(omega_yaw)
        v = max(v, 0.1)

        x, y = point
        patch_size = 30
        x_min, x_max = max(0, x - patch_size), min(current_frame.shape[1], x + patch_size)
        y_min, y_max = max(0, y - patch_size), min(current_frame.shape[0], y + patch_size)
        if x_min >= x_max or y_min >= y_max:
            self.prev_frame = current_frame.copy()
            self.prev_pose = current_pose
            return -1.0

        current_patch = current_frame[y_min:y_max, x_min:x_max]
        result = cv2.matchTemplate(self.prev_frame, current_patch, cv2.TM_CCOEFF_NORMED)
        _, _, _, max_loc = cv2.minMaxLoc(result)
        prev_x = max_loc[0] + patch_size // 2
        prev_y = max_loc[1] + patch_size // 2
        delta_p = np.sqrt((x - prev_x) ** 2 + (y - prev_y) ** 2)

        f = self.camera_params.fy
        D = (v * dt * f) / max(delta_p, 0.1)
        self.prev_frame = current_frame.copy()
        self.prev_pose = current_pose
        return max(0.1, D)

    def calculate_slam_vo(self, frames: List[np.ndarray], poses: List[ImagePose],
                          point: tuple[int, int], num_frames: int = 5) -> dict | None:
        """
        A5: SLAM/VO 重写为真三角化 — 用 LK 跟踪 + MultiViewTriangulator。

        替代了原基于最近 ORB 特征三角化 3 个不同点的错误实现。
        调用方需先对初始点用 PointTracker 跟踪 N 帧, 然后传入 frames/poses/pixels。
        """
        from src.ranging.triangulator import MultiViewTriangulator
        from src.pose.pose_model import DronePose

        if len(frames) < 2 or len(poses) < 2:
            return None

        tri_frames = []
        for i, (f, p) in enumerate(zip(frames[-num_frames:], poses[-num_frames:])):
            drone_pose = DronePose(
                azimuth_angle=p.azimuth_angle, pitch_angle=p.pitch_angle,
                roll_angle=p.roll_angle, height=p.height,
                x_offset=p.x_offset, y_offset=p.y_offset,
            )
            tri_frames.append({"pixel": point, "pose": drone_pose, "frame_idx": i})

        tri = MultiViewTriangulator(self.camera_params, ground_elevation=self.ground_elevation)
        return tri.solve(tri_frames)

    def fuse_distances(self, distances: List[float], dt: float = 0.033) -> float:
        """
        卡尔曼滤波融合多方法测距结果。
        默认仅融合三角测距 + 几何投影（可靠方法）。
        运动视差和 SLAM/VO 为实验性方法，应通过 distances 显式传入。

        :param distances: 可靠方法的测距结果列表
        :param dt: 时间间隔（秒）
        :return: 融合后的距离值，无有效输入时返回 -1
        """
        if not distances:
            return -1.0

        valid_distances = [d for d in distances
                          if d > 0.1 and not np.isnan(d) and not np.isinf(d)]
        if not valid_distances:
            return -1.0

        avg_distance = np.mean(valid_distances)
        filtered_distance, _ = self.kalman_filter.filter(avg_distance, dt)

        return max(0.1, filtered_distance)

    def reset_history(self):
        """重置历史帧信息"""
        self.prev_frame = None
        self.prev_pose = None
        self.prev_features = None
        self.kalman_filter.reset()