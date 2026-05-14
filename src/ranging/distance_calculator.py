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
from typing import List
import numpy as np
import cv2
from scipy.spatial.transform import Rotation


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

    def _world_ray(self, pose: ImagePose, u: float, v: float) -> tuple[np.ndarray, float, bool]:
        """世界坐标系射线-地平面求交。返回 (world_vec, t, valid)。valid=False 表示无地面交点。"""
        x_cam = (u - self.camera_params.cx) / self.camera_params.fx
        y_cam = (v - self.camera_params.cy) / self.camera_params.fy
        R = self._build_world_rotation(pose)
        world_vec = R @ np.array([x_cam, y_cam, 1.0])
        if world_vec[2] >= -1e-6:
            return world_vec, -1.0, False
        t = self._agl(pose) / (-world_vec[2])
        return world_vec, t, True

    def _estimate_uncertainty(self, pose: ImagePose, u: float, v: float) -> float:
        """像素扰动 + 高度误差传播，估算距离不确定度 (m)"""
        d_ref = self.compute_slant_range(pose, u, v)
        if d_ref is None:
            return 0.0
        eps = 1.0
        ds = []
        for du, dv in [(eps, 0), (-eps, 0), (0, eps), (0, -eps)]:
            d = self.compute_slant_range(pose, u + du, v + dv)
            if d is not None:
                ds.append(abs(d - d_ref))
        sigma_pixel = float(np.mean(ds)) if ds else 0.0
        sigma_height = d_ref / self._agl(pose) * 1.0
        return float(np.sqrt(sigma_pixel ** 2 + sigma_height ** 2))

    def compute_slant_range(self, pose: ImagePose, u: float, v: float) -> float | None:
        """核心方法 — 计算从相机到射线-地平面交点的斜距。射线指天时返回 None。"""
        world_vec, t, valid = self._world_ray(pose, u, v)
        if not valid:
            return None
        return float(np.linalg.norm(t * world_vec))

    # ── 公开测距方法 ──────────────────────────────────────

    def calculate_distance(self, pose: ImagePose, point: tuple[int, int]) -> dict:
        """三角测距 — 畸变校正 + 世界射线 + 地平面交点"""
        u, v = self._undistort_point(point)
        world_vec, t, valid = self._world_ray(pose, u, v)
        if not valid:
            return {"valid": False, "slant_distance": -1.0, "horizontal_distance": -1.0,
                    "height_diff": round(self._agl(pose), 2),
                    "target_world_coords": (0.0, 0.0, 0.0), "uncertainty": 0.0}

        tw = t * world_vec
        sd = float(np.linalg.norm(tw))
        hd = float(np.linalg.norm(tw[:2]))
        uncertainty = self._estimate_uncertainty(pose, u, v)

        return {
            "valid": True,
            "slant_distance": round(sd, 2),
            "horizontal_distance": round(hd, 2),
            "height_diff": round(self._agl(pose), 2),
            "target_world_coords": (round(tw[0], 2), round(tw[1], 2), round(-self._agl(pose), 2)),
            "uncertainty": round(uncertainty, 2),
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
        [实验性] 基于尺度变化的运动视差法（用于视频）

        警告: 速度估算公式 v = h * omega 为物理简化，未经过严格验证。
        模板匹配在帧间旋转时可能失效。该方法结果不应作为测距依据。

        :param current_frame: 当前帧图像
        :param current_pose: 当前帧无人机姿态
        :param point: 图像选点坐标 (x, y)
        :param dt: 时间间隔（秒）
        :return: 距离值（米），无历史帧时返回 -1
        """
        # 如果没有前一帧信息，无法计算
        if self.prev_frame is None or self.prev_pose is None:
            self.prev_frame = current_frame.copy()
            self.prev_pose = current_pose
            return -1.0
        
        # 计算无人机速度 v
        # 使用姿态角变化率来估计速度
        h = self._agl(current_pose)
        
        # 计算姿态角的变化（弧度）
        delta_azimuth = np.radians(current_pose.azimuth_angle - self.prev_pose.azimuth_angle)
        delta_pitch = np.radians(current_pose.pitch_angle - self.prev_pose.pitch_angle)
        delta_roll = np.radians(current_pose.roll_angle - self.prev_pose.roll_angle)
        
        # 计算角速度（弧度/秒）
        azimuth_vel = delta_azimuth / dt
        pitch_vel = delta_pitch / dt
        roll_vel = delta_roll / dt
        
        # 转换为线速度（m/s）
        v_azimuth = h * azimuth_vel  # 水平方向线速度
        v_pitch = h * pitch_vel      # 垂直方向线速度
        v_roll = h * roll_vel        # 横向线速度
        
        # 合成速度
        v = np.sqrt(v_azimuth**2 + v_pitch**2 + v_roll**2)
        
        # 如果速度太小，使用一个合理的最小速度估计（例如1 m/s）
        v = max(v, 1.0)
        
        # 提取特征点周围的小区域
        x, y = point
        patch_size = 30
        x_min, x_max = max(0, x - patch_size), min(current_frame.shape[1], x + patch_size)
        y_min, y_max = max(0, y - patch_size), min(current_frame.shape[0], y + patch_size)
        
        if x_min >= x_max or y_min >= y_max:
            self.prev_frame = current_frame.copy()
            self.prev_pose = current_pose
            return -1.0
        
        current_patch = current_frame[y_min:y_max, x_min:x_max]
        
        # 使用模板匹配找到前一帧中的对应位置
        result = cv2.matchTemplate(self.prev_frame, current_patch, cv2.TM_CCOEFF_NORMED)
        _, _, _, max_loc = cv2.minMaxLoc(result)
        
        # 计算像素位移 Δp
        prev_x = max_loc[0] + patch_size // 2
        prev_y = max_loc[1] + patch_size // 2
        delta_p = np.sqrt((x - prev_x) ** 2 + (y - prev_y) ** 2)
        
        # 计算距离
        if delta_p < 0.1:  # 降低阈值，允许更小的位移
            # 即使位移很小，也返回一个基于速度和焦距的估计值
            f = self.camera_params.fy  # 焦距（像素单位）
            # 使用最小位移0.1像素进行计算
            D = (v * dt * f) / 0.1
        else:
            f = self.camera_params.fy  # 焦距（像素单位）
            D = (v * dt * f) / delta_p
            
        # 更新历史信息
        self.prev_frame = current_frame.copy()
        self.prev_pose = current_pose
        
        return max(0.1, D) if D > 0 else 0.0

    def calculate_slam_vo(self, frames: List[np.ndarray], poses: List[ImagePose],
                          point: tuple[int, int], num_frames: int = 5) -> float:
        """
        [实验性] SLAM/VO 多帧三角化算法

        警告: 每帧独立匹配最近关键点，未建立帧间真正对应关系；
        投影矩阵构造未验证 cv2.triangulatePoints 的 t 向量约定。
        该方法结果不应作为测距依据。

        :param frames: 图像帧序列
        :param poses: 姿态序列
        :param point: 像素坐标
        :param num_frames: 使用的帧数
        :return: 距离值（米），数据不足时返回 -1
        """
        if len(frames) < 2 or len(poses) < 2:
            return -1.0
            
        # 提取最近的num_frames帧
        recent_frames = frames[-num_frames:]
        recent_poses = poses[-num_frames:]
        
        # 1. 特征提取和匹配
        orb = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8, edgeThreshold=31)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        
        # 提取所有帧的特征
        all_kps = []
        all_descs = []
        for frame in recent_frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            kps, descs = orb.detectAndCompute(gray, None)
            all_kps.append(kps)
            all_descs.append(descs)
        
        # 2. 相机运动估计
        # 初始化相机内参
        fx = self.camera_params.fx
        fy = self.camera_params.fy
        cx = self.camera_params.cx
        cy = self.camera_params.cy
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        
        # 计算相机姿态序列（含外参），假设无人机水平
        camera_poses = []  # 存储4x4变换矩阵
        for pose in recent_poses:
            R_gimbal = Rotation.from_euler('ZXY', [pose.azimuth_angle, pose.pitch_angle, pose.roll_angle], degrees=True)
            # 假设 R_world_drone = I, R_world_camera = R_gimbal @ R_mount
            R_mat = R_gimbal.as_matrix() @ self.camera_params.extrinsic_rotation
            t = np.array([pose.x_offset, pose.y_offset, self._agl(pose)])
            t = t + R_gimbal.as_matrix() @ self.camera_params.extrinsic_translation

            T = np.eye(4)
            T[:3, :3] = R_mat
            T[:3, 3] = t
            camera_poses.append(T)
        
        # 3. 对目标点进行三角化
        target_x, target_y = point
        
        # 找到最近的几帧进行三角化
        best_matches = []
        min_distance = float('inf')
        
        # 计算选点与所有特征点的距离，找到最近的特征点
        for i, kps in enumerate(all_kps):
            if not kps:
                continue
            
            # 将Keypoint转换为numpy数组
            kps_np = np.array([[kp.pt[0], kp.pt[1]] for kp in kps])
            
            # 计算目标点与所有特征点的距离
            distances = np.sqrt((kps_np[:, 0] - target_x) ** 2 + (kps_np[:, 1] - target_y) ** 2)
            
            # 找到最近的特征点
            min_idx = np.argmin(distances)
            if distances[min_idx] < min_distance:
                min_distance = distances[min_idx]
                best_matches.append((i, min_idx, kps[min_idx]))
        
        # 只保留距离最近的几个匹配点
        best_matches = sorted(best_matches, key=lambda x: np.sqrt((x[2].pt[0] - target_x) ** 2 + (x[2].pt[1] - target_y) ** 2))[:3]
        
        if len(best_matches) < 2:
            return -1.0
        
        # 4. 三角化3D点
        # 准备投影矩阵
        proj_matrices = []
        points_2d = []
        
        for match in best_matches:
            frame_idx, kp_idx, kp = match
            
            # 获取相机姿态
            T = camera_poses[frame_idx]
            
            # 计算投影矩阵 (3x4)
            P = K @ T[:3, :]
            proj_matrices.append(P)
            
            # 2D点坐标
            points_2d.append([kp.pt[0], kp.pt[1]])
        
        # 转换为numpy数组
        points_2d = np.array(points_2d, dtype=np.float32)
        proj_matrices = np.array(proj_matrices, dtype=np.float32)
        
        # 三角化3D点
        # 使用前两个最佳匹配进行三角化
        P1 = proj_matrices[0]
        P2 = proj_matrices[1]
        point1 = points_2d[0].reshape(1, 2)
        point2 = points_2d[1].reshape(1, 2)
        
        # 计算3D点
        points_4d = cv2.triangulatePoints(P1, P2, point1.T, point2.T)
        points_3d = points_4d[:3] / points_4d[3]
        
        # 5. 计算距离
        # 获取最后一帧的相机位置
        last_camera_pose = camera_poses[-1]
        camera_position = last_camera_pose[:3, 3]
        
        # 计算相机到3D点的距离
        distance = np.linalg.norm(points_3d.flatten() - camera_position)
        
        # 6. 优化：结合多帧匹配结果
        if len(best_matches) > 2:
            distances = []
            for i in range(len(best_matches) - 1):
                for j in range(i + 1, len(best_matches)):
                    P1 = proj_matrices[i]
                    P2 = proj_matrices[j]
                    point1 = points_2d[i].reshape(1, 2)
                    point2 = points_2d[j].reshape(1, 2)
                    
                    points_4d = cv2.triangulatePoints(P1, P2, point1.T, point2.T)
                    points_3d = points_4d[:3] / points_4d[3]
                    
                    dist = np.linalg.norm(points_3d.flatten() - camera_position)
                    distances.append(dist)
            
            # 使用中位数作为最终距离
            if distances:
                distance = np.median(distances)
        
        # 7. 验证距离合理性
        avg_height = np.mean([self._agl(pose) for pose in recent_poses])
        if distance < 0.1 or distance > avg_height * 10:  # 距离不合理时返回默认值
            # 基于相机高度和选点位置的备用估计
            frame_height, frame_width = frames[-1].shape[:2]
            normalized_x = (target_x - frame_width / 2) / frame_width
            normalized_y = (target_y - frame_height / 2) / frame_height
            center_distance = np.sqrt(normalized_x ** 2 + normalized_y ** 2)
            distance = avg_height * (1.5 + center_distance)
        
        return max(0.1, distance)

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