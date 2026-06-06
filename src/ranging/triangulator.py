"""多帧最小二乘三角化 + 批量精化

用于视频模式下，利用跟踪到的多帧像素坐标和对应相机姿态，
通过 DLT + SVD 恢复目标的 3D 世界坐标，不依赖地面平面假设。

姿态假设: R_world_drone = I, 输入角度为吊舱云台姿态。
"""
import logging
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from typing import Optional, List, Tuple
from src.pose.pose_model import DronePose
from src.ranging.camera_model import CameraParams
from src.utils.logger import get_logger, log_event

logger = get_logger(__name__)


class MultiViewTriangulator:
    """多帧最小二乘三角化器（假设无人机水平）"""

    def __init__(self, camera_params: CameraParams, ground_elevation: float = 0.0):
        self.camera_params = camera_params
        self.ground_elevation = ground_elevation
        self.K = camera_params.camera_matrix

    def _agl(self, pose: DronePose) -> float:
        return pose.height - self.ground_elevation

    def _camera_center(self, pose: DronePose) -> np.ndarray:
        """世界坐标系下的相机中心位置 (米)。

        A2: x_offset/y_offset 文档为像素, 须经内参转为米; 然后叠加 R * offset + t_mount + (0, 0, AGL)。
        """
        zoom = getattr(pose, 'zoom', 1.0) or 1.0
        R_gimbal = Rotation.from_euler(
            'ZXY',
            [pose.azimuth_angle, pose.pitch_angle, pose.roll_angle],
            degrees=True,
        ).as_matrix()
        R = R_gimbal @ self.camera_params.extrinsic_rotation
        offset_m = R @ np.array([
            pose.x_offset / (self.camera_params.fx * zoom),
            pose.y_offset / (self.camera_params.fy * zoom),
            0.0,
        ])
        t = offset_m + R_gimbal @ self.camera_params.extrinsic_translation
        t[2] += self._agl(pose)
        return t

    def build_projection_matrix(self, pose: DronePose) -> np.ndarray:
        """构建世界→像素投影矩阵 P = K · [R_world_cam | t_world_cam] (3×4)"""
        R_gimbal = Rotation.from_euler(
            'ZXY',
            [pose.azimuth_angle, pose.pitch_angle, pose.roll_angle],
            degrees=True,
        ).as_matrix()
        R = R_gimbal @ self.camera_params.extrinsic_rotation
        # 逐帧变焦: 按 pose.zoom 缩放焦距 (先读 zoom, offset 也需一致缩放)
        zoom = getattr(pose, 'zoom', 1.0) or 1.0
        # A2: x_offset/y_offset 是像素脱靶量, 经内参转为米 (与 _camera_center 一致)
        offset_m = R @ np.array([
            pose.x_offset / (self.camera_params.fx * zoom),
            pose.y_offset / (self.camera_params.fy * zoom),
            0.0,
        ])
        t = offset_m + R_gimbal @ self.camera_params.extrinsic_translation
        t[2] += self._agl(pose)
        K = self.K.copy() if zoom != 1.0 else self.K
        if zoom != 1.0:
            K[0, 0] *= zoom
            K[1, 1] *= zoom
        P = np.eye(4, dtype=np.float64)
        P[:3, :3] = R
        P[:3, 3] = t
        return (K @ P[:3, :]).astype(np.float64)

    def _undistort(self, u: float, v: float) -> Tuple[float, float]:
        pts = np.array([[[u, v]]], dtype=np.float32)
        cu = cv2.undistortPoints(pts, self.K, self.camera_params.distortion, P=self.K)
        return float(cu[0, 0, 0]), float(cu[0, 0, 1])

    def solve(self, frames: List[dict]) -> Optional[dict]:
        """多帧最小二乘三角化。

        Args:
            frames: [{"pixel": (u,v), "pose": DronePose, "frame_idx": int}, ...]

        Returns:
            dict with world_coords, slant_distance, horizontal_distance,
                 reprojection_error, baseline, num_frames, or None if failed
        """
        if len(frames) < 2:
            log_event(logger, logging.WARNING, "triangulation_insufficient_frames",
                      frames=len(frames))
            return None

        # 计算最大基线
        positions = []
        for f in frames:
            p = f["pose"]
            positions.append(self._camera_center(p))
        positions = np.array(positions)
        max_dist = np.max(np.linalg.norm(positions - positions[0], axis=1))

        # A3: 基线 < 0.5m 视为准退化, 退化为单帧三角化
        if max_dist < 0.5:
            return self.solve_single_frame(frames[0]["pose"], frames[0]["pixel"])

        # 构建 DLT 矩阵
        n = len(frames)
        A = np.zeros((2 * n, 4), dtype=np.float64)
        Ps = []

        for i, f in enumerate(frames):
            u, v = self._undistort(*f["pixel"])
            P = self.build_projection_matrix(f["pose"])
            Ps.append(P)
            A[2 * i]     = u * P[2] - P[0]
            A[2 * i + 1] = v * P[2] - P[1]

        # A3: 行归一化改善病态 (Hartley 建议)
        norms = np.linalg.norm(A, axis=1, keepdims=True)
        A_normalized = A / np.clip(norms, 1e-12, None)

        # SVD 求解
        _, _, Vt = np.linalg.svd(A_normalized)
        X = Vt[-1]
        X = X / X[3]

        X_world = X[:3]

        # 计算重投影误差 (复用 Ps)
        errors = []
        for i, f in enumerate(frames):
            u_gt, v_gt = f["pixel"]
            P = Ps[i]
            proj = P @ X
            if abs(proj[2]) < 1e-10:
                continue
            u_proj = proj[0] / proj[2]
            v_proj = proj[1] / proj[2]
            errors.append(np.sqrt((u_proj - u_gt)**2 + (v_proj - v_gt)**2))

        reproj_err = float(np.mean(errors)) if errors else 999.0

        # 从首帧相机位置计算距离
        cam_t = positions[0]
        slant = float(np.linalg.norm(X_world - cam_t))
        horiz = float(np.linalg.norm(X_world[:2] - cam_t[:2]))

        confidence = self._compute_confidence(reproj_err, max_dist, n)

        log_event(logger, logging.INFO, "triangulation_solved",
                  frames=n, slant=slant, reproj_err=reproj_err,
                  baseline=round(max_dist, 2), confidence=round(confidence, 3))

        return {
            "world_coords": X_world,
            "slant_distance": round(slant, 2),
            "horizontal_distance": round(horiz, 2),
            "height_diff": round(abs(X_world[2]), 2),
            "reprojection_error": round(reproj_err, 2),
            "baseline": round(max_dist, 2),
            "num_frames": n,
            "confidence": round(confidence, 3),
        }

    def _compute_confidence(self, reproj_err: float, baseline: float, n_frames: int) -> float:
        """启发式置信度评分 (0.0~1.0)，基于基线、重投影误差和帧数"""
        if baseline < 0.1:
            return 0.0
        base_score = min(1.0, max(0.0, (baseline - 3.0) / 20.0 + 0.2))

        if reproj_err < 1.0:
            err_penalty = 0.0
        elif reproj_err < 3.0:
            err_penalty = (reproj_err - 1.0) / 2.0 * 0.3
        else:
            err_penalty = 0.3 + (reproj_err - 3.0) / 10.0

        frame_bonus = min(0.15, (n_frames - 2) * 0.01)
        return min(1.0, max(0.0, base_score - err_penalty + frame_bonus))

    def solve_single_frame(self, pose: DronePose, pixel: Tuple[float, float]) -> dict:
        """单帧退化为地面交会（有效帧不足时的 fallback）。

        基于射线-地平面交点计算距离，返回与 solve() 兼容的结果格式。
        """
        u, v = self._undistort(*pixel)
        # 逐帧变焦: 按 pose.zoom 缩放焦距
        zoom = getattr(pose, 'zoom', 1.0) or 1.0
        fx = self.camera_params.fx * zoom
        fy = self.camera_params.fy * zoom
        R_gimbal = Rotation.from_euler(
            'ZXY',
            [pose.azimuth_angle, pose.pitch_angle, pose.roll_angle],
            degrees=True,
        ).as_matrix()
        R = R_gimbal @ self.camera_params.extrinsic_rotation
        # 光轴 = +Z (pinhole: 前方点 Z>0, u=fx*X/Z+cx)
        world_vec = R @ np.array([
            (u - self.camera_params.cx) / fx,
            (v - self.camera_params.cy) / fy,
            1.0,
        ])
        if world_vec[2] >= -1e-6:
            return {
                "world_coords": np.array([0.0, 0.0, 0.0]),
                "slant_distance": -1.0,
                "horizontal_distance": -1.0,
                "height_diff": 0.0,
                "reprojection_error": 0.0,
                "baseline": 0.0,
                "num_frames": 1,
                "confidence": 0.0,
                "is_single_frame": True,
            }
        t = self._agl(pose) / (-world_vec[2])
        tw = t * world_vec
        # 绝对世界坐标 = 相机中心 + 相对向量 (与 solve() DLT 输出一致)
        target_world = self._camera_center(pose) + tw
        sd = float(np.linalg.norm(tw))
        hd = float(np.linalg.norm(tw[:2]))
        return {
            "world_coords": target_world,
            "slant_distance": round(sd, 2),
            "horizontal_distance": round(hd, 2),
            "height_diff": round(self._agl(pose), 2),
            "reprojection_error": 0.0,
            "baseline": 0.0,
            "num_frames": 1,
            "confidence": 0.15,
            "is_single_frame": True,
        }

    def _select_diverse_frames(self, frames: List[dict], max_frames: int) -> List[dict]:
        """贪心最远点选择：最大化相机位置多样性。

        从观测集中选择最多 max_frames 个相机位置间距最大的帧。
        用于 DLT/LM 前的帧降采样，避免近邻帧的数值退化。
        """
        if len(frames) <= max_frames:
            return frames
        positions = np.array([self._camera_center(f["pose"]) for f in frames])
        selected = [0]
        for _ in range(max_frames - 1):
            dists = np.array([
                min(np.linalg.norm(positions[i] - positions[s]) for s in selected)
                for i in range(len(frames))
            ])
            dists[selected] = -1.0
            next_idx = int(np.argmax(dists))
            if dists[next_idx] < 0.1:
                break
            selected.append(next_idx)
        return [frames[i] for i in sorted(selected)]

    def refine(self, frames: List[dict], initial_X: Optional[np.ndarray] = None,
               max_iter: int = 20, outlier_thresh: float = 3.0) -> Optional[dict]:
        """Levenberg-Marquardt 批量精化（升级版 P1.4）。

        升级内容:
        - 帧选择：>10 帧时贪心选择几何多样性最大的帧
        - 加权观测：按 tracking_quality × pose_confidence 对残差加权
        - 收敛增强：||delta|| + |Δcost/cost| 双重判据
        - 异常帧剔除后 inlier 重解

        Args:
            frames: 同 solve()，可选含 quality/confidence 字段
            initial_X: 初始 3D 坐标，None 则用 solve() 结果
            max_iter: 最大迭代次数
            outlier_thresh: 异常帧剔除阈值

        Returns:
            同 solve()，但经过非线性优化 + 异常帧剔除
        """
        if len(frames) < 4:
            return self.solve(frames)

        # P1.4: 帧选择 — >10 帧时贪心选几何多样性最大的
        if len(frames) > 10:
            frames = self._select_diverse_frames(frames, 10)

        # 初始估计
        if initial_X is None:
            result = self.solve(frames)
            if result is None:
                return None
            X = result["world_coords"].copy()
        else:
            X = initial_X.copy().astype(np.float64)

        # 计算每帧权重 (quality × confidence)
        weights = []
        for f in frames:
            q = f.get("quality", 0.5)
            c = f.get("confidence", 0.5)
            weights.append(max(0.1, q * c))
        weights = np.array(weights, dtype=np.float64)

        # 预计算所有投影矩阵和观测
        Ps = [self.build_projection_matrix(f["pose"]) for f in frames]
        obs = [self._undistort(*f["pixel"]) for f in frames]

        lam = 1e-2
        prev_cost = float('inf')
        for _ in range(max_iter):
            J = np.zeros((2 * len(frames), 3), dtype=np.float64)
            r = np.zeros(2 * len(frames), dtype=np.float64)
            Xh = np.append(X, 1.0)

            for i, P in enumerate(Ps):
                proj = P @ Xh
                if abs(proj[2]) < 1e-10:
                    continue
                inv_z = 1.0 / proj[2]
                u_proj = proj[0] * inv_z
                v_proj = proj[1] * inv_z

                w = weights[i]
                r[2*i]     = w * (u_proj - obs[i][0])
                r[2*i + 1] = w * (v_proj - obs[i][1])

                J[2*i, 0]     = w * (P[0, 0] - u_proj * P[2, 0]) * inv_z
                J[2*i, 1]     = w * (P[0, 1] - u_proj * P[2, 1]) * inv_z
                J[2*i, 2]     = w * (P[0, 2] - u_proj * P[2, 2]) * inv_z
                J[2*i+1, 0]   = w * (P[1, 0] - v_proj * P[2, 0]) * inv_z
                J[2*i+1, 1]   = w * (P[1, 1] - v_proj * P[2, 1]) * inv_z
                J[2*i+1, 2]   = w * (P[1, 2] - v_proj * P[2, 2]) * inv_z

            H = J.T @ J + lam * np.eye(3)
            g = J.T @ r
            try:
                delta = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                log_event(logger, logging.ERROR, "triangulation_linalg_fail",
                          frames=len(frames))
                break

            X_new = X - delta
            nd = float(np.linalg.norm(delta))
            if nd < 1e-6:
                X = X_new
                break

            # 评估新残差
            Xh_new = np.append(X_new, 1.0)
            r_new = np.zeros(2 * len(frames))
            for i, P in enumerate(Ps):
                proj = P @ Xh_new
                if abs(proj[2]) < 1e-10:
                    continue
                inv_z = 1.0 / proj[2]
                r_new[2*i]     = weights[i] * (proj[0] * inv_z - obs[i][0])
                r_new[2*i+1]   = weights[i] * (proj[1] * inv_z - obs[i][1])

            cost_new = float(np.sum(r_new**2))
            cost_old = float(np.sum(r**2))

            if cost_new < cost_old:
                X = X_new
                lam *= 0.5
                # P1.4: 收敛增强 — 相对 cost 变化判据
                if prev_cost != float('inf') and abs(cost_new - cost_old) / max(cost_old, 1e-12) < 1e-8:
                    break
                prev_cost = cost_new
            else:
                lam *= 2.0

        # 剔除异常帧后重算
        Xh_final = np.append(X, 1.0)
        per_frame_err = []
        for i, P in enumerate(Ps):
            proj = P @ Xh_final
            if abs(proj[2]) < 1e-10:
                per_frame_err.append(999.0)
                continue
            u_p = proj[0] / proj[2]
            v_p = proj[1] / proj[2]
            per_frame_err.append(np.sqrt((u_p - obs[i][0])**2 + (v_p - obs[i][1])**2))

        err_arr = np.array(per_frame_err)
        err_mean = np.mean(err_arr)
        err_std = np.std(err_arr)
        inlier_mask = err_arr < err_mean + outlier_thresh * err_std

        # 仅用 inlier 帧重做一次 solve
        inlier_frames = [frames[i] for i in range(len(frames)) if inlier_mask[i]]
        inlier_ratio = len(inlier_frames) / len(frames)
        if len(inlier_frames) >= 2 and len(inlier_frames) < len(frames):
            refined = self.solve(inlier_frames)
            if refined:
                refined["inlier_ratio"] = round(inlier_ratio, 3)
                refined["outliers_removed"] = len(frames) - len(inlier_frames)
                log_event(logger, logging.INFO, "triangulation_refined",
                          inliers=len(inlier_frames), total=len(frames),
                          outliers_removed=refined["outliers_removed"],
                          reproj_err=round(float(err_mean), 3))
                return refined

        # 返回优化后的结果
        p0 = frames[0]["pose"]
        cam_t0 = self._camera_center(p0)
        slant = float(np.linalg.norm(X - cam_t0))
        horiz = float(np.linalg.norm(X[:2] - cam_t0[:2]))

        all_pos = np.array([self._camera_center(f["pose"]) for f in frames])
        baseline = float(np.max(np.linalg.norm(all_pos - cam_t0, axis=1)))

        confidence = self._compute_confidence(err_mean, baseline, len(frames))

        return {
            "world_coords": X,
            "slant_distance": round(slant, 2),
            "horizontal_distance": round(horiz, 2),
            "height_diff": round(abs(X[2]), 2),
            "reprojection_error": round(float(err_mean), 2),
            "baseline": round(baseline, 2),
            "num_frames": len(frames),
            "confidence": round(confidence, 3),
            "inlier_ratio": 1.0,
        }
