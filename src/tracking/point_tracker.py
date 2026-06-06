"""点跟踪模块 — LK 光流 + NCC 回退 + 质量评分 + EKF 3D 状态估计 (Kalman 回退)"""
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
from src.distance.kalman_filter import KalmanFilter


@dataclass
class TrackState:
    """单点跟踪状态"""
    frame_idx: int
    pixel: Tuple[float, float]
    quality: float = 1.0
    slant_distance: float = 0.0
    raw_slant: float = 0.0
    horizontal_distance: float = 0.0
    height_diff: float = 0.0
    valid: bool = True


class PointTracker:
    """单点跟踪器：LK 光流逐帧跟踪 + NCC 模板匹配回退 + Kalman 滤波"""

    LK_WIN = (31, 31)
    LK_MAX_LEVEL = 3
    LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
    FB_THRESH = 1.0
    NCC_SEARCH = 50
    NCC_WIN = 31
    LOST_CONSECUTIVE = 3
    MAX_LOST_PREDICT = 10

    def __init__(self, init_frame: np.ndarray, pixel: Tuple[int, int],
                 init_distance: float, frame_idx: int = 0,
                 camera_params=None, initial_world_xyz: np.ndarray | None = None,
                 ground_elevation: float = 0.0):
        """
        Args:
            init_frame: 选点帧图像 (灰度)
            pixel: 初始像素坐标
            init_distance: 初始测距结果 (m)
            frame_idx: 起始帧号
            camera_params: CameraParams, 提供则启用 WorldPointEKF (3D 状态估计)
            initial_world_xyz: EKF 初始 3D 世界坐标 [X,Y,Z], camera_params 非 None 时必填
            ground_elevation: 地面高程, EKF 模式时使用
        """
        self._prev_gray = cv2.cvtColor(init_frame, cv2.COLOR_BGR2GRAY) if init_frame.ndim == 3 else init_frame
        self._prev_pt = np.array([[pixel]], dtype=np.float32)
        self._ref_template = self._extract_template(self._prev_gray, pixel)
        self._start_pixel = pixel
        self._start_frame = frame_idx
        self._lost_count = 0
        self._predict_only = 0

        # EKF (3D) 或 KalmanFilter (1D 回退)
        if camera_params is not None and initial_world_xyz is not None:
            from src.tracking.world_point_ekf import WorldPointEKF
            from src.ranging.triangulator import MultiViewTriangulator
            self._ekf = WorldPointEKF(camera_params, initial_world_xyz,
                                      initial_uncertainty_xyz=15.0,
                                      process_noise_v=0.05)
            self._kf = None
            self._triangulator = MultiViewTriangulator(camera_params, ground_elevation)
            self._camera_params = camera_params
            self._ground_elevation = ground_elevation
        else:
            self._ekf = None
            self._kf = KalmanFilter(process_noise=0.05, measurement_noise=1.0,
                                    initial_estimate=init_distance, initial_uncertainty=5.0)
            self._triangulator = None
            self._camera_params = None
            self._ground_elevation = ground_elevation

        self.history: List[TrackState] = []
        self._record(frame_idx, (float(pixel[0]), float(pixel[1])), 1.0,
                     init_distance, init_distance, 0.0, 0.0, True)

    def _extract_template(self, gray: np.ndarray, pt: Tuple[int, int]) -> np.ndarray:
        h, w = gray.shape
        x, y = int(pt[0]), int(pt[1])
        r = self.NCC_WIN // 2
        x0, x1 = max(0, x - r), min(w, x + r + 1)
        y0, y1 = max(0, y - r), min(h, y + r + 1)
        return gray[y0:y1, x0:x1].copy()

    def _compute_ncc(self, gray: np.ndarray, pt: Tuple[float, float]) -> float:
        """计算 NCC 匹配分数"""
        h, w = gray.shape
        x, y = int(pt[0]), int(pt[1])
        r = self.NCC_WIN // 2
        x0, x1 = max(0, x - r), min(w, x + r + 1)
        y0, y1 = max(0, y - r), min(h, y + r + 1)
        patch = gray[y0:y1, x0:x1]
        if patch.shape != self._ref_template.shape:
            return 0.0
        mu_t = np.mean(self._ref_template)
        mu_p = np.mean(patch)
        num = np.sum((self._ref_template - mu_t) * (patch - mu_p))
        den = np.sqrt(np.sum((self._ref_template - mu_t)**2) * np.sum((patch - mu_p)**2))
        return float(num / den) if den > 1e-10 else 0.0

    def track(self, frame: np.ndarray, frame_idx: int,
              gray: np.ndarray | None = None,
              ekf_prediction: tuple[float, float] | None = None) -> TrackState:
        """主跟踪方法：LK → 质量评分 → 返回跟踪状态。

        Args:
            gray: 预计算的灰度图
            ekf_prediction: EKF 预测的当前帧像素位置 (u, v)，
                用于交叉验证 LK 输出。不一致时触发 NCC。

        Returns:
            TrackState，其中 quality < 0 表示跟踪丢失
        """
        if gray is not None:
            pass
        elif frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        h, w = gray.shape

        # 1. LK 光流
        next_pts, status, err = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, self._prev_pt, None,
            winSize=self.LK_WIN, maxLevel=self.LK_MAX_LEVEL, criteria=self.LK_CRITERIA)

        lk_ok = status[0, 0] == 1
        if lk_ok:
            lk_pt = (float(next_pts[0, 0, 0]), float(next_pts[0, 0, 1]))
        else:
            flat = self._prev_pt.ravel()
            lk_pt = (float(flat[0]), float(flat[1]))
        in_bounds = 0 <= lk_pt[0] < w and 0 <= lk_pt[1] < h

        # 2. 前向后向误差
        fb_err = 999.0
        if lk_ok and in_bounds:
            back_pts, back_s, _ = cv2.calcOpticalFlowPyrLK(
                gray, self._prev_gray, next_pts, None,
                winSize=self.LK_WIN, maxLevel=self.LK_MAX_LEVEL, criteria=self.LK_CRITERIA)
            if back_s[0, 0] == 1:
                fb_err = np.linalg.norm(back_pts[0] - self._prev_pt[0])

        # 3. EKF 交叉验证 (P1.1)
        ncc_hint: tuple[float, float] | None = None
        if ekf_prediction is not None and lk_ok and in_bounds:
            ekf_u, ekf_v = ekf_prediction
            ekf_dev = np.sqrt((lk_pt[0] - ekf_u) ** 2 + (lk_pt[1] - ekf_v) ** 2)
            if ekf_dev > 20.0:
                # LK 与 EKF 严重不一致 → 触发 NCC (以 EKF 预测为搜索提示)
                ncc_hint = ekf_prediction
            elif ekf_dev < 5.0:
                ncc_hint = None  # LK 与 EKF 一致, 信任 LK

        # 4. NCC 回退 / 验证
        ncc_score = 0.0
        use_pt = lk_pt
        if lk_ok and in_bounds and fb_err < self.FB_THRESH and ncc_hint is None:
            # LK 通过且无 EKF 冲突：用 NCC 验证
            ncc_score = self._compute_ncc(gray, lk_pt)
        elif in_bounds:
            # LK 失败或有 EKF 冲突：NCC 模板匹配回退
            search_hint = ncc_hint if ncc_hint else lk_pt
            best_pt = self._ncc_search(gray, search_hint)
            if best_pt is not None:
                use_pt = best_pt
                ncc_score = self._compute_ncc(gray, best_pt)
            else:
                use_pt = lk_pt
                # 若有 EKF 预测且 NCC 失败, 仍用 EKF 预测
                if ncc_hint is not None:
                    use_pt = ncc_hint
                    ncc_score = 0.3  # 信任但低分

        # 5. 质量评分 (0~1)
        if lk_ok and in_bounds and fb_err < self.FB_THRESH:
            fb_quality = max(0.0, 1.0 - fb_err / self.FB_THRESH)
            quality = 0.7 * fb_quality + 0.3 * max(0.0, ncc_score)
        elif ncc_score > 0.5:
            quality = 0.3 * ncc_score
        elif ncc_score > 0.0:
            quality = ncc_score  # EKF 预测回退的分数
        else:
            quality = 0.0

        # 6. 丢失检测
        if quality < 0.3 or not in_bounds:
            self._lost_count += 1
        else:
            self._lost_count = 0

        if self._lost_count >= self.LOST_CONSECUTIVE:
            quality = -1.0  # LOST

        # 更新内部状态用于下一帧
        self._prev_gray = gray.copy()
        self._prev_pt = np.array([[use_pt]], dtype=np.float32)

        state = TrackState(frame_idx=frame_idx, pixel=use_pt, quality=quality)
        self.history.append(state)
        if len(self.history) > 300:
            self.history.pop(0)
        return state

    def _ncc_search(self, gray: np.ndarray, guess: Tuple[float, float],
                    search_radius: int | None = None) -> Optional[Tuple[float, float]]:
        """在猜测位置附近模板匹配。

        search_radius: 搜索半径 (px)，默认 NCC_SEARCH=50。
        若有运动补偿提示，可缩小至 15px 加速并减少误匹配。
        """
        radius = search_radius if search_radius is not None else self.NCC_SEARCH
        h, w = gray.shape
        x0 = max(0, int(guess[0]) - radius)
        y0 = max(0, int(guess[1]) - radius)
        x1 = min(w, int(guess[0]) + radius)
        y1 = min(h, int(guess[1]) + radius)
        if x1 <= x0 or y1 <= y0:
            return None
        search = gray[y0:y1, x0:x1]
        if search.shape[0] < self._ref_template.shape[0] or search.shape[1] < self._ref_template.shape[1]:
            return None
        result = cv2.matchTemplate(search, self._ref_template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val < 0.4:
            return None
        return (x0 + max_loc[0] + self.NCC_WIN // 2, y0 + max_loc[1] + self.NCC_WIN // 2)

    def apply_kalman(self, measurement: float, dt: float = 1.0) -> float:
        """卡尔曼滤波 update（仅 Kalman 模式）。返回滤波后的距离。"""
        if self._kf is None:
            return measurement
        if self._lost_count >= self.LOST_CONSECUTIVE:
            self._predict_only += 1
            if self._predict_only > self.MAX_LOST_PREDICT:
                return -1.0
            self._kf.predict(dt)
            return self._kf.get_position()

        self._predict_only = 0
        filtered, _ = self._kf.filter(measurement, dt)
        return filtered

    def kalman_predict(self, dt: float = 1.0) -> float:
        """纯预测一步（仅 Kalman 模式）。"""
        if self._kf is None:
            return self.current_distance
        self._predict_only += 1
        self._kf.predict(dt)
        return self._kf.get_position()

    def apply_measurement(self, slant_distance: float, horizontal_distance: float,
                          height_diff: float, dt: float, valid: bool):
        """将测距结果应用到跟踪器状态（Kalman 模式）。更新最近一条 history。"""
        if self.history:
            state = self.history[-1]
            state.raw_slant = slant_distance if valid else -1.0
            state.slant_distance = self.apply_kalman(slant_distance if valid else state.slant_distance, dt)
            state.horizontal_distance = horizontal_distance if valid else state.horizontal_distance
            state.height_diff = height_diff if valid else state.height_diff
            state.valid = valid

    # ── EKF 3D 状态估计方法 ──────────────────────────────

    @property
    def has_ekf(self) -> bool:
        return self._ekf is not None

    def predict_ekf(self, dt: float):
        """EKF 恒速模型预测一步。Kalman 模式时无操作。"""
        if self._ekf is not None and not self.is_stale_ekf:
            self._ekf.predict(dt)

    def update_ekf(self, pixel: Tuple[float, float], pose,
                   pixel_noise: float | None = None,
                   pose_cov: np.ndarray | None = None):
        """EKF 像素观测更新。Kalman 模式时无操作。

        更新后自动将 3D 位置 → 距离写入 history[-1]。
        """
        if self._ekf is None:
            return
        P = self._triangulator.build_projection_matrix(pose)
        self._ekf.update(pixel, pose, P, pixel_noise, pose_cov)
        if self.history:
            cam_t = self._triangulator._camera_center(pose)
            X = self._ekf.get_3d_position()
            state = self.history[-1]
            state.slant_distance = float(np.linalg.norm(X - cam_t))
            state.raw_slant = state.slant_distance
            state.horizontal_distance = float(np.linalg.norm(X[:2] - cam_t[:2]))
            state.height_diff = float(abs(X[2]))
            state.valid = True
        self._predict_only = 0

    def predict_only_ekf(self, dt: float):
        """仅预测（无观测）。Kalman 模式时委托 kalman_predict。"""
        if self._ekf is not None:
            self._predict_only += 1
            self._ekf.predict_only(dt)
        else:
            self.kalman_predict(dt)

    def project_ekf(self, pose) -> Tuple[float, float] | None:
        """EKF 3D 位置 → 像素投影。Kalman 模式时返回 None。"""
        if self._ekf is None:
            return None
        P = self._triangulator.build_projection_matrix(pose)
        return self._ekf.project(P)

    @property
    def is_stale_ekf(self) -> bool:
        return self._ekf is not None and self._ekf.is_stale

    def get_ekf_position(self) -> np.ndarray | None:
        """返回当前 3D 世界坐标估计，Kalman 模式时返回 None。"""
        if self._ekf is not None:
            return self._ekf.get_3d_position()
        return None

    def get_ekf_uncertainty(self) -> float:
        """返回 EKF 3D 位置 1σ 不确定度 (m)，Kalman 模式时返回 0.0。"""
        if self._ekf is not None:
            cov_3d = self._ekf.get_3d_covariance()
            return float(np.sqrt(np.trace(cov_3d)))
        return 0.0

    def _record(self, frame_idx, pixel, quality, slant, raw, horiz, hdiff, valid):
        self.history.append(TrackState(
            frame_idx=frame_idx, pixel=pixel, quality=quality,
            slant_distance=slant, raw_slant=raw,
            horizontal_distance=horiz, height_diff=hdiff, valid=valid))

    @property
    def is_lost(self) -> bool:
        return self._lost_count >= self.LOST_CONSECUTIVE

    @property
    def is_dead(self) -> bool:
        if self._ekf is not None and self._ekf.is_stale:
            return True
        return self._predict_only > self.MAX_LOST_PREDICT

    @property
    def current_distance(self) -> float:
        if self._ekf is not None and self.history:
            return self.history[-1].slant_distance
        if self._kf is not None:
            return self._kf.get_position()
        return 0.0

    @property
    def current_pixel(self) -> Tuple[float, float]:
        if self.history:
            return self.history[-1].pixel
        return self._start_pixel

    @property
    def quality(self) -> float:
        if self.history:
            return self.history[-1].quality
        return 1.0

    def reinit_at(self, frame: np.ndarray, pixel: Tuple[int, int]):
        """视频跳转后重新初始化"""
        self._prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        self._prev_pt = np.array([[pixel]], dtype=np.float32)
        self._lost_count = 0

    def try_recover(self, frame: np.ndarray) -> bool:
        """死 tracker 恢复：全图 NCC 搜索原模板，匹配成功则重新初始化"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if gray.shape[0] < self._ref_template.shape[0] or gray.shape[1] < self._ref_template.shape[1]:
            return False
        result = cv2.matchTemplate(gray, self._ref_template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val < 0.4:
            return False
        cx = max_loc[0] + self._ref_template.shape[1] // 2
        cy = max_loc[1] + self._ref_template.shape[0] // 2
        self.reinit_at(frame, (cx, cy))
        self._predict_only = 0
        return True
