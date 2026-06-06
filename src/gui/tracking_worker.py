"""后台线程 — 视频帧跟踪计算（LK 光流 + 测距 + Kalman + 三角化）"""
import logging
import cv2
import numpy as np
from collections import deque
from PySide6.QtCore import QObject, Signal, Slot

from src.tracking.point_tracker import PointTracker
from src.ranging import DistanceCalculator
from src.ranging.triangulator import MultiViewTriangulator
from src.utils.logger import get_logger, log_event, bind_context

logger = get_logger(__name__)


class TrackingWorker(QObject):
    """在线程中处理跟踪计算，通过信号回传结果。

    主线程发送 frame + pose → worker 处理 → 回传 tracked_positions / chart_data / status
    """

    # 输出信号
    tracked_positions_ready = Signal(list)  # [{pixel, distance, quality, color_idx, trail}, ...]
    chart_data_ready = Signal(list)          # [[{frame_idx, slant, quality}, ...], ...]
    status_ready = Signal(str)              # 状态文本

    def __init__(self, calculator: DistanceCalculator, parent=None):
        super().__init__(parent)
        self._calculator = calculator
        self._trackers: list[PointTracker] = []
        self._triangulator: MultiViewTriangulator | None = None
        self._tracking_frames: dict[int, list[dict]] = {}
        self._ground_elevation: float = 0.0
        self._tracking_active: bool = False
        self._fps: float = 30.0

    @Slot(np.ndarray, int, object, float, bool)
    def process_frame(self, frame: np.ndarray, frame_idx: int, pose,
                      ground_elevation: float, is_playing: bool):
        """处理一帧 — EKF 预测 + LK 跟踪(EKF 交叉验证) + EKF 更新 + 三角化"""
        if not self._tracking_active or not self._trackers:
            return

        self._ground_elevation = ground_elevation
        dt = 1.0 / max(self._fps, 1.0)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        tracked_data = []
        chart_tracks = []

        alive_count = 0
        for t_idx, tracker in enumerate(self._trackers):
            if tracker.is_dead:
                if tracker.try_recover(gray):
                    alive_count += 1
                else:
                    continue
            else:
                alive_count += 1

            # 1. EKF 预测一步
            tracker.predict_ekf(dt)

            # 2. EKF 像素预测 → LK 交叉验证 (P1.1)
            ekf_uv = None
            if pose is not None and tracker.has_ekf:
                ekf_uv = tracker.project_ekf(pose)

            state = tracker.track(frame, frame_idx, gray, ekf_prediction=ekf_uv)

            # 3. EKF 像素观测更新 (或纯预测)
            uncertainty_val = 0.0
            if pose is not None and not tracker.is_lost and state.quality >= 0:
                if tracker.has_ekf:
                    pixel_noise = max(0.1, (1.0 - state.quality) * 5.0)
                    tracker.update_ekf(state.pixel, pose, pixel_noise=pixel_noise)
                    uncertainty_val = tracker.get_ekf_uncertainty()
                else:
                    # Kalman 回退: 地平面测距 (一次计算, 距离+不确定度共用)
                    result = self._calculator.calculate_distance(pose,
                        (round(state.pixel[0]), round(state.pixel[1])))
                    if result.get("valid"):
                        tracker.apply_measurement(
                            result["slant_distance"], result["horizontal_distance"],
                            result["height_diff"], dt, True)
                        uncertainty_val = result.get("uncertainty", 0.0)
                    else:
                        tracker.kalman_predict(dt)
            elif tracker.is_lost:
                tracker.predict_only_ekf(dt)

            # 跟踪标记数据
            trail = [(s.pixel[0], s.pixel[1]) for s in tracker.history[-20:]]
            tracked_data.append({
                "pixel": (round(state.pixel[0]), round(state.pixel[1])),
                "distance": tracker.current_distance if not tracker.is_lost else 0,
                "quality": state.quality,
                "color_idx": t_idx,
                "trail": trail,
                "uncertainty": round(uncertainty_val, 2),
            })

            # 折线图数据
            chart_tracks.append([
                {"frame_idx": s.frame_idx, "slant": s.slant_distance, "quality": s.quality}
                for s in tracker.history[-300:]
            ])

            # 三角化帧缓存 — D5: deque(maxlen=30) 替代 list+pop(0)
            if state.quality >= 0.3 and pose:
                if t_idx not in self._tracking_frames:
                    self._tracking_frames[t_idx] = deque(maxlen=30)
                self._tracking_frames[t_idx].append({
                    "pixel": (round(state.pixel[0]), round(state.pixel[1])),
                    "pose": pose, "frame_idx": frame_idx,
                })

        # 清理已死 tracker 的缓存
        for t_idx in list(self._tracking_frames.keys()):
            if t_idx >= len(self._trackers) or self._trackers[t_idx].is_dead:
                self._tracking_frames.pop(t_idx, None)

        # 条件三角化校验
        if self._triangulator:
            for t_idx, frames in list(self._tracking_frames.items()):
                if len(frames) < 10:
                    continue
                if t_idx >= len(self._trackers):
                    self._tracking_frames.pop(t_idx, None)
                    continue
                poses_arr = np.array([[f["pose"].x_offset, f["pose"].y_offset,
                                       f["pose"].height - self._ground_elevation]
                                      for f in frames])
                baseline = np.max(np.linalg.norm(poses_arr - poses_arr[0], axis=1))
                if baseline < 10:
                    continue
                tri_result = self._triangulator.solve(frames)
                if tri_result and tri_result.get("reprojection_error", 999) < 2.0:
                    d_tri = tri_result["slant_distance"]
                    d_gp = self._trackers[t_idx].current_distance
                    if d_gp > 0 and abs(d_tri - d_gp) / d_gp > 0.05:
                        self.status_ready.emit(
                            f"跟踪中: {alive_count}点 | 点{t_idx + 1}校验: {d_tri:.0f}m vs {d_gp:.0f}m (偏差>5%)")
                self._tracking_frames[t_idx].clear()

        # 回传结果
        if tracked_data:
            self.tracked_positions_ready.emit(tracked_data)
        if chart_tracks:
            self.chart_data_ready.emit(chart_tracks)

        # 状态
        if alive_count == 0:
            self.status_ready.emit("跟踪丢失")
        elif is_playing:
            self.status_ready.emit(f"跟踪中: {alive_count} 个点")

    def set_fps(self, fps: float):
        self._fps = fps

    def add_tracker(self, init_frame: np.ndarray, pixel: tuple, init_distance: float,
                    frame_idx: int, pose,
                    initial_world_xyz: np.ndarray | None = None):
        """添加新跟踪点（从主线程调用，需在线程安全上下文）。

        initial_world_xyz: EKF 初始 3D 世界坐标 [X,Y,Z]，提供则启用 EKF 模式。
        """
        if len(self._trackers) >= 5:
            logger.warning("event=tracker_add_rejected reason=max_5")
            return
        cam_params = self._calculator.camera_params if initial_world_xyz is not None else None
        tracker = PointTracker(init_frame, pixel, init_distance, frame_idx,
                               camera_params=cam_params,
                               initial_world_xyz=initial_world_xyz,
                               ground_elevation=self._ground_elevation)
        self._trackers.append(tracker)
        self._tracking_active = True
        log_event(logger, logging.INFO, "tracker_added",
                  point_id=len(self._trackers) - 1,
                  init_distance=init_distance, frame_idx=frame_idx,
                  ekf_mode=initial_world_xyz is not None)

        if self._triangulator is None:
            self._triangulator = MultiViewTriangulator(
                self._calculator.camera_params, self._ground_elevation)

        t_idx = len(self._trackers) - 1
        self._tracking_frames[t_idx] = deque([{
            "pixel": pixel, "pose": pose,
            "frame_idx": frame_idx,
        }], maxlen=30)

    def start_tracking(self, init_frame: np.ndarray, points: list[tuple],
                       distances: list[float], frame_idx: int, pose,
                       world_coords_list: list | None = None):
        """批量开始跟踪。

        world_coords_list: 每个点的初始 3D 世界坐标 [X,Y,Z] 列表，提供则启用 EKF 模式。
        """
        self._trackers.clear()
        self._tracking_frames.clear()
        cam_params = self._calculator.camera_params if world_coords_list else None
        for t_idx, (pt, dist) in enumerate(zip(points, distances)):
            wc = world_coords_list[t_idx] if world_coords_list else None
            tracker = PointTracker(init_frame, pt, dist, frame_idx,
                                   camera_params=cam_params,
                                   initial_world_xyz=wc,
                                   ground_elevation=self._ground_elevation)
            self._trackers.append(tracker)
            self._tracking_frames[t_idx] = deque([{
                "pixel": pt, "pose": pose,
                "frame_idx": frame_idx,
            }], maxlen=30)
        self._tracking_active = True
        bind_context(worker="tracking", n_points=len(points))
        log_event(logger, logging.INFO, "tracking_start",
                  n_points=len(points), frame_idx=frame_idx,
                  distances=[round(d, 2) for d in distances],
                  ekf_mode=world_coords_list is not None)

        if self._triangulator is None:
            self._triangulator = MultiViewTriangulator(
                self._calculator.camera_params, self._ground_elevation)

    def stop_tracking(self):
        """停止跟踪，批量精化"""
        self._tracking_active = False
        log_event(logger, logging.INFO, "tracking_stop",
                  n_points=len(self._trackers), alive=self.alive_count())
        if self._triangulator:
            for t_idx, frames in list(self._tracking_frames.items()):
                if len(frames) < 4:
                    continue
                if t_idx >= len(self._trackers):
                    continue
                refined = self._triangulator.refine(frames)
                if refined and refined.get("reprojection_error", 999) < 2.0:
                    d_tri = refined["slant_distance"]
                    d_gp = self._trackers[t_idx].current_distance
                    if d_gp > 0 and abs(d_tri - d_gp) / d_gp > 0.05:
                        self.status_ready.emit(
                            f"精化完成(点{t_idx + 1}): 三角化={d_tri:.1f}m vs 地平面={d_gp:.1f}m (偏差>5%)")
                    else:
                        self.status_ready.emit(
                            f"精化完成(点{t_idx + 1}): {d_tri:.1f}m (校验通过)")

    def clear(self):
        self._trackers.clear()
        self._tracking_frames.clear()
        self._triangulator = None
        self._tracking_active = False

    def alive_count(self) -> int:
        return sum(1 for t in self._trackers if not t.is_dead)

    def has_trackers(self) -> bool:
        return len(self._trackers) > 0

    @property
    def ground_elevation(self) -> float:
        return self._ground_elevation
