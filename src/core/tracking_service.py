"""视频跟踪与多帧三角化 — 纯 Python 业务逻辑，无 Qt 依赖"""
import numpy as np
import cv2
from typing import Optional

from src.pose.pose_model import DronePose
from src.ranging.camera_model import CameraParams
from src.ranging.triangulator import MultiViewTriangulator


def ncc_locate(gray: np.ndarray, template: np.ndarray,
               guess, search_range: int = 50):
    """NCC 模板匹配，在 guess ±search_range 区域内搜索，返回 (x, y) 或 None"""
    h, w = gray.shape
    th, tw = template.shape
    x0 = max(0, int(guess[0]) - search_range)
    y0 = max(0, int(guess[1]) - search_range)
    x1 = min(w, int(guess[0]) + search_range)
    y1 = min(h, int(guess[1]) + search_range)
    if x1 - x0 < tw or y1 - y0 < th:
        return None
    search = gray[y0:y1, x0:x1]
    result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    if max_val < 0.4:
        return None
    return (x0 + max_loc[0] + tw // 2, y0 + max_loc[1] + th // 2)


def multi_frame_ranging(
    video_path: str,
    current_frame: np.ndarray,
    click_x: int,
    click_y: int,
    pose_at_index_fn,  # callable: frame_idx -> DronePose | None
    active_camera: CameraParams,
    ground_elevation: float,
    target_frame: int,
    total_frames: int,
    pose_count_fn,  # callable: -> int
) -> dict | None:
    """多帧窗口追踪 + 三角化 → WorldPointEKF 初始化服务。

    从暂停帧 F 前后各 15 帧窗口中收集多视角观测，
    通过 MultiViewTriangulator 获得初始 3D 世界坐标，
    喂给 WorldPointEKF 构造函数。在线跟踪阶段由 EKF 主导。

    Args:
        pose_at_index_fn: 获取指定帧号的姿态（来自 PosePanel 或 PoseSequence）
        pose_count_fn: 获取姿态总数
        其他参数同 MainWindow._do_multi_frame_ranging

    Returns:
        dict with triangulation result fields (world_coords 用于 EKF 初始化),
        or None to fallback single-frame
    """
    if pose_count_fn() == 0 or current_frame is None:
        return None

    h, w = current_frame.shape[:2]
    gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
    r = 15
    x0, x1 = max(0, click_x - r), min(w, click_x + r + 1)
    y0, y1 = max(0, click_y - r), min(h, click_y + r + 1)
    template = gray[y0:y1, x0:x1].copy()
    if template.shape[0] < 5 or template.shape[1] < 5:
        return None

    start_frame = max(0, target_frame - 15)
    end_frame = min(target_frame + 15, total_frames - 1)

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    ret, frame = cap.read()
    if not ret:
        cap.release()
        return None

    start_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    init_pt = ncc_locate(start_gray, template, (click_x, click_y))
    if init_pt is None:
        start_frame = max(0, target_frame - 5)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        ret, frame = cap.read()
        if ret:
            start_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            init_pt = ncc_locate(start_gray, template, (click_x, click_y))
    if init_pt is None:
        cap.release()
        return None

    lk_params = dict(winSize=(31, 31), maxLevel=3,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    observations = []
    pose0 = pose_at_index_fn(start_frame)
    if pose0 is not None:
        observations.append({
            "pixel": (round(init_pt[0]), round(init_pt[1])),
            "pose": pose0, "frame_idx": start_frame,
        })

    prev_gray = start_gray
    prev_pts = np.array([[init_pt]], dtype=np.float32)

    for frame_idx in range(start_frame + 1, end_frame + 1):
        ret, frame = cap.read()
        if not ret:
            break
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        next_pts, status, _err = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, prev_pts, None, **lk_params)
        if status[0, 0] != 1:
            prev_gray = curr_gray
            continue

        pt = (float(next_pts[0, 0, 0]), float(next_pts[0, 0, 1]))
        back_pts, back_s, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray, prev_gray, next_pts, None, **lk_params)
        fb_err = np.linalg.norm(back_pts[0] - prev_pts[0]) if back_s[0, 0] == 1 else 999.0
        quality = max(0.0, 1.0 - fb_err / 1.0) if fb_err < 1.0 else 0.0

        if quality >= 0.3:
            pose = pose_at_index_fn(frame_idx)
            if pose is not None:
                observations.append({
                    "pixel": (round(pt[0]), round(pt[1])),
                    "pose": pose, "frame_idx": frame_idx,
                })

        prev_gray = curr_gray
        prev_pts = next_pts

    cap.release()

    obs_at_F = None
    for obs in observations:
        if obs["frame_idx"] == target_frame:
            obs_at_F = obs
            break
    if obs_at_F is None and observations:
        obs_at_F = min(observations, key=lambda o: abs(o["frame_idx"] - target_frame))

    deviation = 0.0
    if obs_at_F:
        deviation = np.sqrt((obs_at_F["pixel"][0] - click_x) ** 2 +
                            (obs_at_F["pixel"][1] - click_y) ** 2)

    if len(observations) < 2:
        return None

    triangulator = MultiViewTriangulator(active_camera, ground_elevation)
    result = triangulator.solve(observations)
    if result is None:
        return None
    if len(observations) >= 4:
        refined = triangulator.refine(observations, result.get("world_coords"))
        if refined:
            result = refined

    result["num_obs"] = len(observations)
    result["window_size"] = end_frame - start_frame + 1
    result["deviation_at_F"] = round(deviation, 1)
    return result