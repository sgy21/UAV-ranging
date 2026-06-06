"""Pose 序列时域平滑 — RTS Kalman 前向-后向最优平滑器。

原理：视频预处理后拥有完整姿态序列（~1700 采样点），可以对每条信号独立做
前向卡尔曼滤波 + RTS 后向平滑，将 OCR 随机噪声降低 ~10 倍。

恒速模型 (constant-velocity):
  状态 x = [position, velocity]^T
  状态转移: F = [[1, dt], [0, 1]]
  过程噪声: Q = σ_proc² · [[dt³/3, dt²/2], [dt²/2, dt]]
  观测: H = [1, 0], R = σ_meas²

NaN 处理: NaN 采样点只做预测不做更新，后向平滑自动填补。
"""

import numpy as np
from typing import Optional


def rts_smooth_1d(
    measurements: np.ndarray,
    dt: float,
    process_noise: float,
    measurement_noise: float,
    min_valid: int = 3,
) -> np.ndarray:
    """Rauch-Tung-Striebel 固定区间平滑器（1D 恒速模型）。

    Returns float32 1D 数组（仅位置分量），与输入同形。
    需要协方差请用 rts_smooth_1d_with_cov()。
    """
    result = rts_smooth_1d_with_cov(measurements, dt, process_noise,
                                     measurement_noise, min_valid)
    return result[0] if result is not None else measurements.copy()


def rts_smooth_1d_with_cov(
    measurements: np.ndarray,
    dt: float,
    process_noise: float,
    measurement_noise: float,
    min_valid: int = 3,
):
    """RTS 固定区间平滑器（返回协方差版本）。

    Args:
        measurements: float32 1D 数组, NaN=缺失
        dt: 采样间隔 (秒)
        process_noise: 过程噪声方差 (pos_units²)
        measurement_noise: 测量噪声方差 (pos_units²)
        min_valid: 小于此有效点数则跳过平滑

    Returns:
        (x_smooth, P_smooth): x_smooth 为 float32 1D 位置数组,
        P_smooth 为 float32 1D 位置方差数组。有效点数不足时返回 None。
    """
    n = len(measurements)
    valid_mask = ~np.isnan(measurements)
    n_valid = int(valid_mask.sum())

    if n_valid < min_valid:
        return None

    first = int(np.argmax(valid_mask))

    dt2 = dt * dt
    F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
    Q = process_noise * np.array([
        [dt2 * dt / 3.0, dt2 / 2.0],
        [dt2 / 2.0, dt],
    ], dtype=np.float64)
    H = np.array([[1.0, 0.0]], dtype=np.float64)
    R_val = float(measurement_noise)
    I2 = np.eye(2, dtype=np.float64)

    # ── 前向 Kalman 滤波 ──────────────────────────────────────
    x_f = np.zeros((n, 2), dtype=np.float64)
    P_f = np.zeros((n, 2, 2), dtype=np.float64)

    x = np.array([float(measurements[first]), 0.0], dtype=np.float64)
    P = np.eye(2, dtype=np.float64) * R_val

    for i in range(first + 1):
        x_f[i] = x
        P_f[i] = P

    for k in range(first + 1, n):
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q

        if valid_mask[k]:
            y = float(measurements[k]) - float((H @ x_pred)[0])
            S = float((H @ P_pred @ H.T)[0, 0]) + R_val
            K = (P_pred @ H.T).flatten() / S
            x = x_pred + K * y
            P = (I2 - np.outer(K, H)) @ P_pred
        else:
            x = x_pred
            P = P_pred

        x_f[k] = x
        P_f[k] = P

    # ── 后向 RTS 平滑 ─────────────────────────────────────────
    x_s = np.zeros((n, 2), dtype=np.float64)
    P_s = np.zeros((n, 2, 2), dtype=np.float64)
    x_s[-1] = x_f[-1]
    P_s[-1] = P_f[-1]

    for k in range(n - 2, -1, -1):
        x_pred = F @ x_f[k]
        P_pred = F @ P_f[k] @ F.T + Q
        G = P_f[k] @ F.T @ np.linalg.inv(P_pred)
        x_s[k] = x_f[k] + G @ (x_s[k + 1] - x_pred)
        P_s[k] = P_f[k] + G @ (P_s[k + 1] - P_pred) @ G.T

    return (x_s[:, 0].astype(np.float32),
            P_s[:, 0, 0].astype(np.float32))


# ── 姿态信号默认噪声参数 ─────────────────────────────────────────
# 各参数物理单位和典型噪声量级不同，需分别标定。

DEFAULT_PARAMS = {
    "azimuth":    {"proc": 0.01,  "meas": 0.05},    # deg: 慢转, OCR 精度 ~0.2°
    "pitch":      {"proc": 0.01,  "meas": 0.05},
    "roll":       {"proc": 0.005, "meas": 0.03},    # deg: 横滚最稳定
    "zoom":       {"proc": 0.001, "meas": 0.01},    # 倍数: 几乎不变
    "longitude":  {"proc": 1e-8,  "meas": 1e-6},    # deg: GPS 极稳定
    "latitude":   {"proc": 1e-8,  "meas": 1e-6},
    "height":     {"proc": 0.5,   "meas": 25.0},    # m: σ_meas≈5m, 慢爬升
}


def smooth_pose_arrays(
    azimuth: np.ndarray,
    pitch: np.ndarray,
    roll: np.ndarray,
    zoom: np.ndarray,
    longitude: np.ndarray,
    latitude: np.ndarray,
    height: np.ndarray,
    dt: float,
    params: Optional[dict] = None,
) -> tuple[np.ndarray, ...]:
    """对 7 条姿态信号逐一做 RTS 平滑。

    Args:
        azimuth ~ height: float32 1D 数组, NaN=缺失
        dt: 采样间隔 (秒) = stride / fps
        params: 可选, 覆盖默认噪声参数, 同 DEFAULT_PARAMS 结构

    Returns:
        7 个 float32 数组 (与原数组同长度)
    """
    cfg = DEFAULT_PARAMS if params is None else params

    def smooth_one(arr: np.ndarray, key: str) -> np.ndarray:
        p = cfg.get(key, {"proc": 0.01, "meas": 0.1})
        return rts_smooth_1d(arr, dt, p["proc"], p["meas"])

    return (
        smooth_one(azimuth, "azimuth"),
        smooth_one(pitch, "pitch"),
        smooth_one(roll, "roll"),
        smooth_one(zoom, "zoom"),
        smooth_one(longitude, "longitude"),
        smooth_one(latitude, "latitude"),
        smooth_one(height, "height"),
    )


def smooth_pose_arrays_with_cov(
    azimuth: np.ndarray,
    pitch: np.ndarray,
    roll: np.ndarray,
    zoom: np.ndarray,
    longitude: np.ndarray,
    latitude: np.ndarray,
    height: np.ndarray,
    dt: float,
    params: Optional[dict] = None,
):
    """对 7 条姿态信号逐一做 RTS 平滑，同时返回平滑后位置协方差。

    Returns:
        tuple[7 个 float32 信号数组, 7 个 float32 位置方差数组]
        协方差数组与对应信号数组同长度，无效点处为 NaN。
    """
    cfg = DEFAULT_PARAMS if params is None else params
    n = len(azimuth)
    result_signals = []
    result_covs = []

    for key, arr in [
        ("azimuth", azimuth), ("pitch", pitch), ("roll", roll),
        ("zoom", zoom), ("longitude", longitude), ("latitude", latitude),
        ("height", height),
    ]:
        p = cfg.get(key, {"proc": 0.01, "meas": 0.1})
        r = rts_smooth_1d_with_cov(arr, dt, p["proc"], p["meas"])
        if r is not None:
            result_signals.append(r[0])
            result_covs.append(r[1])
        else:
            result_signals.append(arr.copy())
            result_covs.append(np.full(n, np.nan, dtype=np.float32))

    return (*result_signals, *result_covs)
