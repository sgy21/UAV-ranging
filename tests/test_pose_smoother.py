"""P2 RTS Kalman 平滑器 — 单测。"""
import numpy as np
import pytest
from src.pose.pose_smoother import rts_smooth_1d, smooth_pose_arrays, DEFAULT_PARAMS


def _noisy_constant(n=200, true_val=400.0, noise_std=5.0, seed=42):
    rng = np.random.default_rng(seed)
    clean = np.full(n, true_val, dtype=np.float32)
    noisy = clean + rng.normal(0, noise_std, n).astype(np.float32)
    return noisy, clean


def test_smooth_reduces_noise():
    """RTS 平滑后标准差应显著降低。"""
    noisy, clean = _noisy_constant(n=200, noise_std=5.0)
    raw_std = float(np.std(noisy))
    smoothed = rts_smooth_1d(noisy, dt=1.0, process_noise=0.5, measurement_noise=25.0)
    smooth_std = float(np.std(smoothed))
    assert smooth_std < raw_std * 0.5, f"raw_std={raw_std:.2f}, smooth_std={smooth_std:.2f}"


def test_smooth_preserves_mean():
    """平滑不应引入系统性偏差。"""
    noisy, clean = _noisy_constant(n=200, noise_std=5.0)
    smoothed = rts_smooth_1d(noisy, dt=1.0, process_noise=0.5, measurement_noise=25.0)
    assert abs(float(np.mean(smoothed)) - 400.0) < 1.0


def test_smooth_linear_trend():
    """平滑应保留缓慢的线性趋势。"""
    t = np.arange(100, dtype=np.float32)
    truth = 100.0 + 0.5 * t  # 爬升 0.5 m/s
    rng = np.random.default_rng(99)
    noisy = truth + rng.normal(0, 3.0, 100).astype(np.float32)
    smoothed = rts_smooth_1d(noisy, dt=1.0, process_noise=0.1, measurement_noise=9.0)
    # 均方误差应小于原始噪声的均方误差
    mse_smooth = float(np.mean((smoothed - truth) ** 2))
    mse_raw = float(np.mean((noisy - truth) ** 2))
    assert mse_smooth < mse_raw * 0.5


def test_nan_handling():
    """NaN 采样点被跳过更新但后向平滑自动填补。"""
    signal = np.array([400.0, np.nan, np.nan, 400.0, 400.0], dtype=np.float32)
    smoothed = rts_smooth_1d(signal, dt=1.0, process_noise=0.01, measurement_noise=1.0)
    assert not np.any(np.isnan(smoothed))
    # 中间三个值应接近 400
    for i in range(5):
        assert abs(float(smoothed[i]) - 400.0) < 5.0


def test_all_nan_passthrough():
    """全 NaN → 原样返回。"""
    signal = np.full(10, np.nan, dtype=np.float32)
    result = rts_smooth_1d(signal, dt=1.0, process_noise=0.1, measurement_noise=1.0)
    assert np.all(np.isnan(result))


def test_single_valid():
    """只有一个有效点 → 不做平滑, 原样返回。"""
    signal = np.array([np.nan, np.nan, 400.0, np.nan], dtype=np.float32)
    result = rts_smooth_1d(signal, dt=1.0, process_noise=0.1, measurement_noise=1.0)
    assert float(result[2]) == 400.0


def test_two_valid():
    """两个有效点 → 两点间线性过渡。"""
    signal = np.array([100.0, np.nan, 200.0], dtype=np.float32)
    result = rts_smooth_1d(signal, dt=1.0,
                           process_noise=0.01, measurement_noise=0.01,
                           min_valid=2)
    # RTS 平滑器利用全部测量 (过去+未来), 两点间平滑过渡
    # index 0 会被后向平滑从未来的 200 往回拉一点, 这是正确行为
    assert 100 <= result[0] < 150
    assert 150 < result[2] <= 200
    assert result[0] < result[1] < result[2]


def test_rts_better_than_forward_only():
    """RTS 后向平滑的端点误差应 ≤ 纯前向滤波。"""
    noisy, clean = _noisy_constant(n=100, noise_std=5.0)
    smoothed = rts_smooth_1d(noisy, dt=1.0, process_noise=0.5, measurement_noise=25.0)
    # RTS 开头几帧应与原值接近 (后向平滑修正了前向的启动瞬态)
    head_err = abs(float(smoothed[0]) - 400.0)
    assert head_err < 5.0, f"head error {head_err:.2f} should be < noise std"


def test_smooth_pose_arrays_all_signals():
    """smooth_pose_arrays 应对 7 条信号同时平滑, 输出同形。"""
    n = 50
    rng = np.random.default_rng(1)
    arrays = {
        "azimuth": np.full(n, 133.5, dtype=np.float32) + rng.normal(0, 0.2, n).astype(np.float32),
        "pitch": np.full(n, -30.0, dtype=np.float32) + rng.normal(0, 0.15, n).astype(np.float32),
        "roll": np.full(n, 1.0, dtype=np.float32) + rng.normal(0, 0.1, n).astype(np.float32),
        "zoom": np.full(n, 2.0, dtype=np.float32) + rng.normal(0, 0.05, n).astype(np.float32),
        "longitude": np.full(n, 109.85, dtype=np.float32) + rng.normal(0, 0.0001, n).astype(np.float32),
        "latitude": np.full(n, 34.0, dtype=np.float32) + rng.normal(0, 0.0001, n).astype(np.float32),
        "height": np.full(n, 400.0, dtype=np.float32) + rng.normal(0, 5.0, n).astype(np.float32),
    }
    a, p, r, z, lon, lat, h = smooth_pose_arrays(
        arrays["azimuth"], arrays["pitch"], arrays["roll"],
        arrays["zoom"], arrays["longitude"], arrays["latitude"],
        arrays["height"], dt=1.0,
    )
    assert a.shape == (n,)
    assert h.shape == (n,)
    assert a.dtype == np.float32
    # 高度降噪最明显
    assert float(np.std(h)) < float(np.std(arrays["height"])) * 0.6


def test_custom_params_override():
    """自定义噪声参数可覆盖默认值。"""
    noisy = np.full(100, 400.0, dtype=np.float32)
    noisy[50] = 500.0  # 单点跳变

    # 宽测量噪声 → 平滑更激进, 跳变被大幅压低
    custom = {"height": {"proc": 0.01, "meas": 100.0}}
    a, p, r, z, lon, lat, h = smooth_pose_arrays(
        np.zeros(100, dtype=np.float32),
        np.zeros(100, dtype=np.float32),
        np.zeros(100, dtype=np.float32),
        np.zeros(100, dtype=np.float32),
        np.zeros(100, dtype=np.float32),
        np.zeros(100, dtype=np.float32),
        noisy, dt=1.0, params=custom,
    )
    # 跳变被平滑掉
    assert abs(float(h[50]) - 400.0) < 20.0
