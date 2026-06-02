"""P0.1 OSDLookup: 查表 + 线性插值。"""
import json
import tempfile
import pytest
from src.pose.osd_extractor import OSDLookup, OSDPreprocessor


def _make_cache(frames: list[dict]) -> str:
    """生成临时 sidecar JSON 文件。"""
    meta = {
        "version": OSDPreprocessor.CACHE_VERSION,
        "video": "test.mp4",
        "video_fps": 20,
        "total_frames": 1000,
        "extraction_method": "multi_frame_median",
        "window_size": 5,
        "stride": 30,
        "extracted_at": "2026-06-02T00:00:00",
        "elapsed_seconds": 0.0,
        "samples_extracted": len(frames),
        "samples_requested": len(frames),
        "cancelled": False,
        "frames": frames,
    }
    f = tempfile.NamedTemporaryFile("w", suffix=".osd.json", delete=False)
    json.dump(meta, f)
    f.close()
    return f.name


def _frame(idx, h=400.0, lon=109.0, conf=1.0):
    return {"frame_idx": idx, "azimuth_angle": 0.0, "pitch_angle": -30.0, "roll_angle": 0.0,
            "zoom": 1.0, "longitude": lon, "latitude": 34.0, "height": h, "confidence": conf}


def test_lookup_exact_match():
    path = _make_cache([_frame(0, h=361), _frame(30, h=365), _frame(60, h=370)])
    lk = OSDLookup(path)
    p = lk.get_pose_at(30)
    assert p["height"] == 365
    assert p["longitude"] == 109.0


def test_lookup_dyt_label_swap():
    """DYT 标签 E=lat, N=lon — OSDPreprocessor 应按此语义写入 cache。"""
    # 这里仅测 lookup 的读路径, 确认字段名一致
    path = _make_cache([_frame(0, h=361, lon=109.85), _frame(30, h=365, lon=109.86)])
    lk = OSDLookup(path)
    p = lk.get_pose_at(0)
    assert p["longitude"] == 109.85
    assert p["latitude"] == 34.0


def test_lookup_linear_interpolation():
    path = _make_cache([_frame(0, h=361), _frame(30, h=365)])
    lk = OSDLookup(path)
    p = lk.get_pose_at(15)
    # 中点插值
    assert abs(p["height"] - 363.0) < 0.01


def test_lookup_extrapolation_before():
    """frame_idx 小于最早采样 → 用最早一帧。"""
    path = _make_cache([_frame(0, h=361), _frame(30, h=365)])
    lk = OSDLookup(path)
    p = lk.get_pose_at(-5)
    assert p["height"] == 361


def test_lookup_extrapolation_after():
    """frame_idx 大于最晚采样 → 用最晚一帧。"""
    path = _make_cache([_frame(0, h=361), _frame(30, h=365)])
    lk = OSDLookup(path)
    p = lk.get_pose_at(1000)
    assert p["height"] == 365


def test_lookup_partial_none_falls_back():
    """某字段两帧都 None → 返回 None; 一帧有值 → 用有值的。"""
    frames = [
        _frame(0, h=361),
        {**_frame(30, h=365), "height": None},  # height 缺失
    ]
    path = _make_cache(frames)
    lk = OSDLookup(path)
    p = lk.get_pose_at(15)  # 0~30 中点
    # height 缺失 → 应回退到任一有效值 (这里只有 f0.height=361 有效)
    assert p["height"] == 361


def test_lookup_empty_returns_none():
    path = _make_cache([])
    lk = OSDLookup(path)
    assert not lk.has_data()
    assert lk.get_pose_at(0) is None


def test_lookup_meta_exposed():
    path = _make_cache([_frame(0, h=361), _frame(30, h=365)])
    lk = OSDLookup(path)
    assert lk.meta["total_frames"] == 1000
    assert lk.meta["stride"] == 30


def test_cache_path_for():
    """视频名 + .osd.json sidecar。"""
    p = OSDPreprocessor.cache_path_for("/tmp/test.mp4")
    assert p.endswith(".mp4.osd.json")
    p2 = OSDPreprocessor.cache_path_for("foo.avi")
    assert p2.endswith(".avi.osd.json")
