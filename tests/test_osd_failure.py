"""A6: OSD 失败显式化 — 返回 None/标记, 不再静默 0.0。"""
import numpy as np
import pytest
from unittest.mock import patch
from src.pose.osd_extractor import OSDExtractor


def _make_blank_frame(h=1080, w=1920):
    return np.zeros((h, w, 3), dtype=np.uint8)


def _mock_ocr_returning_nothing(*args, **kwargs):
    return []


def _mock_ocr_returning_garbage(*args, **kwargs):
    return [("???", 0.5)]


class TestOSDExplicitFailure:
    def test_ocr_failure_returns_none_not_zero(self):
        """OCR 全部失败时, 角度字段应为 None (非 0.0)"""
        with patch.object(OSDExtractor, "_ocr_texts", _mock_ocr_returning_nothing):
            ext = OSDExtractor(frame_width=1920, frame_height=1080)
            result = ext.extract(_make_blank_frame())
        assert result["姿态"]["azimuth_angle"] is None
        assert result["姿态"]["pitch_angle"] is None
        assert result["_ocr_success"] is False

    def test_ocr_partial_success_marks_success(self):
        """部分成功也算成功 (用户可见的 OCR 状态)"""
        def _partial(*args, **kwargs):
            return [("方位角度 25.5", 0.9)]
        with patch.object(OSDExtractor, "_ocr_texts", _partial):
            ext = OSDExtractor(frame_width=1920, frame_height=1080)
            result = ext.extract(_make_blank_frame())
        assert result["_ocr_success"] is True
        assert result["姿态"]["azimuth_angle"] is not None

    def test_top_left_roi_uses_percentages(self):
        """顶左 ROI 不再硬编码 1920x1080 像素 — 4K 也工作"""
        ext = OSDExtractor(frame_width=3840, frame_height=2160)
        frame = _make_blank_frame(h=2160, w=3840)
        with patch.object(OSDExtractor, "_ocr_texts", _mock_ocr_returning_nothing):
            result = ext._extract_top_left_values(frame)
        assert result["longitude"] is None
        assert result["latitude"] is None
        assert result["height"] is None
