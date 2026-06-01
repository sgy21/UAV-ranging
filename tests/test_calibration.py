"""calibration 单元测试 — 标定点管理 CRUD"""
import json
import pytest
from pathlib import Path
from src.utils.calibration import CalibrationManager, CalibrationPoint


@pytest.fixture
def tmp_calib_file(tmp_path):
    """创建临时标定点文件"""
    calib_path = tmp_path / "calibration_points.json"
    data = {
        "标定点": [
            {"名称": "GCP-1", "纬度": 34.67, "经度": 109.85, "海拔": 370, "描述": "跑道东南角"},
        ]
    }
    calib_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return calib_path


class TestCalibrationManager:
    def test_load_existing(self, tmp_calib_file):
        mgr = CalibrationManager(tmp_calib_file)
        assert len(mgr.points) == 1
        assert mgr.points[0].name == "GCP-1"

    def test_find_existing(self, tmp_calib_file):
        mgr = CalibrationManager(tmp_calib_file)
        cp = mgr.find("GCP-1")
        assert cp is not None
        assert cp.latitude == 34.67

    def test_find_missing(self, tmp_calib_file):
        mgr = CalibrationManager(tmp_calib_file)
        assert mgr.find("不存在") is None

    def test_add_new_point(self, tmp_calib_file):
        mgr = CalibrationManager(tmp_calib_file)
        result = mgr.add("GCP-2", 34.68, 109.86, 369, "跑道西北角")
        assert result is True
        assert len(mgr.points) == 2
        # 持久化验证
        mgr2 = CalibrationManager(tmp_calib_file)
        assert len(mgr2.points) == 2

    def test_add_duplicate_fails(self, tmp_calib_file):
        mgr = CalibrationManager(tmp_calib_file)
        result = mgr.add("GCP-1", 0, 0, 0, "")
        assert result is False

    def test_remove_point(self, tmp_calib_file):
        mgr = CalibrationManager(tmp_calib_file)
        result = mgr.remove("GCP-1")
        assert result is True
        assert len(mgr.points) == 0

    def test_remove_missing_fails(self, tmp_calib_file):
        mgr = CalibrationManager(tmp_calib_file)
        result = mgr.remove("不存在")
        assert result is False

    def test_update_point(self, tmp_calib_file):
        mgr = CalibrationManager(tmp_calib_file)
        mgr.update("GCP-1", latitude=35.0)
        cp = mgr.find("GCP-1")
        assert cp.latitude == 35.0

    def test_as_gps_dict(self, tmp_calib_file):
        mgr = CalibrationManager(tmp_calib_file)
        cp = mgr.find("GCP-1")
        gps = cp.as_gps_dict()
        assert gps["latitude"] == 34.67
        assert gps["longitude"] == 109.85
        assert gps["altitude"] == 370