"""gps_utils 单元测试 — Haversine 距离精度与参考距离计算"""
import math
import pytest
from src.utils.gps_utils import GeodeticCoord, haversine_distance, calculate_reference_distances


class TestGeodeticCoord:
    def test_valid_coord(self):
        coord = GeodeticCoord(latitude=34.67, longitude=109.85, altitude=370)
        assert coord.is_valid() is True

    def test_invalid_latitude(self):
        coord = GeodeticCoord(latitude=91, longitude=0, altitude=0)
        assert coord.is_valid() is False

    def test_invalid_longitude(self):
        coord = GeodeticCoord(latitude=0, longitude=181, altitude=0)
        assert coord.is_valid() is False

    def test_boundary_values(self):
        assert GeodeticCoord(latitude=90, longitude=180, altitude=0).is_valid()
        assert GeodeticCoord(latitude=-90, longitude=-180, altitude=0).is_valid()


class TestHaversine:
    def test_same_point_zero_distance(self):
        d = haversine_distance(34.67, 109.85, 34.67, 109.85)
        assert abs(d) < 0.01

    def test_known_distance_pole_to_equator(self):
        """北极到赤道 ≈ 10,000 km (四分之一周长)"""
        d = haversine_distance(90, 0, 0, 0)
        assert abs(d - 10018754) < 50000  # ~10,018 km

    def test_short_distance(self):
        """两坦克标定点间距离 ≈ 几十米"""
        # tank1: 34.67543668, 109.84734607
        # tank2: 34.67467122, 109.8480606
        d = haversine_distance(34.67543668, 109.84734607, 34.67467122, 109.8480606)
        assert 50 < d < 200  # 应在几十到几百米之间


class TestCalculateReferenceDistances:
    def test_basic_reference(self):
        cam_gps = GeodeticCoord(latitude=34.67, longitude=109.85, altitude=370)
        pt_gps = GeodeticCoord(latitude=34.68, longitude=109.86, altitude=370)
        ref = calculate_reference_distances(cam_gps, pt_gps, pose_height=200, ground_elevation=0)
        assert "horizontal_distance" in ref
        assert "slant_gps" in ref
        assert "slant_mixed" in ref
        assert ref["slant_mixed"] > ref["horizontal_distance"]  # 斜距 > 水平距

    def test_same_gps_zero_horizontal(self):
        cam_gps = GeodeticCoord(latitude=34.67, longitude=109.85, altitude=370)
        pt_gps = GeodeticCoord(latitude=34.67, longitude=109.85, altitude=370)
        ref = calculate_reference_distances(cam_gps, pt_gps, pose_height=200)
        assert abs(ref["horizontal_distance"]) < 0.01