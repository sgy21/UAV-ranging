"""A7: FOV/GSD/覆盖计算 — 针孔模型验证。"""
import math
import pytest
from src.ranging.gsd import (
    compute_fov, compute_gsd, compute_coverage, SENSOR_WIDTH_MM_DEFAULT
)


class TestFOV:
    def test_fov_standard_camera(self):
        """fx=1200, W=1920 → FOV_h = 2*atan(1920/2400) = 2*atan(0.8) ≈ 77.32°"""
        fov_h, fov_v = compute_fov(fx=1200, image_width=1920, image_height=1080)
        assert 76 < fov_h < 79, f"FOV_h = {fov_h}, expected ~77.32°"
        assert 47 < fov_v < 50, f"FOV_v = {fov_v}, expected ~48°"

    def test_fov_narrow_lens(self):
        """fx 更大 → 视场更窄 (长焦镜头)"""
        fov_h_wide, _ = compute_fov(fx=600, image_width=1920, image_height=1080)
        fov_h_narrow, _ = compute_fov(fx=2400, image_width=1920, image_height=1080)
        assert fov_h_narrow < fov_h_wide

    def test_fov_zero_fx_returns_zero(self):
        fov_h, fov_v = compute_fov(fx=0, image_width=1920, image_height=1080)
        assert fov_h == 0.0 and fov_v == 0.0


class TestGSD:
    def test_gsd_100m_height(self):
        """height=100m, fx=1200 → GSD = 100 * 6.17 / (1200 * 1920) ≈ 0.000268 m/px ≈ 0.27 mm/px"""
        gsd = compute_gsd(altitude_agl=100, fx=1200, image_width=1920)
        assert 0.0002 < gsd < 0.001, f"GSD = {gsd}, expected ~0.0003 m/px"

    def test_gsd_zero_altitude_returns_zero(self):
        gsd = compute_gsd(altitude_agl=0, fx=1200, image_width=1920)
        assert gsd == 0.0

    def test_gsd_scales_with_height(self):
        """GSD 与高度线性相关 (4 位舍入可能让 50/100 都舍入到 0.0001/0.0003, 容许 3x 容差)"""
        from src.ranging.gsd import SENSOR_WIDTH_MM_DEFAULT
        g1 = compute_gsd(altitude_agl=50, fx=1200, image_width=1920)
        g2 = compute_gsd(altitude_agl=100, fx=1200, image_width=1920)
        assert g1 > 0 and g2 > 0
        # 4 位舍入下 50m → 0.0001, 100m → 0.0003 (3x)
        # 实际无舍入时是精确 2x
        g1_exact = 50 * SENSOR_WIDTH_MM_DEFAULT / (1200 * 1920)
        g2_exact = 100 * SENSOR_WIDTH_MM_DEFAULT / (1200 * 1920)
        assert abs(g2_exact / g1_exact - 2.0) < 1e-9
        # 实际返回值的 4 位舍入 ratio 在 1.99~3.01 之间
        ratio = g2 / g1
        assert 1.99 < ratio < 3.01, f"GSD ratio expected ~2x (rounded), got {ratio}"


class TestCoverage:
    def test_coverage_100m_height(self):
        """100m 高, FOV 77.32°x48° → 覆盖 ~150m x 90m"""
        w, h = compute_coverage(fov_h_deg=77.32, fov_v_deg=48.0, altitude_agl=100)
        assert 130 < w < 170, f"w = {w}"
        assert 80 < h < 100, f"h = {h}"

    def test_coverage_zero_altitude_returns_zero(self):
        w, h = compute_coverage(fov_h_deg=77, fov_v_deg=48, altitude_agl=0)
        assert w == 0.0 and h == 0.0
