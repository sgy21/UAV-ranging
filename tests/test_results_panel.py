"""ResultsPanel: _make_row 提取多帧三角化字段 (静态测试, 不实例化 QWidget)。"""
from src.gui.results_panel import ResultsPanel, _COLS, _COL_KEYS

_make_row = ResultsPanel._make_row


def test_make_row_pulls_tri_result_fields():
    tri = {
        "reprojection_error": 0.42,
        "baseline": 12.3,
        "num_frames": 7,
    }
    row = _make_row(1, (524, 380), {
        "slant_distance": 487.3,
        "horizontal_distance": 451.2,
        "fused_distance": 487.3,
        "geometric_distance": 451.2,
        "height_diff": 180.5,
        "uncertainty": 5.2,
        "target_world_coords": (120.5, -85.3, 0.0),
        "method": "多帧(7,基线12.3m,reproj0.4px)",
        "tri_result": tri,
        "frame_idx": 100,
    })
    assert row["reproj_err"] == 0.42
    assert row["baseline"] == 12.3
    assert row["num_frames"] == 7
    assert "多帧" in row["method"]


def test_make_row_no_tri_result_uses_none():
    row = _make_row(1, (100, 200), {
        "slant_distance": 100.0, "horizontal_distance": 95.0,
        "fused_distance": 100.0, "geometric_distance": 95.0,
        "height_diff": 30.0, "uncertainty": 2.0,
        "target_world_coords": (0, 0, 0),
        "method": "地平面",
    })
    assert row["reproj_err"] is None
    assert row["baseline"] is None
    assert row["num_frames"] is None


def test_results_table_columns_count():
    """新加 3 列: reproj/baseline/num_frames。"""
    assert len(_COLS) == len(_COL_KEYS)
    assert "reproj(px)" in _COLS
    assert "基线(m)" in _COLS
    assert "帧数" in _COLS
    assert "reproj_err" in _COL_KEYS
    assert "baseline" in _COL_KEYS
    assert "num_frames" in _COL_KEYS

