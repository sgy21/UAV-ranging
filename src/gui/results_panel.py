"""测距结果面板 — 表格展示 + 双向关联"""
from datetime import datetime

from src.utils.logger import get_logger

logger = get_logger(__name__)
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QTableWidget, QTableWidgetItem,
    QHeaderView, QPushButton, QHBoxLayout, QLabel, QMenu,
)
from PySide6.QtCore import Qt, Signal, QSettings
from PySide6.QtGui import QColor, QAction


_COLS = [
    "#", "时间", "帧", "像素X", "像素Y",
    "斜距(m)", "几何(m)", "融合(m)",
    "水平(m)", "高度差(m)", "不确定度(m)",
    "世界X", "世界Y", "世界Z",
    "质量", "方法",
    "reproj(px)", "基线(m)", "帧数",
    "参考_GPS(m)", "参考_混合(m)", "绝误(m)", "相误(%)",
]
_COL_KEYS = [
    "index", "timestamp", "frame_idx", "pixel_x", "pixel_y",
    "slant_distance", "geometric_distance", "fused_distance",
    "horizontal_distance", "height_diff", "uncertainty",
    "world_x", "world_y", "world_z",
    "quality", "method",
    "reproj_err", "baseline", "num_frames",
    "ref_dist_gps", "ref_dist_mixed", "abs_error", "rel_error_pct",
]


class ResultsPanel(QWidget):

    clear_requested = Signal()
    export_requested = Signal()
    row_selected = Signal(int)
    remove_row_requested = Signal(int)
    associate_calib_requested = Signal(int, str)  # row, gcp_name

    def __init__(self, parent=None):
        super().__init__(parent)
        self._results: list[dict] = []
        self._calib_names: list[str] = []
        self._settings = QSettings("DroneRanging", "UserPrefs")
        self._setup_ui()
        self._restore_column_widths()

    def set_calib_names(self, names: list[str]):
        self._calib_names = names

    def _restore_column_widths(self):
        widths = self._settings.value("results/column_widths", None)
        if widths is None:
            return
        try:
            widths_int = [int(w) for w in widths]
        except (TypeError, ValueError) as e:
            logger.debug("event=column_widths_restore_failed err=%s", e)
            return
        for i, w in enumerate(widths_int):
            if 0 < i < self._table.columnCount() and w > 20:
                self._table.setColumnWidth(i, w)

    def _save_column_widths(self):
        widths = [self._table.columnWidth(i) for i in range(self._table.columnCount())]
        self._settings.setValue("results/column_widths", widths)

    def closeEvent(self, event):
        self._save_column_widths()
        super().closeEvent(event)

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        title = QLabel("测距结果")
        title.setStyleSheet("font-weight: bold; font-size: 13px;")
        layout.addWidget(title)

        self._table = QTableWidget(0, len(_COLS))
        self._table.setHorizontalHeaderLabels(_COLS)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setAlternatingRowColors(True)
        self._table.verticalHeader().setVisible(False)
        self._table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._on_context_menu)
        self._table.itemSelectionChanged.connect(self._on_selection_changed)

        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for i in range(1, 5):
            header.setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
        for i in range(5, len(_COLS)):
            header.setSectionResizeMode(i, QHeaderView.ResizeMode.Stretch)

        layout.addWidget(self._table, stretch=1)

        btn_layout = QHBoxLayout()
        clear_btn = QPushButton("清空全部")
        clear_btn.clicked.connect(self._on_clear)
        export_btn = QPushButton("导出 CSV")
        export_btn.clicked.connect(self._on_export)
        btn_layout.addStretch()
        btn_layout.addWidget(clear_btn)
        btn_layout.addWidget(export_btn)
        layout.addLayout(btn_layout)

    def add_result(self, point: tuple[int, int], result: dict):
        row_data = self._make_row(len(self._results) + 1, point, result)
        self._results.append(row_data)
        self._rebuild_table()

    def update_results(self, results: list[dict]):
        self._results = list(results)
        self._rebuild_table()

    def clear(self):
        self._results.clear()
        self._table.setRowCount(0)

    @staticmethod
    def _make_row(idx: int, pt: tuple, r: dict) -> dict:
        wc = r.get('target_world_coords', (0, 0, 0))
        tri = r.get('tri_result') or {}
        return {
            "index": idx,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "frame_idx": r.get("frame_idx", 0),
            "pixel_x": pt[0], "pixel_y": pt[1],
            "slant_distance": r.get("slant_distance", 0),
            "geometric_distance": r.get("geometric_distance", 0),
            "fused_distance": r.get("fused_distance", 0),
            "horizontal_distance": r.get("horizontal_distance", 0),
            "height_diff": r.get("height_diff", 0),
            "uncertainty": r.get("uncertainty", 0),
            "world_x": float(wc[0]) if wc else 0,
            "world_y": float(wc[1]) if len(wc) > 1 else 0,
            "world_z": float(wc[2]) if len(wc) > 2 else 0,
            "quality": ResultsPanel._fmt_quality(r.get("quality")),
            "method": r.get("method", "地平面"),
            "reproj_err": tri.get("reprojection_error"),
            "baseline": tri.get("baseline"),
            "num_frames": tri.get("num_frames"),
            "ref_dist_gps": None,
            "ref_dist_mixed": None,
            "abs_error": None,
            "rel_error_pct": None,
            "_valid": r.get("valid", True),
            "_point_gps": None,
        }

    def _rebuild_table(self):
        self._table.setRowCount(len(self._results))
        for row, data in enumerate(self._results):
            invalid = not data.get("_valid", True)
            for col, key in enumerate(_COL_KEYS):
                val = data.get(key, "")
                if val is None:
                    val = "—"
                elif isinstance(val, float):
                    val = f"{val:.2f}"
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if invalid:
                    item.setForeground(QColor("#F53F3F"))
                elif col == 0:
                    item.setBackground(QColor(235, 240, 245))
                self._table.setItem(row, col, item)
        if self._results:
            self._table.scrollToBottom()

    def _on_selection_changed(self):
        rows = set(item.row() for item in self._table.selectedItems())
        if len(rows) == 1:
            self.row_selected.emit(rows.pop())

    @staticmethod
    def _fmt_quality(q) -> str:
        if q is None:
            return "—"
        if isinstance(q, str):
            return q
        try:
            v = float(q)
        except (TypeError, ValueError) as e:
            logger.debug("event=quality_format_failed value=%r err=%s", q, e)
            return str(q)
        if v >= 0.6:
            return f"正常({v:.2f})"
        elif v >= 0.3:
            return f"警告({v:.2f})"
        elif v >= 0:
            return f"丢失({v:.2f})"
        return "LOST"

    def _on_context_menu(self, pos):
        row = self._table.rowAt(pos.y())
        if row < 0:
            return
        menu = QMenu(self)
        act = QAction(f"删除第 {row + 1} 点", self)
        act.triggered.connect(lambda: self.remove_row_requested.emit(row))
        menu.addAction(act)
        if self._calib_names:
            calib_menu = menu.addMenu("关联标定点")
            for name in self._calib_names:
                act = QAction(name, self)
                act.triggered.connect(lambda checked, n=name, r=row: self.associate_calib_requested.emit(r, n))
                calib_menu.addAction(act)
        menu.exec(self._table.viewport().mapToGlobal(pos))

    def _on_clear(self):
        if not self._results:
            return
        from PySide6.QtWidgets import QMessageBox
        reply = QMessageBox.question(
            self, "清空确认",
            f"确定要清空全部 {len(self._results)} 个测点吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self.clear()
        self.clear_requested.emit()

    def _on_export(self):
        self.export_requested.emit()

    def get_results(self) -> list[dict]:
        return self._results

    def row_count(self) -> int:
        return len(self._results)

    def get_row_gps(self, row: int) -> dict | None:
        if 0 <= row < len(self._results):
            return self._results[row].get("_point_gps")
        return None

    def set_row_gps(self, row: int, point_gps: dict, error_data: dict | None = None):
        """设置某行的 GPS 参考数据并更新误差列"""
        if not (0 <= row < len(self._results)):
            return
        self._results[row]["_point_gps"] = point_gps
        if error_data:
            self._results[row]["ref_dist_gps"] = error_data.get("ref_dist_gps")
            self._results[row]["ref_dist_mixed"] = error_data.get("ref_dist_mixed")
            self._results[row]["abs_error"] = error_data.get("abs_error")
            self._results[row]["rel_error_pct"] = error_data.get("rel_error_pct")
        else:
            self._results[row]["ref_dist_gps"] = None
            self._results[row]["ref_dist_mixed"] = None
            self._results[row]["abs_error"] = None
            self._results[row]["rel_error_pct"] = None
        self._rebuild_table()

    def to_csv(self) -> str:
        lines = [",".join(_COLS)]
        for r in self._results:
            lines.append(",".join(str(r.get(k, "")) for k in _COL_KEYS))
        return "\n".join(lines)
