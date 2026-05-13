"""距离-帧数折线图 QWidget"""
import math
from PySide6.QtWidgets import QWidget
from PySide6.QtGui import QPainter, QPen, QColor, QFont, QPainterPath
from PySide6.QtCore import Qt, QRectF
from typing import List


_TRACK_COLORS = [
    QColor(50, 130, 255), QColor(255, 80, 80),
    QColor(50, 200, 50), QColor(255, 180, 30),
    QColor(180, 50, 255),
]
_BG = QColor(30, 30, 30)
_GRID = QColor(60, 60, 60)
_TEXT = QColor(200, 200, 200)


class DistanceChart(QWidget):
    """距离-帧数折线图，支持多跟踪点"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._tracks: List[List[dict]] = []  # [[{frame_idx, slant, quality}, ...], ...]
        self._checks: List[dict] = []  # [{frame_idx, slant, label}, ...]
        self.setMinimumHeight(160)

    def set_tracks(self, tracks: List[List[dict]]):
        self._tracks = tracks
        self.update()

    def add_check(self, frame_idx: int, slant: float, label: str = ""):
        self._checks.append({"frame_idx": frame_idx, "slant": slant, "label": label})
        self.update()

    def clear(self):
        self._tracks.clear()
        self._checks.clear()
        self.update()

    def paintEvent(self, event):
        if not self._tracks and not self._checks:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        margin = 40
        pw, ph = w - 2 * margin, h - 2 * margin

        # 背景
        painter.fillRect(0, 0, w, h, _BG)

        # 数据范围
        all_slants = []
        all_frames = []
        for track in self._tracks:
            for pt in track:
                if pt.get("slant", 0) > 0:
                    all_slants.append(pt["slant"])
                    all_frames.append(pt.get("frame_idx", 0))
        for ch in self._checks:
            if ch.get("slant", 0) > 0:
                all_slants.append(ch["slant"])
                all_frames.append(ch.get("frame_idx", 0))

        if not all_slants:
            painter.end()
            return

        y_min = max(0, min(all_slants) * 0.9)
        y_max = max(all_slants) * 1.1
        if y_max - y_min < 10:
            y_mid = (y_min + y_max) / 2
            y_min, y_max = y_mid - 5, y_mid + 5
        x_min, x_max = min(all_frames), max(all_frames)
        if x_max - x_min < 5:
            x_min -= 5; x_max += 5

        def to_scr(x, y):
            sx = margin + (x - x_min) / max(1, x_max - x_min) * pw
            sy = margin + (1 - (y - y_min) / max(1, y_max - y_min)) * ph
            return sx, sy

        # 网格
        pen = QPen(_GRID, 0.5)
        painter.setPen(pen)
        n_grid = 5
        for i in range(n_grid + 1):
            yy = margin + i * ph / n_grid
            painter.drawLine(margin, int(yy), margin + pw, int(yy))
        for i in range(n_grid + 1):
            xx = margin + i * pw / n_grid
            painter.drawLine(int(xx), margin, int(xx), margin + ph)

        # 轴线
        pen = QPen(_TEXT, 1)
        painter.setPen(pen)
        painter.drawLine(margin, margin, margin, margin + ph)
        painter.drawLine(margin, margin + ph, margin + pw, margin + ph)

        # 刻度
        font = QFont()
        font.setPixelSize(9)
        painter.setFont(font)
        for i in range(0, n_grid + 1, max(1, n_grid // 5)):
            val = y_min + i * (y_max - y_min) / n_grid
            painter.drawText(QRectF(0, margin + i * ph / n_grid - 7, margin - 5, 14),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{val:.0f}")
            fval = int(x_min + i * (x_max - x_min) / n_grid)
            painter.drawText(QRectF(margin + i * pw / n_grid - 20, margin + ph + 2, 40, 14),
                             Qt.AlignmentFlag.AlignCenter, str(fval))

        # 折线
        for t_idx, track in enumerate(self._tracks):
            pts = [p for p in track if p.get("slant", 0) > 0]
            if len(pts) < 2:
                # 单个点画圆
                for p in pts:
                    sx, sy = to_scr(p.get("frame_idx", 0), p["slant"])
                    color = _TRACK_COLORS[t_idx % len(_TRACK_COLORS)]
                    q = p.get("quality", 1.0)
                    color.setAlpha(int(255 * max(0.3, q)))
                    pen = QPen(color, 3)
                    painter.setPen(pen)
                    painter.drawEllipse(int(sx - 2), int(sy - 2), 4, 4)
                continue

            path = QPainterPath()
            first = pts[0]
            sx, sy = to_scr(first.get("frame_idx", 0), first["slant"])
            path.moveTo(sx, sy)

            for i, p in enumerate(pts):
                sx, sy = to_scr(p.get("frame_idx", 0), p["slant"])
                path.lineTo(sx, sy)

            color = _TRACK_COLORS[t_idx % len(_TRACK_COLORS)]
            pen = QPen(color, 2)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

            # 低质量点半透明点
            for p in pts:
                q = p.get("quality", 1.0)
                if q < 0.6:
                    sx, sy = to_scr(p.get("frame_idx", 0), p["slant"])
                    c = QColor(color)
                    c.setAlpha(int(255 * max(0.2, q)))
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(c)
                    painter.drawEllipse(int(sx - 3), int(sy - 3), 6, 6)

        # DLT 校验星形标记
        for ch in self._checks:
            sx, sy = to_scr(ch["frame_idx"], ch["slant"])
            painter.setPen(QPen(QColor(255, 255, 0), 2))
            painter.setBrush(QColor(255, 255, 0, 180))
            r = 6
            for k in range(5):
                angle = k * 144 - 90
                rad = math.radians(angle)
                x1 = sx + r * math.cos(rad)
                y1 = sy + r * math.sin(rad)
                rad2 = math.radians(angle + 72)
                x2 = sx + r * 0.4 * math.cos(rad2)
                y2 = sy + r * 0.4 * math.sin(rad2)
                painter.drawLine(int(x1), int(y1), int(x2), int(y2))

        painter.end()
