"""图片/视频显示组件 — 缩放、选点、双向关联"""
from PySide6.QtWidgets import QGraphicsView, QGraphicsScene
from PySide6.QtGui import QPixmap, QImage, QPen, QColor, QPainter, QFont, QBrush
from PySide6.QtCore import Qt, Signal
import cv2
import numpy as np


class ImageViewer(QGraphicsView):

    point_candidate = Signal(int, int)
    point_cleared = Signal()
    point_removed = Signal(int)
    hover_moved = Signal(int, int)
    selection_mode_changed = Signal(bool)

    _CROSS_SIZE = 12
    _COLORS = [
        QColor(255, 50, 50),
        QColor(50, 200, 50),
        QColor(50, 130, 255),
        QColor(255, 180, 30),
        QColor(180, 50, 255),
        QColor(0, 200, 200),
    ]
    _HIGHLIGHT = QColor(255, 255, 0)

    _QUALITY_COLORS = {
        "good": QColor(0, 200, 80),
        "warn": QColor(255, 180, 30),
        "lost": QColor(255, 60, 60),
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = None
        self._points: list[tuple[int, int]] = []
        self._image_shape: tuple[int, int] = (0, 0)
        self._highlighted: int = -1

        self._tracked: list[dict] = []  # [{pixel, distance, quality, color_idx, trail}, ...]
        self._selection_mode: bool = False
        self._dragging: bool = False
        self._drag_start = None

        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setBackgroundBrush(QColor(40, 40, 40))

    # ── 选点模式 ──────────────────────────────────────────────

    def set_selection_mode(self, enabled: bool):
        self._selection_mode = enabled
        if enabled:
            self.setCursor(Qt.CursorShape.CrossCursor)
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
        self.selection_mode_changed.emit(enabled)

    def is_selection_mode(self) -> bool:
        return self._selection_mode

    def toggle_selection_mode(self):
        self.set_selection_mode(not self._selection_mode)

    # ── 图像加载 ──────────────────────────────────────────────

    def load_image(self, image: np.ndarray):
        h, w = image.shape[:2]
        self._image_shape = (w, h)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.tobytes(), w, h, w * 3, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        self._scene.clear()
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(0, 0, w, h)
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._redraw_markers()

    def update_frame(self, image: np.ndarray):
        """快速刷新视频帧 — 不 clear scene，不 fitInView，仅替换 pixmap"""
        h, w = image.shape[:2]
        if (w, h) != self._image_shape:
            self.load_image(image)
            return
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.tobytes(), w, h, w * 3, QImage.Format.Format_RGB888)
        self._pixmap_item.setPixmap(QPixmap.fromImage(qimg))

    @property
    def image_shape(self) -> tuple[int, int] | None:
        """当前加载图像的实际分辨率 (w, h)，无图像时返回 None"""
        return self._image_shape

    def set_points(self, points: list[tuple[int, int]]):
        self._points = list(points)
        self._highlighted = -1
        self._redraw_markers()

    def clear_points(self):
        self._points.clear()
        self._highlighted = -1
        self._redraw_markers()
        self.point_cleared.emit()

    def highlight_point(self, idx: int):
        self._highlighted = idx
        self._redraw_markers()

    def _redraw_markers(self):
        for item in list(self._scene.items()):
            if item is not self._pixmap_item:
                self._scene.removeItem(item)
        for i, (x, y) in enumerate(self._points):
            hl = (i == self._highlighted)
            color = self._HIGHLIGHT if hl else self._COLORS[i % len(self._COLORS)]
            pen = QPen(color, 3 if hl else 2)
            pen.setCosmetic(True)
            s = self._CROSS_SIZE
            self._scene.addLine(x - s, y, x + s, y, pen)
            self._scene.addLine(x, y - s, x, y + s, pen)
            r = 6 if hl else 5
            self._scene.addEllipse(x - r, y - r, r * 2, r * 2, pen)
            # 序号标签 — 半透明底色圆 + 白字
            label_x, label_y = x + 14, y - 14
            bg_r = 11
            bg = self._scene.addEllipse(label_x - bg_r, label_y - bg_r, bg_r * 2, bg_r * 2,
                                         QPen(Qt.PenStyle.NoPen),
                                         QBrush(QColor(0, 0, 0, 140)))
            bg.setZValue(10)
            text = self._scene.addText(str(i + 1))
            text.setDefaultTextColor(QColor(255, 255, 255))
            font = QFont()
            font.setPixelSize(14)
            font.setBold(True)
            text.setFont(font)
            text.setPos(label_x - 5, label_y - 10)
            text.setZValue(11)
        # 跟踪标记
        for t in self._tracked:
            self._draw_tracked_marker(t)

    def set_tracked_positions(self, tracked: list[dict]):
        """设置跟踪点数据并重绘。

        tracked: [{"pixel": (x,y), "distance": float, "quality": float,
                    "color_idx": int, "trail": [(x,y), ...]}, ...]
        """
        self._tracked = tracked
        self._redraw_markers()

    def clear_tracked_positions(self):
        self._tracked.clear()
        self._redraw_markers()

    def _draw_tracked_marker(self, t: dict):
        x, y = t["pixel"]
        dist = t.get("distance", 0)
        quality = t.get("quality", 1.0)
        color = self._COLORS[t.get("color_idx", 0) % len(self._COLORS)]
        cross_s = 10

        # 质量状态环
        if quality >= 0.6:
            ring_color = self._QUALITY_COLORS["good"]
        elif quality >= 0.3:
            ring_color = self._QUALITY_COLORS["warn"]
        else:
            ring_color = self._QUALITY_COLORS["lost"]
        ring_pen = QPen(ring_color, 3)
        ring_pen.setCosmetic(True)
        self._scene.addEllipse(x - 8, y - 8, 16, 16, ring_pen)

        # 十字
        pen = QPen(color, 2)
        pen.setCosmetic(True)
        self._scene.addLine(x - cross_s, y, x + cross_s, y, pen)
        self._scene.addLine(x, y - cross_s, x, y + cross_s, pen)

        # 轨迹尾迹（最近 20 帧）
        trail = t.get("trail", [])
        if len(trail) > 1:
            trail_pen = QPen(color, 1)
            trail_pen.setCosmetic(True)
            trail_pen.setStyle(Qt.PenStyle.DashLine)
            recent = trail[-20:]
            for i in range(len(recent) - 1):
                self._scene.addLine(recent[i][0], recent[i][1],
                                    recent[i+1][0], recent[i+1][1], trail_pen)

        # 距离标签
        if dist > 0:
            label = self._scene.addText(f"{dist:.0f}m")
            label.setDefaultTextColor(color)
            font = QFont()
            font.setPixelSize(12)
            font.setBold(True)
            label.setFont(font)
            label.setPos(x + 14, y - 26)
            label.setZValue(11)

    # ── 鼠标事件 ──────────────────────────────────────────────

    def mousePressEvent(self, event):
        if self._pixmap_item is None:
            super().mousePressEvent(event)
            return

        pos = self.mapToScene(event.pos())
        x, y = int(pos.x()), int(pos.y())

        if event.button() == Qt.MouseButton.LeftButton:
            if self._selection_mode:
                # 选点模式：单击有效像素 → 触发候选
                w, h = self._image_shape
                if 0 <= x < w and 0 <= y < h:
                    self.point_candidate.emit(x, y)
                return
            # 普通模式：拖拽平移
            self._dragging = True
            self._drag_start = event.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

        elif event.button() == Qt.MouseButton.RightButton:
            hit = -1
            for i, (px, py) in enumerate(self._points):
                if abs(x - px) < 15 and abs(y - py) < 15:
                    hit = i
                    break
            if hit >= 0:
                from PySide6.QtWidgets import QMenu
                menu = QMenu(self.viewport())
                act_del = menu.addAction(f"删除第 {hit + 1} 点")
                menu.addAction("取消")
                chosen = menu.exec(event.globalPosition().toPoint())
                if chosen is act_del:
                    del self._points[hit]
                    self._highlighted = -1
                    self._redraw_markers()
                    self.point_removed.emit(hit)
                    if not self._points:
                        self.point_cleared.emit()

        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging and self._drag_start is not None:
            delta = event.pos() - self._drag_start
            self._drag_start = event.pos()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y())
            return

        if self._pixmap_item:
            pos = self.mapToScene(event.pos())
            x, y = int(pos.x()), int(pos.y())
            w, h = self._image_shape
            if 0 <= x < w and 0 <= y < h:
                self.hover_moved.emit(x, y)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self._drag_start = None
            if not self._selection_mode:
                self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 0.87
        self.scale(factor, factor)

    def reset_zoom(self):
        if self._pixmap_item:
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def render_annotated(self) -> np.ndarray:
        """将当前场景（含标注）渲染为 BGR numpy 数组，用于保存"""
        from PySide6.QtCore import QBuffer, QByteArray, QIODevice
        rect = self._scene.sceneRect()
        w, h = int(rect.width()), int(rect.height())
        img = QImage(w, h, QImage.Format.Format_RGB888)
        img.fill(Qt.GlobalColor.black)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._scene.render(painter, rect, rect)
        painter.end()
        buf = QByteArray()
        qbuf = QBuffer(buf)
        qbuf.open(QIODevice.OpenModeFlag.WriteOnly)
        img.save(qbuf, "PNG")
        qbuf.close()
        arr = np.frombuffer(buf.data(), dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
