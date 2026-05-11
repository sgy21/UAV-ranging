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

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = None
        self._points: list[tuple[int, int]] = []
        self._image_shape: tuple[int, int] = (0, 0)
        self._highlighted: int = -1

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
        rect = self._scene.sceneRect()
        w, h = int(rect.width()), int(rect.height())
        img = QImage(w, h, QImage.Format.Format_RGB888)
        img.fill(Qt.GlobalColor.black)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._scene.render(painter, rect, rect)
        painter.end()
        ptr = img.constBits()
        arr = np.ndarray(shape=(h, w, 3), dtype=np.uint8, buffer=ptr, strides=(w * 3, 3, 1)).copy()
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
