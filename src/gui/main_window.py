"""主窗口 — 左固定控制面板 + 右内容区 (UI 改造版, 业务逻辑不变)"""
import json
import math
import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtWidgets import (
    QMainWindow, QSplitter, QTabWidget, QToolBar,
    QFileDialog, QMessageBox, QStatusBar, QLabel,
    QVBoxLayout, QWidget, QHBoxLayout, QLineEdit,
    QSlider, QPushButton, QScrollArea, QFrame, QSizePolicy,
    QInputDialog, QListWidget, QAbstractItemView,
    QDialog, QFormLayout, QDialogButtonBox, QMenu,
    QToolButton,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence, QDoubleValidator, QFont
import cv2
import numpy as np

from src.pose import DronePose
from src.ranging import CameraParams, DistanceCalculator, ErrorEvaluator
from src.utils.gps_utils import GeodeticCoord, calculate_reference_distances
from src.utils.calibration import CalibrationManager
from src.gui.image_viewer import ImageViewer
from src.gui.results_panel import ResultsPanel
from src.gui.camera_panel import CameraPanel
from src.gui.pose_panel import PosePanel
from src.gui.video_worker import VideoWorker
from src.gui.distance_chart import DistanceChart
from src.tracking import PointTracker
from src.ranging.triangulator import MultiViewTriangulator

LEFT_WIDTH = 280
PROJECT_ROOT = Path(sys._MEIPASS) if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent.parent.parent


class CalibPointDialog(QDialog):
    """标定点新增/编辑弹窗 — 一次性填入全部字段"""

    def __init__(self, parent=None, edit_name="", lat=0.0, lon=0.0, alt=0.0, desc=""):
        super().__init__(parent)
        self.setWindowTitle("编辑标定点" if edit_name else "新增标定点")
        self.setMinimumWidth(320)

        form = QFormLayout(self)

        self._name_edit = QLineEdit(edit_name)
        self._name_edit.setPlaceholderText("如 GCP-1")
        form.addRow("名称:", self._name_edit)

        self._lat_edit = QLineEdit(str(lat) if lat else "")
        self._lat_edit.setPlaceholderText("-90 ~ 90")
        self._lat_edit.setValidator(QDoubleValidator(-90, 90, 8))
        form.addRow("纬度 (°):", self._lat_edit)

        self._lon_edit = QLineEdit(str(lon) if lon else "")
        self._lon_edit.setPlaceholderText("-180 ~ 180")
        self._lon_edit.setValidator(QDoubleValidator(-180, 180, 8))
        form.addRow("经度 (°):", self._lon_edit)

        self._alt_edit = QLineEdit(str(alt) if alt else "")
        self._alt_edit.setPlaceholderText("海拔 (m)")
        self._alt_edit.setValidator(QDoubleValidator(-1000, 10000, 3))
        form.addRow("海拔 (m):", self._alt_edit)

        self._desc_edit = QLineEdit(desc)
        self._desc_edit.setPlaceholderText("可选，如跑道东南角")
        form.addRow("描述:", self._desc_edit)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self._on_accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)

    def _on_accept(self):
        name = self._name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "错误", "名称不能为空")
            return
        try:
            lat = float(self._lat_edit.text())
            lon = float(self._lon_edit.text())
            alt = float(self._alt_edit.text())
        except ValueError:
            QMessageBox.warning(self, "错误", "经纬高必须为数字")
            return
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            QMessageBox.warning(self, "错误", "经纬度超出范围")
            return
        self._result = (name, lat, lon, alt, self._desc_edit.text().strip())
        self.accept()

    def get_result(self):
        return getattr(self, "_result", None)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("无人机选点测距系统")
        self.resize(1400, 850)

        self._base_camera: CameraParams | None = None
        self._active_camera: CameraParams | None = None
        self._zoom_factor: float = 1.0
        self._calculator: DistanceCalculator | None = None
        self._pose: DronePose | None = None
        self._results: list[dict] = []
        self._selected_points: list[tuple] = []
        self._image_path: str = ""
        self._pose_path: str = ""

        self._video_worker: VideoWorker | None = None
        self._video_path: str = ""
        self._video_frame_idx: int = 0
        self._video_total_frames: int = 0
        self._current_frame: np.ndarray | None = None
        self._is_video_mode: bool = False
        self._frame_counter: int = 0

        # 视频跟踪
        self._trackers: list[PointTracker] = []
        self._tracking_active: bool = False
        self._triangulator: MultiViewTriangulator | None = None
        self._tracking_frames: list[dict] = []
        self._ground_elevation: float = 0.0  # 累积用于三角化校验

        self._camera_gps: GeodeticCoord | None = None
        self._selected_row: int = -1
        self._calib_mgr = CalibrationManager(PROJECT_ROOT / "config" / "calibration_points.json")

        self._setup_ui()
        self._load_default_config()
        self._connect_signals()

    # ═══════════════════════════════════════════════════════════════
    # UI 搭建
    # ═══════════════════════════════════════════════════════════════

    def _setup_ui(self):
        self._setup_menu()

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── 左侧控制面板 (固定宽度) ──
        left = self._build_left_panel()
        root.addWidget(left)

        # ── 右侧内容区 ──
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        # 右侧顶部状态行
        self._right_status = QLabel("当前显示：图像预览")
        self._right_status.setStyleSheet(
            "background: #F5F5F5; padding: 5px 12px; font-size: 12px; color: #666; border-bottom: 1px solid #E8E8E8;")
        right_layout.addWidget(self._right_status)

        # 选点模式控制条
        mode_bar = QWidget()
        mb_layout = QHBoxLayout(mode_bar)
        mb_layout.setContentsMargins(8, 2, 8, 2)
        mb_layout.setSpacing(8)
        self._lbl_mode = QLabel("当前模式: 浏览")
        self._lbl_mode.setStyleSheet("font-size: 12px; color: #1565C0; font-weight: bold;")
        self._btn_mode_toggle = QPushButton("进入选点模式")
        self._btn_mode_toggle.setProperty("btn", "primary")
        self._btn_mode_toggle.setCheckable(True)
        self._btn_mode_toggle.toggled.connect(self._on_mode_toggled)
        mb_layout.addWidget(self._lbl_mode)
        mb_layout.addWidget(self._btn_mode_toggle)

        self._hover_label = QLabel("")
        self._hover_label.setStyleSheet("font-size: 11px; color: #888; padding-left: 8px;")
        mb_layout.addWidget(self._hover_label)

        self._btn_reset_zoom = QPushButton("适应窗口")
        self._btn_reset_zoom.setProperty("btn", "secondary")
        mb_layout.addStretch()
        mb_layout.addWidget(self._btn_reset_zoom)
        right_layout.addWidget(mode_bar)

        # 图像显示区 (含视频控制条)
        image_area = QWidget()
        ia_layout = QVBoxLayout(image_area)
        ia_layout.setContentsMargins(0, 0, 0, 0)
        ia_layout.setSpacing(0)
        self._viewer = ImageViewer()
        ia_layout.addWidget(self._viewer, stretch=1)
        self._btn_reset_zoom.clicked.connect(self._viewer.reset_zoom)

        # 视频控制条
        self._video_controls = QWidget()
        vc_layout = QHBoxLayout(self._video_controls)
        vc_layout.setContentsMargins(4, 2, 4, 2)
        self._btn_play = QPushButton("播放")
        self._btn_play.setProperty("btn", "primary")
        self._btn_play.clicked.connect(self._toggle_video_play)
        self._video_slider = QSlider(Qt.Orientation.Horizontal)
        self._video_slider.sliderMoved.connect(self._seek_video)
        self._lbl_frame = QLabel("帧: 0/0")
        vc_layout.addWidget(self._btn_play)
        vc_layout.addWidget(self._video_slider)
        vc_layout.addWidget(self._lbl_frame)
        self._video_controls.setVisible(False)
        ia_layout.addWidget(self._video_controls)

        # 标签页 (包裹在 QScrollArea 中, 允许 splitter 压缩)
        self._tabs = QTabWidget()
        self._results_panel = ResultsPanel()
        self._camera_panel = CameraPanel()
        self._pose_panel = PosePanel()
        self._refresh_calib_names()
        self._tabs.addTab(self._results_panel, "测距结果")
        self._tabs.addTab(self._camera_panel, "相机参数")
        self._tabs.addTab(self._pose_panel, "姿态数据")
        self._chart = DistanceChart()
        self._tabs.addTab(self._chart, "距离曲线")

        tab_wrapper = QScrollArea()
        tab_wrapper.setWidgetResizable(True)
        tab_wrapper.setWidget(self._tabs)
        tab_wrapper.setFrameShape(QFrame.Shape.NoFrame)

        # 分割器 — 图片区与标签页可拖动调整比例, 默认 3:1
        self._content_splitter = QSplitter(Qt.Orientation.Vertical)
        self._content_splitter.addWidget(image_area)
        self._content_splitter.addWidget(tab_wrapper)
        self._content_splitter.setStretchFactor(0, 3)
        self._content_splitter.setStretchFactor(1, 1)
        self._content_splitter.setChildrenCollapsible(False)
        right_layout.addWidget(self._content_splitter, stretch=1)

        root.addWidget(right, stretch=1)

        # ── 状态栏 ──
        self._status = QStatusBar()
        self.setStatusBar(self._status)
        self._status_label = QLabel("相机配置已加载 | 请打开图片/视频文件，然后加载姿态文件")
        self._status_label.setStyleSheet("color: #888888;")
        self._status.addWidget(self._status_label)

    def _build_left_panel(self) -> QWidget:
        """构建左侧固定宽度控制面板，4 个模块卡片"""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(LEFT_WIDTH)
        scroll.setStyleSheet("QScrollArea { border: none; background: #F5F5F5; }")

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        layout.addWidget(self._card_file_ops())
        layout.addWidget(self._card_params())
        layout.addWidget(self._card_gps_ref())
        layout.addWidget(self._card_calibration())
        layout.addWidget(self._card_results())
        layout.addWidget(self._card_tracking())
        layout.addStretch()

        scroll.setWidget(container)
        return scroll

    def _make_card(self, title: str, collapsible: bool = False, collapsed: bool = False) -> tuple[QVBoxLayout, QFrame]:
        """创建模块卡片：白色背景 + 边框 + 标题。
        collapsible=True 时标题栏可点击折叠/展开；collapsed 控制初始状态。
        """
        card = QFrame()
        card.setProperty("card", True)
        card.setStyleSheet("QFrame[card=\"true\"] { background: #FFFFFF; border: 1px solid #E8E8E8; border-radius: 4px; }")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # 标题行
        if collapsible:
            toggle = QToolButton()
            toggle.setText(title)
            toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            toggle.setArrowType(Qt.ArrowType.DownArrow if not collapsed else Qt.ArrowType.RightArrow)
            toggle.setStyleSheet(
                "QToolButton { font-weight: bold; font-size: 14px; color: #333; "
                "border: none; padding: 8px 10px 4px 10px; background: transparent; }"
                "QToolButton:hover { background: #F0F0F0; }")
            toggle.setCheckable(True)
            toggle.setChecked(not collapsed)
            outer.addWidget(toggle)
        else:
            lbl = QLabel(title)
            lbl.setStyleSheet("font-weight: bold; font-size: 14px; color: #333; padding: 8px 10px 4px 10px;")
            outer.addWidget(lbl)

        # 内容区
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(10, 4, 10, 10)
        body_layout.setSpacing(6)
        outer.addWidget(body)

        if collapsible:
            body.setVisible(not collapsed)
            toggle.toggled.connect(lambda checked: (body.setVisible(checked),
                toggle.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)))

        return body_layout, card

    def _card_file_ops(self) -> QFrame:
        layout, card = self._make_card("文件操作", collapsible=True, collapsed=True)
        for label, slot, btn_type in [
            ("打开图片", self._open_image, "primary"),
            ("打开视频", self._open_video, "primary"),
            ("打开姿态文件", self._open_pose, "secondary"),
        ]:
            btn = QPushButton(label)
            btn.setProperty("btn", btn_type)
            btn.clicked.connect(slot)
            layout.addWidget(btn)
        sep = QLabel("")
        sep.setFixedHeight(2)
        layout.addWidget(sep)
        btn = QPushButton("保存结果")
        btn.setProperty("btn", "secondary")
        btn.clicked.connect(self._save_project)
        layout.addWidget(btn)
        btn = QPushButton("加载结果")
        btn.setProperty("btn", "secondary")
        btn.clicked.connect(self._load_project)
        layout.addWidget(btn)
        return card

    def _card_params(self) -> QFrame:
        layout, card = self._make_card("参数配置")
        self._lbl_fx = QLabel("fx: 1200.0"); self._lbl_fy = QLabel("fy: 1200.0")
        self._lbl_cx = QLabel("cx: 960.0"); self._lbl_cy = QLabel("cy: 540.0")
        row1 = QHBoxLayout(); row1.setSpacing(4)
        for w in [self._lbl_fx, self._lbl_fy, self._lbl_cx, self._lbl_cy]:
            w.setStyleSheet("font-size: 11px; color: #888;")
            row1.addWidget(w)
        row1.addStretch()
        layout.addLayout(row1)

        self._input_ground_elev = self._make_gps_input("地面高程:", " m")
        self._input_ground_elev._input.setText("0.0")
        self._input_ground_elev._input.textChanged.connect(self._on_ground_elevation_changed)
        layout.addWidget(self._input_ground_elev)

        self._input_zoom = self._make_gps_input("变焦倍数:", "×")
        self._input_zoom._input.setText("1.0")
        self._input_zoom._input.textChanged.connect(self._on_zoom_changed)
        layout.addWidget(self._input_zoom)

        btn_recalc = QPushButton("重算全部结果")
        btn_recalc.setProperty("btn", "secondary")
        btn_recalc.clicked.connect(self._on_recalculate)
        layout.addWidget(btn_recalc)

        hint = QLabel("完整参数 → 右侧「相机参数」")
        hint.setProperty("role", "hint")
        layout.addWidget(hint)
        return card

    def _card_gps_ref(self) -> QFrame:
        layout, card = self._make_card("GPS参考")

        lbl_cam = QLabel("相机GPS")
        lbl_cam.setStyleSheet("font-size: 12px; color: #555; font-weight: bold;")
        layout.addWidget(lbl_cam)

        self._gps_cam_lat = self._make_gps_input("纬度:", "°")
        self._gps_cam_lon = self._make_gps_input("经度:", "°")
        self._gps_cam_alt = self._make_gps_input("高度:", " m")

        self._gps_cam_lat._input.textChanged.connect(self._on_camera_gps_changed)
        self._gps_cam_lon._input.textChanged.connect(self._on_camera_gps_changed)
        self._gps_cam_alt._input.textChanged.connect(self._on_camera_gps_changed)

        layout.addWidget(self._gps_cam_lat)
        layout.addWidget(self._gps_cam_lon)
        layout.addWidget(self._gps_cam_alt)

        sep = QLabel("")
        sep.setFixedHeight(3)
        layout.addWidget(sep)

        lbl_pt = QLabel("已选点GPS")
        lbl_pt.setStyleSheet("font-size: 12px; color: #555; font-weight: bold;")
        layout.addWidget(lbl_pt)

        self._gps_pt_lat = self._make_gps_input("纬度:", "°")
        self._gps_pt_lon = self._make_gps_input("经度:", "°")
        self._gps_pt_alt = self._make_gps_input("高度:", " m")

        layout.addWidget(self._gps_pt_lat)
        layout.addWidget(self._gps_pt_lon)
        layout.addWidget(self._gps_pt_alt)

        self._btn_save_pt_gps = QPushButton("保存选点GPS")
        self._btn_save_pt_gps.setProperty("btn", "secondary")
        self._btn_save_pt_gps.clicked.connect(self._save_point_gps)
        layout.addWidget(self._btn_save_pt_gps)

        return card

    @staticmethod
    def _make_gps_input(label: str, unit: str) -> QWidget:
        w = QWidget()
        lo = QHBoxLayout(w)
        lo.setContentsMargins(0, 0, 0, 0)
        lo.setSpacing(2)
        lbl = QLabel(label)
        lbl.setStyleSheet("font-size: 12px;")
        le = QLineEdit()
        le.setPlaceholderText("—")
        le.setMaximumWidth(80)
        le.setStyleSheet("padding: 2px 4px; border: 1px solid #D0D0D0; border-radius: 3px;")
        ul = QLabel(unit)
        ul.setStyleSheet("font-size: 12px; color: #888;")
        lo.addWidget(lbl)
        lo.addWidget(le)
        lo.addWidget(ul)
        lo.addStretch()
        w._input = le
        return w

    def _card_calibration(self) -> QFrame:
        layout, card = self._make_card("标定点")

        self._calib_list = QListWidget()
        self._calib_list.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._calib_list.setMinimumHeight(30)
        self._calib_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._calib_list.customContextMenuRequested.connect(self._on_calib_context_menu)
        self._calib_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._calib_list.itemDoubleClicked.connect(self._on_calib_double_clicked)
        layout.addWidget(self._calib_list)

        # 根据内容动态调整高度
        self._calib_list.model().rowsInserted.connect(lambda: self._calib_list.setFixedHeight(
            max(30, self._calib_list.sizeHintForRow(0) * max(1, self._calib_list.count()) + 4)))
        self._calib_list.model().rowsRemoved.connect(lambda: self._calib_list.setFixedHeight(
            max(30, self._calib_list.sizeHintForRow(0) * max(1, self._calib_list.count()) + 4)))

        btn_row = QHBoxLayout()
        add_btn = QPushButton("+ 新增")
        add_btn.setProperty("btn", "secondary")
        add_btn.clicked.connect(self._on_add_calibration_point)
        del_btn = QPushButton("× 删除")
        del_btn.setProperty("btn", "secondary")
        del_btn.clicked.connect(self._on_del_calibration_point)
        btn_row.addWidget(add_btn)
        btn_row.addWidget(del_btn)
        layout.addLayout(btn_row)

        self._refresh_calib_list()
        return card

    def _refresh_calib_names(self):
        names = [cp.name for cp in self._calib_mgr.points]
        self._results_panel.set_calib_names(names)

    def _card_results(self) -> QFrame:
        layout, card = self._make_card("结果信息")
        self._lbl_point = QLabel("像素坐标: —")
        self._lbl_slant = QLabel("斜距: —")
        self._lbl_horiz = QLabel("水平距离: —")
        self._lbl_hdiff = QLabel("高度差: —")
        self._lbl_world = QLabel("世界坐标: —")
        self._lbl_uncert = QLabel("不确定度: —")
        self._lbl_ref_gps = QLabel("参考(GPS): —")
        self._lbl_ref_mixed = QLabel("参考(混合): —")
        self._lbl_err_abs = QLabel("绝对误差: —")
        self._lbl_err_rel = QLabel("相对误差: —")
        self._lbl_warning = QLabel("")
        self._lbl_warning.setWordWrap(True)
        self._lbl_warning.setStyleSheet("font-size: 11px; padding: 2px 4px; background: #FFF3E0; color: #E65100; border-radius: 3px;")
        self._lbl_warning.setVisible(False)
        for w in [self._lbl_point, self._lbl_slant, self._lbl_horiz,
                   self._lbl_hdiff, self._lbl_world, self._lbl_uncert,
                   self._lbl_ref_gps, self._lbl_ref_mixed,
                   self._lbl_err_abs, self._lbl_err_rel, self._lbl_warning]:
            w.setStyleSheet("font-size: 12px; padding: 1px 0;" if w is not self._lbl_warning else w.styleSheet())
            layout.addWidget(w)
        return card

    def _card_tracking(self) -> QFrame:
        layout, card = self._make_card("视频跟踪", collapsible=True, collapsed=True)
        self._btn_start_track = QPushButton("开始跟踪")
        self._btn_start_track.setProperty("btn", "primary")
        self._btn_start_track.clicked.connect(self._on_start_tracking)
        self._btn_start_track.setEnabled(False)
        self._btn_stop_track = QPushButton("停止跟踪")
        self._btn_stop_track.setProperty("btn", "secondary")
        self._btn_stop_track.clicked.connect(self._on_stop_tracking)
        self._btn_stop_track.setEnabled(False)
        self._lbl_track_status = QLabel("未启动")
        self._lbl_track_status.setStyleSheet("font-size: 12px; color: #888;")
        layout.addWidget(self._btn_start_track)
        layout.addWidget(self._btn_stop_track)
        layout.addWidget(self._lbl_track_status)
        return card

    # ═══════════════════════════════════════════════════════════════
    # 菜单
    # ═══════════════════════════════════════════════════════════════

    def _setup_menu(self):
        menu = self.menuBar()
        file_menu = menu.addMenu("文件(&F)")
        for label, slot, shortcut in [
            ("打开图片(&I)...", self._open_image, "Ctrl+I"),
            ("打开视频(&V)...", self._open_video, "Ctrl+V"),
            ("打开姿态(&P)...", self._open_pose, "Ctrl+P"),
            ("", None, None),
            ("保存结果(&S)...", self._save_project, "Ctrl+S"),
            ("加载结果(&L)...", self._load_project, "Ctrl+L"),
            ("", None, None),
            ("导出结果 CSV(&E)...", self._export_csv, "Ctrl+E"),
            ("", None, None),
            ("退出(&Q)", self.close, "Ctrl+Q"),
        ]:
            if not label:
                file_menu.addSeparator()
            else:
                act = QAction(label, self)
                if shortcut:
                    act.setShortcut(QKeySequence(shortcut))
                act.triggered.connect(slot)
                file_menu.addAction(act)

    # ═══════════════════════════════════════════════════════════════
    # 信号 (保持不变)
    # ═══════════════════════════════════════════════════════════════

    def _connect_signals(self):
        self._viewer.point_candidate.connect(self._on_point_candidate)
        self._viewer.point_cleared.connect(self._on_points_cleared)
        self._viewer.point_removed.connect(self._on_point_removed)
        self._viewer.hover_moved.connect(self._on_hover_moved)
        self._camera_panel.params_changed.connect(self._on_camera_changed)
        self._pose_panel.pose_changed.connect(self._on_pose_changed)
        self._results_panel.clear_requested.connect(self._clear_all)
        self._results_panel.export_requested.connect(self._export_csv)
        self._results_panel.row_selected.connect(self._on_table_row_selected)
        self._results_panel.remove_row_requested.connect(self._on_remove_row)
        self._results_panel.associate_calib_requested.connect(self._on_associate_calib)
        self._btn_mode_toggle.setEnabled(False)

    def _on_mode_toggled(self, checked: bool):
        self._viewer.set_selection_mode(checked)
        if checked:
            self._btn_mode_toggle.setText("退出选点模式")
            self._btn_mode_toggle.setProperty("btn", "danger")
            self._lbl_mode.setText("当前模式: 选点")
            self._lbl_mode.setStyleSheet("font-size: 12px; color: #C62828; font-weight: bold;")
        else:
            self._btn_mode_toggle.setText("进入选点模式")
            self._btn_mode_toggle.setProperty("btn", "primary")
            self._lbl_mode.setText("当前模式: 浏览")
            self._lbl_mode.setStyleSheet("font-size: 12px; color: #1565C0; font-weight: bold;")
        # 强制刷新按钮样式
        self._btn_mode_toggle.style().unpolish(self._btn_mode_toggle)
        self._btn_mode_toggle.style().polish(self._btn_mode_toggle)

    # ═══════════════════════════════════════════════════════════════
    # 默认配置 (不变)
    # ═══════════════════════════════════════════════════════════════

    def _load_default_config(self):
        try:
            self._base_camera = CameraParams.from_yaml("config/camera.yaml")
            self._camera_panel.load_from_config(self._base_camera)
            self._sync_camera_to_image()
            self._status_label.setText("相机配置已加载 | 请打开图片/视频文件，然后加载姿态文件")
        except Exception as e:
            self._status_label.setText(f"配置加载失败: {e}")

    def _sync_param_labels(self):
        if self._active_camera:
            self._lbl_fx.setText(f"fx: {self._active_camera.fx:.1f}")
            self._lbl_fy.setText(f"fy: {self._active_camera.fy:.1f}")
            self._lbl_cx.setText(f"cx: {self._active_camera.cx:.1f}")
            self._lbl_cy.setText(f"cy: {self._active_camera.cy:.1f}")

    def _sync_camera_to_image(self):
        """根据实际图像分辨率缩放内参 + 变焦因子，重建 calculator 和 triangulator"""
        if self._base_camera is None:
            return
        shape = self._viewer.image_shape
        if shape is not None:
            self._active_camera = self._base_camera.scale_to(*shape)
        else:
            self._active_camera = self._base_camera
        if self._zoom_factor != 1.0:
            self._active_camera = self._active_camera.with_zoom(self._zoom_factor)
        self._calculator = DistanceCalculator(self._active_camera, self._ground_elevation)
        if self._triangulator is not None:
            self._triangulator = MultiViewTriangulator(self._active_camera, self._ground_elevation)
        self._sync_param_labels()
        self._update_selection_mode_state()

    def _update_selection_mode_state(self):
        can = self._calculator is not None and self._pose is not None
        self._btn_mode_toggle.setEnabled(can)
        if not can and self._btn_mode_toggle.isChecked():
            self._btn_mode_toggle.setChecked(False)

    # ═══════════════════════════════════════════════════════════════
    # 文件操作 (不变)
    # ═══════════════════════════════════════════════════════════════

    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开图片", "data/picture",
            "图片文件 (*.jpg *.jpeg *.png *.bmp *.webp *.tiff *.tif);;所有文件 (*)")
        if not path: return
        img = cv2.imread(path)
        if img is None:
            QMessageBox.warning(self, "错误", f"无法加载图片: {path}")
            return
        self._stop_video_worker()
        self._image_path = path
        self._is_video_mode = False
        self._video_controls.setVisible(False)
        self._clear_all()
        self._current_frame = img.copy()
        self._viewer.load_image(img)
        self._sync_camera_to_image()
        self._try_load_param_file(path)
        self._right_status.setText("当前显示：图像预览")
        self._update_status()
        self._tabs.setCurrentWidget(self._results_panel)

    def _try_load_param_file(self, media_path: str):
        """自动加载与图片同名的 JSON 参数文件 (姿态 + 参数 + GPS 可选)
        
        查找顺序: ① 图片同目录的同名 .json  →  ② data/json/ 下同 stem 的 .json
        """
        json_path = Path(media_path).with_suffix('.json')
        if not json_path.exists():
            alt = PROJECT_ROOT / "data" / "json" / (Path(media_path).stem + ".json")
            if alt.exists():
                json_path = alt
            else:
                return
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            return

        # 姿态
        pose_data = data.get("姿态")
        if pose_data:
            self._pose = DronePose.from_dict(pose_data)
            self._pose_panel.set_pose(self._pose)
            self._update_selection_mode_state()

        # 参数
        params = data.get("参数", {})
        zoom = params.get("变焦倍数")
        if zoom is not None:
            self._input_zoom._input.setText(str(float(zoom)))
        ground = params.get("地面高程")
        if ground is not None:
            self._input_ground_elev._input.setText(str(float(ground)))

        # GPS (可选)
        gps = data.get("相机GPS")
        if gps:
            lat = gps.get("纬度", gps.get("latitude", 0))
            lon = gps.get("经度", gps.get("longitude", 0))
            alt = gps.get("海拔", gps.get("altitude", 0))
            if alt == 0 and pose_data:
                alt = pose_data.get("height", 0)
            self._gps_cam_lat._input.setText(str(lat))
            self._gps_cam_lon._input.setText(str(lon))
            self._gps_cam_alt._input.setText(str(alt))

        self._status_label.setText(f"已自动加载参数: {json_path.name}")

    def _open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开视频", "data", "视频 (*.mp4 *.avi *.mov *.mkv)")
        if not path: return
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            QMessageBox.warning(self, "错误", f"无法打开视频: {path}")
            return
        ret, frame = cap.read()
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        cap.release()
        if not ret:
            QMessageBox.warning(self, "错误", "无法读取视频帧")
            return
        self._video_path = path
        self._is_video_mode = True
        self._video_total_frames = total
        self._video_frame_idx = 0
        self._frame_counter = 0
        self._clear_all()
        self._current_frame = frame.copy()
        self._viewer.load_image(frame)
        self._sync_camera_to_image()
        self._video_controls.setVisible(True)
        self._video_slider.setRange(0, total - 1)
        self._video_slider.setValue(0)
        self._lbl_frame.setText(f"帧: 1/{total}")
        self._btn_play.setText("播放")
        self._btn_start_track.setEnabled(False)
        self._start_video_worker(path)
        self._right_status.setText(f"当前显示：视频 — {Path(path).name}")
        self._update_status()
        self._tabs.setCurrentWidget(self._results_panel)

    def _open_pose(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开姿态文件", "data", "JSON/CSV (*.json *.csv)")
        if not path: return
        if self._pose_panel.load_pose_file(path):
            self._pose = self._pose_panel.current_pose()
            self._pose_path = path
            self._update_status()

    def _export_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出结果", "output/results.csv", "CSV (*.csv)")
        if not path: return
        try:
            with open(path, 'w', encoding='utf-8-sig') as f:
                f.write(self._results_panel.to_csv())
            self._status_label.setText(f"结果已导出: {path}")
        except Exception as e:
            QMessageBox.warning(self, "错误", f"导出失败: {e}")

    # ═══════════════════════════════════════════════════════════════
    # 工程文件 (不变)
    # ═══════════════════════════════════════════════════════════════

    def _save_project(self):
        if not self._results:
            QMessageBox.information(self, "提示", "没有可保存的测距结果")
            return

        # 基于源图片名生成 resultN 命名
        if self._image_path:
            stem = Path(self._image_path).stem
            base_name = f"result{stem}"
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_name = ts

        # 确认弹窗
        lines = [f"  #{i+1}  ({pt[0]}, {pt[1]})  斜距 {r.get('slant_distance', 0):.1f}m"
                 for i, (pt, r) in enumerate(zip(self._selected_points, self._results))]
        msg = "将保存当前全部结果：\n\n" + "\n".join(lines[:10])
        if len(lines) > 10:
            msg += f"\n  ... 共 {len(lines)} 个点"
        msg += f"\n\n地面高程: {self._ground_elevation:.1f}m | 变焦: {self._zoom_factor:.1f}×"
        msg += f"\n\n文件名: {base_name}.json  +  {base_name}.png"
        msg += "\n\n确认保存？"
        reply = QMessageBox.question(self, "确认保存", msg,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes)
        if reply != QMessageBox.StandardButton.Yes:
            return

        json_dir = Path("output/results")
        img_dir = Path("output/images")
        json_dir.mkdir(parents=True, exist_ok=True)
        img_dir.mkdir(parents=True, exist_ok=True)

        json_path = json_dir / f"{base_name}.json"
        img_path = img_dir / f"{base_name}.png"

        # 保存标注图片
        try:
            annotated = self._viewer.render_annotated()
            cv2.imwrite(str(img_path), annotated)
        except Exception as e:
            QMessageBox.warning(self, "错误", f"保存标注图片失败: {e}")
            return

        project = {
            "version": "1.4",
            "来源": self._image_path or self._video_path,
            "标注图": str(img_path),
            "参数": {
                "变焦倍数": self._zoom_factor,
                "地面高程": self._ground_elevation,
            },
            "姿态": self._pose_to_dict(self._pose) if self._pose else None,
            "相机GPS": {
                "纬度": self._camera_gps.latitude,
                "经度": self._camera_gps.longitude,
                "海拔": self._camera_gps.altitude,
            } if self._camera_gps else None,
            "选点": [
                {"像素X": pt[0], "像素Y": pt[1]}
                for pt in self._selected_points
            ],
            "结果": [
                {
                    "斜距": res.get("slant_distance", 0),
                    "水平距离": res.get("horizontal_distance", 0),
                    "高度差": res.get("height_diff", 0),
                    "参考_GPS": res.get("ref_dist_gps"),
                    "参考_混合": res.get("ref_dist_mixed"),
                    "绝误(m)": res.get("abs_error"),
                    "相误(%)": res.get("rel_error_pct"),
                    "gps": self._results_panel.get_row_gps(i),
                }
                for i, res in enumerate(self._results)
            ],
        }
        try:
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(project, f, ensure_ascii=False, indent=2)
            self._status_label.setText(f"结果已保存: {base_name}.json  +  {base_name}.png")
        except Exception as e:
            QMessageBox.warning(self, "错误", f"保存失败: {e}")

    def _load_project(self):
        path, _ = QFileDialog.getOpenFileName(self, "加载结果", "output/results", "JSON (*.json)")
        if not path: return
        try:
            with open(path, 'r', encoding='utf-8') as f:
                proj = json.load(f)
        except Exception as e:
            QMessageBox.warning(self, "错误", f"读取失败: {e}")
            return

        ver = proj.get("version", (proj.get("meta", {}) or {}).get("version", ""))
        is_v13 = ver in ("1.3", "1.4")

        def _g(key, old_in=None, old_out=None):
            if is_v13:
                return proj.get(key)
            if old_out:
                return proj.get("output", {}).get(old_out)
            return proj.get("input", {}).get(old_in or key)

        src_path = _g("来源", "source")
        img_file = _g("标注图") or (proj.get("meta", {}) or {}).get("image_file", "")
        loaded = False
        if src_path and Path(src_path).exists():
            img = cv2.imread(src_path)
            if img is not None:
                loaded = True
        if not loaded and img_file:
            img_path = Path(img_file)
            if not img_path.is_absolute():
                img_path = Path.cwd() / img_path
            if img_path.exists():
                img = cv2.imread(str(img_path))
                if img is not None:
                    loaded = True
                    src_path = str(img_path)
        if not loaded:
            QMessageBox.warning(self, "警告",
                f"源图片不存在: {src_path}\n标注图也不存在: {img_file}\n请手动打开图片后重新加载")
            return

        self._image_path = src_path
        self._is_video_mode = False
        self._video_controls.setVisible(False)
        self._stop_video_worker()
        self._clear_points()
        self._current_frame = img.copy()
        self._viewer.load_image(img)
        self._sync_camera_to_image()

        # 恢复姿态
        pose_data = _g("姿态", "pose")
        if pose_data:
            self._pose = DronePose.from_dict(pose_data)
            self._pose_panel.set_pose(self._pose)
            self._update_selection_mode_state()
        elif not is_v13:
            pose_path = proj.get("pose", {}).get("path", "")
            if pose_path and Path(pose_path).exists():
                self._open_pose_at(pose_path)

        # 恢复参数
        params = _g("参数", "params") or {}
        self._ground_elevation = float(params.get("地面高程", 0))
        self._input_ground_elev._input.setText(str(self._ground_elevation))
        self._zoom_factor = float(params.get("变焦倍数", 1.0))
        self._input_zoom._input.setText(str(self._zoom_factor))

        # 恢复相机
        cam_data = _g("相机", "camera")
        if cam_data and self._base_camera:
            self._base_camera = CameraParams(
                fx=float(cam_data["fx"]), fy=float(cam_data["fy"]),
                cx=float(cam_data["cx"]), cy=float(cam_data["cy"]),
                width=int(cam_data.get("width", self._base_camera.width)),
                height=int(cam_data.get("height", self._base_camera.height)),
                distortion=np.array(cam_data.get("distortion", [0]*5), dtype=np.float32),
                extrinsic_rotation=np.array(cam_data.get("extrinsic_rotation", [[1,0,0],[0,1,0],[0,0,1]]), dtype=np.float32),
                extrinsic_translation=np.array(cam_data.get("extrinsic_translation", [0,0,0]), dtype=np.float32),
            )
            self._camera_panel.load_from_config(self._base_camera)
        self._sync_camera_to_image()

        # 恢复相机 GPS
        cam_gps = _g("相机GPS", "camera_gps")
        if cam_gps:
            from src.utils.gps_utils import GeodeticCoord
            lat = cam_gps.get("纬度", cam_gps.get("latitude", 0))
            lon = cam_gps.get("经度", cam_gps.get("longitude", 0))
            alt = cam_gps.get("海拔", cam_gps.get("altitude", 0))
            if alt == 0 and self._pose:
                alt = self._pose.height
            self._gps_cam_lat._input.setText(str(lat))
            self._gps_cam_lon._input.setText(str(lon))
            self._gps_cam_alt._input.setText(str(alt))
            self._camera_gps = GeodeticCoord(latitude=lat, longitude=lon, altitude=alt)
        else:
            self._gps_cam_lat._input.clear()
            self._gps_cam_lon._input.clear()
            self._gps_cam_alt._input.clear()
            self._camera_gps = None

        # 恢复选点 → 重算
        points = _g("选点", "points") or []
        results_list = _g("结果", old_out="results") or []
        self._selected_points.clear(); self._results.clear(); self._results_panel.clear()
        for pt_data in points:
            px = int(pt_data.get("像素X", pt_data.get("pixel_x", 0)))
            py = int(pt_data.get("像素Y", pt_data.get("pixel_y", 0)))
            pt = (px, py)
            self._selected_points.append(pt)
            if self._calculator and self._pose:
                pose = self._get_current_pose()
                r = self._calculator.calculate_distance(pose, pt)
                r['pixel_coords'] = pt
                r['frame_idx'] = 0
                r['geometric_distance'] = r['horizontal_distance']
                r['fused_distance'] = r['slant_distance']
                r['method'] = "地平面"
                self._results.append(r)
                self._results_panel.add_result(pt, r)
            else:
                pt_idx = len(self._results)
                saved = results_list[pt_idx] if pt_idx < len(results_list) else {}
                wc = (saved.get("世界X", 0), saved.get("世界Y", 0), saved.get("世界Z", 0))
                r = {
                    'pixel_coords': pt, 'frame_idx': 0,
                    'slant_distance': saved.get("斜距", 0),
                    'horizontal_distance': saved.get("水平距离", 0),
                    'height_diff': saved.get("高度差", 0),
                    'target_world_coords': wc,
                    'uncertainty': saved.get("不确定度", 0),
                    'method': saved.get("方法", "地平面"),
                    'geometric_distance': saved.get("水平距离", 0),
                    'fused_distance': saved.get("斜距", 0),
                    'valid': True,
                    'ref_dist_gps': saved.get("参考_GPS") or saved.get("真实距离_GPS"),
                    'ref_dist_mixed': saved.get("参考_混合") or saved.get("真实距离_混合"),
                    'abs_error': saved.get("绝误(m)") or saved.get("绝误") or saved.get("绝对误差"),
                    'rel_error_pct': saved.get("相误(%)") or saved.get("相误") or saved.get("相对误差_pct"),
                }
                self._results.append(r)
                self._results_panel.add_result(pt, r)

        self._viewer.set_points(self._selected_points)
        self._rebuild_results_table()

        # 恢复选点 GPS
        for i, r in enumerate(results_list):
            pt_gps = r.get("gps")
            if pt_gps and i < len(self._results):
                error_data = self._calc_gps_error(i, pt_gps)
                if error_data is None:
                    error_data = {
                        "ref_dist_gps": r.get("真实距离_GPS"),
                        "ref_dist_mixed": r.get("真实距离_混合"),
                        "abs_error": r.get("绝对误差"),
                        "rel_error_pct": r.get("相对误差_pct"),
                    }
                self._results_panel.set_row_gps(i, pt_gps, error_data)
                self._results[i]["ref_dist_gps"] = error_data.get("ref_dist_gps")
                self._results[i]["ref_dist_mixed"] = error_data.get("ref_dist_mixed")
                self._results[i]["abs_error"] = error_data.get("abs_error")
                self._results[i]["rel_error_pct"] = error_data.get("rel_error_pct")
                self._results[i]["_point_gps"] = pt_gps

        self._right_status.setText("当前显示：测距结果")
        self._update_status()
        self._tabs.setCurrentWidget(self._results_panel)

    def _open_video_at(self, path: str):
        cap = cv2.VideoCapture(path)
        ret, frame = cap.read()
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if not ret: return
        self._stop_video_worker()
        self._video_path = path
        self._is_video_mode = True
        self._video_total_frames = total
        self._video_frame_idx = 0
        self._frame_counter = 0
        self._clear_all()
        self._current_frame = frame.copy()
        self._viewer.load_image(frame)
        self._sync_camera_to_image()
        self._video_controls.setVisible(True)
        self._video_slider.setRange(0, total - 1)
        self._video_slider.setValue(0)
        self._lbl_frame.setText(f"帧: 1/{total}")
        self._btn_play.setText("播放")
        self._btn_start_track.setEnabled(False)
        self._start_video_worker(path)
        self._right_status.setText(f"当前显示：视频 — {Path(path).name}")
        self._update_status()

    def _open_pose_at(self, path: str):
        if self._pose_panel.load_pose_file(path):
            self._pose = self._pose_panel.current_pose()
            self._pose_path = path


    def _pose_to_dict(self, pose): return {
        "azimuth_angle": pose.azimuth_angle, "pitch_angle": pose.pitch_angle,
        "roll_angle": pose.roll_angle, "x_offset": pose.x_offset,
        "y_offset": pose.y_offset, "azimuth_rate": pose.azimuth_rate,
        "pitch_rate": pose.pitch_rate, "roll_rate": pose.roll_rate, "height": pose.height}

    def _camera_to_dict(self):
        if not self._base_camera: return None
        return {"fx": self._base_camera.fx, "fy": self._base_camera.fy,
                "cx": self._base_camera.cx, "cy": self._base_camera.cy,
                "width": self._base_camera.width, "height": self._base_camera.height,
                "distortion": self._base_camera.distortion.tolist(),
                "extrinsic_rotation": self._base_camera.extrinsic_rotation.tolist(),
                "extrinsic_translation": self._base_camera.extrinsic_translation.tolist()}

    # ═══════════════════════════════════════════════════════════════
    # 选点 → 测距
    # ═══════════════════════════════════════════════════════════════

    def _on_point_candidate(self, x: int, y: int):
        """双击候选点 → 弹窗确认 → 确认后计算距离"""
        if self._calculator is None:
            self._status_label.setText("请先加载相机配置"); return
        if self._get_current_pose() is None:
            self._status_label.setText("请先加载姿态文件"); return
        reply = QMessageBox.question(
            self, "确认选点",
            f"选取像素 ({x}, {y}) 作为测距目标点？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._on_point_selected(x, y)

    def _on_point_selected(self, x: int, y: int):
        if self._calculator is None:
            self._status_label.setText("请先加载相机配置"); return
        pose = self._get_current_pose()
        if pose is None:
            self._status_label.setText("请先加载姿态文件"); return
        point = (x, y)
        self._selected_points.append(point)
        result = self._calculator.calculate_distance(pose, point)
        result['pixel_coords'] = point
        result['frame_idx'] = self._video_frame_idx if self._is_video_mode else 0
        result['geometric_distance'] = result['horizontal_distance']
        result['fused_distance'] = result['slant_distance']
        result['method'] = "地平面"
        self._results.append(result)
        self._results_panel.add_result(point, result)
        self._viewer.set_points(self._selected_points)
        self._update_result_card(result, point)
        self._right_status.setText("当前显示：测距结果")
        self._tabs.setCurrentWidget(self._results_panel)
        self._update_status()

        # 视频模式：初始化跟踪器
        if self._is_video_mode and self._current_frame is not None:
            self._add_tracker(point, result['slant_distance'])
        elif self._is_video_mode:
            self._btn_start_track.setEnabled(True)

    def _update_result_card(self, result: dict, point: tuple):
        self._lbl_point.setText(f"像素坐标: ({point[0]}, {point[1]})")
        if not result.get("valid", True):
            self._lbl_slant.setText("斜距: 无地面交点")
            self._lbl_horiz.setText("水平距离: —")
            self._lbl_hdiff.setText("高度差: —")
            self._lbl_world.setText("世界坐标: —")
            self._lbl_uncert.setText("不确定度: —")
            return
        self._lbl_slant.setText(f"斜距: {result['slant_distance']:.2f} m")
        self._lbl_horiz.setText(f"水平距离: {result['horizontal_distance']:.2f} m")
        self._lbl_hdiff.setText(f"高度差: {result['height_diff']:.2f} m")
        wc = result.get('target_world_coords', (0, 0, 0))
        self._lbl_world.setText(f"世界坐标: ({wc[0]:.1f}, {wc[1]:.1f}, {wc[2]:.1f})")
        unc = result.get('uncertainty', 0)
        self._lbl_uncert.setText(f"不确定度: ±{unc:.2f} m")
        self._update_error_labels(result)

    def _update_error_labels(self, result: dict):
        ref_gps = result.get("ref_dist_gps")
        ref_mix = result.get("ref_dist_mixed")
        abs_err = result.get("abs_error")
        rel_err = result.get("rel_error_pct")
        self._lbl_ref_gps.setText(
            f"参考(GPS): {ref_gps:.2f} m" if ref_gps is not None else "参考(GPS): —")
        self._lbl_ref_mixed.setText(
            f"参考(混合): {ref_mix:.2f} m" if ref_mix is not None else "参考(混合): —")
        self._lbl_err_abs.setText(
            f"绝对误差: {abs_err:+.2f} m" if abs_err is not None else "绝对误差: —")
        self._lbl_err_rel.setText(
            f"相对误差: {rel_err:+.2f}%" if rel_err is not None else "相对误差: —")
        self._update_warning(result)

    def _update_warning(self, result: dict):
        warnings = []
        pose = self._get_current_pose()
        if pose and abs(pose.pitch_angle) < 15.0:
            sens = self._agl() / (math.sin(math.radians(abs(pose.pitch_angle))) ** 2) * math.pi / 180
            warnings.append(f"浅俯角 {pose.pitch_angle:.1f}°：1° 角度误差 ≈ {sens:.0f}m 距离误差，结果不可靠")
        if result.get("ref_dist_gps") is not None:
            slant = result.get("slant_distance", 0)
            ref = result["ref_dist_gps"]
            if ref > 0 and abs(slant - ref) / ref > 0.3:
                warnings.append(f"光学测距({slant:.0f}m)与 GPS 参考({ref:.0f}m)偏差 >30%，请检查相机 GPS 或选点位置")
        if warnings:
            self._lbl_warning.setText("\n".join(warnings))
            self._lbl_warning.setVisible(True)
        else:
            self._lbl_warning.setVisible(False)

    def _agl(self) -> float:
        if self._pose is None:
            return 0.0
        return self._pose.height - self._ground_elevation

    def _on_points_cleared(self):
        self._results.clear(); self._results_panel.clear()

    def _on_point_removed(self, idx: int):
        if 0 <= idx < len(self._selected_points): del self._selected_points[idx]
        if 0 <= idx < len(self._results): del self._results[idx]
        self._rebuild_results_table()
        self._viewer.set_points(self._selected_points)
        self._update_status()

    def _on_remove_row(self, row: int):
        if 0 <= row < len(self._selected_points): del self._selected_points[row]
        if 0 <= row < len(self._results): del self._results[row]
        self._rebuild_results_table()
        self._viewer.set_points(self._selected_points)
        self._update_status()

    def _on_table_row_selected(self, row: int):
        self._selected_row = row
        if 0 <= row < len(self._selected_points):
            self._viewer.highlight_point(row)
            if row < len(self._results):
                self._update_result_card(self._results[row], self._selected_points[row])
        self._load_point_gps_for_row(row)

    def _clear_points(self):
        """轻量清理：选点 + 结果 + 视图，保留参数配置和相机 GPS"""
        self._selected_points.clear(); self._results.clear()
        self._results_panel.clear(); self._viewer.clear_points()
        self._viewer.clear_tracked_positions()
        self._trackers.clear()
        self._tracking_frames.clear()
        self._tracking_active = False
        self._chart.clear()
        self._btn_start_track.setEnabled(False)
        self._btn_stop_track.setEnabled(False)
        self._lbl_track_status.setText("未启动")
        self._lbl_track_status.setStyleSheet("font-size: 12px; color: #888;")
        self._selected_row = -1
        self._clear_point_gps_fields()
        self._right_status.setText("当前显示：图像预览")
        self._update_status()

    def _clear_all(self):
        self._selected_points.clear(); self._results.clear()
        self._results_panel.clear(); self._viewer.clear_points()
        self._viewer.clear_tracked_positions()
        self._trackers.clear()
        self._tracking_frames.clear()
        self._tracking_active = False
        self._chart.clear()
        self._zoom_factor = 1.0
        self._input_zoom._input.setText("1.0")
        self._btn_start_track.setEnabled(False)
        self._btn_stop_track.setEnabled(False)
        self._lbl_track_status.setText("未启动")
        self._lbl_track_status.setStyleSheet("font-size: 12px; color: #888;")
        self._selected_row = -1
        self._clear_point_gps_fields()
        self._right_status.setText("当前显示：图像预览")
        self._update_status()

    # ═══════════════════════════════════════════════════════════════
    # GPS 参考与误差计算
    # ═══════════════════════════════════════════════════════════════

    def _parse_float(self, le: QLineEdit) -> float | None:
        try:
            return float(le.text().strip())
        except ValueError:
            return None

    def _on_camera_gps_changed(self):
        lat = self._parse_float(self._gps_cam_lat._input)
        lon = self._parse_float(self._gps_cam_lon._input)
        alt = self._parse_float(self._gps_cam_alt._input)
        if lat is not None and lon is not None and alt is not None:
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                return
            self._camera_gps = GeodeticCoord(latitude=lat, longitude=lon, altitude=alt)
        else:
            self._camera_gps = None
        self._on_camera_gps_error_clear()

    def _on_camera_gps_error_clear(self):
        cleared = 0
        for r in self._results:
            if r.get("abs_error") is not None:
                r["ref_dist_gps"] = None
                r["ref_dist_mixed"] = None
                r["abs_error"] = None
                r["rel_error_pct"] = None
                cleared += 1
        if cleared:
            self._rebuild_results_table()
            self._status_label.setText(f"相机 GPS 已变更 — {cleared} 个点的误差已清空，请重新标定选点 GPS")

    def _load_point_gps_for_row(self, row: int):
        """选中行时加载该行的 GPS 数据到输入框"""
        gps = self._results_panel.get_row_gps(row)
        if gps:
            self._gps_pt_lat._input.setText(str(gps.get("latitude", "")))
            self._gps_pt_lon._input.setText(str(gps.get("longitude", "")))
            self._gps_pt_alt._input.setText(str(gps.get("altitude", "")))
        else:
            self._clear_point_gps_fields()

    def _clear_point_gps_fields(self):
        self._gps_pt_lat._input.clear()
        self._gps_pt_lon._input.clear()
        self._gps_pt_alt._input.clear()

    def _save_point_gps(self):
        row = self._selected_row
        if row < 0:
            self._status_label.setText("请先在结果表格中选择一行"); return

        lat = self._parse_float(self._gps_pt_lat._input)
        lon = self._parse_float(self._gps_pt_lon._input)
        alt = self._parse_float(self._gps_pt_alt._input)
        if lat is None or lon is None or alt is None:
            self._status_label.setText("请输入完整的选点 GPS (纬度/经度/高度)"); return
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            self._status_label.setText("经纬度超出范围 (纬度: -90~90, 经度: -180~180)"); return

        point_gps = {"latitude": lat, "longitude": lon, "altitude": alt}
        error_data = self._calc_gps_error(row, point_gps)
        self._results_panel.set_row_gps(row, point_gps, error_data)
        if row < len(self._results):
            self._results[row]["ref_dist_gps"] = error_data.get("ref_dist_gps")
            self._results[row]["ref_dist_mixed"] = error_data.get("ref_dist_mixed")
            self._results[row]["abs_error"] = error_data.get("abs_error")
            self._results[row]["rel_error_pct"] = error_data.get("rel_error_pct")
            self._update_result_card(self._results[row], self._selected_points[row])
        self._status_label.setText(f"选点 {row + 1} GPS 已保存" + (
            f" | 绝误: {error_data['abs_error']:+.2f}m" if error_data else ""))

    # ── 标定点管理 ──────────────────────────────────────────

    def _refresh_calib_list(self):
        self._calib_list.clear()
        for cp in self._calib_mgr.points:
            desc = f"  ({cp.description})" if cp.description else ""
            self._calib_list.addItem(f"{cp.name}{desc}")
        self._resize_calib_list()

    def _resize_calib_list(self):
        n = max(1, self._calib_list.count())
        h = self._calib_list.sizeHintForRow(0)
        self._calib_list.setFixedHeight(max(30, h * n + 4))

    def _on_calib_double_clicked(self, item):
        name = item.text().split("  (")[0]
        cp = self._calib_mgr.find(name)
        if cp:
            self._gps_pt_lat._input.setText(str(cp.latitude))
            self._gps_pt_lon._input.setText(str(cp.longitude))
            self._gps_pt_alt._input.setText(str(cp.altitude))
            self._status_label.setText(f"标定点 {name} GPS 已填入，点击「保存选点GPS」应用")

    def _on_add_calibration_point(self):
        dlg = CalibPointDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            result = dlg.get_result()
            if not result:
                return
            name, lat, lon, alt, desc = result
            if self._calib_mgr.find(name):
                QMessageBox.warning(self, "错误", f"标定点 {name} 已存在")
                return
            self._calib_mgr.add(name, lat, lon, alt, desc)
            self._refresh_calib_list()
            self._refresh_calib_names()
            self._status_label.setText(f"标定点 {name} 已添加")

    def _on_calib_context_menu(self, pos):
        item = self._calib_list.itemAt(pos)
        if not item:
            return
        name = item.text().split("  (")[0]
        menu = QMenu(self)
        act_edit = QAction("编辑标定点", self)
        act_edit.triggered.connect(lambda: self._on_edit_calibration_point(name))
        menu.addAction(act_edit)
        act_del = QAction("删除标定点", self)
        act_del.triggered.connect(lambda: self._on_del_calibration_point())
        menu.addAction(act_del)
        menu.exec(self._calib_list.viewport().mapToGlobal(pos))

    def _on_edit_calibration_point(self, name: str):
        cp = self._calib_mgr.find(name)
        if not cp:
            return
        dlg = CalibPointDialog(self, edit_name=cp.name, lat=cp.latitude,
                               lon=cp.longitude, alt=cp.altitude, desc=cp.description)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            result = dlg.get_result()
            if not result:
                return
            new_name, lat, lon, alt, desc = result
            if new_name != name:
                if self._calib_mgr.find(new_name):
                    QMessageBox.warning(self, "错误", f"标定点 {new_name} 已存在")
                    return
                self._calib_mgr.remove(name)
                self._calib_mgr.add(new_name, lat, lon, alt, desc)
            else:
                self._calib_mgr.update(name, latitude=lat, longitude=lon, altitude=alt, description=desc)
            self._refresh_calib_list()
            self._refresh_calib_names()
            self._status_label.setText(f"标定点 {new_name} 已更新")

    def _on_del_calibration_point(self):
        item = self._calib_list.currentItem()
        if not item:
            QMessageBox.information(self, "提示", "请先选择要删除的标定点")
            return
        name = item.text().split("  (")[0]
        self._calib_mgr.remove(name)
        self._refresh_calib_list()
        self._refresh_calib_names()
        self._status_label.setText(f"标定点 {name} 已删除")

    def _on_associate_calib(self, row: int, name: str):
        """右键菜单关联标定点 → 自动填入 GPS 并计算误差"""
        cp = self._calib_mgr.find(name)
        if not cp:
            return
        point_gps = cp.as_gps_dict()
        error_data = self._calc_gps_error(row, point_gps)
        self._results_panel.set_row_gps(row, point_gps, error_data)
        if row < len(self._results):
            self._results[row]["ref_dist_gps"] = error_data.get("ref_dist_gps")
            self._results[row]["ref_dist_mixed"] = error_data.get("ref_dist_mixed")
            self._results[row]["abs_error"] = error_data.get("abs_error")
            self._results[row]["rel_error_pct"] = error_data.get("rel_error_pct")
            self._results[row]["_point_gps"] = point_gps
            self._update_result_card(self._results[row], self._selected_points[row])
        self._status_label.setText(f"第 {row + 1} 点已关联标定点 {name}" + (
            f" | 绝误: {error_data['abs_error']:+.2f}m" if error_data else ""))

    def _calc_gps_error(self, row: int, point_gps: dict) -> dict | None:
        """计算 GPS 参考距离与误差；任一 GPS 缺失则返回 None"""
        if self._camera_gps is None or not self._camera_gps.is_valid():
            return None
        if self._pose is None:
            return None
        if row >= len(self._results):
            return None

        pt_coord = GeodeticCoord(**point_gps)
        ref = calculate_reference_distances(self._camera_gps, pt_coord, self._pose.height, self._ground_elevation)

        result = self._results[row]
        slant = result.get("slant_distance", 0)

        err_gps = ErrorEvaluator.evaluate(slant, ref["slant_gps"])
        err_mixed = ErrorEvaluator.evaluate(slant, ref["slant_mixed"])

        return {
            "ref_dist_gps": ref["slant_gps"],
            "ref_dist_mixed": ref["slant_mixed"],
            "abs_error": err_gps.absolute_error,
            "rel_error_pct": err_gps.relative_error_pct,
        }

    def _rebuild_results_table(self):
        rebuilt = []
        for i, (pt, r) in enumerate(zip(self._selected_points, self._results)):
            rebuilt.append(self._make_row_data(i + 1, pt, r))
        self._results_panel.update_results(rebuilt)

    def _make_row_data(self, idx: int, pt: tuple, r: dict) -> dict:
        wc = r.get('target_world_coords', (0, 0, 0))
        return {
            "index": idx, "timestamp": datetime.now().strftime("%H:%M:%S"),
            "frame_idx": r.get("frame_idx", 0), "pixel_x": pt[0], "pixel_y": pt[1],
            "slant_distance": r.get("slant_distance", 0),
            "geometric_distance": r.get("geometric_distance", 0),
            "fused_distance": r.get("fused_distance", 0),
            "horizontal_distance": r.get("horizontal_distance", 0),
            "height_diff": r.get("height_diff", 0),
            "uncertainty": r.get("uncertainty", 0),
            "world_x": float(wc[0]), "world_y": float(wc[1]), "world_z": float(wc[2]),
            "ref_dist_gps": r.get("ref_dist_gps"),
            "ref_dist_mixed": r.get("ref_dist_mixed"),
            "abs_error": r.get("abs_error"),
            "rel_error_pct": r.get("rel_error_pct"),
            "_point_gps": r.get("_point_gps") or self._results_panel.get_row_gps(idx - 1),
        }

    def _get_current_pose(self):
        if self._is_video_mode and self._pose_panel.pose_count() > 0:
            return self._pose_panel.pose_at_index(self._video_frame_idx)
        return self._pose_panel.current_pose()

    def _update_status(self):
        has_source = bool(self._image_path or self._video_path)
        has_pose = self._pose is not None
        n = len(self._results)
        if not has_source and not has_pose:
            self._status_label.setText("请打开图片/视频文件，然后加载姿态文件")
        elif has_source and not has_pose:
            self._status_label.setText(f"已加载 {Path(self._image_path or self._video_path).name} | 请加载姿态文件")
        elif not has_source and has_pose:
            agl = self._pose.height - self._ground_elevation
            if self._ground_elevation > 0:
                self._status_label.setText(f"已加载姿态 (海拔 {self._pose.height:.0f}m, AGL≈{agl:.0f}m) | 请打开图片/视频文件")
            else:
                self._status_label.setText(f"已加载姿态 (高度 {self._pose.height:.0f}m) | 请打开图片/视频文件")
        elif n == 0:
            self._status_label.setText(f"就绪 — 点击图片上的目标点进行测距")
        else:
            parts = [Path(self._image_path or self._video_path).name, f"{n} 个测点"]
            if self._pose:
                agl = self._pose.height - self._ground_elevation
                if self._ground_elevation > 0:
                    parts.append(f"海拔 {self._pose.height:.0f}m AGL≈{agl:.0f}m")
                else:
                    parts.append(f"高度 {self._pose.height:.0f}m")
            self._status_label.setText(" | ".join(parts))

    def _on_hover_moved(self, x: int, y: int):
        if not self._calculator or not self._pose:
            self._hover_label.setText("")
            return
        r = self._calculator.calculate_distance(self._pose, (x, y))
        if r.get("valid"):
            self._hover_label.setText(
                f"预览 ({x},{y}): 斜距≈{r['slant_distance']:.1f}m ±{r.get('uncertainty',0):.1f}m")
        else:
            self._hover_label.setText(f"预览 ({x},{y}): 无地面交点")

    # ═══════════════════════════════════════════════════════════════
    # 相机变更 (不变)
    # ═══════════════════════════════════════════════════════════════

    def _on_camera_changed(self, camera_params: CameraParams):
        self._base_camera = camera_params
        self._sync_camera_to_image()
        if not self._results:
            self._status_label.setText("相机参数已更新"); return
        pose = self._get_current_pose()
        if pose is None: return
        for i, (pt, old) in enumerate(zip(self._selected_points, self._results)):
            r = self._calculator.calculate_distance(pose, pt)
            r['pixel_coords'] = pt; r['frame_idx'] = old.get('frame_idx', 0)
            r['geometric_distance'] = r['horizontal_distance']
            r['fused_distance'] = r['slant_distance']
            saved_gps = self._results_panel.get_row_gps(i)
            if saved_gps:
                r['_point_gps'] = saved_gps
            self._results[i] = r
        self._rebuild_results_table()
        for i in range(len(self._results)):
            pt_gps = self._results_panel.get_row_gps(i)
            if pt_gps and self._camera_gps:
                error_data = self._calc_gps_error(i, pt_gps)
                self._results_panel.set_row_gps(i, pt_gps, error_data)
                self._results[i]["ref_dist_gps"] = error_data.get("ref_dist_gps")
                self._results[i]["ref_dist_mixed"] = error_data.get("ref_dist_mixed")
                self._results[i]["abs_error"] = error_data.get("abs_error")
                self._results[i]["rel_error_pct"] = error_data.get("rel_error_pct")
                self._results[i]["_point_gps"] = pt_gps
        self._status_label.setText(f"相机参数已更新 — {len(self._results)} 个结果已重算")

    def _on_pose_changed(self, pose):
        self._pose = pose; self._update_status()
        self._update_selection_mode_state()

    def _on_ground_elevation_changed(self):
        try:
            self._ground_elevation = float(self._input_ground_elev._input.text())
        except ValueError:
            self._ground_elevation = 0.0
        if self._calculator:
            self._calculator.ground_elevation = self._ground_elevation
        if self._triangulator:
            self._triangulator.ground_elevation = self._ground_elevation
        self._update_status()

    def _on_zoom_changed(self):
        try:
            self._zoom_factor = float(self._input_zoom._input.text())
        except ValueError:
            self._zoom_factor = 1.0
        if self._zoom_factor <= 0:
            self._zoom_factor = 1.0
            self._input_zoom._input.setText("1.0")
        self._sync_camera_to_image()

    def _on_recalculate(self):
        """用当前参数（地面高程、变焦倍数）重算全部已有测距结果"""
        if not self._results:
            self._status_label.setText("没有可重算的结果"); return
        pose = self._get_current_pose()
        if pose is None:
            self._status_label.setText("缺少姿态数据，无法重算"); return
        self._sync_camera_to_image()
        for i, (pt, old) in enumerate(zip(self._selected_points, self._results)):
            r = self._calculator.calculate_distance(pose, pt)
            r['pixel_coords'] = pt
            r['frame_idx'] = old.get('frame_idx', 0)
            r['geometric_distance'] = r['horizontal_distance']
            r['fused_distance'] = r['slant_distance']
            r['method'] = old.get('method', '地平面')
            # 保留 GPS 数据
            saved_gps = self._results_panel.get_row_gps(i)
            if saved_gps:
                r['_point_gps'] = saved_gps
            self._results[i] = r
        self._rebuild_results_table()
        # 重算所有已标定 GPS 的点的误差
        for i in range(len(self._results)):
            pt_gps = self._results_panel.get_row_gps(i)
            if pt_gps and self._camera_gps:
                error_data = self._calc_gps_error(i, pt_gps)
                self._results_panel.set_row_gps(i, pt_gps, error_data)
                self._results[i]["ref_dist_gps"] = error_data.get("ref_dist_gps")
                self._results[i]["ref_dist_mixed"] = error_data.get("ref_dist_mixed")
                self._results[i]["abs_error"] = error_data.get("abs_error")
                self._results[i]["rel_error_pct"] = error_data.get("rel_error_pct")
                self._results[i]["_point_gps"] = pt_gps
        self._status_label.setText(f"已重算 {len(self._results)} 个结果 (变焦 {self._zoom_factor:.1f}×, AGL≈{self._pose.height - self._ground_elevation:.0f}m)")

    # ═══════════════════════════════════════════════════════════════
    # 视频跟踪
    # ═══════════════════════════════════════════════════════════════

    def _add_tracker(self, point: tuple, init_distance: float):
        """视频模式下为当前选点创建跟踪器"""
        if self._current_frame is None:
            return
        if len(self._trackers) >= 5:
            self._status_label.setText("最多同时跟踪 5 个点"); return

        tracker = PointTracker(self._current_frame, point, init_distance, self._video_frame_idx)
        self._trackers.append(tracker)
        self._tracking_active = True
        self._btn_start_track.setEnabled(False)
        self._btn_stop_track.setEnabled(True)
        self._lbl_track_status.setText(f"跟踪中: {len(self._trackers)} 个点")
        self._lbl_track_status.setStyleSheet("font-size: 12px; color: #1565C0; font-weight: bold;")
        self._triangulator = MultiViewTriangulator(self._active_camera, self._ground_elevation)

        # 初始化三角化帧缓存
        self._tracking_frames.clear()
        self._tracking_frames.append({
            "pixel": point, "pose": self._get_current_pose(),
            "frame_idx": self._video_frame_idx,
        })

        self._status_label.setText(f"开始跟踪点 [{len(self._trackers)}/5]")
        self._chart.clear()
        self._viewer.clear_tracked_positions()

    def _on_start_tracking(self):
        """手动开始跟踪所有已有选点"""
        if not self._is_video_mode or not self._selected_points:
            return
        self._trackers.clear()
        for pt, res in zip(self._selected_points, self._results):
            dist = res.get("slant_distance", 100)
            t = PointTracker(self._current_frame, pt, dist, self._video_frame_idx)
            self._trackers.append(t)
        self._tracking_active = True
        self._btn_start_track.setEnabled(False)
        self._btn_stop_track.setEnabled(True)
        self._lbl_track_status.setText(f"跟踪中: {len(self._trackers)} 个点")
        self._lbl_track_status.setStyleSheet("font-size: 12px; color: #1565C0; font-weight: bold;")
        self._triangulator = MultiViewTriangulator(self._active_camera, self._ground_elevation)
        self._chart.clear()

    def _on_stop_tracking(self):
        self._tracking_active = False
        self._btn_start_track.setEnabled(True)
        self._btn_stop_track.setEnabled(False)
        self._lbl_track_status.setText("已停止")
        self._lbl_track_status.setStyleSheet("font-size: 12px; color: #888;")
        # 批量精化
        if self._tracking_frames and len(self._tracking_frames) >= 4 and self._triangulator:
            refined = self._triangulator.refine(self._tracking_frames)
            if refined and refined.get("reprojection_error", 999) < 2.0:
                d_tri = refined["slant_distance"]
                if self._results:
                    d_gp = self._results[0].get("slant_distance", 0)
                    if d_gp > 0 and abs(d_tri - d_gp) / d_gp > 0.05:
                        self._status_label.setText(f"精化完成: 三角化={d_tri:.1f}m vs 地平面={d_gp:.1f}m (偏差>5%)")
                    else:
                        self._status_label.setText(f"精化完成: {d_tri:.1f}m (校验通过)")
                self._chart.add_check(self._video_frame_idx, d_tri, "精化")

    def _update_tracking(self, frame, frame_idx: int):
        """每视频帧更新所有跟踪器"""
        pose = self._get_current_pose()
        tracked_data = []
        chart_tracks = []

        alive_count = 0
        for t_idx, tracker in enumerate(self._trackers):
            if tracker.is_dead:
                continue
            alive_count += 1

            state = tracker.track(frame, frame_idx)

            # 测距
            if pose and not tracker.is_lost and state.quality >= 0:
                result = self._calculator.calculate_distance(pose,
                    (round(state.pixel[0]), round(state.pixel[1])))
                if result.get("valid"):
                    dt = 1.0 / 30.0
                    tracker.apply_measurement(
                        result["slant_distance"], result["horizontal_distance"],
                        result["height_diff"], dt, True)
                else:
                    tracker.kalman_predict(1.0 / 30.0)
            elif tracker.is_lost:
                tracker.kalman_predict(1.0 / 30.0)

            # 跟踪标记数据
            trail = [(s.pixel[0], s.pixel[1]) for s in tracker.history[-20:]]
            tracked_data.append({
                "pixel": (round(state.pixel[0]), round(state.pixel[1])),
                "distance": tracker.current_distance if not tracker.is_lost else 0,
                "quality": state.quality,
                "color_idx": t_idx,
                "trail": trail,
            })

            # 折线图数据
            chart_tracks.append([
                {"frame_idx": s.frame_idx, "slant": s.slant_distance, "quality": s.quality}
                for s in tracker.history[-300:]
            ])

            # 三角化帧缓存（仅对第一个跟踪点）
            if t_idx == 0 and state.quality >= 0.3 and pose:
                self._tracking_frames.append({
                    "pixel": (round(state.pixel[0]), round(state.pixel[1])),
                    "pose": pose, "frame_idx": frame_idx,
                })
                if len(self._tracking_frames) > 30:
                    self._tracking_frames.pop(0)

        # 更新视图
        if tracked_data:
            self._viewer.set_tracked_positions(tracked_data)

        if chart_tracks:
            self._chart.set_tracks(chart_tracks)

        # 条件三角化校验
        if self._triangulator and len(self._tracking_frames) >= 10:
            poses_arr = np.array([[f["pose"].x_offset, f["pose"].y_offset, f["pose"].height - self._ground_elevation]
                                  for f in self._tracking_frames])
            baseline = np.max(np.linalg.norm(poses_arr - poses_arr[0], axis=1))
            if baseline >= 10:
                tri_result = self._triangulator.solve(self._tracking_frames)
                if tri_result and tri_result.get("reprojection_error", 999) < 2.0:
                    d_tri = tri_result["slant_distance"]
                    d_gp = self._trackers[0].current_distance
                    if d_gp > 0 and abs(d_tri - d_gp) / d_gp > 0.05:
                        self._chart.add_check(frame_idx, d_tri, "校验")
                        self._lbl_track_status.setText(
                            f"跟踪中: {alive_count}点 | 校验: {d_tri:.0f}m vs {d_gp:.0f}m (偏差>5%)")
                        self._lbl_track_status.setStyleSheet(
                            "font-size: 12px; color: #FF7D00; font-weight: bold;")
                self._tracking_frames.clear()

        # 状态
        if alive_count == 0:
            self._lbl_track_status.setText("跟踪丢失")
            self._lbl_track_status.setStyleSheet("font-size: 12px; color: #F53F3F; font-weight: bold;")
            self._btn_stop_track.setEnabled(False)
            self._btn_start_track.setEnabled(True)
        elif self._tracking_active:
            self._lbl_track_status.setText(f"跟踪中: {alive_count} 个点")
            self._lbl_track_status.setStyleSheet("font-size: 12px; color: #1565C0; font-weight: bold;")

    def _stop_video_worker(self):
        if self._video_worker: self._video_worker.stop(); self._video_worker.wait(); self._video_worker = None

    def _start_video_worker(self, path: str):
        self._stop_video_worker()
        self._video_worker = VideoWorker(path)
        self._video_worker.frame_ready.connect(self._on_video_frame)
        self._video_worker.finished.connect(self._on_video_finished)
        self._video_worker.error.connect(lambda e: QMessageBox.warning(self, "视频错误", e))
        self._video_worker.pause()
        self._video_worker.start()

    def _on_video_frame(self, frame, idx: int):
        self._video_frame_idx = idx; self._current_frame = frame.copy(); self._frame_counter += 1
        self._lbl_frame.setText(f"帧: {idx + 1}/{self._video_total_frames}")
        self._video_slider.blockSignals(True); self._video_slider.setValue(idx); self._video_slider.blockSignals(False)
        if self._frame_counter % 3 == 0:
            self._viewer.load_image(frame); self._viewer.set_points(self._selected_points)
        # 跟踪更新
        if self._tracking_active and self._trackers:
            self._update_tracking(frame, idx)

    def _toggle_video_play(self):
        if self._video_worker is None: return
        paused = self._video_worker.toggle_pause()
        if paused: self._btn_play.setText("播放"); self._show_frame_at(self._video_frame_idx)
        else: self._btn_play.setText("暂停"); self._frame_counter = 0

    def _seek_video(self, frame_idx: int):
        self._video_frame_idx = frame_idx
        self._lbl_frame.setText(f"帧: {frame_idx + 1}/{self._video_total_frames}")
        if self._video_worker: self._video_worker.seek(frame_idx)
        self._show_frame_at(frame_idx)

    def _show_frame_at(self, idx: int):
        if not self._video_path: return
        cap = cv2.VideoCapture(self._video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret: self._current_frame = frame.copy(); self._viewer.load_image(frame); self._viewer.set_points(self._selected_points)
        cap.release()

    def _on_video_finished(self): self._btn_play.setText("播放")

    def showEvent(self, event):
        super().showEvent(event)
        h = self._content_splitter.height()
        if h > 0:
            self._content_splitter.setSizes([int(h * 0.75), int(h * 0.25)])

    def closeEvent(self, event):
        self._stop_video_worker(); super().closeEvent(event)
