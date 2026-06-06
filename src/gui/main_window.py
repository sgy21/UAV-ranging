"""主窗口 — 左固定控制面板 + 右内容区 (业务逻辑委托至 src/core/)"""
import json
import logging
import math
import sys
from datetime import datetime
from pathlib import Path

from src.utils.logger import get_logger, log_event, bind_context, clear_context

logger = get_logger(__name__)

from PySide6.QtCore import Qt, QThread, Signal, QObject
from PySide6.QtWidgets import (
    QMainWindow, QSplitter, QTabWidget, QToolBar,
    QFileDialog, QMessageBox, QStatusBar, QLabel,
    QVBoxLayout, QWidget, QHBoxLayout, QLineEdit,
    QSlider, QPushButton, QScrollArea, QFrame, QSizePolicy,
    QInputDialog, QListWidget, QAbstractItemView,
    QDialog, QFormLayout, QDialogButtonBox, QMenu,
    QToolButton,
)
from PySide6.QtGui import QShortcut
from PySide6.QtCore import Qt, QThread, Signal, QObject
from PySide6.QtGui import QAction, QKeySequence, QDoubleValidator, QFont
import cv2
import numpy as np


class _OSDProgressBridge(QObject):
    """跨线程桥接: worker 线程回调 → Qt 信号 → UI 更新。
    必须模块级定义 (Signal 只能在类定义时声明), 实例必须挂在 self 上 (否则局部变量被 GC)。
    """
    progress = Signal(int, int, str)  # cur, tot, phase


from src.pose import DronePose
from src.ranging import CameraParams, DistanceCalculator, ErrorEvaluator
from src.utils.gps_utils import GeodeticCoord, calculate_reference_distances
from src.utils.calibration import CalibrationManager
from src.core.project_manager import (
    pose_to_dict, camera_to_dict, build_project,
    save_project_json, generate_base_name, make_row_data,
)
from src.core.ranging_service import (
    calc_gps_error_full, recalculate_results, compute_single_point,
)
from src.core.tracking_service import multi_frame_ranging
from src.gui.image_viewer import ImageViewer
from src.gui.results_panel import ResultsPanel
from src.gui.camera_panel import CameraPanel
from src.gui.pose_panel import PosePanel
from src.gui.video_worker import VideoWorker

from src.gui.tracking_worker import TrackingWorker
from src.gui.distance_chart import DistanceChart

from src.pose.osd_extractor import OSDPreprocessor, OSDLookup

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
        except ValueError as e:
            logger.warning("event=gps_parse_failed lat=%s lon=%s alt=%s err=%s",
                           self._lat_edit.text(), self._lon_edit.text(),
                           self._alt_edit.text(), e)
            QMessageBox.warning(self, "错误", "经纬高必须为数字")
            return
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            logger.warning("event=gps_range_invalid lat=%s lon=%s", lat, lon)
            QMessageBox.warning(self, "错误", "经纬度超出范围")
            return
        self._result = (name, lat, lon, alt, self._desc_edit.text().strip())
        self.accept()

    def get_result(self):
        return getattr(self, "_result", None)


class MainWindow(QMainWindow):

    # 跨线程信号：将帧 + 上下文转发给 TrackingWorker
    _tracking_frame_ready = Signal(np.ndarray, int, object, float, bool)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("无人机选点测距系统")
        self.resize(1400, 850)
        logger.info("event=app_started pid=%d", __import__("os").getpid())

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
        self._video_fps: float = 30.0  # 加载视频时更新
        self._play_speed: float = 1.0  # 1.0 = 正常速度
        self._video_total_frames: int = 0
        self._current_frame: np.ndarray | None = None
        self._is_video_mode: bool = False
        self._frame_counter: int = 0

        # 视频跟踪（计算由 TrackingWorker 后台线程处理）
        self._tracking_active: bool = False
        self._ground_elevation: float = 0.0
        self._tracking_thread: QThread | None = None
        self._tracking_worker: TrackingWorker | None = None

        self._osd_lookup: OSDLookup | None = None  # 查表读 OSD
        self._osd_preprocessor: OSDPreprocessor | None = None
        self._osd_preprocess_thread: QThread | None = None
        self._cached_longitude: float | None = None
        self._cached_latitude: float | None = None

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
        self._btn_mode_toggle.setToolTip("切换选点/浏览模式 (快捷键: V / Esc)")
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
        self._btn_play.setToolTip("播放/暂停视频 (快捷键: Space)")
        self._btn_play.clicked.connect(self._toggle_video_play)

        # 快退/快进 按钮
        self._btn_back_10 = QPushButton("⟪ 10s")
        self._btn_back_10.setToolTip("后退 10 秒 (Shift+Left)")
        self._btn_back_10.clicked.connect(lambda: self._seek_relative(-10.0))
        self._btn_back_1 = QPushButton("⟨ 1s")
        self._btn_back_1.setToolTip("后退 1 秒 / 1 帧 (Left)")
        self._btn_back_1.clicked.connect(lambda: self._seek_relative(-1.0))
        self._btn_fwd_1 = QPushButton("1s ⟩")
        self._btn_fwd_1.setToolTip("前进 1 秒 / 1 帧 (Right)")
        self._btn_fwd_1.clicked.connect(lambda: self._seek_relative(1.0))
        self._btn_fwd_10 = QPushButton("10s ⟫")
        self._btn_fwd_10.setToolTip("前进 10 秒 (Shift+Right)")
        self._btn_fwd_10.clicked.connect(lambda: self._seek_relative(10.0))

        self._video_slider = QSlider(Qt.Orientation.Horizontal)
        self._video_slider.sliderMoved.connect(self._seek_video)
        self._lbl_frame = QLabel("帧: 0/0")
        self._lbl_time = QLabel("00:00 / 00:00")
        self._lbl_time.setStyleSheet("color: #555; font-family: monospace; font-size: 12px;")
        self._lbl_time.setMinimumWidth(110)

        # 播放速度下拉
        from PySide6.QtWidgets import QComboBox
        self._cmb_speed = QComboBox()
        self._cmb_speed.addItems(["0.25×", "0.5×", "1×", "1.5×", "2×", "4×"])
        self._cmb_speed.setCurrentText("1×")
        self._cmb_speed.setToolTip("播放速度")
        self._cmb_speed.setMaximumWidth(70)
        self._cmb_speed.currentTextChanged.connect(self._on_speed_changed)

        vc_layout.addWidget(self._btn_back_10)
        vc_layout.addWidget(self._btn_back_1)
        vc_layout.addWidget(self._btn_play)
        vc_layout.addWidget(self._btn_fwd_1)
        vc_layout.addWidget(self._btn_fwd_10)
        vc_layout.addWidget(self._video_slider, stretch=1)
        vc_layout.addWidget(self._lbl_time)
        vc_layout.addWidget(self._lbl_frame)
        vc_layout.addWidget(self._cmb_speed)
        self._video_controls.setVisible(False)
        ia_layout.addWidget(self._video_controls)

        # 标签页 (包裹在 QScrollArea 中, 允许 splitter 压缩)
        self._tabs = QTabWidget()
        self._results_panel = ResultsPanel()
        self._camera_panel = CameraPanel()
        self._pose_panel = PosePanel()
        self._refresh_calib_names()
        self._tabs.addTab(self._results_panel, "测距结果")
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
        """左侧控制面板"""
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

        self._input_ground_elev = self._make_gps_input("地面高程:", " m")
        self._input_ground_elev._input.setText("0.0")
        self._input_ground_elev._input.editingFinished.connect(self._on_ground_elevation_changed)
        layout.addWidget(self._input_ground_elev)

        self._input_zoom = self._make_gps_input("变焦倍数:", "×")
        self._input_zoom._input.setText("1.0")
        self._input_zoom._input.editingFinished.connect(self._on_zoom_changed)
        layout.addWidget(self._input_zoom)

        btn_recalc = QPushButton("重算全部结果")
        btn_recalc.setProperty("btn", "secondary")
        btn_recalc.clicked.connect(self._on_recalculate)
        layout.addWidget(btn_recalc)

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
        self._lbl_tri_slant = QLabel("多帧三角化: —")
        self._lbl_tri_slant.setStyleSheet("font-size: 14px; font-weight: bold; padding: 2px 0; color: #1565C0;")
        self._lbl_tri_slant.setVisible(False)
        self._lbl_tri_meta = QLabel("")
        self._lbl_tri_meta.setStyleSheet("font-size: 11px; color: #888; padding: 1px 0;")
        self._lbl_tri_meta.setVisible(False)
        for w in [self._lbl_point, self._lbl_slant, self._lbl_horiz,
                   self._lbl_hdiff, self._lbl_world, self._lbl_uncert,
                   self._lbl_ref_gps, self._lbl_ref_mixed,
                   self._lbl_err_abs, self._lbl_err_rel, self._lbl_warning,
                   self._lbl_tri_slant, self._lbl_tri_meta]:
            w.setStyleSheet("font-size: 12px; padding: 1px 0;" if w is not self._lbl_warning else w.styleSheet())
            layout.addWidget(w)
        return card

    def _card_tracking(self) -> QFrame:
        layout, card = self._make_card("视频跟踪", collapsible=True, collapsed=True)
        self._btn_start_track = QPushButton("开始跟踪")
        self._btn_start_track.setProperty("btn", "primary")
        self._btn_start_track.setToolTip("开始对当前测点执行多帧跟踪 (视频模式)")
        self._btn_start_track.clicked.connect(self._on_start_tracking)
        self._btn_start_track.setEnabled(False)
        self._btn_stop_track = QPushButton("停止跟踪")
        self._btn_stop_track.setProperty("btn", "secondary")
        self._btn_stop_track.setToolTip("停止所有跟踪线程")
        self._btn_stop_track.clicked.connect(self._on_stop_tracking)
        self._btn_stop_track.setEnabled(False)
        self._lbl_track_status = QLabel("未启动")
        self._lbl_track_status.setStyleSheet("font-size: 12px; color: #888;")
        layout.addWidget(self._btn_start_track)
        layout.addWidget(self._btn_stop_track)
        layout.addWidget(self._lbl_track_status)

        # OSD 提取
        sep = QLabel("")
        sep.setFixedHeight(4)
        layout.addWidget(sep)
        self._btn_extract_osd = QPushButton("重新提取OSD")
        self._btn_extract_osd.setProperty("btn", "secondary")
        self._btn_extract_osd.setToolTip("重新扫描全视频, 提取全部 OSD 参数 (角度+变焦+ENH) 并缓存")
        self._btn_extract_osd.setEnabled(False)
        self._btn_extract_osd.clicked.connect(self._on_extract_osd_clicked)
        self._lbl_osd_status = QLabel("")
        self._lbl_osd_status.setStyleSheet("font-size: 11px; color: #888;")
        layout.addWidget(self._btn_extract_osd)
        layout.addWidget(self._lbl_osd_status)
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

        # B3: 键盘快捷键
        QShortcut(QKeySequence("Space"), self, activated=self._on_shortcut_play)
        QShortcut(QKeySequence("V"), self, activated=self._on_shortcut_toggle_mode)
        QShortcut(QKeySequence("Escape"), self, activated=self._on_shortcut_exit_mode)
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self._on_shortcut_undo)
        QShortcut(QKeySequence("Right"), self, activated=lambda: self._on_shortcut_seek(1))
        QShortcut(QKeySequence("Left"), self, activated=lambda: self._on_shortcut_seek(-1))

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
            logger.info("event=default_config_loaded path=config/camera.yaml")
        except Exception as e:
            logger.error("event=default_config_load_failed err=%s", e)
            self._status_label.setText(f"配置加载失败: {e}")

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
        self._update_selection_mode_state()

    def _update_selection_mode_state(self):
        can = self._calculator is not None and (self._pose is not None or self._is_video_mode)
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
            logger.error("event=image_load_failed path=%s", path)
            QMessageBox.warning(self, "错误", f"无法加载图片: {path}")
            return
        bind_context(media=path)
        log_event(logger, logging.INFO, "image_loaded",
                  path=path, height=img.shape[0], width=img.shape[1])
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
        except Exception as e:
            logger.warning("event=param_json_parse_failed path=%s err=%s", json_path, e)
            return

        # 如果是列表 → PoseSequence 格式 → 委托 load_pose_file
        if isinstance(data, list):
            self._pose_panel.load_pose_file(str(json_path))
            self._pose = self._pose_panel.current_pose()
            self._update_selection_mode_state()
            self._status_label.setText(f"已自动加载姿态序列: {json_path.name}")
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
        # P0.2: 脱靶量
        x_off = params.get("X脱靶量")
        if x_off is not None and self._pose_panel._input_x_offset is not None:
            self._pose_panel._input_x_offset.setText(str(float(x_off)))
        y_off = params.get("Y脱靶量")
        if y_off is not None and self._pose_panel._input_y_offset is not None:
            self._pose_panel._input_y_offset.setText(str(float(y_off)))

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
            logger.error("event=video_open_failed path=%s", path)
            QMessageBox.warning(self, "错误", f"无法打开视频: {path}")
            return
        ret, frame = cap.read()
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        cap.release()
        if not ret:
            logger.error("event=video_first_frame_failed path=%s", path)
            QMessageBox.warning(self, "错误", "无法读取视频帧")
            return
        bind_context(media=path)
        log_event(logger, logging.INFO, "video_loaded",
                  path=path, total_frames=total, fps=round(fps, 2))
        self._video_path = path
        self._is_video_mode = True
        self._video_total_frames = total
        self._video_fps = fps if fps > 0 else 30.0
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
        self._update_time_label()
        self._btn_play.setText("播放")
        self._btn_start_track.setEnabled(False)
        self._start_video_worker(path)
        self._right_status.setText(f"当前显示：视频 — {Path(path).name}")

        self._try_load_param_file(path)  # 复用图片模式的二级查找（同名 JSON → data/json/）

        self._btn_extract_osd.setEnabled(True)

        # P0.2: 启动 OSD 预处理器 (后台扫描, 写 sidecar JSON)
        self._start_osd_preprocessor(path)
        self._lbl_osd_status.setText("")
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
            logger.info("event=csv_exported path=%s", path)
        except Exception as e:
            logger.error("event=csv_export_failed path=%s err=%s", path, e)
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
            logger.error("event=annotated_img_save_failed path=%s err=%s", img_path, e)
            QMessageBox.warning(self, "错误", f"保存标注图片失败: {e}")
            return

        row_gps_data = [self._results_panel.get_row_gps(i) for i in range(len(self._results))]
        project = build_project(
            source_path=self._image_path or self._video_path,
            annotated_img_path=str(img_path),
            zoom_factor=self._zoom_factor,
            ground_elevation=self._ground_elevation,
            pose=self._pose,
            camera_gps=self._camera_gps,
            selected_points=self._selected_points,
            results=self._results,
            row_gps_data=row_gps_data,
        )
        try:
            save_project_json(project, json_path)
            self._status_label.setText(f"结果已保存: {base_name}.json  +  {base_name}.png")
            logger.info("event=project_saved json=%s img=%s points=%d",
                        json_path, img_path, len(self._results))
        except Exception as e:
            logger.error("event=project_save_failed json=%s err=%s", json_path, e)
            QMessageBox.warning(self, "错误", f"保存失败: {e}")

    def _load_project(self):
        path, _ = QFileDialog.getOpenFileName(self, "加载结果", "output/results", "JSON (*.json)")
        if not path: return
        try:
            with open(path, 'r', encoding='utf-8') as f:
                proj = json.load(f)
        except Exception as e:
            logger.error("event=project_load_failed path=%s err=%s", path, e)
            QMessageBox.warning(self, "错误", f"读取失败: {e}")
            return
        bind_context(project=path)
        logger.info("event=project_loaded path=%s", path)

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
        # P0.2: 脱靶量
        x_off_p = params.get("X脱靶量")
        if x_off_p is not None and self._pose_panel._input_x_offset is not None:
            self._pose_panel._input_x_offset.setText(str(float(x_off_p)))
        y_off_p = params.get("Y脱靶量")
        if y_off_p is not None and self._pose_panel._input_y_offset is not None:
            self._pose_panel._input_y_offset.setText(str(float(y_off_p)))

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
        self._start_osd_preprocessor(path)
        self._update_status()

    def _open_pose_at(self, path: str):
        if self._pose_panel.load_pose_file(path):
            self._pose = self._pose_panel.current_pose()
            self._pose_path = path


    def _pose_to_dict(self, pose):
        return pose_to_dict(pose)

    def _camera_to_dict(self):
        if not self._base_camera: return None
        return camera_to_dict(self._base_camera)

    # ═══════════════════════════════════════════════════════════════
    # 多帧窗口追踪 + 三角化 (B1)
    # ═══════════════════════════════════════════════════════════════

    def _get_pose_at_for_triangulation(self, frame_idx: int):
        """多帧三角化用: 优先 OSDLookup, 其次 PosePanel.pose_at_index, 最后静态 _pose。"""
        # P1: OSDLookup 优先 (查表 + 插值, 含 H 字段)
        if (self._is_video_mode and self._osd_lookup is not None
                and self._osd_lookup.has_data()):
            cached = self._osd_lookup.get_pose_at(frame_idx)
            if cached is not None:
                # 用户手动改的高度/脱靶量优先
                cur = self._pose_panel.current_pose()
                h = cur.height if (cur and cur.height > 0) else (cached.get("height") or 0.0)
                x_off = cur.x_offset if (cur and cur.x_offset) else (cached.get("x_offset") or 0.0)
                y_off = cur.y_offset if (cur and cur.y_offset) else (cached.get("y_offset") or 0.0)
                if cached.get("azimuth_angle") is not None:
                    from src.pose.pose_model import DronePose
                    return DronePose(
                        azimuth_angle=cached.get("azimuth_angle") or 0.0,
                        pitch_angle=cached.get("pitch_angle") or 0.0,
                        roll_angle=cached.get("roll_angle") or 0.0,
                        height=h,
                        x_offset=x_off,
                        y_offset=y_off,
                        zoom=cached.get("zoom") or 1.0,
                    )
        # PosePanel.pose_at_index (PoseSequence 插值)
        if self._pose_panel.pose_count() > 0:
            return self._pose_panel.pose_at_index(frame_idx)
        # 静态 pose
        return self._pose

    def _has_pose_source_for_triangulation(self) -> bool:
        """多帧三角化的姿态源可用性: OSDLookup 优先, PosePanel 序列次之。"""
        if (self._is_video_mode and self._osd_lookup is not None
                and self._osd_lookup.has_data()):
            return True
        return self._pose_panel.pose_count() > 0

    def _do_multi_frame_ranging(self, click_x: int, click_y: int) -> dict | None:
        """委托至 tracking_service.multi_frame_ranging (用 OSDLookup 优先的 pose 源)。"""
        return multi_frame_ranging(
            video_path=self._video_path,
            current_frame=self._current_frame,
            click_x=click_x,
            click_y=click_y,
            pose_at_index_fn=self._get_pose_at_for_triangulation,
            active_camera=self._active_camera,
            ground_elevation=self._ground_elevation,
            target_frame=self._video_frame_idx,
            total_frames=self._video_total_frames,
            pose_count_fn=self._has_pose_source_for_triangulation,
        )

    # ═══════════════════════════════════════════════════════════════
    # 选点 → 测距
    # ═══════════════════════════════════════════════════════════════

    def _on_point_candidate(self, x: int, y: int):
        """单击候选点 → 直接提交测距 (B2: 去模态)"""
        if self._calculator is None:
            self._status_label.setText("请先加载相机配置"); return

        if self._is_video_mode and self._get_current_pose() is None:
            self._status_label.setText("请暂停视频，OCR 将自动提取姿态后选点测距")
            return

        if self._get_current_pose() is None:
            self._status_label.setText("请先加载姿态文件")
            return
        self._on_point_selected(x, y)

    def _on_point_selected(self, x: int, y: int):
        if self._calculator is None:
            self._status_label.setText("请先加载相机配置"); return
        pose = self._get_current_pose()
        if pose is None:
            self._status_label.setText("请先加载姿态文件"); return
        if pose.height <= 0:
            # Bug E: 明确告诉用户为何 AGL=0, 是 OSD 未就绪 还是 手动没填
            if self._is_video_mode and self._osd_lookup is None:
                self._status_label.setText(
                    "OSD 提取未启动或未就绪 — 请等待 'OSD 已就绪' 后再选点, 或手动填高度")
            elif self._is_video_mode and self._osd_lookup is not None and not self._osd_lookup.has_data():
                self._status_label.setText("OSD 提取中 — 请等待完成后选点, 或手动填高度")
            else:
                self._status_label.setText("请在姿态面板中设置无人机高度 (高度 > 0)")
            return
        # Bug E: AGL=0 时同样提示 (height==ground_elev)
        agl = pose.height - self._ground_elevation
        if agl <= 0:
            self._status_label.setText(
                f"AGL={agl:.1f}m ≤ 0 (海拔{pose.height:.1f}m - 地面{self._ground_elevation:.1f}m) — "
                f"请调整地面高程")
            return
        point = (x, y)
        self._selected_points.append(point)

        # 单帧地面交会 — 始终计算，作为参考/fallback
        result = self._calculator.calculate_distance(pose, point)
        result['pixel_coords'] = point
        result['frame_idx'] = self._video_frame_idx if self._is_video_mode else 0
        result['geometric_distance'] = result['horizontal_distance']
        result['fused_distance'] = result['slant_distance']
        result['method'] = "地平面"

        # 视频模式 + PoseSequence 或 OSDLookup → 尝试多帧三角化提升精度
        if self._is_video_mode and self._active_camera and self._has_pose_source_for_triangulation():
            self._status_label.setText("多帧三角化中...")
            tri_result = self._do_multi_frame_ranging(x, y)
            if tri_result:
                result['tri_result'] = tri_result
                n_frames = tri_result.get('num_frames', 1)
                reproj = tri_result.get('reprojection_error', 0.0)
                baseline = tri_result.get('baseline', 0.0)
                if n_frames >= 2 and baseline >= 0.5:
                    result['method'] = f"多帧({n_frames},基线{baseline:.1f}m,reproj{reproj:.1f}px)"
                else:
                    result['method'] = f"多帧退化→单帧(baseline={baseline:.1f}m)"
                result['slant_distance'] = tri_result['slant_distance']
                result['horizontal_distance'] = tri_result['horizontal_distance']
                result['height_diff'] = tri_result.get('height_diff', result['height_diff'])
                wc = tri_result.get('world_coords')
                if wc is not None:
                    result['target_world_coords'] = (round(float(wc[0]), 2),
                                                      round(float(wc[1]), 2),
                                                      round(float(wc[2]), 2))

        # P1.5: 视频模式下存储逐帧相机 GPS
        if self._is_video_mode and self._osd_lookup is not None and self._osd_lookup.has_data():
            result["_camera_gps_at_frame"] = self._osd_lookup.get_gps_at(self._video_frame_idx)

        self._results.append(result)
        self._results_panel.add_result(point, result)
        self._viewer.set_points(self._selected_points)
        self._update_result_card(result, point)
        self._right_status.setText("当前显示：测距结果")
        self._tabs.setCurrentWidget(self._results_panel)
        self._update_status()

        # 视频模式：初始化跟踪器 (EKF 模式: 传入 3D 世界坐标)
        init_dist = result['slant_distance']
        if self._is_video_mode and self._current_frame is not None:
            wc = result.get('target_world_coords')
            init_xyz = np.array([float(wc[0]), float(wc[1]), float(wc[2])]) if wc else None
            self._add_tracker(point, init_dist, initial_world_xyz=init_xyz)
        elif self._is_video_mode:
            self._btn_start_track.setEnabled(True)

    # ── B3 快捷键处理 ───────────────────────────────────────────

    def _on_shortcut_play(self):
        if not self._is_video_mode or self._btn_play is None:
            return
        self._btn_play.click()

    def _on_shortcut_toggle_mode(self):
        if not self._btn_mode_toggle.isEnabled():
            return
        self._btn_mode_toggle.toggle()

    def _on_shortcut_exit_mode(self):
        if self._btn_mode_toggle.isChecked():
            self._btn_mode_toggle.setChecked(False)

    def _on_shortcut_undo(self):
        if not self._selected_points:
            return
        self._selected_points.pop()
        if self._results:
            self._results.pop()
            self._results_panel.update_results(self._results)
        self._viewer.set_points(self._selected_points)
        self._status_label.setText(f"已撤销最后一个测点 (剩余 {len(self._selected_points)})")

    def _on_shortcut_seek(self, delta: int):
        if not self._is_video_mode or self._video_worker is None:
            return
        new_idx = max(0, (self._video_frame_idx or 0) + delta)
        if hasattr(self._video_worker, "seek"):
            self._video_worker.seek(new_idx)

    def _update_result_card(self, result: dict, point: tuple):
        self._lbl_point.setText(f"像素坐标: ({point[0]}, {point[1]})")
        if not result.get("valid", True):
            self._lbl_slant.setText("斜距: 无地面交点")
            self._lbl_horiz.setText("水平距离: —")
            self._lbl_hdiff.setText("高度差: —")
            self._lbl_world.setText("世界坐标: —")
            self._lbl_uncert.setText("不确定度: —")
            self._lbl_tri_slant.setVisible(False)
            self._lbl_tri_meta.setVisible(False)
            return
        tri = result.get("tri_result")
        if tri:
            self._lbl_tri_slant.setText(f"多帧三角化: {tri['slant_distance']:.2f} m")
            self._lbl_tri_slant.setVisible(True)
            n_obs = tri.get("num_obs", 0)
            win = tri.get("window_size", 0)
            baseline = tri.get("baseline", 0)
            reproj = tri.get("reprojection_error", 0)
            dev = tri.get("deviation_at_F", 0)
            conf = tri.get("confidence", 0)
            parts = [f"基于 {n_obs}/{win} 帧", f"基线 {baseline:.1f}m",
                     f"重投影误差 {reproj:.1f}px", f"置信度 {conf:.2f}"]
            if dev > 5:
                parts.append(f"追踪偏差 {dev:.0f}px")
            self._lbl_tri_meta.setText(" | ".join(parts))
            self._lbl_tri_meta.setVisible(True)
            self._lbl_slant.setText(f"单帧参考: {result['slant_distance']:.2f} m")
            self._lbl_slant.setStyleSheet("font-size: 12px; padding: 1px 0; color: #888;")
        else:
            self._lbl_tri_slant.setVisible(False)
            self._lbl_tri_meta.setVisible(False)
            self._lbl_slant.setText(f"斜距: {result['slant_distance']:.2f} m")
            self._lbl_slant.setStyleSheet("font-size: 12px; padding: 1px 0;")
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
        logger.info("event=points_cleared prev_count=%d", len(self._results))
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
        if self._tracking_worker:
            self._tracking_worker.clear()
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
        if self._tracking_worker:
            self._tracking_worker.clear()
        self._tracking_active = False
        self._chart.clear()
        self._zoom_factor = 1.0
        self._input_zoom._input.setText("1.0")
        self._btn_start_track.setEnabled(False)
        self._btn_stop_track.setEnabled(False)
        self._lbl_track_status.setText("未启动")
        self._lbl_track_status.setStyleSheet("font-size: 12px; color: #888;")
        if self._osd_preprocessor:
            self._osd_preprocessor.cancel()
        self._btn_extract_osd.setEnabled(False)
        self._lbl_osd_status.setText("")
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
        except ValueError as e:
            logger.debug("event=float_parse_failed text=%r err=%s", le.text(), e)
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
        """计算 GPS 参考距离与误差；委托至 ranging_service。

        视频模式优先使用逐帧相机 GPS (来自 OSDLookup), 降级使用静态 camera_gps。
        """
        cam_gps = self._camera_gps
        # P1.5: 优先使用逐帧 GPS
        if row < len(self._results):
            frame_gps = self._results[row].get("_camera_gps_at_frame")
            if frame_gps and frame_gps.get("latitude") is not None \
                    and frame_gps.get("longitude") is not None:
                from src.utils.gps_utils import GeodeticCoord
                cam_gps = GeodeticCoord(
                    latitude=frame_gps["latitude"],
                    longitude=frame_gps["longitude"],
                    altitude=frame_gps.get("height"),
                )
        if cam_gps is None or not cam_gps.is_valid():
            return None
        if self._pose is None:
            return None
        if row >= len(self._results):
            return None

        slant = self._results[row].get("slant_distance", 0)
        return calc_gps_error_full(
            slant_distance=slant,
            camera_gps=cam_gps,
            point_gps=point_gps,
            pose_height=self._pose.height,
            ground_elevation=self._ground_elevation,
        )

    def _rebuild_results_table(self):
        rebuilt = []
        for i, (pt, r) in enumerate(zip(self._selected_points, self._results)):
            rebuilt.append(self._make_row_data(i + 1, pt, r))
        self._results_panel.update_results(rebuilt)

    def _make_row_data(self, idx: int, pt: tuple, r: dict) -> dict:
        data = make_row_data(idx, pt, r)
        data["_point_gps"] = r.get("_point_gps") or self._results_panel.get_row_gps(idx - 1)
        return data

    def _get_current_pose(self):
        # P1: 视频模式 + OSDLookup 就绪 → 查表 (含插值, < 1ms)
        if self._is_video_mode and self._osd_lookup is not None and self._osd_lookup.has_data():
            cached = self._osd_lookup.get_pose_at(self._video_frame_idx)
            if cached is not None and any(cached.get(k) is not None
                                          for k in ("azimuth_angle", "pitch_angle", "roll_angle")):
                from src.pose.pose_model import DronePose
                # 用户手动改的高度/脱靶量优先
                panel = self._pose_panel.current_pose()
                height = panel.height if (panel and panel.height > 0) else (cached.get("height") or 0.0)
                x_off = panel.x_offset if (panel and panel.x_offset) else (cached.get("x_offset") or 0.0)
                y_off = panel.y_offset if (panel and panel.y_offset) else (cached.get("y_offset") or 0.0)
                return DronePose(
                    azimuth_angle=cached.get("azimuth_angle") or 0.0,
                    pitch_angle=cached.get("pitch_angle") or 0.0,
                    roll_angle=cached.get("roll_angle") or 0.0,
                    height=height,
                    x_offset=x_off,
                    y_offset=y_off,
                    zoom=cached.get("zoom") or 1.0,
                )
        # 视频模式 + PoseSequence → 帧插值
        if self._is_video_mode and self._pose_panel.pose_count() > 0:
            return self._pose_panel.pose_at_index(self._video_frame_idx)
        # PosePanel 当前字段值（用户可能已编辑）
        panel = self._pose_panel.current_pose()
        if panel is not None:
            return panel
        # 静态 pose
        if self._pose is not None:
            return self._pose
        return None

    def _is_playing(self) -> bool:
        return self._video_worker is not None and self._video_worker.is_playing()

    def _update_status(self):
        has_source = bool(self._image_path or self._video_path)
        has_pose = self._pose is not None
        n = len(self._results)
        if not has_source and not has_pose:
            self._status_label.setText("请打开图片/视频文件，然后加载姿态文件")
        elif has_source and not has_pose:
            if self._is_video_mode:
                self._status_label.setText(f"已加载 {Path(self._video_path).name} | 暂停后手动输入姿态参数即可选点测距")
            else:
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
        new_results = recalculate_results(self._calculator, pose, self._selected_points, self._results)
        # 保留 GPS 数据
        for i in range(len(new_results)):
            saved_gps = self._results_panel.get_row_gps(i)
            if saved_gps:
                new_results[i]['_point_gps'] = saved_gps
        self._results = new_results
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
        """左侧"参数配置"地面高程编辑 → 同步到 self._ground_elevation + PosePanel + 重算。"""
        try:
            self._ground_elevation = float(self._input_ground_elev._input.text())
        except ValueError as e:
            logger.debug("event=ground_elev_parse_failed text=%r err=%s",
                         self._input_ground_elev._input.text(), e)
            self._ground_elevation = 0.0
        if self._calculator:
            self._calculator.ground_elevation = self._ground_elevation
        # 同步到 PosePanel 只读字段 + AGL 标签
        self._pose_panel.set_ground_elevation(self._ground_elevation)
        self._update_status()
        self._recalculate_results()

    def _on_zoom_changed(self):
        try:
            self._zoom_factor = float(self._input_zoom._input.text())
        except ValueError as e:
            logger.debug("event=zoom_parse_failed text=%r err=%s",
                         self._input_zoom._input.text(), e)
            self._zoom_factor = 1.0
        if self._zoom_factor <= 0:
            self._zoom_factor = 1.0
            self._input_zoom._input.setText("1.0")
        self._sync_camera_to_image()

    def _on_recalculate(self):
        """用当前参数重算全部结果 — 委托至 ranging_service"""
        if not self._results:
            self._status_label.setText("没有可重算的结果"); return
        pose = self._get_current_pose()
        if pose is None:
            self._status_label.setText("缺少姿态数据，无法重算"); return
        self._sync_camera_to_image()
        new_results = recalculate_results(self._calculator, pose, self._selected_points, self._results)
        log_event(logger, logging.INFO, "results_recalculated",
                  n_points=len(new_results),
                  valid=sum(1 for r in new_results if r.get("valid")))
        # 保留 GPS 数据
        for i in range(len(new_results)):
            saved_gps = self._results_panel.get_row_gps(i)
            if saved_gps:
                new_results[i]['_point_gps'] = saved_gps
        self._results = new_results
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

        # A8: 多帧一致性自检 — 统计 GPS 关联点的相对误差率
        rel_errors = [self._results[i].get("rel_error_pct")
                      for i in range(len(self._results))
                      if self._results[i].get("rel_error_pct") is not None]
        if len(rel_errors) >= 3:
            avg_err = sum(abs(e) for e in rel_errors) / len(rel_errors)
            if avg_err > 30:
                QMessageBox.warning(
                    self, "标定/姿态异常警告",
                    f"已关联 GPS 的 {len(rel_errors)} 个测点平均相对误差 {avg_err:.1f}%。\n"
                    "强烈建议检查相机标定或姿态数据。",
                )
            elif avg_err > 10:
                self._status_label.setText(
                    self._status_label.text() +
                    f" ⚠ 平均相对误差 {avg_err:.1f}% (偏高)"
                )

    # ═══════════════════════════════════════════════════════════════
    # ═══════════════════════════════════════════════════════════════
    # OSD 预处理管线 — 全视频扫描 → .osd.npz → 查表读取
    # ═══════════════════════════════════════════════════════════════

    def _start_osd_preprocessor(self, video_path: str):
        """启动后台预处理: 扫描整段视频 → .osd.npz 缓存。

        如果已有缓存, 直接加载; 否则启动 QThread 跑 OSDPreprocessor。
        """
        cache_path = OSDPreprocessor.cache_path_for(video_path)
        if Path(cache_path).exists():
            try:
                self._osd_lookup = OSDLookup(cache_path)
                meta = self._osd_lookup.meta
                self._status_label.setText(
                    f"OSD 缓存已加载 ({meta.get('samples_extracted', '?')} 采样, "
                    f"步长 {meta.get('stride', '?')}, "
                    f"上次提取 {meta.get('extracted_at', '?')[:10]})")
                return
            except (OSError, ValueError) as e:
                logger.warning("OSD cache load failed, will re-extract: %s", e)

        # 启动后台线程 (带进度回调, 跨线程安全)
        self._osd_preprocess_thread = QThread(self)

        # 桥接: worker 线程回调 → Qt 信号 → UI 更新
        # 必须挂到 self 上, 否则局部变量会被 GC, worker 线程调 emit 时报
        # "SignalInstance object was already deleted"
        self._osd_progress_bridge = _OSDProgressBridge(self)
        def _on_progress(cur: int, tot: int, phase: str = "scanning"):
            pct = cur * 100 // tot if tot else 0
            phase_text = {
                "warming_up": "OCR 模型预热中",
                "scanning": "采样中",
            }.get(phase, phase)
            self._lbl_osd_status.setText(f"OSD {phase_text} ({pct}%)")
            self._pose_panel.set_osd_progress(cur, tot)
        self._osd_progress_bridge.progress.connect(
            _on_progress, Qt.ConnectionType.QueuedConnection)
        self._pose_panel.set_osd_progress(0, 1)
        self._lbl_osd_status.setText("OSD 启动中...")

        worker = OSDPreprocessor(video_path, progress_cb=self._osd_progress_bridge.progress.emit)
        worker.moveToThread(self._osd_preprocess_thread)
        self._osd_preprocess_thread.started.connect(worker.run)
        # 用 worker.finished 而不是 QThread.finished, 后者在 moveToThread + 普通方法 run 模式下
        # 不可靠。worker 自己 emit 完成后, 主线程进入加载流程。
        worker.finished.connect(
            lambda path, w: self._on_osd_preprocess_finished(path, w))
        # 不用 QThread.finished 兜底 — 它在 worker.finished 之前触发, 此时 cache 文件
        # 还没写完, 会误报"提取失败"。worker.finished 已足够可靠。
        self._osd_preprocessor = worker
        self._osd_preprocess_thread.start()
        self._status_label.setText("OSD 提取中 (全字段高精度) — 可继续浏览, 完成后自动就绪")

    def _on_osd_preprocess_finished(self, cache_path: str, worker):
        """预处理完成, 加载 cache。"""
        self._osd_preprocessor = None
        if self._osd_preprocess_thread is not None:
            self._osd_preprocess_thread = None
        self._pose_panel.hide_osd_progress()
        if not Path(cache_path).exists():
            self._status_label.setText("OSD 提取失败 (查看日志)")
            self._lbl_osd_status.setText("提取失败")
            return
        try:
            self._osd_lookup = OSDLookup(cache_path)
            meta = self._osd_lookup.meta
            n = meta.get('samples_extracted', '?')
            elapsed = meta.get('elapsed_seconds', '?')
            self._lbl_osd_status.setText(
                f"OSD 就绪 ({n} 采样, {elapsed}s) — PosePanel 现可显示全部姿态/ENH")
            msg = f"OSD 已就绪 ({n} 采样, "
            if meta.get("cancelled"):
                msg += "用户取消, 部分就绪) — "
            else:
                msg += f"用时 {elapsed}s) — "
            msg += "PosePanel 现可显示全部姿态/ENH"
            self._status_label.setText(msg)
            # 立即把当前帧的姿态刷新到 PosePanel
            self._refresh_pose_from_lookup()
        except (OSError, ValueError) as e:
            logger.error("OSD cache load after preprocess failed: %s", e)
            self._status_label.setText("OSD 缓存加载失败")
            self._lbl_osd_status.setText("缓存加载失败")

    def _refresh_pose_from_lookup(self):
        """按当前 video frame_idx 从 OSDLookup 查姿态, 同步到 PosePanel。

        纯查表模式: 仅在 OSD 缓存就绪时有效。
        """
        if self._osd_lookup is None:
            self._status_label.setText("OSD 缓存未就绪 — 请等待预处理完成 (查看进度)")
            return
        if not self._osd_lookup.has_data():
            self._status_label.setText("OSD 缓存为空 — 请点击 '重新提取OSD'")
            return
        pose = self._osd_lookup.get_pose_at(self._video_frame_idx)
        if pose is None:
            return

        panel = self._pose_panel
        # ENH: 只在当前高度 = 0 时才覆盖, 避免覆盖用户手动输入
        cur = panel.current_pose()
        if cur is None or cur.height <= 0:
            if pose.get("height") is not None and pose["height"] > 0:
                panel._input_height.setText(f"{pose['height']:.1f}")
        # 经纬度: 总是刷新 (用户不手动输入)
        if pose.get("longitude") is not None:
            self._cached_longitude = pose["longitude"]
        if pose.get("latitude") is not None:
            self._cached_latitude = pose["latitude"]
        # 角度/变焦: 总是从缓存覆盖
        if pose.get("azimuth_angle") is not None:
            panel._input_azimuth.setText(f"{pose['azimuth_angle']:.2f}")
        if pose.get("pitch_angle") is not None:
            panel._input_pitch.setText(f"{pose['pitch_angle']:.2f}")
        if pose.get("roll_angle") is not None:
            panel._input_roll.setText(f"{pose['roll_angle']:.2f}")
        if pose.get("zoom") is not None and pose["zoom"] > 0:
            self._input_zoom._input.setText(f"{pose['zoom']:.2f}")
        self._pose = panel.current_pose()
        panel.update_agl_label()

    def _on_extract_osd_clicked(self):
        """手动触发全视频 OSD 预提取 (覆盖已有缓存)。"""
        if not self._video_path:
            return
        self._osd_lookup = None
        self._start_osd_preprocessor(self._video_path)

    # ═══════════════════════════════════════════════════════════════
    # 视频跟踪
    # ═══════════════════════════════════════════════════════════════

    def _ensure_tracking_worker(self):
        """延迟构造 TrackingWorker + QThread，首次 _add_tracker 时调用"""
        if self._tracking_worker is not None:
            return
        self._tracking_worker = TrackingWorker(self._calculator)
        self._tracking_thread = QThread(self)
        self._tracking_worker.moveToThread(self._tracking_thread)

        # worker 输出信号 → 主线程 UI 更新
        self._tracking_worker.tracked_positions_ready.connect(self._viewer.set_tracked_positions)
        self._tracking_worker.chart_data_ready.connect(self._chart.set_tracks)
        self._tracking_worker.status_ready.connect(self._status_label.setText)

        # MainWindow._tracking_frame_ready → worker.process_frame（跨线程 QueuedConnection）
        self._tracking_frame_ready.connect(self._tracking_worker.process_frame)

        self._tracking_thread.start()

    def _update_track_status(self, alive_count: int = 0):
        """根据播放/暂停状态显示不同跟踪状态文本"""
        if self._is_playing():
            self._lbl_track_status.setText(f"跟踪中: {alive_count} 个点")
            self._lbl_track_status.setStyleSheet("font-size: 12px; color: #1565C0; font-weight: bold;")
        else:
            self._lbl_track_status.setText(f"已就绪 ({alive_count}点, 待播放)")
            self._lbl_track_status.setStyleSheet("font-size: 12px; color: #888;")

    def _add_tracker(self, point: tuple, init_distance: float,
                     initial_world_xyz=None):
        """视频模式下为当前选点创建跟踪器（委托 TrackingWorker）"""
        if self._current_frame is None or self._calculator is None:
            return
        self._ensure_tracking_worker()
        if self._tracking_worker is None:
            return

        n_existing = 1 if self._tracking_worker.has_trackers() else 0
        if n_existing >= 5:
            self._status_label.setText("最多同时跟踪 5 个点"); return

        self._tracking_worker.set_fps(self._video_worker.fps if self._video_worker else 30.0)
        self._tracking_worker.add_tracker(
            self._current_frame, point, init_distance,
            self._video_frame_idx, self._get_current_pose(),
            initial_world_xyz=initial_world_xyz)

        self._tracking_active = True
        self._btn_start_track.setEnabled(False)
        self._btn_stop_track.setEnabled(True)
        n = self._tracking_worker.alive_count()
        self._update_track_status(n)
        self._status_label.setText(f"开始跟踪点 [{n}/5]")
        self._chart.clear()
        self._viewer.clear_tracked_positions()

    def _on_start_tracking(self):
        """手动开始跟踪所有已有选点（委托 TrackingWorker）"""
        if not self._is_video_mode or not self._selected_points or self._calculator is None:
            return
        self._ensure_tracking_worker()
        if self._tracking_worker is None:
            return

        self._tracking_worker.set_fps(self._video_worker.fps if self._video_worker else 30.0)
        points = list(self._selected_points)
        distances = [res.get("slant_distance", 100) for res in self._results[:len(points)]]
        wc_list = []
        for res in self._results[:len(points)]:
            wc = res.get('target_world_coords')
            if wc:
                wc_list.append(np.array([float(wc[0]), float(wc[1]), float(wc[2])]))
            else:
                wc_list.append(None)
        self._tracking_worker.start_tracking(
            self._current_frame, points, distances,
            self._video_frame_idx, self._get_current_pose(),
            world_coords_list=wc_list if any(w is not None for w in wc_list) else None)

        self._tracking_active = True
        self._btn_start_track.setEnabled(False)
        self._btn_stop_track.setEnabled(True)
        self._update_track_status(len(points))
        self._chart.clear()

    def _on_stop_tracking(self):
        if self._tracking_worker:
            self._tracking_worker.stop_tracking()
        self._tracking_active = False
        self._btn_start_track.setEnabled(True)
        self._btn_stop_track.setEnabled(False)
        n_alive = self._tracking_worker.alive_count() if self._tracking_worker else 0
        if n_alive > 0:
            self._lbl_track_status.setText(f"已就绪 ({n_alive}点, 待播放)")
        else:
            self._lbl_track_status.setText("已停止")
        self._lbl_track_status.setStyleSheet("font-size: 12px; color: #888;")

    def _stop_video_worker(self):
        if self._video_worker: self._video_worker.stop(); self._video_worker.wait(); self._video_worker = None

    def _start_video_worker(self, path: str):
        self._stop_video_worker()
        self._video_worker = VideoWorker(path)
        self._video_worker.frame_ready.connect(self._on_video_frame)
        self._video_worker.finished.connect(self._on_video_finished)
        self._video_worker.error.connect(
            lambda e: (logger.error("event=video_decode_error err=%s", e),
                       QMessageBox.warning(self, "视频错误", e)))
        self._video_worker.pause()
        self._video_worker.start()

    def _on_video_frame(self, frame, idx: int):
        self._video_frame_idx = idx
        self._current_frame = frame  # Qt 信号已做拷贝，无需 .copy()
        self._frame_counter += 1
        self._lbl_frame.setText(f"帧: {idx + 1}/{self._video_total_frames}")
        self._video_slider.blockSignals(True)
        self._video_slider.setValue(idx)
        self._video_slider.blockSignals(False)

        if self._frame_counter == 1:
            self._viewer.load_image(frame)
        else:
            self._viewer.update_frame(frame)
        self._viewer.set_points(self._selected_points)

        # 转发帧到后台跟踪线程
        if self._tracking_active and self._tracking_worker:
            self._tracking_frame_ready.emit(
                frame, idx, self._get_current_pose(),
                self._ground_elevation, self._is_playing())

    def _toggle_video_play(self):
        if self._video_worker is None: return
        paused = self._video_worker.toggle_pause()
        if paused:
            self._btn_play.setText("播放")
            self._show_frame_at(self._video_frame_idx)
            self._refresh_pose_from_lookup()
        else:
            self._btn_play.setText("暂停")
            self._frame_counter = 0

    def _seek_video(self, frame_idx: int):
        self._video_frame_idx = frame_idx
        self._lbl_frame.setText(f"帧: {frame_idx + 1}/{self._video_total_frames}")
        if self._video_worker: self._video_worker.seek(frame_idx)
        self._show_frame_at(frame_idx)
        self._refresh_pose_from_lookup()
        self._update_time_label()

    def _seek_relative(self, seconds: float):
        """相对当前帧跳转 ±秒。Shift+Left/Right 用 ±10s, 普通 Left/Right 用 ±1s。"""
        if not self._is_video_mode:
            return
        delta = int(round(seconds * self._video_fps))
        new_idx = max(0, min(self._video_total_frames - 1,
                             self._video_frame_idx + delta))
        if new_idx == self._video_frame_idx:
            return
        # 若在播放中, 暂停以便用户看到新位置
        was_playing = self._video_worker.is_playing() if self._video_worker else False
        self._seek_video(new_idx)
        if was_playing:
            self._video_worker.resume() if self._video_worker else None
        self._update_time_label()

    def _on_speed_changed(self, text: str):
        """播放速度变化: '1×' → 1.0, '2×' → 2.0。"""
        try:
            self._play_speed = float(text.rstrip("×xX"))
        except ValueError:
            self._play_speed = 1.0
        if self._video_worker is not None:
            self._video_worker.set_speed(self._play_speed)

    def _update_time_label(self):
        """MM:SS / MM:SS 显示。"""
        if not self._is_video_mode:
            return
        cur = int(self._video_frame_idx / self._video_fps) if self._video_fps > 0 else 0
        tot = int(self._video_total_frames / self._video_fps) if self._video_fps > 0 else 0
        self._lbl_time.setText(f"{cur // 60:02d}:{cur % 60:02d} / {tot // 60:02d}:{tot % 60:02d}")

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
        logger.info("event=app_shutting_down")
        # 先停止跟踪线程，再停止视频/OSD worker
        if self._tracking_thread and self._tracking_thread.isRunning():
            self._tracking_thread.quit()
            self._tracking_thread.wait(3000)
        self._stop_video_worker()
        if self._osd_preprocessor:
            self._osd_preprocessor.cancel()
        clear_context()
        super().closeEvent(event)
