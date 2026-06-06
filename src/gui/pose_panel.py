"""姿态数据面板 — 文件加载 + PoseSequence 插值 + 手动编辑"""
from src.utils.logger import get_logger

logger = get_logger(__name__)
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QFormLayout, QLabel,
    QPushButton, QFileDialog, QGroupBox,
    QHBoxLayout, QMessageBox, QProgressBar, QLineEdit,
)
from PySide6.QtCore import Signal

from src.pose import PoseParser, PoseSequence, DronePose


class PosePanel(QWidget):
    """显示/编辑无人机姿态数据，支持 PoseSequence 帧插值。

    四个姿态字段为 QLineEdit，用户可随时编辑：
      - 文件加载或 OSD 提取时自动填充
      - 编辑后实时生效
    """

    pose_changed = Signal(object)  # DronePose
    sequence_loaded = Signal(int)  # sample_count

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pose = None
        self._pose_list = []
        self._pose_sequence = None
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        group = QGroupBox("吊舱姿态")
        form = QFormLayout(group)

        self._input_azimuth = QLineEdit("--")
        self._input_azimuth.setStyleSheet("font-size: 13px; font-weight: bold;")
        self._input_azimuth.editingFinished.connect(self._on_field_edit)
        form.addRow("方位角 (°):", self._input_azimuth)

        self._input_pitch = QLineEdit("--")
        self._input_pitch.setStyleSheet("font-size: 13px; font-weight: bold;")
        self._input_pitch.editingFinished.connect(self._on_field_edit)
        form.addRow("俯仰角 (°):", self._input_pitch)

        self._input_roll = QLineEdit("--")
        self._input_roll.setStyleSheet("font-size: 13px; font-weight: bold;")
        self._input_roll.editingFinished.connect(self._on_field_edit)
        form.addRow("滚转角 (°):", self._input_roll)

        self._input_height = QLineEdit("--")
        self._input_height.setStyleSheet("font-size: 13px; font-weight: bold;")
        self._input_height.editingFinished.connect(self._on_field_edit)
        form.addRow("高度 (m):", self._input_height)

        # P0.2: 脱靶量 — 像素不在图像中心时的相机光心修正量
        self._input_x_offset = QLineEdit("0.0")
        self._input_x_offset.setStyleSheet("font-size: 13px; font-weight: bold;")
        self._input_x_offset.setToolTip("OSD 准星相对目标中心的横向像素偏移\n"
                                        "正值=目标在画面右侧 (相机需左偏)")
        self._input_x_offset.editingFinished.connect(self._on_field_edit)
        form.addRow("X 脱靶量 (px):", self._input_x_offset)

        self._input_y_offset = QLineEdit("0.0")
        self._input_y_offset.setStyleSheet("font-size: 13px; font-weight: bold;")
        self._input_y_offset.setToolTip("OSD 准星相对目标中心的纵向像素偏移\n"
                                        "正值=目标在画面下方")
        self._input_y_offset.editingFinished.connect(self._on_field_edit)
        form.addRow("Y 脱靶量 (px):", self._input_y_offset)

        # P0.3: 地面高程 (只读, 由左侧"参数配置"输入; AGL 自动显示)
        self._input_ground_elev = QLineEdit("0")
        self._input_ground_elev.setReadOnly(True)
        self._input_ground_elev.setStyleSheet(
            "font-size: 14px; font-weight: bold; background: #F0F0F0; padding: 2px;")
        self._input_ground_elev.setToolTip("地面海拔高度 (m) — 请在左侧\"参数配置\"卡片中修改")
        form.addRow("地面高程 (m):", self._input_ground_elev)

        self._lbl_agl = QLabel("AGL: —")
        self._lbl_agl.setStyleSheet(
            "color: #1976d2; font-size: 14px; font-weight: bold; padding: 2px;")
        self._lbl_agl.setToolTip("AGL = 海拔高度 - 地面高程\n"
                                  "未设高度时显示 '—'")
        form.addRow("离地高度 (m):", self._lbl_agl)

        layout.addWidget(group)

        self._seq_status = QLabel("")
        self._seq_status.setStyleSheet("font-size: 11px; color: #888; padding: 2px 0;")
        layout.addWidget(self._seq_status)

        self._progress = QProgressBar()
        self._progress.setVisible(False)
        self._progress.setTextVisible(True)
        self._progress.setFormat("OSD提取 %p%")
        layout.addWidget(self._progress)

        layout.addStretch()

        btn_layout = QHBoxLayout()
        load_btn = QPushButton("加载姿态文件")
        load_btn.clicked.connect(self._load_pose_file)
        btn_layout.addWidget(load_btn)
        layout.addLayout(btn_layout)

    # ── 字段编辑 ──────────────────────────────────────────────

    def _on_field_edit(self):
        """用户编辑任意字段时实时更新 pose 并通知外部"""
        pose = self._build_pose_from_fields()
        if pose:
            self._pose = pose
            self.pose_changed.emit(pose)
        self.update_agl_label()

    def _build_pose_from_fields(self) -> DronePose | None:
        """从输入框构建 DronePose，解析失败返回 None"""
        try:
            return DronePose(
                azimuth_angle=float(self._input_azimuth.text()),
                pitch_angle=float(self._input_pitch.text()),
                roll_angle=float(self._input_roll.text()),
                height=float(self._input_height.text()),
                x_offset=float(self._input_x_offset.text() or 0.0),
                y_offset=float(self._input_y_offset.text() or 0.0),
            )
        except (ValueError, TypeError) as e:
            logger.warning("event=pose_parse_failed az=%s pitch=%s roll=%s h=%s err=%s",
                           self._input_azimuth.text(), self._input_pitch.text(),
                           self._input_roll.text(), self._input_height.text(), e)
            return None

    def ground_elevation(self) -> float:
        """当前地面高程 (m)。解析失败回退 0。"""
        try:
            return float(self._input_ground_elev.text())
        except (ValueError, TypeError):
            return 0.0

    def update_agl_label(self):
        """根据当前 height 与 ground_elevation 更新 AGL 显示。"""
        try:
            h = float(self._input_height.text())
        except (ValueError, TypeError):
            self._lbl_agl.setText("AGL: —")
            return
        ge = self.ground_elevation()
        agl = h - ge
        self._lbl_agl.setText(f"AGL: {agl:.1f} m (海拔 {h:.1f} - 地面 {ge:.1f})")

    def set_ground_elevation(self, value: float):
        """外部设置地面高程 (由左侧"参数配置"编辑触发) — 更新只读字段 + AGL。"""
        self._input_ground_elev.setText(f"{value:.1f}")
        self.update_agl_label()

    # ── 程序化填充（文件加载 / OSD 提取） ─────────────────────

    def _set_fields(self, pose):
        """用 DronePose 填充输入框，不触发 textChanged 信号"""
        if pose is None:
            return
        for field, value in [
            (self._input_azimuth, pose.azimuth_angle),
            (self._input_pitch, pose.pitch_angle),
            (self._input_roll, pose.roll_angle),
            (self._input_height, pose.height),
            (self._input_x_offset, getattr(pose, "x_offset", 0.0)),
            (self._input_y_offset, getattr(pose, "y_offset", 0.0)),
        ]:
            field.blockSignals(True)
            field.setText(f"{value:.2f}")
            field.blockSignals(False)
        self._pose = pose
        self.update_agl_label()

    # ── 文件加载 ──────────────────────────────────────────────

    def load_pose_file(self, path: str) -> bool:
        try:
            import json
            if path.endswith('.json'):
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if isinstance(data, list):
                    if data and "frame_idx" in data[0]:
                        self._pose_sequence = PoseParser.from_osd_sequence(data)
                        self._pose_list = []
                    else:
                        self._pose_list = PoseParser.from_json_sequence(path)
                        self._pose_sequence = None
                    self._pose = self._pose_sequence.interpolate_at(0) if self._pose_sequence else (
                        self._pose_list[0] if self._pose_list else None)
                else:
                    self._pose = PoseParser.from_json(path)
                    self._pose_list = [self._pose]
                    self._pose_sequence = None
            else:
                self._pose_list = PoseParser.from_csv_sequence(path)
                self._pose = self._pose_list[0] if self._pose_list else None
                self._pose_sequence = None

            self._set_fields(self._pose)
            if self._pose:
                self.pose_changed.emit(self._pose)
                logger.info("event=pose_loaded path=%s az=%.2f pitch=%.2f roll=%.2f h=%.2f",
                            path, self._pose.azimuth_angle, self._pose.pitch_angle,
                            self._pose.roll_angle, self._pose.height)
            return self._pose is not None
        except Exception as e:
            logger.error("event=pose_load_failed path=%s err=%s", path, e)
            QMessageBox.warning(self, "加载失败", str(e))
            return False

    def _load_pose_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "加载姿态文件", "data", "JSON/CSV (*.json *.csv)")
        if path:
            self.load_pose_file(path)

    def load_osd_sequence(self, osd_list: list, fps: float):
        if not osd_list:
            return
        self._pose_sequence = PoseParser.from_osd_sequence(osd_list, fps)
        self._pose_list = []
        self._pose = self._pose_sequence.interpolate_at(0)
        self._set_fields(self._pose)
        self.pose_changed.emit(self._pose)
        self.sequence_loaded.emit(len(osd_list))
        self._seq_status.setText(f"OSD姿态: {len(osd_list)} 采样点 (插值已就绪)")

    def set_osd_progress(self, current: int, total: int):
        self._progress.setVisible(True)
        self._progress.setRange(0, total)
        self._progress.setValue(current)

    def hide_osd_progress(self):
        self._progress.setVisible(False)

    # ── 查询 ──────────────────────────────────────────────────

    def current_pose(self):
        """返回当前有效姿态：字段值优先，否则返回上次加载的 pose"""
        return self._build_pose_from_fields() or self._pose

    def set_pose(self, pose):
        """外部设置姿态（如从视频输入面板同步过来）"""
        self._set_fields(pose)
        self._pose_list = [pose]
        self._pose_sequence = None

    def pose_at_index(self, idx: int):
        """获取第 idx 帧的姿态 — 通过 PoseSequence 插值"""
        if self._pose_sequence is not None:
            return self._pose_sequence.interpolate_at(idx)
        if 0 <= idx < len(self._pose_list):
            return self._pose_list[idx]
        return self._pose_list[-1] if self._pose_list else None

    def pose_count(self) -> int:
        if self._pose_sequence is not None:
            return len(self._pose_sequence)
        return len(self._pose_list)

    @property
    def has_sequence(self) -> bool:
        return self._pose_sequence is not None or len(self._pose_list) > 0
