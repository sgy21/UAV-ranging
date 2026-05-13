"""姿态数据面板 — 文件加载 + 实时数据预留"""
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QFormLayout, QLabel,
    QPushButton, QFileDialog, QGroupBox,
    QHBoxLayout, QComboBox, QMessageBox,
)
from PySide6.QtCore import Signal, QTimer


class PosePanel(QWidget):
    """显示/加载无人机姿态数据"""

    pose_changed = Signal(object)  # DronePose

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pose = None
        self._pose_sequence = []  # 视频用
        self._realtime_timer = QTimer(self)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # 姿态值显示
        group = QGroupBox("吊舱姿态 (假设无人机水平)")
        form = QFormLayout(group)

        self._azimuth = QLabel("--")
        form.addRow("方位角 (°):", self._azimuth)
        self._pitch = QLabel("--")
        form.addRow("俯仰角 (°):", self._pitch)
        self._roll = QLabel("--")
        form.addRow("滚转角 (°):", self._roll)
        self._height = QLabel("--")
        form.addRow("高度 (m):", self._height)
        self._x_off = QLabel("--")
        form.addRow("X脱靶量:", self._x_off)
        self._y_off = QLabel("--")
        form.addRow("Y脱靶量:", self._y_off)
        layout.addWidget(group)

        layout.addStretch()

        # 加载按钮
        btn_layout = QHBoxLayout()
        load_btn = QPushButton("加载姿态文件")
        load_btn.clicked.connect(self._load_pose_file)
        btn_layout.addWidget(load_btn)
        layout.addLayout(btn_layout)

        # 实时数据预留
        realtime_group = QGroupBox("实时数据 (预留)")
        realtime_layout = QVBoxLayout(realtime_group)
        self._source_combo = QComboBox()
        self._source_combo.addItems(["文件模式", "UDP (预留)", "串口 (预留)"])
        self._source_combo.setEnabled(False)
        realtime_layout.addWidget(self._source_combo)
        layout.addWidget(realtime_group)

    def load_pose_file(self, path: str) -> bool:
        """公共方法：从文件路径加载姿态（单帧或序列），返回是否成功"""
        try:
            from src.pose import PoseParser
            import json
            if path.endswith('.json'):
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if isinstance(data, list):
                    self._pose_sequence = PoseParser.from_json_sequence(path)
                    self._pose = self._pose_sequence[0] if self._pose_sequence else None
                else:
                    self._pose = PoseParser.from_json(path)
                    self._pose_sequence = [self._pose]
            else:
                self._pose_sequence = PoseParser.from_csv_sequence(path)
                self._pose = self._pose_sequence[0] if self._pose_sequence else None
            self._update_display()
            if self._pose:
                self.pose_changed.emit(self._pose)
            return self._pose is not None
        except Exception as e:
            QMessageBox.warning(self, "加载失败", str(e))
            return False

    def _load_pose_file(self):
        """按钮回调：弹对话框 → 调用公共加载方法"""
        path, _ = QFileDialog.getOpenFileName(
            self, "加载姿态文件", "data", "JSON/CSV (*.json *.csv)")
        if path:
            self.load_pose_file(path)

    def _update_display(self):
        if self._pose is None:
            return
        self._azimuth.setText(f"{self._pose.azimuth_angle:.2f}")
        self._pitch.setText(f"{self._pose.pitch_angle:.2f}")
        self._roll.setText(f"{self._pose.roll_angle:.2f}")
        self._height.setText(f"{self._pose.height:.2f}")
        self._x_off.setText(f"{self._pose.x_offset:.2f}")
        self._y_off.setText(f"{self._pose.y_offset:.2f}")

    def current_pose(self):
        return self._pose

    def set_pose(self, pose):
        """直接设置当前姿态（用于工程加载恢复）"""
        self._pose = pose
        self._pose_sequence = [pose]
        self._update_display()

    def pose_at_index(self, idx: int):
        """获取姿态序列中第 idx 帧的姿态"""
        if 0 <= idx < len(self._pose_sequence):
            return self._pose_sequence[idx]
        return self._pose_sequence[-1] if self._pose_sequence else None

    def pose_count(self) -> int:
        return len(self._pose_sequence)
