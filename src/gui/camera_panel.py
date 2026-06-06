"""相机参数编辑面板"""
from src.utils.logger import get_logger

logger = get_logger(__name__)
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QFormLayout, QDoubleSpinBox,
    QSpinBox, QPushButton, QHBoxLayout, QGroupBox, QLabel,
    QFileDialog, QMessageBox,
)
from PySide6.QtCore import Signal
import numpy as np


class CameraPanel(QWidget):
    """相机内参/外参编辑器，参数变更时发出信号触发重算"""

    params_changed = Signal(object)  # CameraParams

    def __init__(self, parent=None):
        super().__init__(parent)
        self._camera_params = None
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # -- 内参 --
        intrinsic_group = QGroupBox("内参")
        intrinsic_form = QFormLayout(intrinsic_group)

        self._fx = QDoubleSpinBox()
        self._fx.setRange(100, 10000); self._fx.setDecimals(1); self._fx.setValue(1200)
        intrinsic_form.addRow("fx:", self._fx)

        self._fy = QDoubleSpinBox()
        self._fy.setRange(100, 10000); self._fy.setDecimals(1); self._fy.setValue(1200)
        intrinsic_form.addRow("fy:", self._fy)

        self._cx = QDoubleSpinBox()
        self._cx.setRange(0, 10000); self._cx.setDecimals(1); self._cx.setValue(960)
        intrinsic_form.addRow("cx:", self._cx)

        self._cy = QDoubleSpinBox()
        self._cy.setRange(0, 10000); self._cy.setDecimals(1); self._cy.setValue(540)
        intrinsic_form.addRow("cy:", self._cy)

        self._width = QSpinBox()
        self._width.setRange(1, 8192); self._width.setValue(1920)
        intrinsic_form.addRow("宽度:", self._width)

        self._height = QSpinBox()
        self._height.setRange(1, 8192); self._height.setValue(1080)
        intrinsic_form.addRow("高度:", self._height)

        hint = QLabel("提示：宽高为基准分辨率，实际缩放由图像尺寸自动计算")
        hint.setStyleSheet("font-size: 11px; color: #888; padding-top: 2px;")
        intrinsic_form.addRow(hint)

        layout.addWidget(intrinsic_group)

        # -- 畸变 --
        dist_group = QGroupBox("畸变系数 [k1, k2, p1, p2, k3]")
        dist_form = QFormLayout(dist_group)
        self._dist_spins = []
        defaults = [0.1, -0.05, 0.001, 0.001, 0.0]
        for i, d in enumerate(defaults):
            sp = QDoubleSpinBox()
            sp.setRange(-10, 10); sp.setDecimals(4); sp.setValue(d)
            dist_form.addRow(f"d{i}:", sp)
            self._dist_spins.append(sp)
        layout.addWidget(dist_group)

        # -- 外参 --
        ext_group = QGroupBox("外参 — 安装偏移 (m)")
        ext_form = QFormLayout(ext_group)
        self._ext_x = QDoubleSpinBox()
        self._ext_x.setRange(-10, 10); self._ext_x.setDecimals(2)
        ext_form.addRow("X:", self._ext_x)
        self._ext_y = QDoubleSpinBox()
        self._ext_y.setRange(-10, 10); self._ext_y.setDecimals(2)
        ext_form.addRow("Y:", self._ext_y)
        self._ext_z = QDoubleSpinBox()
        self._ext_z.setRange(-10, 10); self._ext_z.setDecimals(2); self._ext_z.setValue(-0.1)
        ext_form.addRow("Z:", self._ext_z)
        layout.addWidget(ext_group)

        layout.addStretch()

        # -- 按钮 --
        btn_layout = QHBoxLayout()
        load_btn = QPushButton("从 YAML 加载")
        load_btn.clicked.connect(self._load_yaml)
        apply_btn = QPushButton("应用参数")
        apply_btn.setProperty("accent", True)
        apply_btn.clicked.connect(self._apply)
        btn_layout.addWidget(load_btn)
        btn_layout.addWidget(apply_btn)
        layout.addLayout(btn_layout)

        # 连接变更信号
        for sp in [self._fx, self._fy, self._cx, self._cy,
                    self._width, self._height] + self._dist_spins + [
                    self._ext_x, self._ext_y, self._ext_z]:
            sp.valueChanged.connect(lambda: None)  # 不自动触发，手动点"应用"

    # ---- 加载 / 应用 ----

    def load_from_config(self, camera_params):
        """从 CameraParams 对象加载到表单"""
        self._camera_params = camera_params
        self._fx.setValue(camera_params.fx)
        self._fy.setValue(camera_params.fy)
        self._cx.setValue(camera_params.cx)
        self._cy.setValue(camera_params.cy)
        self._width.setValue(camera_params.width)
        self._height.setValue(camera_params.height)
        for sp, d in zip(self._dist_spins, camera_params.distortion):
            sp.setValue(float(d))
        self._ext_x.setValue(float(camera_params.extrinsic_translation[0]))
        self._ext_y.setValue(float(camera_params.extrinsic_translation[1]))
        self._ext_z.setValue(float(camera_params.extrinsic_translation[2]))

    def _load_yaml(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "加载相机配置", "config", "YAML (*.yaml *.yml)")
        if not path:
            return
        try:
            from src.ranging.camera_model import CameraParams
            cp = CameraParams.from_yaml(path)
            self.load_from_config(cp)
            logger.info("event=camera_loaded path=%s fx=%.1f fy=%.1f cx=%.1f cy=%.1f",
                        path, cp.fx, cp.fy, cp.cx, cp.cy)
        except Exception as e:
            logger.error("event=camera_load_failed path=%s err=%s", path, e)
            QMessageBox.warning(self, "加载失败", str(e))

    def _apply(self):
        from src.ranging.camera_model import CameraParams
        distortion = np.array([sp.value() for sp in self._dist_spins], dtype=np.float32)
        ext_rot = np.eye(3, dtype=np.float32)
        ext_trans = np.array([self._ext_x.value(), self._ext_y.value(),
                              self._ext_z.value()], dtype=np.float32)

        cp = CameraParams(
            fx=self._fx.value(), fy=self._fy.value(),
            cx=self._cx.value(), cy=self._cy.value(),
            width=self._width.value(), height=self._height.value(),
            distortion=distortion,
            extrinsic_rotation=ext_rot,
            extrinsic_translation=ext_trans,
        )
        self._camera_params = cp
        self.params_changed.emit(cp)
