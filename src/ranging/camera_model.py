import yaml
import numpy as np
from dataclasses import dataclass, field


@dataclass
class CameraParams:
    """相机内参和外参结构"""
    fx: float  # 焦距x（像素）
    fy: float  # 焦距y（像素）
    cx: float  # 主点x（像素）
    cy: float  # 主点y（像素）
    width: int  # 图像宽度
    height: int  # 图像高度
    distortion: np.ndarray = field(default_factory=lambda: np.zeros(5))  # 畸变系数 [k1,k2,p1,p2,k3]
    extrinsic_rotation: np.ndarray = field(default_factory=lambda: np.eye(3))  # 相机→机体坐标轴对齐矩阵 (固定安装偏置)
    extrinsic_translation: np.ndarray = field(default_factory=lambda: np.zeros(3))  # 相机→机体平移(m)

    @property
    def camera_matrix(self) -> np.ndarray:
        """相机内参矩阵 3x3"""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ], dtype=np.float32)

    def scale_to(self, actual_width: int, actual_height: int) -> "CameraParams":
        """按实际图像分辨率缩放内参，返回新的 CameraParams。
        fx/fy/cx/cy 按宽高比例缩放，畸变和外参不变。
        分辨率相同时返回 self。
        """
        if actual_width == self.width and actual_height == self.height:
            return self
        sx = actual_width / self.width
        sy = actual_height / self.height
        return CameraParams(
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            width=actual_width,
            height=actual_height,
            distortion=self.distortion.copy(),
            extrinsic_rotation=self.extrinsic_rotation.copy(),
            extrinsic_translation=self.extrinsic_translation.copy(),
        )

    def with_zoom(self, factor: float) -> "CameraParams":
        """按变焦倍数缩放等效焦距 (仅 fx/fy, 不动 cx/cy)。
        镜头变焦改变 FOV 但不改变主点位置。
        factor=1.0 时返回 self，fx/fy=0 返回 self (占位参数)。
        """
        if factor == 1.0 or self.fx == 0:
            return self
        return CameraParams(
            fx=self.fx * factor,
            fy=self.fy * factor,
            cx=self.cx,
            cy=self.cy,
            width=self.width,
            height=self.height,
            distortion=self.distortion.copy(),
            extrinsic_rotation=self.extrinsic_rotation.copy(),
            extrinsic_translation=self.extrinsic_translation.copy(),
        )

    @classmethod
    def from_yaml(cls, file_path: str) -> "CameraParams":
        """从YAML配置加载相机参数"""
        with open(file_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)["camera_params"]

        intrinsic = config["intrinsic"]
        resolution = config["resolution"]

        # 畸变系数
        distortion = np.array(config.get("distortion", [0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float32)

        # 外参
        extrinsic = config.get("extrinsic", {})
        rot = np.array(extrinsic.get("rotation_matrix", [[1,0,0],[0,1,0],[0,0,1]]), dtype=np.float32)
        trans = np.array(extrinsic.get("translation", [0.0, 0.0, 0.0]), dtype=np.float32)

        return cls(
            fx=intrinsic["fx"],
            fy=intrinsic["fy"],
            cx=intrinsic["cx"],
            cy=intrinsic["cy"],
            width=resolution["width"],
            height=resolution["height"],
            distortion=distortion,
            extrinsic_rotation=rot,
            extrinsic_translation=trans,
        )