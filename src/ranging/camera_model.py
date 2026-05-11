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
    extrinsic_rotation: np.ndarray = field(default_factory=lambda: np.eye(3))  # 相机→机体旋转矩阵
    extrinsic_translation: np.ndarray = field(default_factory=lambda: np.zeros(3))  # 相机→机体平移(m)

    @property
    def camera_matrix(self) -> np.ndarray:
        """相机内参矩阵 3x3"""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ], dtype=np.float32)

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