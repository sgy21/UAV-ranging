import json
import csv
import bisect
from .pose_model import DronePose
from typing import List, Optional


class PoseSequence:
    """稀疏采样姿态序列 + 帧插值。

    从 OSD 提取的采样列表中构建，提供任意帧号的插值查询。
    角度使用 ±180° 环绕线性插值，高度/GPS 线性插值，变焦取最近邻。
    """

    def __init__(self, samples: list, fps: float = 20.0):
        """samples: [{"frame_idx": int, "pose": DronePose, "zoom": float}, ...]"""
        self._samples = sorted(samples, key=lambda s: s["frame_idx"])
        self._indices = [s["frame_idx"] for s in self._samples]
        self._fps = fps
        self._max_idx = self._indices[-1] if self._indices else 0

    def __len__(self) -> int:
        return self._max_idx + 1

    def _lerp(self, a, b, t):
        return a + (b - a) * t

    def _angle_lerp(self, a: float, b: float, t: float) -> float:
        """带 ±180° 环绕的角度线性插值"""
        diff = b - a
        if diff > 180:
            diff -= 360
        elif diff < -180:
            diff += 360
        result = a + diff * t
        if result > 180:
            result -= 360
        elif result < -180:
            result += 360
        return result

    def interpolate_at(self, frame_idx: int) -> Optional[DronePose]:
        """获取第 frame_idx 帧的姿态（线性插值）。"""
        if not self._samples:
            return None

        # 边界外取最近
        if frame_idx <= self._indices[0]:
            return self._samples[0]["pose"]
        if frame_idx >= self._indices[-1]:
            return self._samples[-1]["pose"]

        # 二分查找 + 线性插值
        pos = bisect.bisect_left(self._indices, frame_idx)
        if self._indices[pos] == frame_idx:
            return self._samples[pos]["pose"]

        i0, i1 = pos - 1, pos
        s0, s1 = self._samples[i0], self._samples[i1]
        f0, f1 = self._indices[i0], self._indices[i1]
        t = (frame_idx - f0) / (f1 - f0) if f1 != f0 else 0

        p0, p1 = s0["pose"], s1["pose"]
        interpolated = DronePose(
            azimuth_angle=self._angle_lerp(p0.azimuth_angle, p1.azimuth_angle, t),
            pitch_angle=self._angle_lerp(p0.pitch_angle, p1.pitch_angle, t),
            roll_angle=self._angle_lerp(p0.roll_angle, p1.roll_angle, t),
            height=self._lerp(p0.height, p1.height, t),
            x_offset=self._lerp(p0.x_offset, p1.x_offset, t),
            y_offset=self._lerp(p0.y_offset, p1.y_offset, t),
            azimuth_rate=self._lerp(p0.azimuth_rate, p1.azimuth_rate, t),
            pitch_rate=self._lerp(p0.pitch_rate, p1.pitch_rate, t),
            roll_rate=self._lerp(p0.roll_rate, p1.roll_rate, t),
        )
        return interpolated

    def zoom_at(self, frame_idx: int) -> float:
        """获取第 frame_idx 帧的变焦倍数（最近邻）。"""
        if not self._samples:
            return 1.0
        if frame_idx <= self._indices[0]:
            return self._samples[0].get("zoom", 1.0)
        if frame_idx >= self._indices[-1]:
            return self._samples[-1].get("zoom", 1.0)
        pos = bisect.bisect_left(self._indices, frame_idx)
        if pos > 0 and abs(self._indices[pos] - frame_idx) > abs(self._indices[pos - 1] - frame_idx):
            pos -= 1
        return self._samples[pos].get("zoom", 1.0)

    @staticmethod
    def from_osd_sequence(osd_list: list, fps: float = 20.0) -> "PoseSequence":
        """从 OSD 提取结果列表构建 PoseSequence。

        osd_list: [{"frame_idx": int, "姿态": {...}, "参数": {...}, "相机GPS": {...}}, ...]
        """
        samples = []
        for item in osd_list:
            pose_data = item.get("姿态", {})
            params = item.get("参数", {})
            samples.append({
                "frame_idx": item["frame_idx"],
                "pose": DronePose.from_dict(pose_data),
                "zoom": params.get("变焦倍数", 1.0),
            })
        return PoseSequence(samples, fps)


class PoseParser:
    """姿态数据解析器，支持JSON/CSV格式，包括单帧和视频序列"""
    @staticmethod
    def from_json(file_path: str) -> DronePose:
        """从JSON文件加载单帧姿态数据"""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        pose_data = data.get("姿态", data)
        return DronePose.from_dict(pose_data)

    @staticmethod
    def from_json_sequence(file_path: str) -> List[DronePose]:
        """从JSON文件加载姿态序列数据（视频用）。

        支持两种格式：
        1. 普通姿态序列: [{"azimuth_angle": ..., ...}, ...]
        2. OSD提取格式: [{"frame_idx": 0, "姿态": {...}, ...}, ...]
        """
        with open(file_path, "r", encoding="utf-8") as f:
            data_list = json.load(f)
        poses = []
        for data in data_list:
            pose_data = data.get("姿态", data)
            poses.append(DronePose.from_dict(pose_data))
        return poses

    @staticmethod
    def from_osd_sequence(osd_list: list, fps: float = 20.0) -> PoseSequence:
        """从 OSD 提取结果列表直接构建 PoseSequence。"""
        return PoseSequence.from_osd_sequence(osd_list, fps)

    @staticmethod
    def from_csv(file_path: str, row_idx: int = 0) -> DronePose:
        """从CSV文件加载指定行的姿态数据"""
        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        return DronePose.from_dict(rows[row_idx])

    @staticmethod
    def from_csv_sequence(file_path: str) -> List[DronePose]:
        """从CSV文件加载完整的姿态序列数据（视频用）"""
        poses = []
        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                poses.append(DronePose.from_dict(row))
        return poses

    @staticmethod
    def from_realtime(data: dict) -> DronePose:
        """从实时数据流（如UDP/TCP）加载姿态数据"""
        return DronePose.from_dict(data)
