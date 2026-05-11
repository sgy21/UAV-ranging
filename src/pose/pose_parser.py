import json
import csv
from .pose_model import DronePose
from typing import List

class PoseParser:
    """姿态数据解析器，支持JSON/CSV格式，包括单帧和视频序列"""
    @staticmethod
    def from_json(file_path: str) -> DronePose:
        """从JSON文件加载单帧姿态数据"""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return DronePose.from_dict(data)

    @staticmethod
    def from_json_sequence(file_path: str) -> List[DronePose]:
        """从JSON文件加载姿态序列数据（视频用）"""
        with open(file_path, "r", encoding="utf-8") as f:
            data_list = json.load(f)
        return [DronePose.from_dict(data) for data in data_list]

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