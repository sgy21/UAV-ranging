"""标定点管理 — 地面控制点 (GCP) 的持久化存储与查询"""
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class CalibrationPoint:
    """地面标定点 — 已知精确 GPS 坐标的参考点"""
    name: str
    latitude: float
    longitude: float
    altitude: float
    description: str = ""

    def as_gps_dict(self) -> dict:
        return {"latitude": self.latitude, "longitude": self.longitude, "altitude": self.altitude}


class CalibrationManager:
    """标定点集合的加载/保存/增删/查询"""

    def __init__(self, config_path: Path):
        self._path = config_path
        self._points: List[CalibrationPoint] = []
        self._load()

    def _load(self):
        if not self._path.exists():
            self._save()
            return
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._points = [
                CalibrationPoint(
                    name=p["名称"],
                    latitude=p["纬度"],
                    longitude=p["经度"],
                    altitude=p.get("海拔", 0),
                    description=p.get("描述", ""),
                )
                for p in data.get("标定点", [])
            ]
        except Exception as e:
            logger.warning("calibration_load_failed path=%s err=%s", self._path, e)
            self._points = []

    def _save(self):
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump({
                "标定点": [
                    {
                        "名称": p.name,
                        "纬度": p.latitude,
                        "经度": p.longitude,
                        "海拔": p.altitude,
                        "描述": p.description,
                    }
                    for p in self._points
                ]
            }, f, ensure_ascii=False, indent=2)

    @property
    def points(self) -> List[CalibrationPoint]:
        return list(self._points)

    def find(self, name: str) -> Optional[CalibrationPoint]:
        for p in self._points:
            if p.name == name:
                return p
        return None

    def add(self, name: str, latitude: float, longitude: float, altitude: float, description: str = "") -> bool:
        if self.find(name):
            return False
        self._points.append(CalibrationPoint(name, latitude, longitude, altitude, description))
        self._save()
        return True

    def remove(self, name: str) -> bool:
        for i, p in enumerate(self._points):
            if p.name == name:
                del self._points[i]
                self._save()
                return True
        return False

    def update(self, name: str, **kwargs) -> bool:
        p = self.find(name)
        if not p:
            return False
        for k, v in kwargs.items():
            if hasattr(p, k):
                setattr(p, k, v)
        self._save()
        return True
