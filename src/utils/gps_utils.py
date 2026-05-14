"""GPS坐标工具 — WGS84 经纬度距离计算"""
from dataclasses import dataclass
import math


@dataclass
class GeodeticCoord:
    """WGS84 大地坐标"""
    latitude: float   # 度, -90~90
    longitude: float  # 度, -180~180
    altitude: float   # 米 (WGS84椭球高)

    def is_valid(self) -> bool:
        return -90 <= self.latitude <= 90 and -180 <= self.longitude <= 180


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine 公式计算两点水平距离 (m)"""
    R = 6371000.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(a))


def calculate_reference_distances(
    camera_gps: GeodeticCoord,
    point_gps: GeodeticCoord,
    pose_height: float,
    ground_elevation: float = 0.0,
) -> dict:
    """
    计算两种 GPS 参考斜距

    方案1 — 纯GPS:  水平用 haversine, 垂直用 GPS 高度差
    方案2 — 混合:   水平用 haversine, 垂直用 AGL (pose.height - ground_elevation)
    """
    horiz = haversine_distance(
        camera_gps.latitude, camera_gps.longitude,
        point_gps.latitude, point_gps.longitude,
    )
    vert_gps = abs(camera_gps.altitude - point_gps.altitude)
    slant_gps = math.sqrt(horiz ** 2 + vert_gps ** 2)
    agl = pose_height - ground_elevation
    slant_mixed = math.sqrt(horiz ** 2 + agl ** 2)

    return {
        "horizontal_distance": round(horiz, 2),
        "slant_gps": round(slant_gps, 2),
        "slant_mixed": round(slant_mixed, 2),
    }
