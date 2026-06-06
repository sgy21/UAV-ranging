from dataclasses import dataclass


@dataclass
class ImagePose:
    """图片测距用姿态 — 仅含测距必需的 4 个参数。

    角度为吊舱/云台相对于无人机机体的姿态角（非无人机自身姿态）。
    测距时假设无人机保持水平: R_world_drone = I。
    """
    azimuth_angle: float  # 吊舱方位角（°），绕机体 Z 轴，0=前，正=右偏
    pitch_angle: float    # 吊舱俯仰角（°），绕机体 X 轴，0=水平，正=抬头，负=低头
    roll_angle: float     # 吊舱滚转角（°），绕机体 Y 轴，0=水平，正=右倾
    height: float         # 无人机离地高度 AGL (m)
    x_offset: float = 0.0 # X 脱靶量（像素），P0.2 — 偏离像主点时光心平移修正
    y_offset: float = 0.0 # Y 脱靶量（像素）

    @classmethod
    def from_dict(cls, data: dict) -> "ImagePose":
        return cls(
            azimuth_angle=data.get("azimuth_angle", 0.0),
            pitch_angle=data.get("pitch_angle", 0.0),
            roll_angle=data.get("roll_angle", 0.0),
            height=data.get("height", 0.0),
            x_offset=data.get("x_offset", 0.0),
            y_offset=data.get("y_offset", 0.0),
        )


@dataclass
class DronePose:
    """视频测距用完整姿态 — 包含角速率和脱靶量，用于多帧跟踪和视差计算。

    角度为吊舱/云台相对于无人机机体的姿态角（非无人机自身姿态）。
    测距时假设无人机保持水平: R_world_drone = I。
    """
    azimuth_angle: float  # 吊舱方位角（°），绕机体 Z 轴，0=前，正=右偏
    pitch_angle: float    # 吊舱俯仰角（°），绕机体 X 轴，0=水平，正=抬头，负=低头
    roll_angle: float     # 吊舱滚转角（°），绕机体 Y 轴，0=水平，正=右倾
    x_offset: float       # X轴脱靶量（像素）
    y_offset: float       # Y轴脱靶量（像素）
    azimuth_rate: float   # 方位角速率（°/s）
    pitch_rate: float     # 俯仰角速率（°/s）
    roll_rate: float      # 滚转角速率（°/s）
    height: float         # 无人机离地高度 AGL (m)
    zoom: float = 1.0     # 变焦倍数（用于逐帧焦距调整）

    @classmethod
    def from_dict(cls, data: dict) -> "DronePose":
        return cls(
            azimuth_angle=data.get("azimuth_angle", 0.0),
            pitch_angle=data.get("pitch_angle", 0.0),
            roll_angle=data.get("roll_angle", 0.0),
            x_offset=data.get("x_offset", 0.0),
            y_offset=data.get("y_offset", 0.0),
            azimuth_rate=data.get("azimuth_rate", 0.0),
            pitch_rate=data.get("pitch_rate", 0.0),
            roll_rate=data.get("roll_rate", 0.0),
            height=data.get("height", 0.0),
            zoom=data.get("zoom", 1.0),
        )