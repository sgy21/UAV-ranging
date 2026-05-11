from dataclasses import dataclass

@dataclass
class DronePose:
    """无人机姿态数据结构"""
    azimuth_angle: float  # 方位角度（°）
    pitch_angle: float    # 俯仰角度（°）
    roll_angle: float     # 滚转角度（°）
    x_offset: float       # X轴脱靶量（像素）
    y_offset: float       # Y轴脱靶量（像素）
    azimuth_rate: float   # 方位角速率（°/s）
    pitch_rate: float     # 俯仰角速率（°/s）
    roll_rate: float      # 滚转角速率（°/s）
    height: float         # 无人机高度（m）

    @classmethod
    def from_dict(cls, data: dict):
        """从字典初始化姿态数据"""
        return cls(
            azimuth_angle=data.get("azimuth_angle", 0.0),
            pitch_angle=data.get("pitch_angle", 0.0),
            roll_angle=data.get("roll_angle", 0.0),
            x_offset=data.get("x_offset", 0.0),
            y_offset=data.get("y_offset", 0.0),
            azimuth_rate=data.get("azimuth_rate", 0.0),
            pitch_rate=data.get("pitch_rate", 0.0),
            roll_rate=data.get("roll_rate", 0.0),
            height=data.get("height", 0.0)
        )