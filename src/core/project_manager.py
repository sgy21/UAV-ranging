"""工程文件管理 — 保存/加载/导出，无 Qt 依赖"""
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.pose.pose_model import DronePose, ImagePose
from src.ranging.camera_model import CameraParams
from src.utils.gps_utils import GeodeticCoord


def pose_to_dict(pose: DronePose | ImagePose) -> dict:
    return {
        "azimuth_angle": pose.azimuth_angle,
        "pitch_angle": pose.pitch_angle,
        "roll_angle": pose.roll_angle,
        "height": pose.height,
    }


def camera_to_dict(camera: CameraParams) -> dict:
    return {
        "fx": camera.fx, "fy": camera.fy,
        "cx": camera.cx, "cy": camera.cy,
        "width": camera.width, "height": camera.height,
        "distortion": camera.distortion.tolist(),
        "extrinsic_rotation": camera.extrinsic_rotation.tolist(),
        "extrinsic_translation": camera.extrinsic_translation.tolist(),
    }


def build_project(
    source_path: str,
    annotated_img_path: str,
    zoom_factor: float,
    ground_elevation: float,
    pose: Optional[DronePose | ImagePose],
    camera_gps: Optional[GeodeticCoord],
    selected_points: list[tuple],
    results: list[dict],
    row_gps_data: list[dict | None],
) -> dict:
    """构建 v1.4 工程文件数据结构"""
    params = {
        "变焦倍数": zoom_factor,
        "地面高程": ground_elevation,
    }
    if pose is not None:
        # P0.2: 持久化脱靶量
        params["X脱靶量"] = float(getattr(pose, "x_offset", 0.0) or 0.0)
        params["Y脱靶量"] = float(getattr(pose, "y_offset", 0.0) or 0.0)
    project = {
        "version": "1.4",
        "来源": source_path,
        "标注图": annotated_img_path,
        "参数": params,
        "姿态": pose_to_dict(pose) if pose else None,
        "相机GPS": {
            "纬度": camera_gps.latitude,
            "经度": camera_gps.longitude,
            "海拔": camera_gps.altitude,
        } if camera_gps else None,
        "选点": [
            {"像素X": pt[0], "像素Y": pt[1]}
            for pt in selected_points
        ],
        "结果": [
            {
                "斜距": res.get("slant_distance", 0),
                "水平距离": res.get("horizontal_distance", 0),
                "高度差": res.get("height_diff", 0),
                "参考_GPS": res.get("ref_dist_gps"),
                "参考_混合": res.get("ref_dist_mixed"),
                "绝误(m)": res.get("abs_error"),
                "相误(%)": res.get("rel_error_pct"),
                "gps": row_gps_data[i] if i < len(row_gps_data) else None,
            }
            for i, res in enumerate(results)
        ],
    }
    return project


def save_project_json(project: dict, json_path: Path) -> None:
    """保存工程 JSON 文件"""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(project, f, ensure_ascii=False, indent=2)


def generate_base_name(source_path: str) -> str:
    if source_path:
        return f"result{Path(source_path).stem}"
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def make_row_data(idx: int, pt: tuple, r: dict) -> dict:
    """将单行测距结果转为表格行数据"""
    wc = r.get('target_world_coords', (0, 0, 0))
    return {
        "index": idx,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "frame_idx": r.get("frame_idx", 0),
        "pixel_x": pt[0], "pixel_y": pt[1],
        "slant_distance": r.get("slant_distance", 0),
        "geometric_distance": r.get("geometric_distance", 0),
        "fused_distance": r.get("fused_distance", 0),
        "horizontal_distance": r.get("horizontal_distance", 0),
        "height_diff": r.get("height_diff", 0),
        "uncertainty": r.get("uncertainty", 0),
        "world_x": float(wc[0]), "world_y": float(wc[1]), "world_z": float(wc[2]),
        "ref_dist_gps": r.get("ref_dist_gps"),
        "ref_dist_mixed": r.get("ref_dist_mixed"),
        "abs_error": r.get("abs_error"),
        "rel_error_pct": r.get("rel_error_pct"),
    }