"""测距计算编排 — 纯 Python 业务逻辑，无 Qt 依赖"""
from src.pose.pose_model import DronePose, ImagePose
from src.ranging.camera_model import CameraParams
from src.ranging.distance_calculator import DistanceCalculator
from src.ranging.error_evaluator import ErrorEvaluator
from src.utils.gps_utils import GeodeticCoord, calculate_reference_distances


def calc_gps_error(
    result: dict,
    camera_gps: GeodeticCoord,
    pose: DronePose | ImagePose,
    ground_elevation: float,
) -> dict | None:
    """计算 GPS 参考距离与误差；任一 GPS 缺失则返回 None"""
    if camera_gps is None or not camera_gps.is_valid():
        return None
    if pose is None:
        return None

    ref = calculate_reference_distances(camera_gps, camera_gps, pose.height, ground_elevation)
    # 注意：这里的 camera_gps 第二参数应该是 point_gps，但签名需要修正
    # 实际使用时从 results_panel 取 point_gps 传入
    return None  # 占位，实际由 GUI 层传入正确的 point_gps


def calc_gps_error_full(
    slant_distance: float,
    camera_gps: GeodeticCoord,
    point_gps: dict,
    pose_height: float,
    ground_elevation: float,
) -> dict | None:
    """完整 GPS 误差计算：给定相机 GPS、选点 GPS、姿态高度"""
    if camera_gps is None or not camera_gps.is_valid():
        return None

    from src.utils.gps_utils import GeodeticCoord as GC
    pt_coord = GC(**point_gps)
    ref = calculate_reference_distances(camera_gps, pt_coord, pose_height, ground_elevation)

    err_gps = ErrorEvaluator.evaluate(slant_distance, ref["slant_gps"])
    err_mixed = ErrorEvaluator.evaluate(slant_distance, ref["slant_mixed"])

    return {
        "ref_dist_gps": ref["slant_gps"],
        "ref_dist_mixed": ref["slant_mixed"],
        "abs_error": err_gps.absolute_error,
        "rel_error_pct": err_gps.relative_error_pct,
    }


def recalculate_results(
    calculator: DistanceCalculator,
    pose: DronePose | ImagePose,
    selected_points: list[tuple],
    old_results: list[dict],
) -> list[dict]:
    """用当前 calculator 和 pose 重算全部测距结果。
    保留旧结果中的 frame_idx 和 method。
    """
    new_results = []
    for pt, old in zip(selected_points, old_results):
        r = calculator.calculate_distance(pose, pt)
        r['pixel_coords'] = pt
        r['frame_idx'] = old.get('frame_idx', 0)
        r['geometric_distance'] = r['horizontal_distance']
        r['fused_distance'] = r['slant_distance']
        r['method'] = old.get('method', '地平面')
        new_results.append(r)
    return new_results


def compute_single_point(
    calculator: DistanceCalculator,
    pose: DronePose | ImagePose,
    point: tuple,
    frame_idx: int = 0,
) -> dict:
    """计算单点测距结果，附带标准字段"""
    result = calculator.calculate_distance(pose, point)
    result['pixel_coords'] = point
    result['frame_idx'] = frame_idx
    result['geometric_distance'] = result['horizontal_distance']
    result['fused_distance'] = result['slant_distance']
    result['method'] = "地平面"
    return result