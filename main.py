"""无人机选点测距系统 — CLI 入口

Phase 1: 图像模式 — 加载图片，交互选点，输出测距结果。
Phase 2: 视频模式 — 多帧三角化测距（委托至 tracking_service）。
"""

import argparse
import json
import os
import sys
from datetime import datetime

import cv2

from src.pose import PoseParser
from src.pose.pose_model import DronePose
from src.pose.pose_parser import PoseSequence
from src.ranging import CameraParams, DistanceCalculator
from src.selection.point_selector import PointSelector
from src.visualization.annotator import ImageAnnotator
from src.core.tracking_service import multi_frame_ranging


# ---------------------------------------------------------------------------
# Phase 1: 图像处理
# ---------------------------------------------------------------------------

def run_image_mode(image_path: str, pose_path: str,
                   camera_config: str, output_dir: str):
    """图像模式：加载 → 选点 → 测距 → 标注 → 保存"""

    image = cv2.imread(image_path)
    if image is None:
        sys.exit(f"无法加载图像: {image_path}")

    pose = _load_pose(pose_path)
    camera = CameraParams.from_yaml(camera_config)
    calc = DistanceCalculator(camera)

    print_help()
    results = []

    while True:
        selector = PointSelector("无人机选点测距")
        display = _build_display(image, results)
        point = selector.select_point(display)

        if point is None:
            break

        result = calc.calculate_distance(pose, point)
        result['pixel_coords'] = point
        result['geometric_distance'] = result['horizontal_distance']
        result['fused_distance'] = result['slant_distance']

        results.append(result)

        _print_result(len(results), result)

        preview = _build_display(image, results)
        cv2.imshow("测距结果 (N=继续 Q=退出)", preview)
        key = cv2.waitKey(0)
        cv2.destroyAllWindows()

        if key in (ord('q'), ord('Q')):
            break

    if results:
        _save_output(image, results, image_path, output_dir)


def _load_pose(path: str):
    if path.endswith('.json'):
        return PoseParser.from_json(path)
    elif path.endswith('.csv'):
        return PoseParser.from_csv(path)
    sys.exit(f"不支持姿态文件格式: {path}")


def _build_display(image, results):
    """构建带标注和信息的显示图像"""
    img = image.copy()
    for r in results:
        img = ImageAnnotator.annotate_point(img, r['pixel_coords'], r)
    if results:
        img = ImageAnnotator.overlay_info_panel(img, results)
    return img


def _print_result(idx, result):
    print(f"\n=== 点 {idx} 测距结果 ===")
    print(f"  像素坐标: {result['pixel_coords']}")
    print(f"  三角测距: {result['slant_distance']:.2f} m")
    print(f"  水平距离: {result['horizontal_distance']:.2f} m")
    print(f"  高度差:   {result['height_diff']:.2f} m")
    print(f"  世界坐标: {result['target_world_coords']}")
    if not result.get('valid', True):
        print(f"  ⚠ 无效测量 — 射线未与地面相交")


def _save_output(image, results, src_path, output_dir):
    final = image.copy()
    for r in results:
        final = ImageAnnotator.annotate_point(final, r['pixel_coords'], r)
    final = ImageAnnotator.overlay_info_panel(final, results)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = os.path.splitext(os.path.basename(src_path))[0]
    path = os.path.join(output_dir, f"{name}_annotated_{ts}.jpg")
    ImageAnnotator.save_image(final, path)
    print(f"\n标注图像已保存: {path}")


# ---------------------------------------------------------------------------
# Phase 2: 视频处理 — 多帧三角化测距（委托 tracking_service）
# ---------------------------------------------------------------------------

def run_video_mode(video_path: str, pose_path: str,
                   camera_config: str, output_dir: str,
                   frame_idx: int = 0, point_str: str = "",
                   ground_elevation: float = 0.0):
    """视频模式 — 指定帧号+像素坐标，输出多帧三角化测距"""
    camera = CameraParams.from_yaml(camera_config)

    pose_seq = _load_pose_sequence(pose_path)
    if pose_seq is None:
        sys.exit("姿态文件加载失败")
    print(f"姿态: {pose_path}  ({len(pose_seq)} 帧覆盖)")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"无法打开视频: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    print(f"视频: {video_path}  ({total_frames} 帧, {fps:.1f} fps)")

    if not point_str:
        print(f"\n使用 --point X,Y 指定像素坐标进行测距")
        cap.release()
        return

    try:
        px, py = map(int, point_str.split(","))
    except ValueError:
        sys.exit(f"像素坐标格式错误: {point_str} (应为 X,Y)")

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        sys.exit(f"无法读取第 {frame_idx} 帧")

    h, w = frame.shape[:2]
    if not (0 <= px < w and 0 <= py < h):
        sys.exit(f"像素坐标 ({px},{py}) 超出画面范围 {w}x{h}")

    result = multi_frame_ranging(
        video_path=video_path,
        current_frame=frame,
        click_x=px, click_y=py,
        pose_at_index_fn=pose_seq.interpolate_at,
        active_camera=camera,
        ground_elevation=ground_elevation,
        target_frame=frame_idx,
        total_frames=total_frames,
        pose_count_fn=lambda: len(pose_seq),
    )

    if result is None:
        print(f"\n三角化失败 — 窗口内有效观测不足")
        return

    print(f"\n=== 帧 {frame_idx} 像素 ({px},{py}) 测距结果 ===")
    print(f"  多帧三角化斜距:  {result['slant_distance']:.2f} m")
    print(f"  水平距离:        {result['horizontal_distance']:.2f} m")
    print(f"  高度差:          {result.get('height_diff', 0):.2f} m")
    wc = result.get('world_coords')
    if wc is not None:
        print(f"  世界坐标:        ({wc[0]:.1f}, {wc[1]:.1f}, {wc[2]:.1f})")
    print(f"  重投影误差:      {result.get('reprojection_error', 0):.2f} px")
    print(f"  基线:            {result.get('baseline', 0):.2f} m")
    print(f"  有效帧/窗口:     {result.get('num_obs', 0)}/{result.get('window_size', 0)}")
    print(f"  置信度:          {result.get('confidence', 0):.3f}")


def _load_pose_sequence(pose_path: str) -> PoseSequence | None:
    """加载姿态文件，支持 OSD 提取格式和纯姿态序列"""
    if not pose_path.endswith('.json'):
        print("警告: 仅支持 JSON 姿态文件")
        return None
    with open(pose_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, list):
        print("警告: 姿态文件应为 JSON 数组")
        return None
    if data and "frame_idx" in data[0]:
        return PoseSequence.from_osd_sequence(data)
    samples = []
    for i, item in enumerate(data):
        pose_data = item.get("姿态", item)
        samples.append({
            "frame_idx": i,
            "pose": DronePose.from_dict(pose_data),
            "zoom": item.get("参数", {}).get("变焦倍数", 1.0),
        })
    return PoseSequence(samples)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_help():
    print("\n操作说明:")
    print("  左键单击 → 选择目标点")
    print("  按 S 键  → 确认选点")
    print("  按 N 键  → 完成当前点，继续下一个点")
    print("  按 Q 键  → 退出并保存结果")


def main():
    parser = argparse.ArgumentParser(description="无人机选点测距系统")
    parser.add_argument("--input-type", choices=['image', 'video'],
                        default='image', help="输入类型 (默认: image)")
    parser.add_argument("--input", required=True, help="输入文件路径")
    parser.add_argument("--pose", required=True, help="姿态文件路径 (JSON/CSV)")
    parser.add_argument("--camera-config", default="config/camera.yaml",
                        help="相机配置文件")
    parser.add_argument("--output", default="output", help="输出目录")
    parser.add_argument("--frame", type=int, default=0,
                        help="视频模式: 目标帧号 (默认 0)")
    parser.add_argument("--point", default="",
                        help="视频模式: 像素坐标 X,Y (如 960,540)")
    parser.add_argument("--ground-elevation", type=float, default=0.0,
                        help="地面高程 (m)")
    args = parser.parse_args()

    for p in [args.input, args.pose, args.camera_config]:
        if not os.path.exists(p):
            sys.exit(f"文件不存在: {p}")
    os.makedirs(args.output, exist_ok=True)

    print(f"=== 无人机选点测距系统 ===")
    print(f"  输入: {args.input}  ({args.input_type})")
    print(f"  姿态: {args.pose}")
    print(f"  相机: {args.camera_config}")
    print(f"  输出: {args.output}")

    if args.input_type == 'image':
        run_image_mode(args.input, args.pose, args.camera_config, args.output)
    else:
        run_video_mode(args.input, args.pose, args.camera_config, args.output,
                       args.frame, args.point, args.ground_elevation)


if __name__ == "__main__":
    main()
