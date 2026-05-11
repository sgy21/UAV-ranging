"""无人机选点测距系统 — 入口

Phase 1: 图像模式 — 加载图片，交互选点，输出测距结果。
Phase 2 (预留): 视频模式 + 实时检测测距。
"""

import argparse
import os
import sys
from datetime import datetime

import cv2

from src.pose import PoseParser
from src.ranging import CameraParams, DistanceCalculator
from src.selection.point_selector import PointSelector
from src.visualization.annotator import ImageAnnotator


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

        geo = calc.calculate_geometric_projection(pose, point)
        result['geometric_distance'] = geo

        fused = calc.fuse_distances([result['slant_distance'], geo])
        result['fused_distance'] = fused

        results.append(result)

        _print_result(len(results), result, geo, fused)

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


def _print_result(idx, result, geo, fused):
    print(f"\n=== 点 {idx} 测距结果 ===")
    print(f"  像素坐标: {result['pixel_coords']}")
    print(f"  三角测距: {result['slant_distance']:.2f} m")
    print(f"  几何投影: {geo:.2f} m")
    print(f"  融合结果: {fused:.2f} m")
    print(f"  水平距离: {result['horizontal_distance']:.2f} m")
    print(f"  高度差:   {result['height_diff']:.2f} m")
    print(f"  世界坐标: {result['target_world_coords']}")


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
# Phase 2 (预留): 视频处理
# ---------------------------------------------------------------------------

def run_video_mode(video_path: str, pose_path: str,
                   camera_config: str, output_dir: str):
    """视频模式 — 预留，后续通过 src/real_time/ 扩展"""
    print("[Phase 2] 视频模式尚未实现，请使用图像模式。")
    print(f"  输入: {video_path}")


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
        run_video_mode(args.input, args.pose, args.camera_config, args.output)


if __name__ == "__main__":
    main()
