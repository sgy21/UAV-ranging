#!/usr/bin/env python3
"""CLI 批量提取工具 — 从 DYT 录屏视频中采样提取 OSD 姿态数据。

用法:
    python tools/extract_osd.py --input video.mp4 --output poses.json
    python tools/extract_osd.py --input video.mp4 --output poses.json --interval 5
    python tools/extract_osd.py --input video.mp4 --output poses.json --start 0 --end 1000 --interval 1
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.pose.osd_extractor import OSDExtractor


def main():
    parser = argparse.ArgumentParser(description="DYT 视频 OSD 姿态批量提取")
    parser.add_argument("--input", "-i", required=True, help="输入视频路径")
    parser.add_argument("--output", "-o", required=True, help="输出 JSON 路径")
    parser.add_argument("--interval", "-n", type=int, default=5,
                        help="采样间隔帧数 (默认 5 = 4Hz @ 20fps)")
    parser.add_argument("--start", type=int, default=0, help="起始帧号 (含)")
    parser.add_argument("--end", type=int, default=None, help="结束帧号 (含), 默认到视频末尾")
    parser.add_argument("--ground-elevation", type=float, default=367.2,
                        help="地面高程 (m), 默认 367.2")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"错误: 无法打开视频 {args.input}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    end_frame = args.end if args.end is not None else total_frames - 1
    end_frame = min(end_frame, total_frames - 1)

    print(f"视频: {Path(args.input).name}")
    print(f"分辨率: {w}×{h}, FPS: {fps:.1f}, 总帧数: {total_frames}")
    print(f"采样范围: 帧 {args.start} ~ {args.end if args.end else total_frames - 1}")
    print(f"采样间隔: {args.interval} 帧 ({args.interval/fps:.2f}s)")
    print()

    extractor = OSDExtractor(frame_width=w, frame_height=h,
                             ground_elevation=args.ground_elevation)

    results = []
    frame_idx = args.start
    processed = 0
    failed = 0

    try:
        from tqdm import tqdm
        total_samples = (end_frame - args.start) // args.interval + 1
        pbar = tqdm(total=total_samples, unit="帧", desc="提取中")
    except ImportError:
        pbar = None

    while frame_idx <= end_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            print(f"  ⚠ 帧 {frame_idx} 读取失败，跳过")
            frame_idx += args.interval
            continue

        try:
            data = extractor.extract(frame)
            data["frame_idx"] = frame_idx
            results.append(data)
            processed += 1
        except Exception as e:
            print(f"  ⚠ 帧 {frame_idx} OCR 失败: {e}")
            failed += 1

        if pbar:
            pbar.update(1)
        elif processed % 100 == 0:
            print(f"  已处理 {processed} 帧...")

        frame_idx += args.interval

    if pbar:
        pbar.close()

    cap.release()

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n完成: {processed} 成功, {failed} 失败, 输出 → {args.output}")


if __name__ == "__main__":
    main()
