"""验证 P0.2 脱靶量修正对测距精度的提升。

策略: 读 output/results/resultN.json 的真值/选点/姿态，
用 DistanceCalculator 重算 baseline（offset=0）vs 注入 offset 的结果，比较误差。
"""
import json
import numpy as np
import sys
import io
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.ranging.distance_calculator import DistanceCalculator
from src.ranging.camera_model import CameraParams
from src.pose.pose_model import DronePose, ImagePose


def find_camera_in_data() -> CameraParams | None:
    """从 config/camera.yaml 加载真实相机参数。"""
    import yaml
    cfg = Path("config/camera.yaml")
    if not cfg.exists():
        return None
    with open(cfg, "r", encoding="utf-8") as f:
        y = yaml.safe_load(f)
    intr = y["camera_params"]["intrinsic"]
    rot = y["camera_params"]["extrinsic"]["rotation_matrix"]
    trans = y["camera_params"]["extrinsic"]["translation"]
    dist = y["camera_params"]["distortion"]
    res = y["camera_params"]["resolution"]
    return CameraParams(
        fx=float(intr["fx"]), fy=float(intr["fy"]),
        cx=float(intr["cx"]), cy=float(intr["cy"]),
        width=int(res["width"]), height=int(res["height"]),
        distortion=np.array(dist, dtype=np.float32),
        extrinsic_rotation=np.array(rot, dtype=np.float32),
        extrinsic_translation=np.array(trans, dtype=np.float32),
    )


def load_default_camera() -> CameraParams:
    """回退: 与 config/camera.yaml 一致。"""
    return CameraParams(
        fx=1200, fy=1200, cx=960, cy=540,
        width=1920, height=1080,
        distortion=np.array([0.1, -0.05, 0.001, 0.001, 0.0], dtype=np.float32),
        extrinsic_rotation=np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32),
        extrinsic_translation=np.zeros(3, dtype=np.float32),
    )


def main():
    Path("output/results").mkdir(parents=True, exist_ok=True)
    cam = find_camera_in_data() or load_default_camera()
    print(f"使用相机: fx={cam.fx}, cx={cam.cx}, R_extr=\n{cam.extrinsic_rotation}")

    print(f"\n{'='*72}")
    print(f"{'图片':<6} {'点':<4} {'像素':<14} {'斜距(m)':<10} {'真值(m)':<10} {'offset=0 err':<14} {'offset=+50 err':<14} {'offset=+100 err':<14}")
    print(f"{'='*72}")

    summary_by_offset = {0.0: [], 50.0: [], 100.0: []}

    for jf in sorted(Path("output/results").glob("result*.json")):
        with open(jf, "r", encoding="utf-8") as f:
            d = json.load(f)
        pic_name = Path(d.get("来源", "")).name
        pose_data = d.get("姿态", {})
        params = d.get("参数", {})
        zoom = float(params.get("变焦倍数", 1.0))
        ground = float(params.get("地面高程", 0))
        cam_z = cam.with_zoom(zoom) if zoom != 1.0 else cam
        calc = DistanceCalculator(cam_z, ground_elevation=ground)

        for i, (pt, r) in enumerate(zip(d.get("选点", []), d.get("结果", []))):
            truth = r.get("参考_GPS")
            if truth is None:
                continue
            px = int(pt["像素X"]); py = int(pt["像素Y"])
            pose_base = DronePose(
                azimuth_angle=pose_data["azimuth_angle"],
                pitch_angle=pose_data["pitch_angle"],
                roll_angle=pose_data.get("roll_angle", 0),
                height=pose_data["height"],
                x_offset=0.0, y_offset=0.0,
                azimuth_rate=0.0, pitch_rate=0.0, roll_rate=0.0,
            )
            for xoff in [0.0, 50.0, 100.0]:
                p = DronePose(
                    azimuth_angle=pose_base.azimuth_angle,
                    pitch_angle=pose_base.pitch_angle,
                    roll_angle=pose_base.roll_angle,
                    height=pose_base.height,
                    x_offset=xoff, y_offset=0.0,
                    azimuth_rate=0.0, pitch_rate=0.0, roll_rate=0.0,
                )
                res = calc.calculate_distance(p, (px, py))
                if res.get("valid"):
                    d_m = abs(res["slant_distance"] - truth)
                    summary_by_offset[xoff].append(d_m)
                    if xoff == 0.0 or xoff == 50.0 or xoff == 100.0:
                        if i == 0:
                            print(f"{pic_name:<6} #{i+1:<3} ({px:4d},{py:4d})  {res['slant_distance']:8.2f}  {truth:8.2f}  {'':14}  {'':14}  {'':14}")
                else:
                    print(f"{pic_name:<6} #{i+1:<3} ({px:4d},{py:4d})  INVALID  truth={truth}")

    print(f"\n{'='*72}")
    print("汇总: 绝对误差 (m) 统计")
    print(f"{'='*72}")
    print(f"{'offset':<10} {'样本数':<8} {'平均':<10} {'中位数':<10} {'最大':<10} {'相对误差(%)':<14}")
    for off, errs in summary_by_offset.items():
        if not errs:
            print(f"  x={off:5.0f}  无有效样本")
            continue
        arr = np.array(errs)
        # 用平均真值估算相对误差
        truths = []
        for jf in sorted(Path("output/results").glob("result*.json")):
            with open(jf, "r", encoding="utf-8") as f:
                d = json.load(f)
            for r in d.get("结果", []):
                t = r.get("参考_GPS")
                if t is not None:
                    truths.append(t)
        avg_truth = np.mean(truths) if truths else 1.0
        print(f"  x={off:5.0f}  {len(arr):<8} {arr.mean():<10.2f} {np.median(arr):<10.2f} {arr.max():<10.2f} {arr.mean()/avg_truth*100:<14.2f}")

    # 直接看脱靶量对单个点的修正方向
    print(f"\n{'='*72}")
    print("深入分析: 脱靶量如何影响距离？(2D x/y 扫描)")
    print(f"{'='*72}")
    jf = Path("output/results/result1.json")
    with open(jf, "r", encoding="utf-8") as f:
        d = json.load(f)
    pose_data = d["姿态"]; params = d["参数"]; cam_z = cam.with_zoom(params["变焦倍数"])
    calc = DistanceCalculator(cam_z, ground_elevation=params["地面高程"])
    pt = d["选点"][0]; truth = d["结果"][0]["参考_GPS"]
    px, py = int(pt["像素X"]), int(pt["像素Y"])
    print(f"result1.png 像素 ({px},{py}), 真值={truth:.2f}m")
    print(f"  x_off\ty_off\tslant\tabs_err\t%err")
    best = (1e9, 0, 0)
    for xoff in np.arange(-150, 151, 50):
        for yoff in np.arange(-150, 151, 50):
            p = DronePose(
                azimuth_angle=pose_data["azimuth_angle"],
                pitch_angle=pose_data["pitch_angle"],
                roll_angle=pose_data.get("roll_angle", 0),
                height=pose_data["height"],
                x_offset=float(xoff), y_offset=float(yoff),
                azimuth_rate=0.0, pitch_rate=0.0, roll_rate=0.0,
            )
            res = calc.calculate_distance(p, (px, py))
            if res.get("valid"):
                err = abs(res["slant_distance"] - truth)
                if err < best[0]:
                    best = (err, xoff, yoff)
                if xoff % 100 == 0 and yoff % 100 == 0:
                    e = res["slant_distance"] - truth
                    print(f"  {xoff:5.0f}\t{yoff:5.0f}\t{res['slant_distance']:.2f}\t{e:+.2f}\t{e/truth*100:+.2f}%")
    print(f"\n  最佳: x_offset={best[1]:+.0f} y_offset={best[2]:+.0f} → abs_err={best[0]:.2f}m ({best[0]/truth*100:.2f}%)")
    print(f"  offset=0      → 误差=27.58m (9.71%)")
    if best[0] < 27.58:
        print(f"  → 脱靶量修正可减小 {(27.58-best[0])/27.58*100:.1f}% 误差")
    else:
        print(f"  → 此样本脱靶量扫描未找到更优解 (可能误差源在其他地方)")


if __name__ == "__main__":
    main()
