"""修复后全面验算"""
import sys; sys.path.insert(0, r"C:\Users\27695\Desktop\66")
import numpy as np
from src.ranging.camera_model import CameraParams
from src.pose.pose_model import DronePose
from src.ranging.distance_calculator import DistanceCalculator

cam = CameraParams.from_yaml("config/camera.yaml")
pose = DronePose(133.57, -23.36, -0.27, -0.05, 0.0, 2.33, 0.87, 0.95, 367.6)
calc = DistanceCalculator(cam)

results = []
for label in ["PASS", "FAIL", "WARN"]:
    print(f"{'='*60}")

# ── P0-1: 伪融合已取消 ──
print("[P0-1] 伪融合检查")
r = calc.calculate_distance(pose, (889, 485))
print(f"  calculate_distance 只调一次: slant={r['slant_distance']}m, horiz={r['horizontal_distance']}m")
geo = calc.calculate_geometric_projection(pose, (889, 485))
print(f"  geometric_projection 仍可用(视频保留): {geo:.2f}m")
# 验证 horizontal == geometric (同一计算)
diff = abs(r['horizontal_distance'] - geo)
print(f"  horizontal vs geometric 差异: {diff:.4f}m {'PASS (同源)' if diff < 0.01 else 'FAIL'}")
results.append("PASS" if diff < 0.01 else "FAIL")

# ── P0-2: 不确定度含高度误差 ──
print(f"\n[P0-2] 不确定度含高度传播")
u = r['uncertainty']
# 纯像素扰动大约 0.3-0.5m，加上高度 1m @ h=367.6, d=819
# sigma_height ≈ 819/367.6 * 1.0 ≈ 2.23m
# total ≈ sqrt(0.3² + 2.23²) ≈ 2.25m
expected_min = 1.5  # 至少1.5m (高度传播主导)
print(f"  斜距={r['slant_distance']}m, 不确定度={u}m")
print(f"  高度误差贡献 ≈ {r['slant_distance']/pose.height*1.0:.2f}m")
if u >= expected_min:
    print(f"  PASS (含高度传播, u={u}m ≥ {expected_min}m)")
    results.append("PASS")
else:
    print(f"  WARN (不确定度偏小, 可能未含高度项)")
    results.append("WARN")
# 注意：姿态误差暂未传播，这是已知的待完善点

# ── P0-3: 射线指天拒绝计算 ──
print(f"\n[P0-3] 射线指天拒绝计算")
# 用极高俯仰角模拟指天
sky_pose = DronePose(0, 30, 0, 0, 0, 0, 0, 0, 100)  # 抬头30°+相机下倾30°=0°, 但向上看的像素
r_sky = calc.calculate_distance(sky_pose, (960, 100))  # 接近顶部
print(f"  抬头姿态+顶部像素: valid={r_sky['valid']}, slant={r_sky['slant_distance']}")
if not r_sky['valid']:
    print(f"  PASS (指天时valid=False, 正确拒绝)")
    results.append("PASS")
else:
    # 也可能正好指向地面
    world_vec, t, v = calc._world_ray(sky_pose, *(calc._undistort_point((960, 100))))
    print(f"  world_vec Z = {world_vec[2]:.4f} (应 < 0 才指向地面)")
    if world_vec[2] < 0:
        print(f"  PASS (该像素恰好指向地面, 不是bug)")
        results.append("PASS")
    else:
        print(f"  FAIL (指天却没有拒绝)")
        results.append("FAIL")

# ── P0 综合：_world_ray 公共化 ──
print(f"\n[_world_ray 重构]")
# 验证 calculate_distance 和 calculate_geometric_projection 都用了 _world_ray
import inspect
cd_src = inspect.getsource(calc.calculate_distance)
cg_src = inspect.getsource(calc.calculate_geometric_projection)
print(f"  calculate_distance 用 _world_ray: {'PASS' if '_world_ray' in cd_src else 'FAIL'}")
print(f"  geometric_projection 用 _world_ray: {'PASS' if '_world_ray' in cg_src else 'FAIL'}")
results.append("PASS" if '_world_ray' in cd_src and '_world_ray' in cg_src else "FAIL")

# ── P1-1: 表格含不确定度列 ──
print(f"\n[P1-1] 结果表格列")
from src.gui.results_panel import _COLS, _COL_KEYS
print(f"  列: {_COLS}")
print(f"  不确定度: {'PASS' if '不确定度(m)' in _COLS else 'FAIL'}")
print(f"  uncertainty key: {'PASS' if 'uncertainty' in _COL_KEYS else 'FAIL'}")
results.append("PASS" if '不确定度(m)' in _COLS and 'uncertainty' in _COL_KEYS else "FAIL")

# ── P1-2: 系统误差校准 ──
print(f"\n[P1-2] 系统误差校准")
# 检查 fit_systematic_model 是否仍为注释
with open("src/ranging/error_evaluator.py") as f:
    ee_src = f.read()
if "# @staticmethod" in ee_src and "fit_systematic_model" in ee_src:
    print(f"  WARN fit_systematic_model 仍为注释，未实现")
    results.append("WARN")
else:
    print(f"  PASS 已实现")
    results.append("PASS")

# ── P2: 单帧不伪称多方法 ──
print(f"\n[P2] 单帧方法去重")
# 检查 main_window.py 中图片选点不再调用 geometric_projection 和 fuse_distances
with open("src/gui/main_window.py", encoding="utf-8") as f:
    mw = f.read()
# 查找 _calculate_for_point 或类似的选点计算逻辑
geo_calls = mw.count("calculate_geometric_projection")
fuse_calls = mw.count("fuse_distances")
print(f"  main_window 中 geometric_projection 调用: {geo_calls}")
print(f"  main_window 中 fuse_distances 调用: {fuse_calls}")
if geo_calls == 0 and fuse_calls == 0:
    print(f"  PASS (GUI 不再调用伪融合)")
    results.append("PASS")
else:
    print(f"  WARN (仍有调用残留)")
    results.append("WARN")

# ── 汇总 ──
print(f"\n{'='*60}")
print(f"汇总: {results.count('PASS')}/{len(results)} PASS, {results.count('WARN')} WARN, {results.count('FAIL')} FAIL")
print(f"{'='*60}")

import os; os.remove(__file__)
