# 视频选点测距 — 技术方案

## 1. 问题定义

无人机挂载单目相机，飞行中拍摄视频，同时飞控记录每帧姿态（高度、方位角、俯仰角、横滚角）。当前系统仅支持图片模式：加载单张图片 → 点击选点 → 三角测距。视频播放基础设施已就绪（VideoWorker、播放控制、姿态序列），但缺少核心能力：**选点后自动跟踪、逐帧连续测距、时序滤波**。

目标：用户在视频任意帧选点后，系统自动跟踪该点并输出逐帧测距序列。

---

## 2. 设计思路

### 2.1 总体架构

**不改变现有三角测距算法**（`DistanceCalculator.calculate_distance` 已充分验证）。视频模式在其之上叠加三层：

1. **跟踪层**：Lucas-Kanade 光流 + 地面单应性验证，将用户选点逐帧传递
2. **滤波层**：每跟踪点一个 KalmanFilter，平滑测距序列
3. **校验层**（条件触发）：当累积基线 ≥ 10m 时，用 DLT 双帧三角化做一次 3D 重建，校验地平面法的系统偏差

```
VideoWorker → frame ─┬→ ImageViewer 显示（叠加跟踪标记）
                     ├→ PointTracker.track(frame) → 更新像素位置
                     ├→ DistanceCalculator.calculate_distance(pose, pixel) → 每帧地平面测距
                     ├→ KalmanFilter.filter(distance, dt) → 平滑
                     ├→ [条件] Triangulator.triangulate(frames) → 3D 坐标校验
                     ├→ DistanceChart 追加数据点
                     └→ ResultsPanel 追加行
```

### 2.2 为什么必须保留地平面法作为主路径

- 用户场景是平坦地面，假设成立
- 每帧地平面法给出连续测距序列，用户关注的是"距离如何变化"而非单次精度
- DLT 三角化退化时（小基线、纯旋转）必须回退，回退目标就是地平面法

### 2.3 为什么加入 DLT 三角化

- 当无人机飞行一段距离后（≥10m 基线），双帧三角化可以不依赖地面假设恢复目标 3D 坐标
- 用于校验：三角化结果与地平面法偏差 > 5% → 提示"目标可能不在地面"
- 不是主路径，是校验器

---

## 3. 跟踪算法：Lucas-Kanade 光流 + 单应性验证

### 3.1 算法选择

**为什么 LK 而非 CSRT/KCF**：CSRT/KCF 是 bounding-box 跟踪器，输出粗糙区域。测距对像素精度敏感（1px 误差可导致数米测距误差）。LK 光流专为稀疏点跟踪设计，支持亚像素精度。

**为什么不用已有实验方法**：`calculate_motion_parallax` 和 `calculate_slam_vo` 的 docstring 已标注"不应作为测距依据"，且它们试图用视觉估计距离（替代三角测距）而非跟踪选点。

### 3.2 混合策略

| 信号 | 作用 | 实现 |
|------|------|------|
| LK 光流 | 主跟踪器，输出亚像素坐标 | `cv2.calcOpticalFlowPyrLK` + 前向后向误差 |
| 地面单应性预测 | 验证信号：利用已知姿态预测点位，与光流结果比较 | 新模块 `HomographyPredictor` |
| NCC 模板匹配 | 光流失败时的回退方案 | `cv2.matchTemplate` |

### 3.3 质量评分（0~1）

三信号加权：
- LK 前向后向误差（主导，60% 权重）
- NCC 匹配分数（30% 权重）
- 单应性预测一致性（10% 权重）

| 评分区间 | 判定 | 行为 |
|------|------|------|
| ≥ 0.6 | 正常跟踪 | 测距可信 |
| 0.3 ~ 0.6 | 警告 | 测距仍计算，标记低置信 |
| < 0.3 连续 3 帧 | 丢失 | 暂停该点跟踪，通知用户 |

### 3.4 跟踪参数

| 参数 | 值 | 说明 |
|------|:--:|------|
| LK 窗口 | 31×31 px | 标准金字塔 LK 窗口 |
| 金字塔层数 | 3 | 处理大位移 |
| FB 误差阈值 | 1.0 px | 前向后向一致性检查 |
| NCC 搜索窗口 | ±50 px | 在单应性预测位置附近搜索 |
| 最大跟踪点数 | 5 | 同时跟踪 |

---

## 4. 逐帧测距 + 卡尔曼滤波

### 4.1 主路径：地平面法

每帧用跟踪到的像素坐标调用已有 `DistanceCalculator.calculate_distance(pose, pixel)`。

### 4.2 卡尔曼滤波

每跟踪点独立一个 `KalmanFilter`，state = `[slant_distance, velocity]`：

| 情况 | 行为 |
|------|------|
| 正常帧（有姿态 + 测距有效）| predict + update |
| 姿态缺失帧 | 仅 predict，不 update |
| 跟踪丢失帧 | 仅 predict，连续 10 帧无 update → 标记 LOST |

### 4.3 距离输出

```
逐帧输出结构（追加到跟踪点的 history）:
{
    "frame_idx": 42,
    "pixel": (810, 495),
    "slant_distance": 819.37,      # 滤波后
    "raw_slant": 820.12,           # 滤波前
    "horizontal_distance": 732.28,
    "height_diff": 367.60,
    "quality": 0.85,               # 跟踪质量
    "method": "ground_plane",
}
```

---

## 5. DLT 三角化校验（条件触发）

### 5.1 触发条件

跟踪成功帧数 ≥ 10 且首帧到当前帧的相机位移（基线）≥ 10 m。

### 5.2 算法

取首帧（选点帧）和当前帧（最大基线帧）：
- 已知：两帧相机内参 K、投影矩阵 P_a / P_b、畸变校正后的像素坐标
- DLT 构造 4×4 矩阵 A，SVD 分解，最小奇异值对应向量 = 齐次 3D 坐标
- 重投影误差 < 2px → 三角化可信

### 5.3 校验逻辑

```
三角化 3D 坐标 → 计算与相机距离 D_tri
地平面法当前滤波值 D_gp

if |D_tri - D_gp| / D_gp > 5%:
    提示 "目标可能不在地面，地平面法存在系统偏差"
    折线图上用特殊标记标注该校验点
```

### 5.4 参数

| 参数 | 值 | 说明 |
|------|:--:|------|
| 最小跟踪帧数 | 10 | 确保跟踪稳定 |
| 最小基线 | 10 m | 确保三角化有意义 |
| 重投影误差阈值 | 2 px | 超过标记异常 |
| 偏差告警阈值 | 5% | 地平面法 vs 三角化偏差超过此值告警 |

---

## 6. 数据流细节

### 6.1 跟踪初始化

```
用户选点 (x, y) at frame_idx = N
  → 提取 31×31 参考模板
  → 检测 Shi-Tomasi 角点（确保可跟踪）
  → 初始化 KalmanFilter(state = [slant_distance, 0])
  → 创建 PointTracker 实例
```

### 6.2 逐帧更新

```
frame K 到来 (K > N):
  1. LK 光流: prev_pts → cur_pts (金字塔 3 层, 窗口 31px)
  2. 前向后向误差: cur → prev 反推, 误差 > 1px → 标记低质量
  3. 单应性预测: HomographyPredictor.predict(pixel_N, pose_N, pose_K) → 期望位置
  4. 验证: |光流位置 - 单应性预测| < 30px → 一致性 OK
  5. 若光流失败: NCC 模板匹配在预测位置 ±50px 窗口搜索
  6. 若全部失败: lost_count++, ≥ 3 → LOST 状态
  7. 测距: DistanceCalculator.calculate_distance(pose_K, pixel_K)
  8. 卡尔曼滤波: kalman.filter(slant_distance, dt = 1/fps)
  9. 条件: 帧数 ≥ 10 且基线 ≥ 10m → DLT 三角化校验
  10. 追加到 DistanceChart + 存储到 history
```

### 6.3 视频跳转

`seek_to(frame_idx)` 时所有跟踪器在最后已知位置重新初始化，使用 NCC 模板匹配定位当前帧中的目标。

---

## 7. 结果展示

### 7.1 跟踪标记叠加（image_viewer）

- 跟踪点：彩色十字 + 序号标签
- 距离标签：`819m` 浮动在跟踪点旁
- 质量状态环：绿色（≥ 0.6）、黄色（0.3~0.6）、红色（< 0.3）
- 轨迹尾迹：最近 20 帧的跟踪位置，半透明线段连接

### 7.2 距离折线图（distance_chart）

- `QWidget` + `QPainter` 自绘
- 每跟踪点一条折线，X = 帧号，Y = 距离
- 自动缩放 Y 轴
- 低质量帧用半透明点
- DLT 校验点用星形标记
- 上限 300 帧，超出滚动

### 7.3 结果表格

- 照片模式列保持不变
- 视频模式新增：帧号列、质量列、方法列（"地平面"/"三角化校验"）

---

## 8. 边界情况

| 情况 | 处理 |
|------|------|
| 跟踪点移出画面 | LK 返回越界坐标，标记 LOST |
| 姿态数据缺失某帧 | 跳过测距，Kalman 仅执行 predict |
| 姿态序列短于视频 | `pose_at_index` 截断至最后一帧，状态栏警告 |
| 快速旋转/模糊 | 光流失败 → NCC 回退 → 连续 3 帧低分 → LOST |
| 选点在高出地面物体上 | 地平面法含系统误差；DLT 校验触发后告警 |
| 多跟踪点 | 独立跟踪，最多 5 个 |
| 长视频内存 | 每点 history 上限 300 帧，折线图上限 300 点 |
| DLT 退化（纯旋转/小基线）| 不触发校验，仅用地平面法，不告警 |

---

## 9. 新增与修改文件

### 9.1 新增模块

| 文件 | 职责 | 预估行数 |
|------|------|:--:|
| `src/tracking/__init__.py` | 导出 | ~5 |
| `src/tracking/quality.py` | `TrackQuality` 评分、`compute_ncc`、`check_fb_error` | ~60 |
| `src/tracking/point_tracker.py` | `PointTracker`：单点 LK 跟踪 + NCC 回退 + Kalman | ~200 |
| `src/ranging/homography.py` | `HomographyPredictor`：地面单应性预测，复用 `_world_ray` 数学 | ~80 |
| `src/ranging/triangulator.py` | `Triangulator`：DLT 双帧三角化 + 重投影校验 | ~80 |
| `src/gui/distance_chart.py` | `DistanceChart`：距离-帧数折线图 QWidget | ~150 |

### 9.2 修改现有文件

| 文件 | 改动 |
|------|------|
| `src/gui/main_window.py` | 左侧面板新增"视频跟踪"卡片（开始/停止、跟踪状态列表）；右侧 QTabWidget 新增"距离曲线"标签页；`_on_video_frame()` 注入跟踪更新逻辑；新增 `_on_start_tracking`、`_on_add_track_point` |
| `src/gui/image_viewer.py` | 新增 `set_tracked_positions()`（彩色十字 + 距离标签 + 质量环 + 轨迹尾迹）；新增 `clear_tracked_positions()` |
| `src/gui/results_panel.py` | 新增帧号列、质量列、方法列 |
| `main.py` | `run_video_mode()` 基础实现：播放视频 + 暂停选点 + OpenCV 光流跟踪 |

---

## 10. 实现顺序

| 序号 | 模块 | 说明 |
|:---:|------|------|
| 1 | `src/ranging/homography.py` | 无依赖，可独立测试 |
| 2 | `src/tracking/quality.py` | 无依赖 |
| 3 | `src/tracking/point_tracker.py` | 依赖 1 + 2 + 已有 KalmanFilter |
| 4 | `src/tracking/__init__.py` | 导出 |
| 5 | `src/gui/distance_chart.py` | 独立 QWidget |
| 6 | `src/ranging/triangulator.py` | DLT 三角化（校验用） |
| 7 | `src/gui/image_viewer.py` | 增加跟踪标记绘制 |
| 8 | `src/gui/results_panel.py` | 增加帧号/质量/方法列 |
| 9 | `src/gui/main_window.py` | 集成所有新组件 |
| 10 | `main.py` | CLI 视频模式基础实现 |

---

## 11. 验证

1. **单应性预测**：用同一姿态预测自身 → 应输出原始像素坐标
2. **LK 跟踪**：取视频连续两帧，手动标注对应点，验证 LK 输出偏差 < 3px
3. **DLT 三角化**：合成测试——已知 3D 点 → 投影到两帧 → 三角化恢复 → 误差 < 1%
4. **端到端**：加载测试视频 + 姿态序列，选点后播放 30 帧，检查：
   - 跟踪点始终在目标上（目视检查）
   - 测距序列变化平滑（无跳变）
   - 卡尔曼滤波后序列方差 < 原始序列方差
   - DLT 校验点与地平面法偏差 < 5%（地面目标）
5. **已有测试不受影响**：`pytest tests/ -v` 全部通过
