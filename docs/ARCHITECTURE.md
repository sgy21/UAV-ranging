# 架构说明

本文档面向开发者，描述系统的模块划分、类层次、数据流和并发模型。

---

## 1. 设计原则

1. **业务与 UI 分离**：`src/core/` 全部无 Qt 依赖，可独立单元测试；`src/gui/` 只负责 UI 编排
2. **算法与配置分离**：相机/无人机参数全部走 `config/camera.yaml`，不硬编码
3. **线程隔离**：视频解码、OSD 提取、跟踪计算全部后台化（QThread + Signal/Slot）
4. **算法可替换**：每个核心算法（三角化 / 跟踪 / 滤波）独立模块，对外暴露统一接口
5. **GPU/CPU 双轨**：RapidOCR-ONNX-GPU 优先，CPU 兜底

---

## 2. 模块全景

```
                    ┌─────────────────────────────────────────┐
                    │              入口 (Entry)               │
                    │  launch_gui.py (GUI) / main.py (CLI)    │
                    └────────┬────────────────────────────────┘
                             │
                ┌────────────┴────────────┐
                ▼                         ▼
        ┌──────────────┐         ┌──────────────┐
        │  src/gui/    │         │  src/core/   │
        │  (UI 编排)    │  调用    │  (业务编排)   │
        └──────┬───────┘◄────────┴──────┬───────┘
               │                        │
               │  ┌─────────────────────┤
               │  │                     │
               ▼  ▼                     ▼
   ┌──────────────────┐    ┌──────────────────┐
   │   src/pose/      │    │  src/ranging/    │
   │ 姿态模型+OSD提取  │    │  三角测距+误差    │
   └────────┬─────────┘    └─────────┬────────┘
            │                        │
            ▼                        ▼
   ┌──────────────────┐    ┌──────────────────┐
   │  src/tracking/   │    │  src/utils/      │
   │  LK + EKF 跟踪   │    │  日志/GPS/GCP     │
   └──────────────────┘    └──────────────────┘
```

---

## 3. 模块详解

### 3.1 `src/pose/` — 姿态模型

| 文件 | 类 / 函数 | 职责 |
|------|-----------|------|
| `pose_model.py` | `ImagePose` (dataclass) | 图片模式：az/pitch/roll/AGL/x_offset/y_offset |
| | `DronePose` (dataclass) | 视频模式：加角速率 + 变焦倍数 |
| `pose_parser.py` | `PoseParser` | 从 JSON/CSV 加载单帧或序列 |
| | `PoseSequence` | 稀疏采样 + 帧插值（角度环绕 ±180°） |
| `pose_smoother.py` | `rts_smooth_1d` | 1D RTS 平滑（恒速模型） |
| | `smooth_pose_arrays` | 7 通道姿态信号批量平滑 |
| | `smooth_pose_arrays_with_cov` | 同上 + 协方差 |
| `osd_extractor.py` | `OSDExtractor` | DYT 视频 OSD OCR (RapidOCR-ONNX-GPU) |
| | `OSDPreprocessor` | 图像预处理 (OTSU/CLAHE) |
| | `OSDLookup` | 查表校正 + 行号识别 |

**数据契约**：

```python
# 图片模式
@dataclass
class ImagePose:
    azimuth_angle: float  # 吊舱方位角(°), 0=前, 正=右偏
    pitch_angle: float    # 吊舱俯仰角(°), 0=水平, 负=低头
    roll_angle: float     # 吊舱滚转角(°)
    height: float         # 离地高度 AGL (m)
    x_offset: float       # X脱靶量 (像素)
    y_offset: float       # Y脱靶量 (像素)

# 视频模式（继承 + 扩展）
@dataclass
class DronePose(ImagePose):
    azimuth_rate: float   # °/s
    pitch_rate: float     # °/s
    roll_rate: float      # °/s
    zoom: float = 1.0     # 变焦倍数（影响焦距缩放）
```

### 3.2 `src/ranging/` — 测距核心

| 文件 | 类 / 函数 | 职责 |
|------|-----------|------|
| `camera_model.py` | `CameraParams` (dataclass) | 内参/外参/畸变 |
| | `scale_to(w, h)` | 按实际分辨率缩放内参 |
| `distance_calculator.py` | `DistanceCalculator` | **单帧三角测距**（图片模式） |
| | `_undistort_point` | 畸变校正 |
| | `_camera_center` | 像素→世界坐标 |
| | `_estimate_uncertainty` | 8方向扰动估计 1σ |
| `triangulator.py` | `MultiViewTriangulator` | **多帧 DLT + SVD 三角化**（视频模式） |
| | `build_projection_matrix` | 构造 P = K·[R\|t] |
| | `solve` | 最小二乘 SVD |
| `error_evaluator.py` | `ErrorEvaluator` / `ErrorReport` | 单点 GPS 误差（预留多点建模） |
| `gsd.py` | `compute_fov` / `compute_gsd` / `compute_coverage` | 视场角/地面采样距离/覆盖面积 |

**三角测距管线**：

```
像素坐标 (u, v)
   │
   ▼  畸变校正
归一化坐标 (x, y) = K^-1 · [u, v, 1]
   │
   ▼  相机坐标系方向
相机射线 d_cam = (x, y, 1)
   │
   ▼  吊舱旋转: R = R_gimbal(az, pitch, roll) @ R_mount
世界射线 d_world = R · d_cam
   │
   ▼  光心 + 方向: O = t_mount + (0, 0, AGL)
   │
   ▼  与地平面 Z=0 求交
交点 (X, Y, 0)
   │
   ▼  距离计算
d_slant = ||目标 - O||
d_horizontal = √(X² + Y²)
d_height = AGL (光心 Z)
```

### 3.3 `src/tracking/` — 目标跟踪

| 文件 | 类 / 函数 | 职责 |
|------|-----------|------|
| `point_tracker.py` | `TrackState` (dataclass) | 单点跟踪状态 |
| | `PointTracker` | LK 光流 + NCC 回退 + 1D Kalman |
| `world_point_ekf.py` | `WorldPointEKF` | 3D 状态 EKF ([X,Y,Z,Vx,Vy,Vz]) |

**PointTracker 工作流**：

```
init: (frame, pixel, init_distance, init_world_xyz)
   │
   ▼  提取模板 (31×31 NCC template)
   │
   ▼  每帧：
   │   1. LK 光流 (前向-后向校验, 阈值 1.0 px)
   │   2. LK 失败 → NCC 模板匹配 (search_range=50)
   │   3. 都失败 → EKF 预测
   │   4. 连续 3 帧丢失 → 标记 LOST
   │
   ▼  输出: TrackState(pixel, quality, slant_distance, ...)
```

**WorldPointEKF 状态**：

| 维度 | 含义 | 过程噪声 |
|------|------|----------|
| X, Y, Z | 目标世界坐标 (m, ENU) | - |
| Vx, Vy, Vz | 目标速度 (m/s) | σ_v=0.05 m²/s² |
| 观测 | 像素 (u, v) | σ_meas=1.0 px |
| 初始 P 对角线 | (20m)² | - |

### 3.4 `src/core/` — 业务编排（无 Qt）

| 文件 | 函数 | 职责 |
|------|------|------|
| `project_manager.py` | `pose_to_dict` / `camera_to_dict` | 数据类 → dict |
| | `build_project` / `save_project_json` | 构建并保存 v1.4 工程 |
| | `load_project_json` | 加载并恢复 |
| | `generate_base_name` | 命名（去重） |
| `ranging_service.py` | `calc_gps_error_full` | 完整 GPS 误差 |
| | `recalculate_results` | 用新参数重算全部测点 |
| | `compute_single_point` | 单点测距 + 标准字段 |
| `tracking_service.py` | `ncc_locate` | 模板匹配 |
| | `multi_frame_ranging` | 多帧窗口三角化 + EKF 初始化 |

### 3.5 `src/gui/` — 桌面 UI（PySide6）

| 文件 | 类 | 职责 |
|------|-----|------|
| `app.py` | `launch()` | QApplication 启动 + QSS 样式 |
| `main_window.py` | `MainWindow` | 主窗口编排（左控制 + 右内容） |
| | `CalibPointDialog` | 标定点编辑弹窗 |
| `image_viewer.py` | `ImageViewer` | QGraphicsView 图片/视频显示 + 选点 |
| `results_panel.py` | `ResultsPanel` | 24 列表格 + 双向关联 |
| `camera_panel.py` | `CameraPanel` | 内参/外参编辑 |
| `pose_panel.py` | `PosePanel` | 姿态数据编辑 + 序列加载 |
| `distance_chart.py` | `DistanceChart` | 距离-帧曲线 |
| `video_worker.py` | `VideoWorker` (QThread) | 后台视频解码 |
| `osd_worker.py` | `OSDWorker` (QThread) | 后台 OSD 提取 |
| `tracking_worker.py` | `TrackingWorker` (QObject) | 跟踪计算（与主线程信号通信） |

**信号约定**：

```python
# VideoWorker
frame_ready = Signal(np.ndarray, int)   # (frame, frame_idx)
finished = Signal()
error = Signal(str)

# OSDWorker
progress = Signal(int, int)              # (current, total)
finished = Signal(list)                  # [{姿态:..., 参数:..., 相机GPS:...}]
error = Signal(str)

# TrackingWorker
tracked_positions_ready = Signal(list)   # [{pixel, distance, quality, color_idx, trail}, ...]
chart_data_ready = Signal(list)           # [[{frame_idx, slant, quality}, ...]]
status_ready = Signal(str)
```

### 3.6 `src/utils/` — 工具集

| 文件 | 函数 | 职责 |
|------|------|------|
| `logger.py` | `configure_logging` / `get_logger` / `log_event` / `bind_context` | 统一日志 (stderr + 按天轮转 + contextvars) |
| `gps_utils.py` | `GeodeticCoord` / `haversine_distance` / `calculate_reference_distances` | WGS84 距离 |
| `calibration.py` | `CalibrationPoint` / `CalibrationManager` | GCP 持久化 |
| `recent_files.py` | `RecentFiles` | 最近文件 (QSettings) |

### 3.7 `src/distance/` — 1D Kalman

| 文件 | 类 | 职责 |
|------|-----|------|
| `kalman_filter.py` | `KalmanFilter` | 1D 距离卡尔曼平滑（恒速模型） |

### 3.8 `src/selection/` — CLI 选点

| 文件 | 类 | 职责 |
|------|-----|------|
| `point_selector.py` | `PointSelector` | OpenCV 鼠标交互选点 |

### 3.9 `src/visualization/` — 标注

| 文件 | 类 | 职责 |
|------|-----|------|
| `annotator.py` | `ImageAnnotator` | 测点标注 + 信息面板叠加 |

---

## 4. 数据流

### 4.1 图片模式数据流

```
[用户] 打开图片
   │
   ▼
ImageViewer 显示
   │
   ▼ 选点 (u, v)
   │
   ▼
DistanceCalculator.calculate_distance(pose, (u, v))
   │
   ├─ 畸变校正 → 归一化坐标
   ├─ R = R_gimbal(az, pitch, roll) @ R_mount
   ├─ O = R · t_mount + (0, 0, AGL)
   ├─ 与 Z=0 求交 → (X, Y, 0)
   └─ 返回 {slant, horizontal, height_diff, world_xyz, uncertainty}
   │
   ▼
ResultsPanel.add_row(result)
   │
   ▼
[用户] 保存工程 → ProjectManager.save_project_json(v1.4)
   │
   ▼
[用户] 导出 CSV → ResultsPanel.export_csv()
```

### 4.2 视频模式数据流

```
[用户] 打开视频
   │
   ▼
VideoWorker (后台) 逐帧解码
   │
   ├─→ ImageViewer 显示 (signal: frame_ready)
   │
   ▼
[用户] 点击"从 OSD 提取姿态"
   │
   ▼
OSDWorker (后台) 采样 + RapidOCR
   │
   ├─ 提取 (az, pitch, roll, zoom, GPS) 每 N 帧
   ├─ 进度信号: progress(cur, total)
   └─ 完成信号: finished(list)
   │
   ▼
PosePanel 接收序列 + RTS 平滑
   │
   ▼
PoseSequence (帧插值)
   │
   ▼
[用户] 暂停在目标帧 + 选点
   │
   ▼
TrackingWorker.process_frame(frame, idx, pose, ground_elev, is_playing)
   │
   ├─ LK 光流 + NCC 回退
   ├─ WorldPointEKF 预测 + 更新
   ├─ 输出: tracked_positions / chart_data
   └─ 信号回传主线程
   │
   ▼
ImageViewer 叠加跟踪点
ResultsPanel 更新表格
DistanceChart 更新曲线
```

---

## 5. 并发模型

### 5.1 线程清单

| 线程 | 触发 | 通信方式 | 退出条件 |
|------|------|----------|----------|
| **主线程** | QApplication.exec() | UI 渲染 + 用户交互 | 窗口关闭 |
| **VideoWorker** | 打开视频 | `frame_ready` signal | `_running=False` 或播放完 |
| **OSDWorker** | 点击"提取 OSD" | `progress` / `finished` signal | `_running=False` 或完成 |
| **TrackingWorker** | (随 VideoWorker 启动) | `tracked_positions_ready` 等 signal | 视频停止 |

### 5.2 线程安全

- **日志 contextvars**：`bind_context(worker="osd", video=path)` 在 `worker.run()` 入口设置，所有子调用自动带上上下文
- **跨线程对象**：`_OSDProgressBridge` 等 Qt Signal 桥接**必须**定义为类属性（Signal 只能在类定义时声明）且**实例挂到 self**（防止局部变量被 GC）
- **共享状态**：跟踪结果缓存 `deque(maxlen=30)` 替代 `list+pop(0)`，append O(1)
- **GPU 上下文冲突**：`ORT_DISABLE_CUDA_GRAPH=1` 关闭 cuDNN graph capture，避免与 PyTorch 遗留上下文冲突

### 5.3 性能

- 主线程 CPU < 30%（跟踪后台化）
- OSD 提取 4Hz @ 20fps 视频
- RapidOCR GPU 加速 2.4×（vs PaddleOCR）

---

## 6. 错误模型

### 6.1 静默零检查（A4 修复）

```python
# src/ranging/distance_calculator.py
def compute_slant_range(pose: ImagePose, ...):
    agl = pose.height - self.ground_elevation
    if agl <= 0:
        return None  # 不是 0, 是 None — 防止下游误用
    ...
```

### 6.2 警告信号

- 浅俯角警告：pitch < 15° → 状态栏橙色 banner
- 多点一致性：A8 模块检查 ≥3 个 GPS 关联点平均相对误差
- 跟踪丢失：连续 3 帧 → 标红 + EKF 预测

### 6.3 异常传播

- 视频解码失败 → `VideoWorker.error` signal → 主线程弹 QMessageBox
- OSD 提取失败 → 跳过该帧，继续后续
- 三角化失败（基线 < 0.5m）→ 自动退化为单帧三角化

---

## 7. 测试架构

### 7.1 测试栈

- 框架：pytest 9.0.3 + pytest-cov 7.1.0
- 配置：`pyproject.toml` → `[tool.pytest.ini_options]`
- 覆盖范围：`tests/test_*.py` (17 个模块，65 个用例)

### 7.2 测试模块

| 模块 | 覆盖目标 |
|------|----------|
| `test_agl_zero.py` | AGL=0 静默零防护 |
| `test_calibration.py` | GCP 持久化 |
| `test_camera_model.py` | CameraParams 缩放 |
| `test_distance_calculator.py` | 单帧三角 + 1D Kalman |
| `test_error_evaluator.py` | GPS 误差 |
| `test_gps_utils.py` | Haversine |
| `test_gsd.py` | FOV/GSD |
| `test_logger.py` | 统一日志 |
| `test_osd_failure.py` | OSD 失败处理 |
| `test_osd_lookup.py` | OSD 查表 |
| `test_pose_model.py` | DronePose / ImagePose |
| `test_pose_smoother.py` | RTS 平滑 |
| `test_results_panel.py` | 表格双向关联 |
| `test_triangulator.py` | DLT + SVD |
| `test_uncertainty_breakdown.py` | 不确定度分项 |
| `test_unit_consistency.py` | 像素/米单位 |
| `test_world_point_ekf.py` | 3D EKF |

### 7.3 运行

```bash
make test
# 或
pytest --cov=src --cov-report=term-missing
```

---

## 8. 扩展点

| 现状 | 扩展方向 |
|------|----------|
| 单点 GPS 误差 | `ErrorEvaluator.fit_systematic_model` 多点拟合 scale_factor + offset |
| 1D Kalman | WorldPointEKF 6D 已替代部分 1D 场景 |
| OSD 仅识别 DYT 格式 | 修改 `OSDExtractor` 适配其他地面站 |
| 无云台姿态自校准 | 加入 BA (Bundle Adjustment) 全局精化 |
| 单机单相机 | 接入双目 / 多相机融合 |

---

## 9. 常见开发任务

### 9.1 新增测点输出字段

1. 修改 `DistanceCalculator.calculate_distance` 返回 dict
2. 修改 `ResultsPanel._COL_KEYS` 添加键
3. 修改 `ProjectManager.make_row_data` 序列化

### 9.2 新增跟踪算法

1. 在 `src/tracking/` 创建新文件
2. 实现统一接口：`update(frame) -> TrackState`
3. 在 `TrackingWorker.process_frame` 中替换或组合

### 9.3 新增 OSD 来源

1. 在 `OSDExtractor` 中新增 ROI 区域
2. 新增 `extract_<format>` 方法
3. 修改 `OSDLookup` 适配新格式

### 9.4 修改 UI

1. 编辑对应 panel (e.g. `camera_panel.py`)
2. 通过 `Signal/Slot` 与 `MainWindow` 通信
3. 保持 `src/core/` 不变

---

## 10. 依赖方向

```
       gui/  ──→  core/  ──→  ranging/  ──→  utils/
         │          │            │             ▲
         │          │            ▼             │
         │          │         pose/  ──────────┘
         │          │            │
         │          ▼            ▼
         │       tracking/  ──→  utils/
         │
         └─→  selection/  (CLI 独立)

visualization/  ←→  ranging/  (标注)
distance/  ←→  ranging/  (Kalman 基类)
```

**核心约束**：

- `core/` 严禁 `from PySide6 import ...`
- `ranging/` 可依赖 `pose/`, `utils/`, `distance/`，不可依赖 `gui/`
- `pose/` 可依赖 `utils/`，不可依赖 `gui/`, `ranging/`
- `utils/` 无业务依赖
