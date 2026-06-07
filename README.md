# 无人机选点测距系统

基于单目视觉与吊舱姿态数据的地面目标测距系统。在平坦地面、无人机水平飞行假设下，通过鼠标选点实时计算目标斜距、水平距离与高度差；视频模式下通过 OSD 自动姿态提取 + 多帧三角化进一步提升精度。

- 仓库版本：`v2.x`（详见 [docs/CHANGELOG.md](docs/CHANGELOG.md)）
- 当前 Python：`>=3.8`（CI 验证 3.10/3.11/3.12）
- 平台：Windows（生产）/ macOS / Linux（CI）

## 功能特性

### 图片测距
- 加载图片 → 鼠标选点 → 即时计算斜距 / 水平距离 / 高度差
- 单帧三角测距：`d_slant = H_AGL / sin(|pitch_eff|)`

### 视频测距
- **OSD 自动姿态提取**：RapidOCR (ONNX Runtime GPU) 识别 DYT 地面站录屏，提取方位角 / 俯仰角 / 横滚角 / 变焦 / GPS
- **RTS Kalman 平滑**：前向-后向最优平滑器，将 OCR 随机噪声降低 ~10×
- **多帧三角化 (DLT + SVD)**：在跟踪窗口内（默认 ±15 帧）做最小二乘恢复 3D 世界坐标
- **在线跟踪**：
  - LK 光流逐帧跟踪（窗口 31×31，前向-后向校验）
  - NCC 模板匹配回退（search_range=50）
  - **WorldPointEKF** 3D 状态估计（[X,Y,Z,Vx,Vy,Vz]，6D 状态，ENU 世界坐标）
  - 跟踪窗口缓存（`deque(maxlen=30)`）
- 跟踪线程化（`TrackingWorker` + Qt Signal），主线程 CPU < 30%

### 通用
- **参数联动**：修改地面高程 / 变焦倍数 / 姿态后一键重算全部结果
- **GPS 误差评估**：输入相机 GPS + 目标 GPS → 自动计算绝对误差 / 相对误差（纯 GPS / 混合 AGL 两套参考）
- **FOV/GSD 实时显示**：根据焦距 + AGL + 传感器尺寸计算视场角、地面采样距离、覆盖面积
- **标定点系统（GCP）**：预存常用 GCP，双击快速填入 GPS，右键编辑删除
- **浅俯角警告**：pitch < 15° 时自动提示误差放大风险（橙色 banner）
- **工程文件**：v1.4 JSON 格式保存/加载（含相机参数、姿态、GPS、选点、误差、参考距离）
- **结果导出**：CSV（含水平/斜距/高度差/GPS 误差列）
- **最近文件**：最近 8 个工程（`QSettings` 持久化）
- **键盘快捷键**：`Space` 播放/暂停, `V` 切换选点, `Esc` 退出选点, `Ctrl+Z` 撤销, `←/→` 帧步进

## 项目结构

```
├── launch_gui.py              # GUI 启动器 (预加载 VC++ 运行时 + 配置日志)
├── main.py                    # CLI 入口 (图片/视频 双模式)
├── pyproject.toml             # 项目元数据 + 依赖
├── requirements.txt           # 完整运行时依赖锁定
├── Makefile                   # 常用命令: install/test/lint/format/build/clean
├── 无人机选点测距系统.spec     # PyInstaller 打包配置
│
├── config/
│   ├── camera.yaml            # 相机内参/外参/畸变/无人机参数
│   └── calibration_points.json # 标定点 (GCP) 持久化
│
├── src/
│   ├── gui/                   # PySide6 桌面应用
│   │   ├── app.py             #   QApplication 启动 + 样式表 (Fusion 主题)
│   │   ├── main_window.py     #   主窗口编排 (左控制面板 + 右内容区)
│   │   ├── image_viewer.py    #   图片显示 + 选点交互
│   │   ├── results_panel.py   #   结果表格 + GPS 误差列
│   │   ├── camera_panel.py    #   相机参数编辑
│   │   ├── pose_panel.py      #   姿态数据 (静态/序列)
│   │   ├── video_worker.py    #   视频后台解码线程
│   │   ├── osd_worker.py      #   OSD 后台提取线程
│   │   ├── tracking_worker.py #   LK + EKF 跟踪后台线程
│   │   └── distance_chart.py  #   距离-帧曲线图
│   │
│   ├── core/                  # 业务编排 (无 Qt 依赖, 可独立测试)
│   │   ├── project_manager.py #   工程文件 save/load (v1.4 JSON)
│   │   ├── ranging_service.py #   测距重算 + GPS 误差计算
│   │   └── tracking_service.py#   多帧窗口三角化 → EKF 初始化
│   │
│   ├── pose/                  # 无人机姿态模型
│   │   ├── pose_model.py      #   DronePose / ImagePose dataclass
│   │   ├── pose_parser.py     #   PoseSequence (稀疏采样 + 帧插值)
│   │   ├── pose_smoother.py   #   RTS Kalman 固定区间平滑器
│   │   └── osd_extractor.py   #   RapidOCR-ONNX 视频文字提取
│   │
│   ├── ranging/               # 相机模型 + 三角测距 + 误差评估
│   │   ├── camera_model.py    #   CameraParams (内参/外参/畸变)
│   │   ├── distance_calculator.py #   单帧三角测距 + 1D Kalman
│   │   ├── triangulator.py    #   MultiViewTriangulator (DLT + SVD)
│   │   ├── error_evaluator.py #   ErrorReport (abs/rel)
│   │   └── gsd.py             #   FOV / GSD / 覆盖面积
│   │
│   ├── tracking/              # LK 光流 + EKF
│   │   ├── point_tracker.py   #   单点跟踪 (LK + NCC + 1D Kalman)
│   │   └── world_point_ekf.py #   3D 目标状态 EKF ([X,Y,Z,Vx,Vy,Vz])
│   │
│   ├── utils/                 # 工具集
│   │   ├── logger.py          #   统一日志 (stderr + 按天轮转文件 + contextvars)
│   │   ├── gps_utils.py       #   WGS84 Haversine 距离
│   │   ├── calibration.py     #   GCP 标定点管理
│   │   └── recent_files.py    #   最近文件持久化
│   │
│   ├── selection/             # CLI 选点交互
│   │   └── point_selector.py
│   ├── visualization/         # 图像标注
│   │   └── annotator.py
│   └── distance/              # 1D Kalman 基类
│       └── kalman_filter.py
│
├── tests/                     # 17 个 pytest 测试模块 (65 用例)
├── data/                      # 测试数据 (picture/ json/ video/)
├── output/                    # 输出目录 (images/ results/)
├── logs/                      # 按天轮转的日志
├── tools/
│   └── extract_osd.py         # 离线 OSD 提取 CLI
│
├── docs/                      # 项目文档
│   ├── CHANGELOG.md           # 版本变更记录
│   ├── ARCHITECTURE.md        # 架构说明
│   ├── TECH-STACK.md          # 依赖库与技术栈
│   ├── OPERATION-MANUAL.md    # 操作手册
│   ├── TROUBLESHOOTING.md     # 常见问题
│   ├── OPTIMIZATION_PLAN.md   # v2.x 优化计划
│   ├── plan_video_ranging_optimization.md # 视频测距优化方案
│   ├── monocular_ranging_survey.md         # 单目测距综述
│   ├── plan_video_ranging.md              # 视频测距方案
│   ├── video_ranging_design.md            # 视频测距设计
│   └── video_ranging_final.md             # 视频测距总结
│
└── .github/workflows/test.yml # CI: ubuntu/windows × py3.10/3.11/3.12
```

## 快速开始

### 环境要求

- Python 3.8+（CI 验证 3.10/3.11/3.12）
- Windows 10/11（生产），macOS / Linux（CI）
- NVIDIA GPU（推荐，用于 OSD OCR 加速；非 GPU 也可跑，回退到 ONNX CPU）
- 磁盘 ≥ 2 GB（含 venv）

### 安装

```bash
# 克隆并进入目录
cd 66

# 推荐: 创建虚拟环境
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# 安装依赖 (含 dev 工具)
pip install -r requirements.txt
pip install -e ".[dev]"

# 或使用 Makefile
make install
```

### 运行

#### GUI 模式 (推荐)

```bash
python launch_gui.py
# 或
make test  # 跑测试后再启动
```

启动流程：
1. 左侧 **文件操作** → **打开图片**（`data/picture/`）或 **打开视频**（`data/video/`）
2. 自动匹配 `data/json/` 同名参数文件，或在 **相机参数** / **姿态** 面板手动编辑
3. 进入选点模式 → 左键单击图片
4. 修改参数后点 **重算全部结果**
5. **保存工程** / **导出CSV**

#### CLI 模式

```bash
# 图片模式 (单帧)
python main.py \
  --input-type image \
  --input data/picture/sample.jpg \
  --pose data/json/sample.json \
  --camera-config config/camera.yaml \
  --output output/

# 视频模式 (多帧三角化)
python main.py \
  --input-type video \
  --input data/video/clip.mp4 \
  --pose data/json/pose_sequence.json \
  --camera-config config/camera.yaml \
  --frame 500 \
  --point 960,540 \
  --ground-elevation 369.5 \
  --output output/
```

CLI 操作：
- `左键单击` → 选择目标点
- `S` 键 → 确认选点
- `N` 键 → 完成当前点，继续下一个
- `Q` 键 → 退出并保存结果

### 打包为 EXE

```bash
# 使用 PyInstaller
pyinstaller 无人机选点测距系统.spec
# 或
make build
```

输出在 `dist/无人机选点测距系统.exe`（含 `config/`、`data/json/`、`data/picture/` 资源）。

> ⚠️ Windows 打包后运行时需要本机已安装 VC++ 运行时（`vcruntime140.dll` 等），`launch_gui.py` 已预加载。

## 操作速查

| 操作 | 方式 |
|------|------|
| 打开图片 | 左侧"文件操作" → 打开图片 |
| 打开视频 | 左侧"文件操作" → 打开视频 |
| 选点 | 进入选点模式 → 左键单击图片 |
| 播放/暂停视频 | `Space` 键 或工具栏按钮 |
| 切换选点 | `V` 键 |
| 退出选点 | `Esc` 键 |
| 撤销 | `Ctrl+Z` |
| 帧步进 | `←/→` 键 |
| 加载参数 | 自动匹配 `data/json/` 同名 JSON，或手动编辑面板 |
| 输入目标 GPS | 左侧"GPS 参考"面板填入经纬高 |
| 快速填入 GPS | 双击标定点列表中的 GCP |
| 重算结果 | 修改参数后点击"重算全部结果" |
| 保存工程 | 左侧"文件操作" → 保存结果 |
| 导出 CSV | 结果面板"导出 CSV"按钮 |

> 完整 GUI 流程与高级用法参见 [docs/OPERATION-MANUAL.md](docs/OPERATION-MANUAL.md)。

## 测距原理

### 单帧三角测距（图片模式 / 视频单点）

```
d_slant = H_AGL / sin(|pitch_eff|)
```

姿态假设：无人机水平飞行 (R_world_drone = I)，吊舱角度直接作为相机→世界姿态。

坐标系：右手系 ENU — X 东, Y 北, Z 天。

测距管线：
1. **畸变校正** (`cv2.undistortPoints`) — 去径向/切向畸变
2. **像素→相机射线** — 内参矩阵 K 求逆
3. **吊舱姿态旋转** — R_gimbal(az, pitch, roll) @ R_mount
4. **世界射线** — 光心 + 方向向量
5. **地平面求交** — Z=0 解

### 多帧三角化（视频模式）

通过 DLT (Direct Linear Transform) 构造投影矩阵 P = K · [R | t]，对窗口内多帧像素观测做最小二乘 SVD，恢复 3D 世界坐标；初始化 **WorldPointEKF** 后由 EKF 主导在线跟踪。

### 注意事项

- **浅俯角警告**：`pitch < 15°` 时误差放大效应显著（1° 角度误差可致百米级距离误差），界面会显示橙色警告
- **基线 < 0.5m**：自动退化为单帧三角化（DLT 矩阵归一化）
- **AGL = 0**：返回 `None`，不静默输出 0
- **OSD 底部 Row2 右侧**（纬度/经度/高度）已知错误，不使用

## 配置

| 文件 | 说明 |
|------|------|
| `config/camera.yaml` | 相机内参 (fx/fy/cx/cy)、图像分辨率、畸变系数、外参 (R_mount)、无人机参数 |
| `config/calibration_points.json` | 标定点 (GCP) 列表 — 名称/纬度/经度/海拔/描述 |

### camera.yaml 关键字段

```yaml
camera_params:
  resolution: { width: 1920, height: 1080 }
  intrinsic: { fx: 1200.0, fy: 1200.0, cx: 960.0, cy: 540.0 }
  distortion: [k1, k2, p1, p2, k3]
  extrinsic:
    rotation_matrix: [[r00, r01, r02], ...]   # 3x3
    translation: [tx, ty, tz]                  # 3-vector (m)
drone_params:
  altitude_range: { min: 50.0, max: 500.0 }
  sensors: { gps_accuracy: 3.0, imu_update_rate: 100, barometer_accuracy: 1.0 }
calibration:
  checkerboard: { pattern_size: [9, 6], square_size: 0.025 }
  reprojection_error_threshold: 0.5
```

## 开发

```bash
# 跑测试
make test
# 或
pytest --cov=src --cov-report=term-missing

# 代码风格
make lint     # black + flake8
make format   # black 自动格式化

# 清理
make clean
```

详细开发指南参见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 常见问题

参见 [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)。

## 文档导航

- [docs/CHANGELOG.md](docs/CHANGELOG.md) — 版本变更记录
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — 模块/类架构、数据流
- [docs/TECH-STACK.md](docs/TECH-STACK.md) — 依赖库、技术选型、版本约束
- [docs/OPERATION-MANUAL.md](docs/OPERATION-MANUAL.md) — GUI 详细操作流程
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) — 常见问题与排查
- [docs/OPTIMIZATION_PLAN.md](docs/OPTIMIZATION_PLAN.md) — v2.x 优化路线图

## 许可证

本项目基于 [MIT License](LICENSE) 开源。

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
