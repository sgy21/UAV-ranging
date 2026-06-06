# 操作手册

本手册面向最终用户，详细介绍无人机选点测距系统的两种工作模式（图片 / 视频）以及常用功能。

---

## 目录

1. [快速启动](#1-快速启动)
2. [界面总览](#2-界面总览)
3. [图片测距流程](#3-图片测距流程)
4. [视频测距流程](#4-视频测距流程)
5. [GPS 误差评估](#5-gps-误差评估)
6. [标定点（GCP）管理](#6-标定点gcp管理)
7. [工程文件保存与加载](#7-工程文件保存与加载)
8. [结果导出](#8-结果导出)
9. [高级：姿态序列与 OSD 自动提取](#9-高级姿态序列与-osd-自动提取)
10. [常见错误与排查](#10-常见错误与排查)

---

## 1. 快速启动

### 1.1 启动 GUI

```bash
# 激活虚拟环境（推荐）
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# 启动
python launch_gui.py
```

启动后界面分为：

```
┌──────────────────────────────────────────────────────┐
│ 菜单栏：文件 / 编辑 / 视图 / 帮助                        │
├──────────┬───────────────────────────────────────────┤
│          │                                           │
│  左侧    │            右侧内容区                       │
│  控制    │   ┌─ 顶部：工具栏（播放控制 / 选点模式）     │
│  面板    │   │                                       │
│  (280px) │   ├─ 中部：图片/视频查看器                  │
│          │   │                                       │
│          │   └─ 底部：测距结果表格                     │
│          │                                           │
├──────────┴───────────────────────────────────────────┤
│ 状态栏：AGL / FOV / GSD / 帧号 / 提示                  │
└──────────────────────────────────────────────────────┘
```

### 1.2 启动 CLI

```bash
# 图片模式
python main.py --input-type image --input data/picture/test.jpg \
  --pose data/json/test.json --camera-config config/camera.yaml

# 视频模式（指定帧 + 像素坐标）
python main.py --input-type video --input data/video/clip.mp4 \
  --pose data/json/poses.json --camera-config config/camera.yaml \
  --frame 500 --point 960,540 --ground-elevation 369.5

# 离线 OSD 提取
python tools/extract_osd.py --input data/video/clip.mp4 \
  --output data/json/poses.json --interval 5
```

---

## 2. 界面总览

### 2.1 左侧控制面板

按从上到下顺序包含以下折叠组：

| 组 | 功能 |
|-----|------|
| **文件操作** | 打开图片 / 打开视频 / 保存工程 / 加载工程 / 最近文件 |
| **相机参数** | 内参 (fx/fy/cx/cy)、畸变系数、外参 (R/t)、图像分辨率 |
| **吊舱姿态** | 方位角 / 俯仰角 / 横滚角 / AGL（高度） |
| **GPS 参考** | 相机 GPS（经纬高）+ 地面高程（AGL 基准） |
| **变焦倍数** | 当前帧的相机变焦倍数（影响焦距缩放） |
| **标定点列表** | GCP 列表（双击填入 GPS，右键编辑/删除） |
| **操作按钮** | 选点模式、重算全部、清除全部、导出 CSV |

### 2.2 右侧内容区

- **顶部工具栏**：打开 / 保存 / 播放-暂停 / 帧步进 / 选点模式开关
- **中部 ImageViewer**：图像/视频渲染、选点高亮、跟踪轨迹叠加
- **底部 ResultsPanel**：测距结果表格（行 = 测点，列 = 见下表，共 23 列）

#### 结果表格列

| 列 | 字段 | 含义 |
|-----|------|------|
| # | `index` | 测点序号 |
| 时间 | `timestamp` | 选点时间戳 |
| 帧 | `frame_idx` | 视频帧号（图片模式为 0） |
| 像素 X/Y | `pixel_x/y` | 选点的图像坐标 |
| 斜距(m) | `slant_distance` | 目标到相机光心的距离 |
| 几何(m) | `geometric_distance` | 水平距离（地平面投影） |
| 融合(m) | `fused_distance` | 当前默认距离（= 斜距） |
| 水平(m) | `horizontal_distance` | 目标到光心正下方的水平距离 |
| 高度差(m) | `height_diff` | AGL - 斜距的水平投影 |
| 不确定度(m) | `uncertainty` | 1σ 估计，95% CI ≈ ±2σ |
| 世界 X/Y/Z | `world_x/y/z` | 目标在 ENU 坐标系下的 3D 坐标 |
| 质量 | `quality` | 跟踪质量 (good/warn/lost) |
| 方法 | `method` | "地平面" / "多帧三角化" 等 |
| reproj(px) | `reproj_err` | 三角化重投影误差 |
| 基线(m) | `baseline` | 跟踪窗口内的相机位移量 |
| 帧数 | `num_frames` | 有效观测帧数 / 窗口大小 |
| 参考_GPS(m) | `ref_dist_gps` | 纯 GPS 斜距参考 |
| 参考_混合(m) | `ref_dist_mixed` | 水平 GPS + AGL 混合参考 |
| 绝误(m) | `abs_error` | 绝对误差 (m) |
| 相误(%) | `rel_error_pct` | 相对误差 (%) |

> 列宽会自动保存到 `QSettings("DroneRanging", "UserPrefs")`，下次启动恢复。

### 2.3 状态栏

显示 AGL / FOV_h / FOV_v / GSD / 帧号 / 当前提示。浅俯角时变橙色警告。

---

## 3. 图片测距流程

### 3.1 准备数据

将图片放入 `data/picture/`，同名参数文件放入 `data/json/`：

```
data/
├── picture/
│   ├── tank1.jpg
│   └── tank1A.jpg
└── json/
    ├── tank1.json     # 与图片同名（自动匹配）
    └── tank1A.json
```

`tank1.json` 格式：

```json
{
  "参数": {
    "变焦倍数": 1.0,
    "相机GPS": { "latitude": 34.6754, "longitude": 109.8473, "altitude": 370.34 }
  },
  "姿态": {
    "azimuth_angle": 0.0,
    "pitch_angle": -30.0,
    "roll_angle": 0.0,
    "height": 100.0,
    "x_offset": 0.0,
    "y_offset": 0.0
  }
}
```

### 3.2 操作步骤

1. 启动 GUI
2. 左侧"文件操作" → **打开图片** → 选 `data/picture/tank1.jpg`
3. 系统自动匹配 `data/json/tank1.json`，填充参数面板
4. 工具栏点击 **选点模式**（或按 `V` 键），鼠标变为十字
5. 在图片目标位置**左键单击** → 结果表格新增一行
6. 重复选点可加多点
7. 修改参数后点 **重算全部结果** → 表格实时刷新
8. 左侧"文件操作" → **保存工程** → 生成 `.json` 工程文件

### 3.3 选点操作

- **单击**：添加测点（单击即提交，无确认弹窗，B2 修复）
- **右键**：弹出菜单 → 删除当前测点 / 取消（B1 修复）
- **拖动**：框选区域缩放
- **滚轮**：放大/缩小
- **双击测点**：高亮 + 居中显示

### 3.4 快速填入 GPS

- 左侧"标定点列表"中**双击** GCP → 自动填入 GPS 参考
- 或在"GPS 参考"面板手动输入经纬高

### 3.5 重算结果

修改以下任一参数后必须点 **重算全部结果** 才能更新表格：

- 相机内参 / 畸变 / 外参
- 吊舱姿态 (az/pitch/roll)
- AGL 高度
- 地面高程
- 变焦倍数

> 输入框采用 `editingFinished` 触发（B5 修复），不会逐字符重算。

---

## 4. 视频测距流程

### 4.1 准备姿态数据

视频模式需要每个采样帧的吊舱姿态（az/pitch/roll/AGL/x_offset/y_offset/zoom）。

两种获取方式：

#### 方式 A：OSD 自动提取（推荐）

适用于 **DYT 地面站录屏** 视频（1920×1080，底部状态栏含 3 行 OSD）：

```bash
python tools/extract_osd.py \
  --input data/video/clip.mp4 \
  --output data/json/poses.json \
  --interval 5
```

参数：
- `--interval N`：每隔 N 帧采样一次（默认 5 = 4Hz @ 20fps）
- `--start N` / `--end N`：采样范围
- `--ground-elevation H`：地面高程 (m)

> ⚠️ OSD **底部 Row2 右侧**（纬度/经度/高度）数值已知错误，**不要** 用于测距。系统只采用 Row1/3 的方位/俯仰/横滚以及左上角 E/N/H。

#### 方式 B：手动导入 JSON

将外部地面站导出的姿态序列保存为 JSON 数组，元素格式同 `data/json/tank1.json` 中的 `姿态` 字段。

### 4.2 操作步骤

1. 左侧"文件操作" → **打开视频** → 选 `data/video/clip.mp4`
2. 视频开始解码，进度条显示加载状态
3. 工具栏点 **选点模式**（或按 `V`）
4. 拖动进度条到目标出现的帧 → 暂停（`Space`）
5. 在目标位置**左键单击** → 触发多帧三角化
   - 系统在 ±15 帧窗口内收集观测
   - DLT + SVD 三角化恢复 3D 坐标
   - 初始化 WorldPointEKF
6. 点 **播放**（`Space`）→ 视频继续播放，跟踪自动进行
7. 跟踪结果实时更新到结果表格与距离曲线图
8. 修改参数（变焦 / AGL）→ 点 **重算全部**

### 4.3 视频快捷键

| 键 | 动作 |
|----|------|
| `Space` | 播放 / 暂停 |
| `←` / `→` | 上一帧 / 下一帧 |
| `V` | 切换选点模式 |
| `Esc` | 退出选点模式 |
| `Ctrl+Z` | 撤销选点 |

### 4.4 跟踪状态指示

`ImageViewer` 中每个跟踪点的颜色反映当前质量：

| 颜色 | 质量 | 含义 |
|------|------|------|
| 🟢 绿 | good | LK + EKF 交叉验证一致 |
| 🟡 橙 | warn | LK 失败，回退到 NCC 或 EKF 预测 |
| 🔴 红 | lost | 连续 3 帧丢失，仅 EKF 预测 |

### 4.5 距离曲线图

底部"距离曲线"标签页显示每点的**斜距随帧号变化**曲线。鼠标悬停显示当前帧的精确值。

---

## 5. GPS 误差评估

### 5.1 输入要求

- **相机 GPS**：从姿态 JSON 读取（`参数.相机GPS`）或在 GPS 面板手动填入
- **目标 GPS**：两种方式
  1. 双击标定点列表中的 GCP → 自动填入
  2. 手动输入经纬高

### 5.2 误差类型

系统在结果表格中给出 **两套** 参考距离：

| 字段 | 含义 | 用途 |
|------|------|------|
| `ref_dist_gps` | 纯 GPS 斜距（Haversine + GPS 高差） | 评估 GPS 自洽性 |
| `ref_dist_mixed` | 水平 GPS + AGL 垂直 | 评估系统综合误差 |
| `abs_error` | 绝对误差 = 计算值 - 参考值 | |
| `rel_error_pct` | 相对误差 = abs_error / 参考值 | |

### 5.3 多点一致性自检

A8 模块自动检查：

- 当 ≥3 个 GPS 关联点**平均相对误差 > 30%**：弹警告对话框
- 当 **>10%**：状态栏橙色提示

---

## 6. 标定点（GCP）管理

### 6.1 数据存储

`config/calibration_points.json` 格式：

```json
{
  "标定点": [
    {
      "名称": "tank1",
      "纬度": 34.67543668,
      "经度": 109.84734607,
      "海拔": 370.34,
      "描述": "靠近沥青路"
    }
  ]
}
```

### 6.2 新增 / 编辑 / 删除

- **新增**：左侧"标定点"组 → 右键空白 → **新增** → 弹窗填字段 → OK
- **编辑**：右键 GCP → **编辑** → 改字段 → OK
- **删除**：右键 GCP → **删除** → 确认
- **快速填入 GPS**：双击 GCP（自动复制到 GPS 参考面板）

### 6.3 持久化

所有增删改立即写回 `config/calibration_points.json`，无需手动保存。

---

## 7. 工程文件保存与加载

### 7.1 工程文件格式 (v1.4)

```json
{
  "schema_version": "1.4",
  "source_path": "data/picture/tank1.jpg",
  "annotated_img_path": "output/images/tank1_20260606.jpg",
  "zoom_factor": 1.0,
  "ground_elevation": 369.5,
  "pose": { "azimuth_angle": 0, "pitch_angle": -30, "roll_angle": 0, "height": 100 },
  "camera_gps": { "latitude": 34.6754, "longitude": 109.8473, "altitude": 370.34 },
  "camera": {
    "fx": 1200, "fy": 1200, "cx": 960, "cy": 540,
    "width": 1920, "height": 1080,
    "distortion": [0.1, -0.05, 0.001, 0.001, 0.0],
    "extrinsic_rotation": [[1,0,0],[0,0,1],[0,-1,0]],
    "extrinsic_translation": [0, 0, -0.1]
  },
  "selected_points": [[100, 200], [350, 480]],
  "results": [ ... ]   // 完整测距结果数组
}
```

### 7.2 保存 / 加载

- **保存**：左侧"文件操作" → **保存工程** → 选路径 → 写 v1.4 JSON
- **加载**：左侧"文件操作" → **加载工程** → 选 .json → 恢复全部面板状态
- **最近文件**：B12 模块记录最近 8 个工程路径（`QSettings` 持久化）

### 7.3 兼容 v1.3

v1.3 工程文件可被自动识别（字段名差异）并转换为 v1.4。无破坏性升级。

---

## 8. 结果导出

### 8.1 导出 CSV

底部"结果表格" → **导出 CSV** 按钮 → 选路径 → 写出。

CSV 列与表格列一致（23 列），Excel/Numbers/WPS 可直接打开。

### 8.2 标注图片

图片模式自动保存 `_annotated_<timestamp>.jpg` 到 `output/images/`。
视频模式不自动生成标注图（如需可单独写脚本）。

---

## 9. 高级：姿态序列与 OSD 自动提取

### 9.1 OSD 自动提取流程

DYT 地面站录屏视频 → `OSDExtractor`（RapidOCR-ONNX-GPU）→ `OSDLookup`（查表校正）→ RTS 平滑 → `PoseSequence`（帧插值）

```
┌────────────────┐    ┌──────────────┐    ┌──────────────┐    ┌────────────┐    ┌──────────┐
│ 视频帧 (BGR)  │ →  │ OTSU/CLAHE  │ →  │ RapidOCR    │ →  │ OSDLookup  │ →  │ RTS 平滑 │
└────────────────┘    └──────────────┘    └──────────────┘    └────────────┘    └──────────┘
                            预处理              文字识别            查表纠错          时域降噪
```

### 9.2 批量 CLI 提取

```bash
# 完整视频，5 帧采样
python tools/extract_osd.py --input video.mp4 --output poses.json

# 特定范围 + 加密采样
python tools/extract_osd.py --input video.mp4 --output poses.json \
  --start 0 --end 1000 --interval 1
```

### 9.3 GUI 内提取

加载视频后 → 左侧"姿态"组 → **从 OSD 提取** 按钮 → 弹出进度对话框 → 完成自动填充。

### 9.4 提取失败排查

- 视频分辨率非 1920×1080 → 修改 `OSDExtractor` 的 `frame_width/height` 参数
- OSD 字体差异 → 调整 ROI 区域（`osd_extractor.py` 中的 y/h 比例常量）
- OCR 全部 NaN → 检查 `ORT_DISABLE_CUDA_GRAPH=1` 环境变量（与 PyTorch 冲突）

---

## 10. 常见错误与排查

### 10.1 测距误差过大

| 现象 | 原因 | 解决 |
|------|------|------|
| 距离 0 / NaN | AGL = 0 | 检查姿态 JSON 的 `height` 字段 |
| 距离异常大 | pitch 太浅（<15°） | 看橙色警告，调整飞行角度 |
| 方向相反 | 旋转矩阵符号错 | 重新标定相机外参 |
| 高度差为负 | 目标高于 AGL | 不适用于本系统（地面假设） |

### 10.2 视频跟踪丢失

- LK 失败 → 系统自动回退到 NCC 模板
- NCC 也失败 → 连续 3 帧后变红，仅 EKF 预测
- 解决方案：手动选新点继续

### 10.3 GUI 启动失败

参见 [docs/TROUBLESHOOTING.md](TROUBLESHOOTING.md)。常见原因：

- `ImportError: DLL load failed`：VC++ 运行时缺失
- `qt.qpa.plugin: Could not load the Qt platform plugin`：显卡驱动
- ONNX Runtime 报 `cudaErrorStreamCaptureUnsupported`：未设 `ORT_DISABLE_CUDA_GRAPH=1`

### 10.4 CSV 导出乱码

CSV 使用 UTF-8 编码，Excel 默认按 GBK 打开会乱码。解决：

- 用 WPS / Numbers / VSCode 打开
- 或在 Excel"数据 → 自文本"中选 UTF-8

---

## 11. 最佳实践

1. **浅俯角数据**：标定相机外参后用 GCP 验证，给出误差修正系数
2. **视频测距**：优先保证 OSD 提取准确；失败时手动导入 JSON 序列
3. **多点误差评估**：至少 3 个 GCP 关联点，给出统计置信度
4. **工程文件命名**：建议 `<目标类型>_<日期>_<飞行编号>.json`
5. **结果复核**：测量前用 GCP 验证一次单帧精度，再开始批量测量

---

## 12. 反馈与支持

内部问题：联系项目组。  
版本变更：参见 [docs/CHANGELOG.md](CHANGELOG.md)。  
开发文档：参见 [docs/ARCHITECTURE.md](ARCHITECTURE.md)。
