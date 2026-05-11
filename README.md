# 无人机选点测距系统

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![PySide6](https://img.shields.io/badge/GUI-PySide6-green.svg)](https://pypi.org/project/PySide6/)
[![OpenCV](https://img.shields.io/badge/CV-OpenCV-orange.svg)](https://opencv.org/)

基于单目视觉与无人机姿态数据的实时目标测距系统。支持图片/视频选点测距，提供 CLI 与 PySide6 桌面 GUI 两种操作方式。

## 功能特性

- **双入口**: CLI 命令行 (`main.py`) + 桌面 GUI (`launch_gui.py`)
- **图片测距**: 加载图片 → 鼠标选点 → 即时输出斜距/水平距离/高度差/世界坐标
- **视频测距**: 加载视频 + 姿态序列 → 逐帧暂停选点 → 自动匹配对应帧姿态
- **4 种测距方法**: 三角测距、几何投影、运动视差、SLAM/VO
- **卡尔曼融合**: 多方法结果自动加权融合
- **相机参数编辑**: GUI 内直接修改内参/外参/畸变，修改后自动重算全部结果
- **工程文件**: JSON 格式保存/恢复完整测量会话
- **结果导出**: CSV 格式导出

## 项目结构

```
├── launch_gui.py              # GUI 启动器
├── main.py                    # CLI 入口
├── config/
│   ├── camera.yaml            # 相机内参/外参/畸变
│   └── distance.yaml          # 测距算法参数
├── src/
│   ├── gui/                   # PySide6 桌面应用
│   │   ├── main_window.py     #   主窗口编排
│   │   ├── image_viewer.py    #   图片显示 + 选点交互
│   │   ├── results_panel.py   #   结果表格
│   │   ├── camera_panel.py    #   相机参数编辑
│   │   ├── pose_panel.py      #   姿态数据
│   │   └── video_worker.py    #   视频后台线程
│   ├── pose/                  # 无人机姿态模型 + JSON/CSV 解析
│   ├── ranging/               # 相机模型 + 4 种测距算法 + 卡尔曼滤波
│   ├── selection/             # OpenCV 选点工具 (CLI 用)
│   ├── visualization/         # 图像标注叠加 (CLI 用)
│   ├── distance/              # [Phase 2] 检测驱动测距
│   ├── real_time/             # [Phase 2] 实时处理流水线
│   └── utils/                 # 几何计算 / 配置加载 / 性能监控
├── data/test/                 # 测试数据
├── tests/                     # 单元测试
└── output/                    # 输出结果
```

## 快速开始

### 环境要求

- Python 3.8+
- Windows / macOS / Linux

### 安装

```bash
pip install -r requirements.txt
```

### 运行

**GUI 模式 (推荐)**:
```bash
python launch_gui.py
```

**CLI 模式**:
```bash
# 图片测距
python main.py --input-type image \
    --input data/test/test_image.jpg \
    --pose data/test/test_pose.json

# 视频测距
python main.py --input-type video \
    --input data/test/video/test_video.mp4 \
    --pose data/test/test_pose_sequence.json
```

### 操作说明

| 操作 | GUI | CLI |
|------|-----|-----|
| 打开图片 | 菜单/工具栏 "打开图片" | `--input` 参数 |
| 选点 | 左键单击图片 | 左键单击 + S 确认 |
| 撤销上个点 | 右键点击标记 | 右键点击 |
| 加载姿态 | 菜单/工具栏 "打开姿态" | `--pose` 参数 |
| 保存工程 | Ctrl+S / 工具栏按钮 | - |
| 导出 CSV | 结果面板 "导出CSV" 按钮 | 自动保存输出图片 |
| 修改相机参数 | "相机参数"标签页 → 应用 | 编辑 `config/camera.yaml` |

## 测距方法

| 方法 | 原理 | 适用 |
|------|------|:--:|
| 三角测距 | 畸变校正 → 相机射线 → 世界射线 → 地平面交点 | 图/视频 |
| 几何投影 | 世界射线与地平面求交 → 水平距离 | 图/视频 |
| 运动视差 | 帧间模板匹配 × 速度 × 焦距 / 像素位移 | 视频 |
| SLAM/VO | ORB 特征提取 + 多帧三角化 | 视频 |

## 配置

- `config/camera.yaml` — 相机内参 (fx/fy/cx/cy)、分辨率、畸变系数、外参
- `config/distance.yaml` — 测距算法参数、滤波参数、跑道参考数据

## 测试

```bash
pytest tests/ -v
```
