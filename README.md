# 无人机选点测距系统

基于单目视觉与吊舱姿态数据的地面目标测距系统。在平坦地面、无人机水平飞行假设下，通过鼠标选点实时计算目标斜距、水平距离与高度差。

## 功能特性

- **图片测距**: 加载图片 → 鼠标选点 → 即时计算斜距/水平距离/高度差
- **视频测距**: 加载视频 + 姿态序列 → 逐帧暂停选点 + LK 光流跟踪
- **参数联动**: 修改地面高程/变焦倍数后一键重算全部结果
- **GPS 误差评估**: 输入目标 GPS → 自动计算绝对误差与相对误差
- **标定点系统**: 预存常用 GCP，双击快速填入 GPS，右键编辑删除
- **工程文件**: v1.4 JSON 格式保存/加载，含 GPS 参考误差字段
- **结果导出**: CSV 格式
- **浅俯角警告**: pitch < 15° 时自动提示误差放大风险

## 项目结构

```
├── launch_gui.py              # GUI 启动器
├── config/
│   ├── camera.yaml            # 相机内参/外参/畸变
│   └── calibration_points.json # 标定点(GCP) 持久化
├── src/
│   ├── gui/                   # PySide6 桌面应用
│   │   ├── main_window.py     #   主窗口编排
│   │   ├── image_viewer.py    #   图片显示 + 选点交互
│   │   ├── results_panel.py   #   结果表格 + GPS 误差列
│   │   ├── camera_panel.py    #   相机参数编辑
│   │   ├── pose_panel.py      #   姿态数据
│   │   ├── video_worker.py    #   视频后台线程
│   │   └── distance_chart.py  #   距离曲线图
│   ├── pose/                  # 无人机姿态模型
│   ├── ranging/               # 相机模型 + 三角测距 + 误差评估
│   ├── tracking/              # LK 光流点跟踪
│   ├── utils/                 # GPS 距离计算(Haversine) + 标定点管理
│   └── distance/              # 卡尔曼滤波
├── data/
│   ├── picture/               # 测试图片
│   └── json/                  # 图片对应参数文件
└── output/
    ├── images/                # 标注结果图片
    └── results/               # 结果 JSON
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

```bash
python launch_gui.py
```

### 打包为 EXE

```bash
pyinstaller --onefile --windowed --name "无人机选点测距系统" ^
  --add-data "config;config" ^
  --add-data "data/json;data/json" ^
  --add-data "data/picture;data/picture" ^
  --exclude-module PyQt5 --exclude-module matplotlib --exclude-module torch ^
  --noconfirm launch_gui.py
```

## 操作说明

| 操作 | 方式 |
|------|------|
| 打开图片 | 左侧 "文件操作" → 打开图片 |
| 选点 | 进入选点模式 → 左键单击图片 |
| 加载参数 | 自动匹配 `data/json/` 下的同名 JSON |
| 输入目标 GPS | 左侧 "GPS 参考" 面板填入经纬高 → 保存选点GPS |
| 快速填入 GPS | 双击标定点列表中的 GCP |
| 重算结果 | 修改参数后点击 "重算全部结果" |
| 保存工程 | 左侧 "文件操作" → 保存结果 |
| 导出 CSV | 结果面板 "导出CSV" 按钮 |

## 测距原理

**三角测距**: 畸变校正 → 像素→相机射线 → 吊舱姿态旋转(R_gimbal @ R_mount) → 世界射线 → 地平面求交

```
d_slant = H_AGL / sin(|pitch_eff|)
```

假设：无人机水平飞行 (R_world_drone = I)，地面平坦，目标在地平面上。

**注意事项**: pitch < 15° 时误差放大效应显著（1° 角度误差可导致百米级距离误差），界面会给出橙色警告。

## 配置

- `config/camera.yaml` — 相机内参 (fx/fy/cx/cy)、图像分辨率、畸变系数、外参 (R_mount)
- `config/calibration_points.json` — 标定点 (名称/纬度/经度/海拔/描述)
