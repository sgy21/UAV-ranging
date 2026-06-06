# 技术栈与依赖库

本文档系统梳理项目的技术选型、依赖库及其版本约束、设计理由。

## 1. 编程语言与运行时

| 项目 | 版本 | 说明 |
|------|------|------|
| Python | `>=3.8`（CI: 3.10/3.11/3.12） | 主开发语言 |
| 平台 | Windows 10/11（生产）/ Ubuntu（CI） | 跨平台支持 |

---

## 2. 核心依赖（`pyproject.toml` `[project.dependencies]`）

### 2.1 计算机视觉与图像处理

| 库 | 版本约束 | 用途 | 备注 |
|----|----------|------|------|
| `opencv-python` | `>=4.8,<4.13` | 图像/视频 I/O、畸变校正、LK 光流、NCC 匹配、DLT 三角化 | 4.13+ 强制 numpy>=2 |
| `numpy` | `>=1.24,<2.0` | 数组运算、矩阵变换 | shiboken6 与 NumPy 2.x 不兼容 |
| `scipy` | `>=1.10` | 旋转 (`Rotation`)、优化、滤波 | |
| `Pillow` | `>=9.5` | 图像读取辅助 | |

> **选型理由**：OpenCV 是工业标准，含所有测距/跟踪算法实现。NumPy 锁 1.x 是因为 PySide6 的底层 `shiboken6` ABI 与 NumPy 2.x 不兼容（参见 [CHANGELOG C2](CHANGELOG.md)）。

### 2.2 GUI 框架

| 库 | 版本约束 | 用途 | 备注 |
|----|----------|------|------|
| `PySide6` | `>=6.6` | Qt for Python 桌面应用 | 比 PyQt5 更轻、LTS 友好 |

样式采用 **Fusion** 主题 + 自定义 QSS（`src/gui/app.py`），专业工程工具风格（蓝绿主色 `#2E7D32` / `#1565C0`）。

### 2.3 数据与配置

| 库 | 版本约束 | 用途 |
|----|----------|------|
| `PyYAML` | `>=6.0` | 解析 `config/camera.yaml` |
| `psutil` | `>=5.8` | 进程/系统监控（备用于性能统计） |

### 2.4 GPU OCR 栈（仅 Windows）

| 库 | 版本约束 | 用途 |
|----|----------|------|
| `rapidocr-onnxruntime` | `>=1.4` | OSD 文字识别（替代 PaddleOCR） |
| `onnxruntime-gpu` | `>=1.19`（win32） | ONNX Runtime CUDA 后端 |
| `nvidia-cudnn-cu12` | `>=9.9,<9.10` | cuDNN 9.9（ORT 1.19 ABI 锁） |
| `nvidia-cublas-cu12` | `>=12.9` | cuBLAS |
| `nvidia-cuda-nvrtc-cu12` | `>=12.9` | NVRTC |

> **选型理由**：C2 优化期移除 `paddlepaddle/paddleocr/paddlex`（3GB 依赖），改用 RapidOCR + ONNX Runtime GPU。体积减小 ~2.5GB，速度提升 2.4×。  
> ABI 版本严格锁定以避免 ORT 1.19 内部的 DLL 解析冲突；运行时通过 `ORT_DISABLE_CUDA_GRAPH=1` 关闭 graph capture（与 PyTorch 上下文冲突，见 `src/pose/osd_extractor.py`）。

---

## 3. 可选依赖（`pyproject.toml` `[project.optional-dependencies]`）

### 3.1 `dev` — 开发与测试

| 库 | 版本约束 | 用途 |
|----|----------|------|
| `pytest` | `>=7.4` | 单元测试 |
| `black` | `>=23.0` | 代码格式化（line-length=100） |
| `flake8` | `>=6.0` | 静态检查（max-line-length=100） |

### 3.2 `full` — 高级分析与可视化（运行时未启用）

| 库 | 版本约束 | 用途 |
|----|----------|------|
| `torch` | `>=2.0` | 未来深度学习模块（已通过 PyInstaller 排除） |
| `pandas` | `>=2.0` | 数据分析（PyInstaller 排除） |
| `matplotlib` | `>=3.7` | 备选图表后端（PyInstaller 排除） |
| `scikit-learn` | `>=1.3` | 系统误差建模（规划中） |
| `scikit-image` | `>=0.20` | 高级图像处理 |
| `tifffile` | `<2024.1` | TIFF 读写（2024.1+ 强制 numpy>=2） |
| `shapely` | `>=2.0` | 几何运算（规划中） |

> ⚠️ `full` extra 包含对 `tifffile<2024.1` 的强约束，必须与主依赖 `numpy<2.0` 一起安装。

---

## 4. 间接依赖（`requirements.txt` 中锁定版本）

`requirements.txt` 是 CI 验证过的全量锁定版本清单，包含以下关键第三方包（截取）：

| 库 | 版本 | 用途 |
|----|------|------|
| `PySide6` | 6.6.3.1 | GUI 框架 |
| `opencv-contrib-python` | 4.10.0.84 | 包含 SIFT/SURF 等专利算法 |
| `opencv-python-headless` | 4.10.0.84 | 无 GUI 版本（CI 用） |
| `numpy` | 1.26.4 | 数值计算 |
| `scipy` | 1.17.1 | 科学计算 |
| `pillow` | 12.2.0 | 图像 |
| `pytest` | 9.0.3 | 测试 |
| `pytest-cov` | 7.1.0 | 覆盖率 |
| `pydantic` | 2.13.4 | 数据校验（间接） |
| `paddleocr` / `paddlepaddle` / `paddlex` | 3.6.x / 3.3.1 / 3.6.1 | 旧 OCR 依赖（可清理） |
| `torch` / `torchaudio` / `torchvision` | 2.7.1+cu128 | 旧深度学习依赖（PyInstaller 排除） |
| `nvidia-cublas-cu12` | 12.9.2.10 | cuBLAS |
| `nvidia-cudnn-cu12` | 9.9.0.52 | cuDNN |
| `onnxruntime` / `onnxruntime-gpu` | 1.19.0 | ONNX 推理 |
| `shiboken6` | 6.6.3.1 | PySide6 底层 |
| `shapely` | 2.1.2 | 几何运算 |
| `tifffile` | 2023.12.9 | TIFF（锁 <2024.1） |
| `paddleocr` 系列 | 3.6.0 | 旧依赖（待清理） |

> 历史包袱：`requirements.txt` 中仍含 `paddleocr` / `torch` 等**主依赖未声明**的包。这些是开发期遗留，建议在 v2.x 末期执行 `pip-chill` 类的精简操作。

---

## 5. 开发与构建工具

| 工具 | 用途 |
|------|------|
| `pytest` | 单元测试 + 覆盖率 (`--cov=src`) |
| `black` | 代码格式化（`line-length=100`，`target-version=["py38"]`） |
| `flake8` | 静态检查（`max-line-length=100`，忽略 E203/W503） |
| `PyInstaller` | 打包 EXE（spec 文件：`无人机选点测距系统.spec`） |
| `GitHub Actions` | CI（ubuntu/windows × py3.10/3.11/3.12） |
| `Codecov` | 覆盖率上报（仅 ubuntu py3.11 任务上传） |

### 5.1 PyInstaller 配置要点

`无人机选点测距系统.spec` 的关键排除项：

```python
excludes=['PyQt5', 'PyQt6', 'matplotlib', 'pandas', 'torch',
          'sklearn', 'plotly', 'seaborn', 'IPython', 'jupyter',
          'black', 'flake8', 'pytest', 'tkinter']
```

打包数据：
```python
datas=[('config', 'config'),
       ('data/json', 'data/json'),
       ('data/picture', 'data/picture')]
```

### 5.2 CI 矩阵（`.github/workflows/test.yml`）

| 维度 | 矩阵 |
|------|------|
| OS | `ubuntu-latest`, `windows-latest` |
| Python | `3.10`, `3.11`, `3.12` |
| 步骤 | checkout → setup-python → (ubuntu: `libgl1-mesa-glx libglib2.0-0`) → install → lint (black+flake8) → test → (可选) codecov |

---

## 6. 算法栈选型说明

### 6.1 三角测距

| 模式 | 算法 | 实现位置 |
|------|------|----------|
| 图片 | 单帧三角 (`d_slant = H/sin\|pitch\|`) | `src/ranging/distance_calculator.py` |
| 视频单点 | 单帧 + LK 跟踪 + 1D Kalman | 同上 |
| 视频多点 | **DLT + SVD** 多帧最小二乘 | `src/ranging/triangulator.py` |

### 6.2 目标跟踪

| 阶段 | 算法 | 说明 |
|------|------|------|
| 像素跟踪 | **LK 光流**（金字塔 3 层，win 31×31） | `cv2.calcOpticalFlowPyrLK` + 前向-后向校验 |
| 回退 | **NCC 模板匹配** | `cv2.matchTemplate`，search_range=50 |
| 滤波（1D） | Kalman 平滑距离 | `src/distance/kalman_filter.py` |
| 滤波（3D） | **WorldPointEKF**（6D 状态） | `src/tracking/world_point_ekf.py` |
| 姿态平滑 | **RTS Kalman** 固定区间平滑 | `src/pose/pose_smoother.py` |

### 6.3 OSD 提取

| 组件 | 选型 | 理由 |
|------|------|------|
| 文字识别 | **RapidOCR + ONNX Runtime GPU** | 比 PaddleOCR 轻 95%（依赖 3GB → 100MB），快 2.4× |
| 文字检测 | DBNet (内置) | 旋转 / 倾斜文字鲁棒 |
| 文本行方向 | 默认 | 假设水平叠加 |
| 区域 | 底部状态栏（不透明深色背景） | 高对比度，主管线 |
| 区域（备用） | 左上角 E/N/H（半透明叠加） | 已实现但未接入主流程 |
| ⚠️ 黑名单 | 底部 Row2 右侧（纬度/经度/高度） | 已知错误，禁用 |

---

## 7. 系统要求

### 7.1 最低配置

- CPU：4 核
- 内存：8 GB
- 磁盘：2 GB（含 venv + PyInstaller 缓存）
- Python：3.8+
- 操作系统：Windows 10/11 / macOS 10.15+ / Ubuntu 20.04+

### 7.2 推荐配置

- CPU：8 核
- 内存：16 GB
- GPU：NVIDIA ≥ 8GB 显存（用于 OSD OCR 加速）
- 磁盘：SSD 5 GB

### 7.3 Windows 运行时

- VC++ 2015-2022 Redistributable（`vcruntime140.dll` / `msvcp140.dll` / `vcruntime140_1.dll` / `msvcp140_1.dll`）
- CUDA Toolkit 12.x（系统级，与 pip 装的 `nvidia-*-cu12` 共存）
- `launch_gui.py` 已 `ctypes.CDLL` 预加载上述 DLL，防止 Anaconda/nvidia 库版本冲突

---

## 8. 环境变量

| 变量 | 作用 | 默认 |
|------|------|------|
| `ORT_DISABLE_CUDA_GRAPH` | 关闭 cuDNN graph capture（避免与 PyTorch 上下文冲突） | `1`（osd_extractor 强制设置） |
| `ONNXRUNTIME_DISABLE_AOT` | 关闭 ONNX Runtime AOT 编译 | `0` |
| `DRONE_RANGING_LOG_DIR` | 日志输出目录 | `logs/` |
| `DRONE_RANGING_LOG` | 日志级别 | `INFO` |

---

## 9. 设计原则

1. **业务与 UI 分离**：`src/core/` 无 Qt 依赖，可独立测试；`src/gui/` 只做 UI 编排
2. **算法与配置分离**：相机/无人机参数全部走 `config/camera.yaml`，不硬编码
3. **依赖最小化**：生产运行时不含 torch/matplotlib/pandas（PyInstaller 排除）
4. **ABI 锁定**：核心 CUDA 库严格版本对齐（cuDNN 9.9 / cuBLAS 12.9 / ORT 1.19）
5. **NumPy 1.x 锁版**：shiboken6 兼容性硬约束
6. **跨平台 CI**：ubuntu/windows × py3.10/3.11/3.12 矩阵验证
