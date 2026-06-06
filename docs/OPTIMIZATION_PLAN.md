# 无人机选点测距系统 — 工程优化方案

> **版本**: v1.0  ·  **日期**: 2026-06-01  ·  **状态**: 待评审（未执行）
>
> 本文档由代码全面审查后产出，给出 7 阶段、分优先级、可独立验证的优化路线。

---

## 0. 决策记录

| 决策点 | 选择 |
|--------|------|
| 是否执行？ | **先不执行**，仅形成方案 |
| `distance_estimator.py` 等死模块 | **直接删除**（不保留 deprecated 副本） |
| 日志方案 | **引入 loguru**（替代标准 logging） |
| loguru 用法 | 仅用于后台线程（OSD/Tracking）和异常捕获路径；GUI 主流程仍用 `QMessageBox` |

---

## 1. 现状评估（摘要）

### 1.1 项目体量

- **代码量**: 约 7,200 行 Python（src/ 约 5,500；tests/ 约 380；tools/ 等少量）
- **模块数**: 10 个 src/ 子包（core, distance, gui, pose, ranging, real_time, selection, tracking, utils, visualization）
- **提交历史**: 8 次 commit，最后一次 2025-07（v2.0.0 标签）
- **依赖**: PySide6, OpenCV, NumPy, SciPy, PaddleOCR/PaddleX（dev: pytest, black, flake8）
- **测试现状**: 6 个测试文件，但 **pytest 未安装于 venv**，基线无法直接跑

### 1.2 主要问题分布

| 维度 | 问题数量 | 严重度 |
|------|:--:|:--:|
| 死代码 / 误命名 | ~1,700 行 / 25% 体积 | 🔴 严重 |
| UI/UX 布局与交互 | 10+ | 🟠 重要 |
| 架构（main_window 1921 行等） | 4 | 🟠 重要 |
| 测试覆盖 | 仅 6 文件，未覆盖 OSD/Tracker/Triangulator | 🟠 重要 |
| 算法精度提升空间 | 5 | 🟡 中等 |
| 文档完整度 | 缺 CHANGELOG/ARCHITECTURE/USER_GUIDE | 🟡 中等 |
| 构建/部署/CI | 缺 4 个配置文件 | 🟡 中等 |
| 新功能差异化 | 6+ 候选 | 🟢 锦上添花 |

### 1.3 死代码清单（已验证，附行数）

| 文件 | 死代码段 | 行数 | 删除影响 |
|------|----------|:--:|----------|
| `src/distance/distance_estimator.py` | 全文 | 544 | 0（无外部引用） |
| `src/real_time/main_processor.py` | 全文 | 272 | 0（无外部引用） |
| `src/ranging/distance_calculator.py` | `calculate_motion_parallax` (L135-216) + `calculate_slam_vo` (L218-376) | 242 | 0（无人调用） |
| `src/distance/kalman_filter.py` | `AdaptiveKalmanFilter` (L195-252) + `MultiModelKalmanFilter` (L255-344) | 150 | 0（无人调用） |
| `src/utils/image_utils.py` | `ImageProcessor` | 232 | 0 |
| `src/utils/geometry_utils.py` | `GeometryCalculator` | 177 | 0 |
| `src/utils/performance_monitor.py` | `PerformanceMonitor` + `TimingContext` | 285 | 0 |
| `src/utils/config_loader.py` | `ConfigLoader` | 111 | 0（仅被 `distance_estimator` 引用，将被一起删除） |
| `src/core/ranging_service.py` | `calc_gps_error` (L9-24 占位) | 16 | 0（main_window 用 `calc_gps_error_full`） |
| **小计** | — | **2,029 行** | — |

### 1.4 命名误导

| 现状 | 问题 | 建议 |
|------|------|------|
| `src/distance/` | 实际只有卡尔曼滤波 + 1 个死估算器 | → `src/filtering/` |
| `src/real_time/` | 仅 1 个未集成文件 | 整个目录删除 |
| `src/ranging/distance_calculator.py` | 含实验性死方法 | 改名为 `triangulation.py` 更准确 |

---

## 2. 优化方案 — 7 阶段路线

### Phase 依赖图

```
Phase 1 (死代码清理) ──┬──> Phase 2 (架构重构) ──┬──> Phase 4 (UI/UX)
                        │                          │
                        └──> Phase 3 (测试)        └──> Phase 5 (算法)
                                                       │
                                                       └──> Phase 6 (文档)
                                                            │
                                                            └──> Phase 7 (CI/打包)
```

**关键路径**: 1 → 2 → 3 → 4/5（可并行） → 6 → 7

---

## Phase 1 — 死代码清理与命名修正

**目标**: 减体积 25%+，消除命名误导，建立清晰的模块边界

**工作量**: 1–2 天

### 1.1 删除死模块

按以下顺序删除（确保不破坏任何 import）：

```bash
# 一次性删除（每个文件先 grep 确认无引用）
git rm src/distance/distance_estimator.py
git rm src/real_time/main_processor.py
git rm src/real_time/__init__.py
git rm src/utils/image_utils.py
git rm src/utils/geometry_utils.py
git rm src/utils/performance_monitor.py
git rm src/utils/config_loader.py

# 同步更新 __init__.py
# - src/distance/__init__.py  → 移除 export KalmanFilter（移到 src/filtering/）
# - src/utils/__init__.py     → 移除对应 export
```

### 1.2 剥离 `distance_calculator.py` 实验方法

保留以下方法（生产用）：
- `__init__`, `_agl`, `_undistort_point`, `_build_world_rotation`, `_world_ray`, `_estimate_uncertainty`, `compute_slant_range`, `calculate_distance`, `calculate_geometric_projection`, `fuse_distances`, `reset_history`

删除（`calculate_motion_parallax` L135-216、`calculate_slam_vo` L218-376），文件从 406 行减到 ~165 行。

**可选**：重命名 `src/ranging/distance_calculator.py` → `src/ranging/triangulation.py`（更准确）。`DistanceCalculator` 类保留原名（兼容性）。

### 1.3 剥离 `kalman_filter.py` 实验类

保留 `KalmanFilter`（基础类），删除 `AdaptiveKalmanFilter`、`MultiModelKalmanFilter`。文件从 344 行减到 ~195 行。

### 1.4 目录重命名 `src/distance/` → `src/filtering/`

```bash
mkdir -p src/filtering
git mv src/distance/kalman_filter.py src/filtering/kalman_filter.py
git mv src/distance/__init__.py src/filtering/__init__.py
rmdir src/distance
```

更新所有 import：
- `from src.distance.kalman_filter import ...` → `from src.filtering.kalman_filter import ...`
- 影响文件：`main_window.py`, `point_tracker.py`, `triangulator.py` 等约 4 处

### 1.5 删除 `ranging_service.py` 的占位函数

直接删除 `calc_gps_error` 函数（L9-24），保留 `calc_gps_error_full`、`recalculate_results`、`compute_single_point`。

### 1.6 引入 loguru（轻量替换）

`pyproject.toml` 添加：
```toml
dependencies = [
    ...,
    "loguru>=0.7",
]
```

新增 `src/utils/logger.py`:
```python
from loguru import logger
import sys

# 配置：默认 INFO 级别，彩色输出，写文件到 logs/app_{time}.log
logger.remove()
logger.add(sys.stderr, level="INFO", colorize=True,
           format="<green>{time:HH:mm:ss}</green> | <level>{level: <7}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>")
logger.add("logs/app_{time:YYYY-MM-DD}.log", level="DEBUG", rotation="10 MB", retention="7 days")
```

**用法规则**：
- 后台线程（OSDWorker/TrackingWorker/VideoWorker）→ 用 logger
- GUI 主流程关键异常 → 用 `logger.exception()` + `QMessageBox.critical()`
- 现有 `print(...)` 在 `distance_estimator.py` 等将死代码中——随删除自然消失

### 1.7 验证

```bash
# 1. import 链路无断
python -c "from src.gui import launch; from src.ranging import DistanceCalculator; from src.tracking import PointTracker; print('OK')"

# 2. 现有测试全过
pip install pytest pytest-cov
pytest tests/ -v

# 3. 死代码确实无引用
grep -rn "from src.distance.d" --include="*.py"  # 应无输出
grep -rn "from src.real_time" --include="*.py"    # 应无输出
grep -rn "ImageProcessor|GeometryCalculator|PerformanceMonitor" --include="*.py"  # 应无输出
```

### 1.8 风险

- **低风险**：死代码确认无引用，删除是纯减法
- `src/distance/` 改名涉及多处 import 替换——逐个 `grep -l` 验证
- loguru 引入后**不要全局替换**所有 logging，避免大爆炸式改动

---

## Phase 2 — 核心架构重构

**目标**: 拆 `main_window.py` 1921 行 → 4 个协调器 + 1 个 UI 编排类（总计 < 1200 行）

**工作量**: 3–4 天

### 2.1 新增模块结构

```
src/
├── controllers/                    # 新增：业务协调器（无 Qt 强依赖）
│   ├── __init__.py
│   ├── base.py                    # BaseController：状态 + 信号桥接
│   ├── image_controller.py        # 图片模式业务
│   ├── video_controller.py        # 视频模式业务（含跟踪/三角化）
│   ├── gps_controller.py          # GPS 误差计算
│   └── pose_controller.py         # 姿态/标定管理
├── project/
│   └── compat.py                  # 从 main_window.py 提取 _g() 兼容层
└── gui/
    └── main_window.py             # 仅 UI 编排，目标 < 500 行
```

### 2.2 拆分 `main_window.py`（按功能块）

| 现有方法 | 目标位置 | 备注 |
|----------|----------|------|
| `_open_image`, `_try_load_param_file`, `_clear_points`, `_clear_all` | `ImageController` | 图片加载、参数关联、清空 |
| `_open_video`, `_start_video_worker`, `_stop_video_worker`, `_toggle_video_play`, `_seek_video`, `_show_frame_at`, `_on_video_frame` | `VideoController` | 视频生命周期 |
| `_ensure_tracking_worker`, `_on_start_tracking`, `_on_stop_tracking`, `_add_tracker`, `_update_track_status` | `VideoController`（跟部分并入） | 跟踪线程管理 |
| `_calc_gps_error`, `_on_camera_gps_changed`, `_on_camera_gps_error_clear`, `_save_point_gps`, `_load_point_gps_for_row` | `GpsController` | GPS 误差 |
| `_on_add_calibration_point`, `_on_calib_double_clicked`, `_on_calib_context_menu`, `_on_edit_calibration_point`, `_on_del_calibration_point`, `_refresh_calib_list`, `_resize_calib_list` | `PoseController` | 标定管理 |
| `_on_hover_moved`, `_on_point_candidate`, `_on_point_selected`, `_on_point_removed`, `_on_points_cleared` | `ImageController` | 选点交互 |
| `_update_result_card`, `_update_error_labels`, `_update_warning`, `_rebuild_results_table`, `_make_row_data` | `ImageController` | 结果卡渲染 |
| `_on_start_tracking`, `_on_stop_tracking` (现存) | `VideoController` | 跟踪启停 |
| `_on_recalculate`, `_on_camera_changed`, `_on_pose_changed` | `ImageController` | 参数变更重算 |
| `_start_osd_extraction`, `_on_osd_progress`, `_on_osd_finished`, `_on_osd_error`, `_stop_osd_worker`, `_on_extract_osd_clicked`, `_ocr_current_frame`, `_try_auto_ocr`, `_do_auto_ocr` | `VideoController` | OSD 处理 |
| `_setup_ui`, `_setup_menu`, `_connect_signals`, `_build_left_panel`, `_make_card`, `_card_*` | **保留** `MainWindow` | UI 构建 |
| `_setup_menu` | **保留** | 菜单构建 |
| `showEvent`, `closeEvent` | **保留** | 生命周期 |

### 2.3 BaseController 协议

```python
# src/controllers/base.py
from PySide6.QtCore import QObject, Signal
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from src.gui.main_window import MainWindow

class BaseController(QObject):
    """控制器基类 — 拥有 MainWindow 弱引用，定义跨控制器信号"""
    
    def __init__(self, window: 'MainWindow'):
        super().__init__()
        self._window = window  # 不 weakref，因为控制器与窗口同生命周期
    
    @property
    def viewer(self): return self._window._viewer
    @property
    def results_panel(self): return self._window._results_panel
    # ... 必要时通过 window 访问其他 GUI 组件
```

### 2.4 `project/compat.py` 提取

```python
# 从 main_window._load_project() 提取的 _g() 嵌套闭包
def get_project_field(proj: dict, key: str, is_v13: bool, old_in: str = None, old_out: str = None):
    """统一处理 v1.3/v1.4 JSON 字段差异"""
    if is_v13:
        return proj.get(key)
    if old_out:
        return proj.get("output", {}).get(old_out)
    return proj.get("input", {}).get(old_in or key)
```

### 2.5 验证

```bash
# 行数验证
wc -l src/gui/main_window.py  # < 500
wc -l src/controllers/*.py    # 各自 100-300

# 行为不变
pytest tests/ -v                                # 全过
python launch_gui.py                            # GUI 启动正常
# 手测：打开图片→选点→测距→保存→加载（图片模式）
# 手测：打开视频→选点→跟踪→停止→重算（视频模式）
```

### 2.6 风险

- **中风险**：跨控制器共享 `self._results`、`self._selected_points` 等状态——需要清晰的所有权规则
- 建议**状态归属 MainWindow**，控制器只读 + 触发变更
- 跨控制器通信用**信号**而非直接调用

---

## Phase 3 — 测试覆盖与质量保证

**目标**: 核心算法模块测试覆盖率 0% → 80%；CI 自动化

**工作量**: 2–3 天

### 3.1 新增测试文件

| 新文件 | 覆盖目标 | 关键测试点 |
|--------|----------|------------|
| `tests/test_osd_extractor.py` | `OSDExtractor` | ROI 提取、OTSU 阈值、文本解析、坐标范围启发式、变焦倍数修正（>100 → /100） |
| `tests/test_point_tracker.py` | `PointTracker` | 初始化、track() 返回值、quality 评分、NCC 回退、Kalman 集成、is_lost/is_dead 状态机、try_recover() |
| `tests/test_triangulator.py` | `MultiViewTriangulator` | 合成 3D 点 → 投影 6 帧 → DLT 三角化误差 < 1%；LM 精化；inlier 异常帧剔除 |
| `tests/test_tracking_service.py` | `multi_frame_ranging` | 合成视频帧 + 姿态序列；NCC 初始化；LK 跟踪；质量过滤；最终距离 |
| `tests/test_project_manager.py` | `project_manager` | pose_to_dict、camera_to_dict、build_project、save/load 往返 |
| `tests/test_kalman_filter.py` | `KalmanFilter` | predict/update 数学正确性、状态变量、reset() |
| `tests/test_controllers.py` | 各 Controller | mock GUI，验证业务逻辑（重算流程、GPS 误差流程、跟踪启停） |

### 3.2 测试基础设施

新增 `tests/conftest.py`:
```python
import pytest
import numpy as np

@pytest.fixture
def standard_camera():
    """与 test_distance_calculator 相同的标准相机配置"""
    from src.ranging.camera_model import CameraParams
    return CameraParams(fx=1200, fy=1200, cx=960, cy=540,
                       width=1920, height=1080,
                       distortion=np.zeros(5, dtype=np.float32),
                       extrinsic_rotation=np.eye(3, dtype=np.float32),
                       extrinsic_translation=np.zeros(3, dtype=np.float32))

@pytest.fixture
def synthetic_video_frame():
    """合成 1920x1080 测试帧（带角点特征）"""
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # 绘制棋盘格角点，确保可被 LK 跟踪
    for y in range(100, 1080, 100):
        for x in range(100, 1920, 100):
            img[y, x] = (255, 255, 255)
    return img

@pytest.fixture
def osd_mock_responses(monkeypatch):
    """Mock RapidOCR，避免真实加载模型"""
    def fake_ocr(img):
        return [([[0,0],[100,0],[100,30],[0,30]], "方位角度 133.5", 0.95)]
    from src.pose import osd_extractor
    monkeypatch.setattr(osd_extractor, "RapidOCR", lambda: fake_ocr)
```

### 3.3 GitHub Actions CI

新增 `.github/workflows/test.yml`:
```yaml
name: tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix: {python: ["3.10", "3.11", "3.12"]}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: ${{ matrix.python }}}
      - name: Install system deps (OpenCV GUI 依赖)
        run: sudo apt-get install -y libgl1-mesa-glx libglib2.0-0
      - name: Install Python deps
        run: |
          pip install -e ".[dev]"
          pip install pytest pytest-cov
      - name: Lint
        run: |
          black --check src/ tests/
          flake8 src/ tests/
      - name: Test
        run: pytest --cov=src --cov-report=xml --cov-fail-under=70
      - name: Upload coverage
        uses: codecov/codecov-action@v3
```

### 3.4 pre-commit 配置

新增 `.pre-commit-config.yaml`:
```yaml
repos:
  - repo: https://github.com/psf/black
    rev: 24.3.0
    hooks: [{id: black, line_length: 100}]
  - repo: https://github.com/pycqa/flake8
    rev: 7.0.0
    hooks: [{id: flake8, args: ["--max-line-length=100", "--extend-ignore=E203,W503"]}]
  - repo: local
    hooks:
      - id: pytest-quick
        name: pytest-quick
        entry: pytest tests/ -x -q
        language: system
        pass_filenames: false
```

### 3.5 验证

```bash
# 覆盖率
pytest --cov=src --cov-report=term-missing
# 目标：src/core/ 100%、src/ranging/ 90%+、src/tracking/ 80%+、src/pose/ 80%+

# CI 触发
git push origin phase-3-tests
# 应在 .github/workflows 中看到 ✅

# pre-commit
pre-commit run --all-files
```

### 3.6 风险

- OSD 测试需 mock RapidOCR（避免下载模型拖慢 CI）
- 视频/图像测试需合成数据，不能依赖 `data/` 实际文件（CI 上可能没有）

---

## Phase 4 — UI/UX 改进

**目标**: 专业工程工具的交互感

**工作量**: 3–4 天

### 4.1 左面板重组

| 现状（6 卡片） | 新结构（4 卡片） |
|----------------|------------------|
| 文件操作 | **源与参数**：文件操作 + 参数配置（合并） |
| 参数配置 | (合并到上) |
| GPS参考 | **参考数据**：GPS参考 + 标定点（合并） |
| 标定点 | (合并到上) |
| 结果信息 | **删除**（右侧已有"测距结果"Tab） |
| 视频跟踪 | **目标操作**：视频跟踪 + 撤销/重做/清空 |

新增"目标操作"卡片内容：
- 撤销（Cmd+Z）
- 重做（Cmd+Shift+Z）
- 删除当前点（Del）
- 清空所有点

### 4.2 Undo/Redo 系统

新增 `src/utils/command.py`（命令模式）:
```python
class Command(Protocol):
    def execute(self) -> None: ...
    def undo(self) -> None: ...

class CommandStack:
    def push(self, cmd: Command) -> None
    def undo(self) -> None
    def redo(self) -> None
```

命令实现：
- `AddPointCommand` (添加点)
- `RemovePointCommand` (删除点)
- `ClearPointsCommand` (清空)
- `ModifyPoseCommand` (修改姿态)

集成到 MainWindow/Controllers：所有变更通过 `cmd_stack.push()` 记录。

### 4.3 快捷键

| 快捷键 | 功能 |
|--------|------|
| `Space` | 切换选点/浏览模式 |
| `Del` | 删除当前选中的点 |
| `Cmd/Ctrl + Z` | 撤销 |
| `Cmd/Ctrl + Shift + Z` | 重做 |
| `Cmd/Ctrl + S` | 保存工程 |
| `Cmd/Ctrl + O` | 打开图片/视频 |
| `Cmd/Ctrl + E` | 导出 CSV |
| `Cmd/Ctrl + I` | 打开图片 |
| `Cmd/Ctrl + V` | 打开视频 |
| `Cmd/Ctrl + P` | 打开姿态 |
| `F1` | 显示帮助 |

### 4.4 最近文件菜单

新增 `src/utils/recent_files.py`:
```python
class RecentFiles:
    """持久化最近 8 个文件路径到 config/recent.json"""
    def __init__(self, config_path: Path, max_count: int = 8)
    def add(self, path: str) -> None
    def list(self) -> list[str]
    def clear(self) -> None
```

集成到文件菜单：在 "打开图片/视频/姿态" 子菜单下显示最近项。

### 4.5 视频模式一键选点

当前流程：暂停 → 点模式按钮 → 进入选点模式 → 点图。
优化：在视频控制条旁新增"⏸ 测距"按钮（仅视频模式可见），点击 = 暂停 + 自动进入选点模式 + 当前帧 OCR 提取姿态。

### 4.6 模式条柔和化

当前：文字 `当前模式: 浏览/选点` + 颜色硬切。
优化：图标 + 文字。浏览时 `🔍 浏览`，选点时 `🎯 选点`，颜色统一仅强调当前状态。

### 4.7 FOV/GSD 实时显示

`ImageViewer` 右下角叠加：
```
FOV: 78.5° × 50.2° | GSD: 1.5 cm/px | AGL: 120m
```

FOV/GSD 计算依据当前 `active_camera` 和 `pose.height`。

### 4.8 "距离曲线"Tab 条件显示

- 图片模式：隐藏（无跟踪数据）
- 视频模式：跟踪启动后自动显示
- 跟踪停止且无历史：隐藏

实现：在 MainWindow 中根据 `_tracking_active` 动态添加/移除 Tab。

### 4.9 状态栏分段 + Tooltip

当前状态栏是一长串 `|` 分隔的字符串。
优化：拆分为 `QStatusBar` 的多个 `QLabel` widget，每段独立 tooltip：
- 文件名 tooltip 显示完整路径
- 点数 tooltip 显示列表
- 高度 tooltip 显示 AGL 计算

### 4.10 验证

手测用例：
1. **图片测距**: 打开 → 选点 → 保存 → 重新加载（数据完整）
2. **视频测距**: 打开视频 → 点"⏸ 测距" → 选点 → 出结果
3. **视频跟踪**: 选点 → 启动跟踪 → 播放 30 帧 → 停止
4. **批量选点**: 连续 5 个点 → 误删第 3 个 → Cmd+Z 恢复
5. **标定关联**: 双击标定点 → 选点 GPS 自动填 → 误差显示
6. **GSD 显示**: 加载 1920×1080 图片 + 100m 高度 → 显示"1.7 cm/px"

### 4.11 风险

- Undo/Redo 实现需贯穿所有数据修改路径——工作量大、易遗漏
- 建议**先实现 AddPoint/RemovePoint 两种命令**，其它后续追加
- 快捷键冲突需检查（特别是菜单已有 `Ctrl+S` 等）

---

## Phase 5 — 算法增强

**目标**: 精度提升 + 智能校准

**工作量**: 2–3 天

### 5.1 不确定度估算改进

**现状** (`distance_calculator.py:80-93`): 仅 4 个方向 ±1px 扰动，公式 `√(σ_pixel² + σ_height²)`

**改进**:
1. **8 方向扰动**：增加对角线
2. **解析 Jacobian 传播**：直接对像素 → 距离求偏导
   ```python
   # dslant/du = |world_vec| * t / fx  (水平)
   # dslant/dh = sqrt(1 + (tw[:2]·tw[:2]) / h²)  (垂直)
   ```
3. **姿态角误差传播**：pitch 误差 0.1° 时的距离误差
4. 输出分项：
   - `sigma_pixel` (像素扰动贡献)
   - `sigma_attitude` (姿态扰动贡献)  
   - `sigma_height` (高度扰动贡献)
   - `sigma_total` (RSS 合成)

修改 `calculate_distance` 返回 dict 增加 4 个字段。

### 5.2 GSD 计算与显示

`src/ranging/gsd.py` (新):
```python
def compute_gsd(altitude_agl: float, fx: float, image_width: int) -> float:
    """GSD (m/px) = altitude_agl * image_width / (fx * sensor_width_mm * image_width) 
    简化: GSD ≈ altitude_agl / fx (px)  ... 实际需要传感器物理尺寸"""
    pass

def compute_fov(fx: float, image_width: int, image_height: int) -> tuple[float, float]:
    """FOV (H, V) in degrees"""
    pass
```

传感器物理尺寸需在 `camera.yaml` 中新增 `sensor_width_mm` 字段（向后兼容，默认 6.17mm = 1/1.7"）。

集成到 `ImageViewer` 角落显示。

### 5.3 FOV 覆盖计算

```python
def compute_coverage(fov_h_deg: float, fov_v_deg: float, altitude_agl: float) -> tuple[float, float]:
    """返回地面覆盖 (width_m, height_m)"""
    pass
```

显示在 GSD 旁边：`覆盖 145m × 95m @ 100m AGL`。

### 5.4 在线外参校准

需求：用户选 1 个已知 GPS 坐标的地面参考点（标定点系统已支持），系统反解 Δpitch。

`src/ranging/calibration.py` (新):
```python
def calibrate_extrinsic(
    camera: CameraParams,
    pose: DronePose,
    pixel: tuple,
    world_point: np.ndarray,  # (x, y, z) 已知 GPS 转换得到
    initial_delta: float = 0.0,
) -> dict:
    """求解 Δpitch 使重投影误差最小
    Returns: {delta_pitch, residual_px, success}"""
```

GUI 集成：右键结果行 → "设为地面参考点" → 选已有 GCP 或输入新坐标 → 自动校准。

### 5.5 多帧一致性自检

`recalculate_results` 完成后，若已有 ≥3 个点：
- 统计各点与 GPS 参考的相对误差率
- 平均 > 10% → 警告："结果可能存在系统性偏差"
- 平均 > 30% → 错误："强烈建议检查相机标定或姿态数据"

实现位置：`main_window.py` 状态栏文本生成处。

### 5.6 验证

合成数据测试：
- 已知 3D 点的相机投影 → 单帧测距 → 与真值对比误差 < 5%
- 已知姿态误差（pitch 偏 0.5°）→ 不确定度估计应覆盖真值
- 1 个已知 GCP 校准后 → 全部点误差 < 2%

### 5.7 风险

- 外参校准可能因初值不当陷入局部最优——需多初值重启或用 Levenberg-Marquardt 全局
- 不确定度改进需重写 `_estimate_uncertainty`——有回归风险，需用现有测试验证

---

## Phase 6 — 文档与可发现性

**目标**: 新人可独立上手

**工作量**: 1 天

### 6.1 新增文档

| 文件 | 内容 |
|------|------|
| `docs/ARCHITECTURE.md` | 包结构图 + 数据流图 + 关键类关系（mermaid） |
| `docs/USER_GUIDE.md` | 面向终端用户的操作手册（基于 `monocular_ranging_survey.md` 的"我们的方法"部分扩展） |
| `docs/CHANGELOG.md` | 从 git log 整理的版本历史（v0.1.0 ~ v2.0.0） |
| `docs/TROUBLESHOOTING.md` | 常见错误 + 解决方法（OSD 提取失败、姿态加载失败等） |

### 6.2 README 升级

增加：
- 架构图（mermaid 流程图）
- 截图占位（`docs/screenshots/` 待补）
- 关键功能 GIF 动图说明（可选，Phase 7 后）
- 贡献指南链接
- 引用论文列表（基于 `monocular_ranging_survey.md`）

### 6.3 代码注释规范

新增 `docs/CONTRIBUTING.md`:
- 中文注释 OK，但函数/类 docstring 用英文
- 复杂算法需引用论文（如"多帧三角化基于 Monocular Geolocation 2023"）
- 每个公共 API 至少 1 行 docstring

### 6.4 验证

- `mkdocs serve`（如启用 mkdocs）— 无构建错误
- README 链接全部可点击

### 6.5 风险

- 文档维护成本高，初期写完后需在 CI 中检查"代码与文档一致"（可后续 Phase 7+ 加）

---

## Phase 7 — CI/CD 完善与打包

**目标**: 一键测试、一键打包

**工作量**: 1 天

### 7.1 文件移动与补全

```bash
git mv dist/无人机选点测距系统.spec ./drone-ranging.spec
# dist/ 已 .gitignore，无需改
```

`.spec` 内容优化：
- 添加版本号（从 `pyproject.toml` 读取）
- 添加图标（待用户提供）
- 排除 torch（已 `--exclude-module`）
- 添加 `paddleocr` 数据目录

### 7.2 `requirements.txt` 同步

虽然 `pyproject.toml` 已规范，但 `pip install -r requirements.txt` 仍是更广泛兼容方式。

```bash
pip-compile pyproject.toml -o requirements.txt    # 用 pip-tools
pip-compile pyproject.toml --extra=dev -o requirements-dev.txt
```

或手动生成（一次）：
```
# requirements.txt
opencv-python>=4.8
numpy>=1.24,<2.0
scipy>=1.10
PyYAML>=6.0
PySide6>=6.6
Pillow>=9.5
psutil>=5.8
paddlepaddle>=3.0
paddleocr>=3.6
paddlex>=3.6
loguru>=0.7
```

### 7.3 `Makefile`

```makefile
.PHONY: help install test lint format build clean

help:
	@echo "常用命令: install / test / lint / format / build / clean"

install:
	pip install -e ".[dev]"
	pip install pytest pytest-cov pre-commit

test:
	pytest --cov=src --cov-report=term-missing

lint:
	black --check src/ tests/
	flake8 src/ tests/

format:
	black src/ tests/

build:
	pyinstaller drone-ranging.spec

clean:
	rm -rf build/ dist/ *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
```

### 7.4 GitHub Actions 完善

- 已存在 `.github/workflows/test.yml`（Phase 3 添加）
- 新增 `.github/workflows/release.yml`：打 tag 时自动构建 .exe 并上传 Release

### 7.5 验证

```bash
make install  # 一键装依赖
make test     # 跑测试
make lint     # 风格检查
make build    # 构建 .exe（需 Windows 环境或注释掉）
```

### 7.6 风险

- PyInstaller 跨平台构建需在 Windows 上做——CI 用 windows-latest runner
- paddleocr 打包后体积大（~500MB），spec 配置需谨慎

---

## 3. 建议执行策略

### 3.1 Git 分支模型

每个 Phase 一个 feature 分支，按顺序合并：

```bash
main
├── phase-1/dead-code-removal       (Phase 1)
├── phase-2/architecture-refactor   (Phase 2)
├── phase-3/tests-and-ci            (Phase 3)
├── phase-4-ui-ux-improvements      (Phase 4)
├── phase-5-algorithm-enhancements  (Phase 5)
├── phase-6-documentation           (Phase 6)
└── phase-7-cicd-polish             (Phase 7)
```

### 3.2 提交粒度

每个 Phase 内部按"原子提交"细分：
- Phase 1: 每个删除的模块 1 个 commit + 目录重命名 1 个 commit + loguru 引入 1 个 commit
- Phase 2: 每个新文件 1 个 commit + MainWindow 迁移 1 个 commit
- Phase 3: 每个测试文件 1 个 commit + CI 配置 1 个 commit

### 3.3 回滚策略

每个 Phase 完成后打 tag `phase-N-complete`，回滚只需 `git reset --hard phase-(N-1)-complete`。

### 3.4 验证关卡

每个 Phase 完成后**必须**通过：
1. `pytest tests/ -v` 全过
2. `python -c "import src.gui"` 无 import 错误
3. `python launch_gui.py` 启动正常（手测）
4. `git diff --stat` 中**只**包含本 Phase 计划内的文件

---

## 4. 附录

### A. 关键文件状态表

| 文件 | 当前行数 | Phase 1 后 | Phase 2 后 |
|------|:--:|:--:|:--:|
| `main_window.py` | 257 | 257 | 257 |
| `src/gui/main_window.py` | 1921 | 1921 | **<500** |
| `src/ranging/distance_calculator.py` | 406 | ~165 | 165 |
| `src/filtering/kalman_filter.py` | 344 | ~195 | 195 |
| `src/distance/distance_estimator.py` | 544 | **删除** | — |
| `src/real_time/main_processor.py` | 272 | **删除** | — |
| `src/utils/image_utils.py` | 232 | **删除** | — |
| `src/utils/geometry_utils.py` | 177 | **删除** | — |
| `src/utils/performance_monitor.py` | 285 | **删除** | — |
| `src/utils/config_loader.py` | 111 | **删除** | — |
| `src/core/ranging_service.py` | 87 | 71 | 71 |
| `tests/` 总计 | ~380 | 380 | 380 |
| **小计（src/）** | **~5,500** | **~3,500** | **~3,800** |
| `tests/` Phase 3 后 | — | — | **~1,200** |
| `src/controllers/` 新增 | — | — | **~1,200** |

### B. 依赖变化

| 阶段 | 新增 | 删除 |
|------|------|------|
| Phase 1 | loguru>=0.7 | — |
| Phase 3 | pytest-cov, pre-commit（dev） | — |
| Phase 7 | pip-tools（构建） | — |

### C. 已确认的硬约束

- **Python 3.8+ 兼容**（pyproject `requires-python = ">=3.8"`）— 所有新代码避免 3.9+ 语法
- **numpy<2.0**（shiboken6 不兼容）— 测试中不引入 numpy 2.x 特性
- **Windows PyInstaller 打包** — 跨平台构建需在 Windows runner
- **不引入 PyQt5 / matplotlib / torch**（已被 .spec exclude）

### D. 风险矩阵

| 风险 | 概率 | 影响 | 缓解 |
|------|:--:|:--:|------|
| 重构破坏现有功能 | 中 | 高 | Phase 3 测试先行；每个 commit 后跑全测试 |
| 死代码删除遗漏引用 | 低 | 中 | 删除前 grep + 实际运行 import 测试 |
| Undo/Redo 实现不完整 | 中 | 中 | 优先实现 Add/Remove 两种命令；其它后续追加 |
| 第三方库 API 变化 | 低 | 中 | Phase 5 引入 loguru 时验证 API；pin 版本 |
| 用户 UI 习惯改变 | 中 | 低 | Phase 4 保留原菜单项，**仅添加**新功能，不删除 |

---

## 5. 总结

| 阶段 | 工作量 | 价值 | 风险 |
|------|:--:|:--:|:--:|
| Phase 1: 死代码清理 | 1–2 天 | 高（减 25% 体积） | 低 |
| Phase 2: 架构重构 | 3–4 天 | 高（拆 1921 行） | 中 |
| Phase 3: 测试+CI | 2–3 天 | 高（覆盖率 0→70%） | 低 |
| Phase 4: UI/UX | 3–4 天 | 高（用户立即感知） | 中 |
| Phase 5: 算法增强 | 2–3 天 | 中（精度提升） | 中 |
| Phase 6: 文档 | 1 天 | 中（可发现性） | 低 |
| Phase 7: CI/打包 | 1 天 | 中（一键发布） | 低 |
| **总计** | **13–19 天** | — | — |

**最高 ROI**: Phase 1（立即可见收益）+ Phase 4（用户立即感知）

**最具长期价值**: Phase 2 + Phase 3（为后续迭代建立护栏）

**推荐起步**: Phase 1 → Phase 2+3（并行） → Phase 4+5（按用户偏好） → Phase 6 → Phase 7

---

*本文档由 Sisyphus 自动生成，基于全量代码审查。*
*代码基线: git tag v2.0.0 (8 commits, 2025-07)*
*下次评审触发: Phase 1 完成后*
