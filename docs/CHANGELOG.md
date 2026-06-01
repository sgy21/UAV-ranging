# Changelog

所有项目变更新增于此。版本遵循 [Semantic Versioning](https://semver.org/)。

## [Unreleased] — v2.x 工程优化

### Fixed (Track A — 计算正确性)
- **A1 跳过** — 针孔符号约定经核实为 OpenCV 标准（相机 +Z = 光轴），`camera.yaml` 的 `extrinsic_rotation` 是真实物理安装外参，非 hack。原审计误诊。
- **A2 像素/米单位混淆** — `triangulator.py` 的 `t_body = [x_offset, y_offset, agl]` 把像素脱靶量当米用。改为 `_camera_center()` 统一处理：x_offset/fx 转为米，再叠加 AGL。
- **A3 DLT 矩阵归一化** — `triangulator.solve()` 增加行归一化（Hartley 建议），基线 < 0.5m 退化为单帧三角化。
- **A4 AGL=0 静默零** — `compute_slant_range` 开头显式检查 `AGL > 0`，否则返回 None；`_estimate_uncertainty` 改 8 方向扰动，文档明确"1σ 估计，95% CI ≈ ±2σ"。
- **A5 SLAM/VO 重写** — 删除基于最近 ORB 特征三角化 3 个不同点的错误实现，改为调用 `MultiViewTriangulator.solve()`。

### Added (Track A — 算法增强)
- **A7 FOV/GSD 模块** — `src/ranging/gsd.py` 新增，提供 `compute_fov / compute_gsd / compute_coverage`。
- **A8 多帧一致性自检** — 重算后若 ≥3 个 GPS 关联点平均相对误差 >30% 弹警告，>10% 状态栏提示。
- **A9 不确定度分项** — `_estimate_uncertainty` 输出 `sigma_pixel / sigma_total` 字段。

### Fixed (Track B — UX)
- **B1** 危险操作加确认 — 右键图片改 QMenu 显式选"删除/取消"，清空全部弹 `QMessageBox.question`。
- **B2** 选点去模态 — 删除 `QMessageBox.question` 选点确认弹窗，单击即提交。
- **B3** 键盘快捷键 — `Space` 播放/暂停, `V` 切换选点, `Esc` 退出选点, `Ctrl+Z` 撤销, `←/→` 帧步进。
- **B4** 工具提示 — 关键按钮加 `setToolTip`。
- **B5** 输入控件升级 — pose/zoom/elevation 改 `editingFinished`（避免逐字符触发重算）。
- **B10** 表格列宽持久化 — `QSettings("DroneRanging", "UserPrefs")` 存列宽，closeEvent 保存。
- **B12** 最近文件菜单 — `src/utils/recent_files.py` 持久化最近 8 个文件。

### Fixed (Track C — 工程化)
- **C2** pyproject.toml 依赖错配 — 移除 `paddlepaddle/paddleocr/paddlex`（3GB），改 `rapidocr-onnxruntime + onnxruntime-gpu + nvidia-cudnn-cu12` ABI 锁版本。
- **C5** GitHub Actions CI — `.github/workflows/test.yml` 多 OS (ubuntu + windows) × 多 Python (3.10/3.11/3.12)。

### Added (Track D — 性能)
- **D5** 跟踪帧缓存改 `deque(maxlen=30)` — 替代 `list+pop(0)`，append O(1)。

### Tests
- 单元测试从 45 → 65（+9 GSD, +3 OSD failure, +4 triangulator/agl/unit_consistency）

---

## [v2.0.0] — 2025-07-XX

### Added
- GPU OCR (RapidOCR + ONNX Runtime CUDA) — 替代 PaddleOCR，2.4x 速度提升
- 视频自动姿态提取 — OSD OCR → DronePose
- 多帧三角化 (DLT + SVD) — 视频模式精度提升
- 跟踪线程化 — 主线程 CPU < 30%
- GCP 标定点系统
- v1.4 工程文件格式 (GPS 误差字段)
- 变焦倍数参数

## [v1.4] — 2025-XX

### Added
- 左侧面板折叠布局
- 浅俯角/GPS 偏差橙色警告
- 变焦 onChange 修复

## [v1.3] — 2025-XX

### Added
- GCP 标定点系统
- 双重 v1.3/v1.4 JSON schema 兼容

## [v1.2] — 2025-XX

### Added
- 卡尔曼滤波 (KalmanFilter 基类)
- 单帧三角化基础 (DistanceCalculator)

## [v1.0] — 2025-XX

### Added
- 初始版本：图片模式单帧三角测距
- GUI 框架 (PySide6)
- 相机内参管理
