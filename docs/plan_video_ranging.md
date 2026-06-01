# 视频测距功能 — 实现计划

## Context

当前系统图片测距功能已完整可用：加载图片 → 点击地面点 → 输出斜距/水平距/高差/误差。视频测距的代码链路（LK跟踪→Kalman滤波→多帧三角化→LM精化→图表展示）也已实现，但存在多个影响可用性的问题。用户的核心诉求是：**输入视频 → 选地面点 → 输出距离和误差**，与图片测距一样简单可靠。

---

## Phase A: 修复关键缺陷（先让现有功能可靠）

### A1. JSON 姿态格式兼容 — `src/pose/pose_parser.py`

`PoseParser.from_json()` 将整个 JSON dict 传给 `DronePose.from_dict()`，但实际数据文件格式为 `{"姿态": {...}, "参数": {...}}`。导致直接加载时所有姿态字段为默认值 0.0。

**修改**：在 `from_json()` 和 `from_json_sequence()` 中检测 `"姿态"` key，自动解包。

### A2. 视频姿态文件自动关联 — `src/gui/main_window.py`

图片模式有 `_try_load_param_file()` 自动查找同名 JSON，视频模式没有。

**修改**：在 `_open_video()` 末尾调用自动查找逻辑，先尝试 `data/json/{视频名}.json`，再尝试同目录同名 JSON/CSV。

### A3. Seek 后跟踪状态修复 — `src/gui/main_window.py`

用户拖动进度条跳转帧时，`PointTracker` 的内部状态（`_prev_gray`, `_prev_pt`）未更新，导致下一帧跟踪必然丢失。

**修改**：在 `_seek_video()` 中，对所有活跃 tracker 调用 `tracker.reinit_at(frame, current_pixel)`。

### A4. Kalman dt 使用真实帧率 — `src/gui/main_window.py`

`_update_tracking()` 硬编码 `dt = 1/30`，忽略了视频实际 FPS。

**修改**：使用 `self._video_worker.fps` 计算实际的 `dt = 1.0 / max(fps, 1.0)`。

### A5. 跟踪状态提示优化 — `src/gui/main_window.py`

选点后立即显示"跟踪中: N 点"，但视频是暂停的，用户看到跟踪中实际什么都没发生。

**修改**：增加状态判断（是否正在播放），暂停时显示"已就绪 (N点, 待播放)"，播放中显示"跟踪中: N 点"。

### A6. 多 tracker 三角化支持 — `src/gui/main_window.py`

当前 `_tracking_frames` 只收集第一个 tracker 的数据，tracker 2-5 没有多帧校验。

**修改**：将 `_tracking_frames` 改为 `dict[int, list]`，每个 tracker 独立累积和校验。

### A7. 死 tracker 可恢复 — `src/tracking/point_tracker.py`

`is_dead` 后永久跳过。应支持周期尝试恢复。

**修改**：新增 `try_recover(frame)` 方法，NCC 全图搜索原模板，匹配成功则 `reinit_at()`。

---

## Phase B: 基础视频测距（核心流程）

### B1. 暂停-选点-测距 UX 优化 — `src/gui/main_window.py`

当前视频打开后用户需要手动进入选点模式、双击、确认三步。应让流程更接近图片模式。

**修改**：
- 视频加载后自动尝试加载姿态
- 姿态就绪后，在视频控制栏旁显示"暂停测距"按钮
- 点击后直接进入选点模式，暂停帧上点击出结果
- 结果表 `frame_idx` 列标记当前帧号

### B2. CLI 视频模式 — `main.py`

`run_video_mode()` 当前是空桩。实现命令行视频测距：

```
python main.py --input-type video --input test.mp4 --pose poses.json --output output/
```

**修改**：打开视频 → 读首帧 → 加载姿态序列 → OpenCV 选点 → 逐帧 LK 跟踪测距 → CSV 输出。

---

## Phase C: 跟踪体验提升

### C1. 跟踪计算移出主线程 — 新建 `src/gui/tracking_worker.py`

当前 LK 光流 + 测距在 GUI 线程同步执行，多 tracker 时导致播放卡顿。

**修改**：创建 `TrackingWorker(QObject)` 在线程中处理 track + calculate + Kalman，通过信号回传结果。主线程只更新 view/chart。

### C2. 显示刷新对齐 — `src/gui/main_window.py`

跟踪每帧计算但显示每 3 帧刷新，视觉上标记跳跃。

**修改**：统一渲染节拍，跟踪标记叠加与图像刷新同频（可配参数，默认 10fps）。

---

## Phase D: 高级功能（远期）

### D1. 框选半自动跟踪

用户在目标上拉框 → 系统用 CSRT/KCF 跟踪边框 → 取边框底边中点作为测距输入点。适用于车辆、建筑等有轮廓目标。

### D2. YOLO 自动检测

接入轻量 YOLO 模型在视频帧上检测车辆/人员等地面目标 → 叠加检测框 → 用户点击框直接测距。需 GPU 可选、CPU 降级策略。

---

## 执行顺序

```
Phase A (1-2天): A1 → A2 → A3, A4, A5, A6, A7 (A3-A7 相互独立可并行)
Phase B (1-2天): A2 完成后 → B1, B2 (B1/B2 可并行)
Phase C (3-4天): A5 完成后 → C1 → C2
Phase D (2-3周): B1 完成后 → D1 → D2
```

---

## 涉及的关键文件

| 文件 | Phase | 改动性质 |
|------|-------|---------|
| `src/pose/pose_parser.py` | A1 | JSON 解包兼容 |
| `src/gui/main_window.py` | A2-A6, B1 | 核心编排逻辑 |
| `src/tracking/point_tracker.py` | A7 | 新增 try_recover() |
| `main.py` | B2 | CLI 视频模式实现 |
| `src/gui/tracking_worker.py` | C1 | **新建**，跟踪计算线程 |

---

## 验证方法

1. **A1**: 用 `data/json/1.json` 直接调 `PoseParser.from_json()`，验证 azimuth_angle=133.57 而非 0.0
2. **A3**: 播放视频 → 选点跟踪 → 拖动进度条跳转 → 确认跟踪不丢失
3. **A4**: 加载 60fps 视频 → 确认 dt≈0.0167 而非 0.033
4. **B1**: 打开视频+姿态 → 暂停 → 点击"暂停测距" → 点地面 → 结果表出现正确距离
5. **B2**: `python main.py --input-type video --input test.mp4 --pose poses.json` → 选点 → 输出 CSV
6. **Phase B 整体**: 用图片序列合成测试视频 + 手工姿态序列 → 端到端验证测距精度
