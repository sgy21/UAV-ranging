# 视频测距精度优化 — 实施计划

## Context

当前系统已完成"图片测距 + 视频测距基础链路"：视频帧 → LK 跟踪 → 卡尔曼滤波 → 距离折线图 → 多帧三角化校验。代码层面从单帧 DLT 升级到多帧 LS 平差 + Levenberg-Marquardt 精化（见 `docs/video_ranging_final.md`），但**仅在单帧粒度上做几何优化**，没有利用"视频模式独有的预处理管线"红利。

**核心观察**：系统已运行 OSD 自动提取 + RTS 时序平滑，每帧能拿到 **RTS 平滑后的精确姿态**。这是单帧图片测距所没有的强先验（米制、无需尺度恢复、无需深度学习），但当前架构只在"提供当前帧姿态"一个维度使用了它：

- 三角化层拿到的只是**当前帧像素 + 当前帧姿态**——没有把"前后帧共享同一相机轨迹"作为约束
- 卡尔曼层只过滤 1D 斜距，**目标世界坐标从未作为状态量**——每帧的像素观测相互独立，没有跨帧累积
- 角速率 `azimuth_rate/pitch_rate`、脱靶量 `x_offset/y_offset` 在 `DronePose` 字段中存在，**测距计算器从未读取**
- RTS 平滑模块丢弃了**协方差信息**，下游不知道"这帧角度信 0.1° 还是 1°"
- 跟踪器间相互独立，**5 个跟踪点没有共享任何信息**

本计划通过 5 个 Phase / 13 个具体改造任务，将视频测距从"逐帧独立测距 + 偶尔三角化"升级为"**连续 3D 目标状态估计 + 滑动窗口平差**"，预期在标准场景下把相对误差从 2-3% 降到 1-1.5%，在复杂场景（浅俯角、快速转向、平面假设失效）下把鲁棒性提升一个数量级。

**推荐路径**：先做 P0（4 任务，1 周）。P0.1（WorldPointEKF）是所有后续优化的地基。

---

## 核心原则

1. **不破坏现有可用功能** —— 任何 PR 都要保持 `pytest tests/ -v` 全绿，保持图片测距链路完全不变
2. **纯函数优先** —— 测距/三角化/平滑层保持无 Qt 依赖，便于单测
3. **每步有测试** —— 任何数学推导（雅可比、状态转移、协方差传播）必须配单元测试
4. **P0 是地基** —— P1.1/P1.4/P2.2/P2.5 全都依赖 P0.1 的"目标 3D 状态"抽象，必须先落地
5. **可逆性** —— 通过新文件优先于修改老文件的方式引入新能力，避免一次性大改

---

## 现状分析 — 8 个"浪费点"

| # | 已用 | 未用 | 损失精度估算 |
|---|---|---|---|
| 1 | 当前帧 R_gimbal | `x_offset/y_offset` 脱靶量 | 5-15%（偏离光轴时） |
| 2 | 当前帧 H_AGL | H_AGL 时间序列先验 | 1-3% |
| 3 | 单帧 R_world_camera | 相机在世界系下连续轨迹 | 三角化精度受限 |
| 4 | OSD 平滑后角度 | RTS 平滑的协方差 | 不确定度估计不可信 |
| 5 | 每帧像素观测 | LK 输出的亚像素协方差 | 滤波权重不准确 |
| 6 | 30 fps 视频流 | 跨帧"目标世界坐标时不变"约束 | 跟踪丢失后无外推 |
| 7 | 已知地面高程 | 目标"是否真在地面"软检测 | 平面假设失效无提示 |
| 8 | 跟踪器相互独立 | 多点共享相机状态 | 5 点同时跟踪时浪费信息 |

---

## Phase P0 — 地基重构 (Week 1)

### P0.1 WorldPointEKF — 3D 目标卡尔曼 ⭐ 关键路径

**目标**：把目标的世界坐标 `X=(X,Y,Z)` + 速度 `V=(Vx,Vy,Vz)` 作为 Kalman 状态量，每帧像素观测都参与 3D 重建。

**新增文件**：`src/tracking/world_point_ekf.py` (~250 行)

**状态量**：
```
state = [X, Y, Z, Vx, Vy, Vz]  (ENU 世界系, 6D)
P     = 6×6 协方差
F     = 6×6 恒速模型, dt 可配
H     = 2×6 像素观测雅可比 (随当前帧姿态变化)
R     = 2×2 像素观测噪声 (与 LK fb_err 联动)
```

**观测方程**：
```
h(x) = π(P(pose_k) · x_homog)
     = (P·[X,Y,Z,1] / P·[X,Y,Z,1] 第三分量) 取前两维
```

**雅可比**（`H = ∂h/∂x` 在 `x̂` 处线性化）：
```
H[0, 0:3] = (P[0,0:3] - u·P[2,0:3]) / z
H[0, 3:6] = 0     (速度不影响当前像素位置)
H[1, 0:3] = (P[1,0:3] - v·P[2,0:3]) / z
H[1, 3:6] = 0
```
`z = P[2,:]·[X,Y,Z,1]`

**关键 API**：
```python
class WorldPointEKF:
    def __init__(self, camera_params, initial_pixel, initial_pose, initial_uncertainty_xyz=20.0)
    def predict(self, dt) -> np.ndarray         # 返回状态
    def update(self, pixel_uv, pose, pixel_noise=None) -> dict  # 返回残差、新息
    def get_3d_position(self) -> np.ndarray
    def get_3d_covariance(self) -> np.ndarray
    def project(self, pose) -> tuple[float, float]  # 用于反向校验
```

**集成点**：
- `src/tracking/point_tracker.py` `PointTracker.__init__` 改为 `self._ekf = WorldPointEKF(...)`，替换 `self._kf`
- `PointTracker.apply_measurement` 改为 `self._ekf.update(pixel, pose, pixel_noise)`
- `PointTracker.history` 中 `slant_distance` 字段改为派生量 `np.linalg.norm(self._ekf.get_3d_position() - camera_center(pose))`

**验证**：
- `tests/test_world_point_ekf.py`：合成 3D 点 + 已知轨迹 → 用 10 帧像素观测重建 → 重建误差 < 0.5m
- 现有 `tests/test_distance_calculator.py` 全绿
- 现有 `tests/test_triangulator.py` 全绿
- 端到端：用一个已知 GPS 的 GCP 测试视频，距离误差 < 2%

**风险**：中。雅可比推导 + 数值稳定性需仔细测试。

---

### P0.2 `x_offset/y_offset` 脱靶量接入测距计算器

**现状**：`src/ranging/distance_calculator.py` `_world_ray` (L73-86) **完全不读** `pose.x_offset/y_offset`。`triangulator.py` 已读（L60-65），但**测距主路径漏了**。

**修改**：
- `DistanceCalculator.calculate_distance(pose, point)` 接受 `pose: DronePose`（而非 `ImagePose`）—— 接口需要扩展
- `_world_ray` 增加参数 `x_offset_px, y_offset_px`：
  ```python
  # 当前光轴方向 = R @ (0, 0, 1) + offset
  # offset_m = R @ [x_offset/fx, y_offset/fy, 0]^T
  # t (相机中心在 Z=0 平面投影) = (AGL - offset_m[2]) / (-world_vec[2])
  # 注意 offset 影响 AGL 等效值
  ```
- `calculate_distance` 返回值新增 `pose_offset_applied: bool`

**接口兼容性**：保留 `calculate_distance(pose: ImagePose, point)` 重载，新方法 `calculate_distance_with_offset(pose: DronePose, point)` 走完整逻辑。

**验证**：
- 单元测试：相同像素 + 偏移 0 vs 偏移 50px → 距离差符合解析公式
- 与 `triangulator._camera_center` 行为一致（共享同一计算逻辑）

**风险**：低。改动局部，逻辑清晰。

---

### P0.3 RTS 平滑输出协方差

**现状**：`src/pose/pose_smoother.py` `rts_smooth_1d` 返回 `x_s[:, 0]`，**丢了 `P_s`（平滑后协方差）**。

**修改**：
- `rts_smooth_1d` 内部已计算 `P_f`（前向协方差），**直接缓存 `P_s`（后向平滑协方差）**
- 新增 `rts_smooth_1d_with_cov()` 返回 `(x_s, P_s)`
- `smooth_pose_arrays` 同步改为 `smooth_pose_arrays_with_cov()`，返回 7 元组 + 7 协方差
- 旧 `smooth_pose_arrays` 保留为薄包装（向后兼容）

**验证**：
- `tests/test_pose_smoother.py` 增加：噪声信号 → 平滑后协方差 < 平滑前协方差
- 与 P0.1 集成：EKF 用 `σ²_pitch` 调整 R 矩阵

**风险**：低。纯 numpy 计算，已实现 P_f。

---

### P0.4 Kalman 噪声按姿态不确定度自适应

**现状**：`PointTracker.__init__` 硬编码 `process_noise=0.05, measurement_noise=1.0`（`point_tracker.py` L50-51）。

**修改**：
- `PointTracker.__init__` 新增参数 `pose_sigma: dict = None` (e.g. `{"az": 0.1, "pitch": 0.1, "roll": 0.1, "height": 1.5}`)
- `process_noise` 计算公式：
  ```python
  # 假设目标在距离 d 处的世界坐标抖动方差
  # 由姿态抖动投影: σ²_X ≈ (d · σ_pitch_rad)² + (d · σ_roll_rad)²
  # 因此 process_noise = (d · σ_pitch_rad)² + (d · σ_roll_rad)² + σ_height²
  ```
- `measurement_noise` 默认仍 1.0，但允许外部覆盖（与 P1.1 LK 残差联动）

**验证**：
- 浅俯角（pitch=5°）视频 vs 正常俯角（pitch=30°）视频，相同观测噪声下后者卡尔曼更稳
- 单元测试：构造 `pose_sigma={"pitch": 1.0}` 的退化输入，Kalman 不应发散

**风险**：低。

---

## Phase P1 — 跟踪与三角化融合 (Week 2-3)

### P1.1 EKF 残差反向校验 LK 输出

**目标**：把"像素观测"与"EKF 预测"做交叉验证。EKF 预测位置与 LK 输出差距大时，**说明 LK 可能跑偏**，改用预测辅助的 NCC。

**修改**：
- `PointTracker.track()` 注入：
  ```python
  # 1. EKF 预测当前帧目标世界坐标
  X_pred = self._ekf.predict(dt)
  # 2. 投影到当前帧得到预测像素
  u_pred, v_pred = self._ekf.project(current_pose)
  # 3. LK 输出 (u_lk, v_lk)
  # 4. 残差 r = ||(u_lk - u_pred, v_lk - v_pred)||
  # 5. 若 r > 20px → LK 跑偏, 改用 NCC 在 (u_pred, v_pred) ±30px 搜索
  # 6. 若 r < 5px → LK 一致, 信任 LK
  # 7. 更新 EKF: update(u_used, v_used, current_pose, pixel_noise=f(r))
  ```

**关键变化**：当前 `track()` 第 122-132 行的"LK 失败才 NCC"逻辑改为"LK 与 EKF 不一致才 NCC"。

**验证**：
- 合成视频：目标快速移动 + 突然出现相似纹理 → LK 原本会跑偏，新方法保持跟踪
- 单元测试：模拟 LK 输出偏 25px，应触发 NCC 搜索

**风险**：中。需要仔细处理"pose 缺失"时的退化。

---

### P1.2 运动补偿 NCC 搜索

**目标**：利用相邻帧姿态估计单应性 `H`，把上一帧模板 warp 到当前帧，**缩小 NCC 搜索窗**。

**修改**：
- `PointTracker._ncc_search` 接收参数 `search_hint: tuple[float, float] | None`
- 内部计算 `H = K · (R_curr · R_prev⁻¹) · K⁻¹`
- 用 H warp 上一帧模板得到"预测当前帧模板"
- 搜索窗 = 预测位置 ±15px（当前是 ±50px）

**验证**：
- 相机快速 yaw 时，跟踪质量评分 (quality) 提升
- 误匹配率下降（搜索窗小 = 错配概率低）

**风险**：低。

---

### P1.3 不确定度 UI 展示

**现状**：`DistanceCalculator._estimate_uncertainty` 返回 σ 分项但只写日志。

**修改**：
- `src/gui/results_panel.py`：结果表格增加 "σ_total (m)" 列
- `src/gui/tracking_worker.py`：把 `uncertainty_breakdown` 加入回传信号 `tracked_positions_ready` 的 payload
- 折线图上叠加"±1σ 误差带"（浅色阴影）

**验证**：
- 浅俯角视频：σ_total 应明显大于正常俯角
- 用户体验：能识别"±50m 误差"的不可信结果

**风险**：低。

---

### P1.4 滑动窗口 Bundle Adjustment ⭐ 关键路径

**目标**：用滑窗 + LM 优化每个窗口内的"目标 3D + 相机姿态扰动"。

**新增文件**：`src/ranging/bundle_adjustment.py` (~350 行)

**核心算法**：
```
滑窗大小 = 15 帧
滑窗步长 = 5 帧
优化变量 = 1 个目标 3D (3DOF) + N 个相机姿态扰动 (6·N DOF)
  相机姿态扰动 = Δξ ∈ se(3), 6D twist vector
  通过指数映射 exp(Δξ) 作用于 R_world_camera
固定 Gauge: 第 1 帧的 Δξ = 0 (gauge freedom 消除)
```

**代价函数**：
```
min Σ_i ||π(P(R_i · exp(Δξ_i), t_i) · X) - (u_i, v_i)||²_Σ_pixel
     + Σ_i ||Δξ_i||²_Σ_pose_prior     # 姿态扰动先验
     + ||X - X_prior||²_Σ_X_prior      # 目标位置先验（来自边缘化）
```

**稀疏结构**：
- `J = [J_target  J_pose]`, J_target 是常数块（每帧相同），J_pose 是对角块
- 用 `scipy.sparse.block_diag` 组装 Hessian
- `cholesky` 求解（数值稳定）

**边缘化**：
- 窗口滑出时，把旧帧信息用 Schur complement 折叠到剩余状态的先验项
- 保留 **3D 目标位置先验** + **当前首帧相机姿态先验**

**集成点**：
- `src/ranging/triangulator.py` `solve()` 改为 `solve_ba()`，内部用 `BundleAdjustment` 类
- `src/gui/tracking_worker.py` `_tracking_frames` 触发逻辑改为"窗口满 → BA → 重置窗口"
- 保留 `MultiViewTriangulator.solve()` 作为轻量级 fallback（小窗口 / 实时预览）

**验证**：
- 合成数据：已知 3D 点 + 已知相机轨迹 → 10 帧 BA 后重建误差 < 0.3m
- 真实数据：与 `MultiViewTriangulator.solve()` 对比，BA 结果精度更高（重投影误差更低）
- `pytest tests/test_triangulator.py` 全绿
- 性能：15 帧窗口 BA < 50ms（单帧预算允许）

**风险**：中高。稀疏 BA 数值稳定性是公认的工程难点，需要充分测试。

---

## Phase P2 — 高级特性 (Week 4+, 按需)

### P2.1 角速率外推替代线性插值

**现状**：`PoseSequence.interpolate_at` 线性插值（`pose_parser.py` L60-75），未读 `azimuth_rate/pitch_rate`。

**修改**：
- 新增 `interpolate_with_rate()`：用 `α(k) ≈ α(k-1) + α_rate · Δt` 外推
- 与线性插值对比验证：相机 yaw 5°/s 时误差从 0.3° → 0.05°

**风险**：低。

### P2.2 目标高度软约束（树梢/屋顶检测）

**修改**：
- `WorldPointEKF` 状态量加 `Vz` 软约束：`Q[Z, Z] = σ_Z² = 0.25` (m²)
- 残差监控：观测新息大 + 状态 `Ẑ` 偏移 → 提示"目标可能不在地面"
- 在折线图上用特殊标记标注异常帧

**风险**：中。需要小心避免"目标真在空中"和"测量噪声"的混淆。

### P2.3 多跟踪点共享约束

**修改**：
- 5 个目标构建联合状态 `[X1, X2, X3, X4, X5, V_cam]`
- 共享相机轨迹先验（5 个点 → 同 1 个相机轨迹约束）
- 1 个点提供 GCP → 反解外参偏差（自动 P2.5）

**风险**：高。状态空间 5×6 + 6 = 36 维，BA 求解复杂度上升。

### P2.4 DEM 集成（消除平面假设）

**修改**：
- 引入 SRTM 30m DEM 缓存（`elevation`/`srtm.py`）
- `WorldPointEKF` 观测噪声 `R` 与"目标周围地形起伏"挂钩
- 估计的 `Z` 与 DEM 高度差 > 5m → 提示"目标高出地形 X 米"

**风险**：中。依赖外部 DEM 库，国内访问需代理。

### P2.5 在线外参标定

**修改**：
- 用户右键某行 → "设为地面参考点" → 输入 GPS
- 求解 `ΔR = R_x(Δpitch) · R_y(Δroll) · R_z(Δyaw)`：
  ```
  min ||π(P(R_ext · ΔR, K) · X_GCP) - (u, v)||²
  ```
- `ΔR` 应用到当前 video worker 所有后续帧

**风险**：低（外参是 3 参数优化）。但依赖 P0.1 的目标 3D 估计。

---

## 实施顺序

```
Week 1 (P0 地基):
  ┌─ P0.2 x_offset ────┐
  ├─ P0.3 RTS cov ─────┤  并行, 各 0.5 天
  ├─ P0.4 KF 自适应 ───┤
  └─ P0.1 WorldPointEKF ┘  独立, 2 天, 关键路径

Week 2-3 (P1 融合):
  ├─ P1.3 不确定度 UI  ─── 0.5 天 (最早做, 立即可见收益)
  ├─ P1.1 EKF 反向校验 ─── 1 天   (依赖 P0.1)
  ├─ P1.2 运动补偿 NCC ── 1 天
  └─ P1.4 滑窗 BA ─────── 3 天   (依赖 P0.1 + P0.3, 关键路径)

Week 4+ (P2 按需):
  ├─ P2.1 角速率外推 ──── 0.5 天
  ├─ P2.2 目标高度软约束 ── 1.5 天 (依赖 P0.1)
  ├─ P2.3 多点共享 ────── 3 天  (依赖 P1.4)
  ├─ P2.4 DEM 集成 ────── 2 天  (依赖 P2.2)
  └─ P2.5 在线外参 ────── 1 天  (依赖 P0.1)
```

---

## 涉及文件

| 文件 | Phase | 改动 |
|------|-------|------|
| `src/tracking/world_point_ekf.py` | P0.1 | **新建** |
| `src/tracking/point_tracker.py` | P0.1, P0.4, P1.1, P1.2 | 内部 Kalman → EKF; 集成 EKF 残差校验; 运动补偿 NCC |
| `src/ranging/distance_calculator.py` | P0.2 | 读取 `x_offset/y_offset`; 新增 `DronePose` 重载 |
| `src/pose/pose_smoother.py` | P0.3 | `rts_smooth_1d` 返回协方差 |
| `src/ranging/bundle_adjustment.py` | P1.4 | **新建** 滑窗 BA |
| `src/ranging/triangulator.py` | P1.4 | `solve()` 改用 BA 求解器 |
| `src/gui/tracking_worker.py` | P1.3, P1.4 | 回传 uncertainty; 触发 BA |
| `src/gui/results_panel.py` | P1.3 | 显示 σ_total |
| `src/pose/pose_parser.py` | P2.1 | 角速率外推插值 |
| `src/core/tracking_service.py` | P2.3 | 多点联合 BA 入口 |
| `src/ranging/ba_with_dem.py` | P2.4 | **新建** BA + DEM 集成 |
| `tests/test_world_point_ekf.py` | P0.1 | **新建** |
| `tests/test_bundle_adjustment.py` | P1.4 | **新建** |
| `tests/test_pose_smoother.py` | P0.3 | 扩展 |
| `tests/test_distance_calculator.py` | P0.2 | 扩展 |

---

## 验证方法

### 单元测试 (每个 Phase 必跑)

```bash
pytest tests/ -v --tb=short
```

| Phase | 关键测试 |
|-------|----------|
| P0.1 | `test_world_point_ekf.py`: 合成轨迹重建误差 < 0.5m |
| P0.2 | `test_distance_calculator.py`: offset=0 vs offset=50px 距离差符合公式 |
| P0.3 | `test_pose_smoother.py`: 平滑后协方差 < 平滑前协方差 |
| P0.4 | `test_point_tracker.py`: 浅俯角不滤波发散 |
| P1.1 | `test_point_tracker.py`: 模拟 LK 偏离 25px 触发 NCC |
| P1.2 | `test_point_tracker.py`: yaw 30°/s 跟踪质量 > 0.6 |
| P1.3 | GUI 手动验证 |
| P1.4 | `test_bundle_adjustment.py`: 合成 15 帧 BA 重建误差 < 0.3m, 求解 < 50ms |

### 集成测试 (Phase 完成后)

1. **P0 完成时**：用 `data/json/1.json` 对应的图片 + 合成姿态序列 → 端到端距离误差 < 2m
2. **P1 完成时**：合成测试视频（已知 3D 点 + 已知相机轨迹 + 已知姿态序列）→ 全流程输出距离序列 → 与真值对比均方误差 < 1m
3. **P2 完成时**：真实飞行视频（有 GPS 真值）→ 对比报告

### 性能基准

| 阶段 | 关键指标 | 目标 |
|------|----------|------|
| P0.1 | EKF 单帧推理 | < 2ms |
| P1.1 | track() 整体 | < 5ms |
| P1.4 | 15 帧滑窗 BA | < 50ms |
| 整体 | 30 fps 视频不丢帧 | 关键 |

---

## 预期收益

| 阶段 | 现状 | 优化后 | 提升 |
|------|------|--------|------|
| 单帧地平面法（基础） | 1-5% 相对误差 | 不变 | — |
| + P0 系列 | — | 浅俯角不滤波发散 | 鲁棒性 ↑ |
| + P1.1/P1.2 跟踪融合 | 质量评分 ~0.5 | 质量评分 ~0.75+ | 跟踪失败率 ↓ 30-50% |
| + P1.4 滑窗 BA | 三角化 2-3% | 1-1.5% | **精度提升 30-50%** |
| + P2.2 目标高度软约束 | 平面假设失效 5-15% | 1-3% | 复杂地形大幅受益 |
| + P2.5 在线外参 | 系统偏差 1°→13m@150m | 0.1°→1.3m | 系统误差 ↓ 10× |

**端到端目标**（P0+P1 完成后）：
- 正常场景：相对误差 < 1.5%
- 浅俯角（pitch<15°）：仍能给出可信结果（不再是 5% 误差）
- 平面假设失效：能识别并告警，而非沉默地给错答案

---

## 不建议做的事

| 想法 | 不建议原因 |
|------|------------|
| 引入深度学习 MDE 模型 | `monocular_ranging_survey.md` §8.3 已论证：输出全图相对深度、需 GPU、需尺度恢复，对交互选点场景无收益 |
| 引入 ORB-SLAM3 / VINS-Mono | SLAM 解决定位（相机在哪），不解决测距（目标在哪），对"用户点哪里"无帮助 |
| 用 Transformer/ViT 重写跟踪 | LK+NCC 在 30 fps 视频上 ~3ms，无性能瓶颈值得引入重模型 |
| Marigold / 扩散模型深度估计 | 比 MiDaS 慢 10×，精度提升不抵成本 |
| 全局一次性 BA（非滑窗） | 视频是流式，滑窗 + 边缘化已足够；全 BA 数值不稳、内存爆炸 |
| 改动图片测距链路 | 图片测距已稳定可用，**任何本计划的 PR 不得影响 `pytest tests/test_distance_calculator.py`** |

---

## 立即开始 — P0 启动检查清单

开始 P0 之前需要确认：
- [ ] 当前 `pytest tests/ -v` 全部通过
- [ ] 现有 GUI 可正常打开视频 + 跟踪 + 显示曲线
- [ ] 已选定测试视频（建议用 `data/json/1.json` 对应的真实飞行视频）
- [ ] 已记录 baseline 距离误差（用 GCP 已知点对比）

P0 完成后回归检查：
- [ ] `pytest tests/ -v` 全部通过（含新增的 `test_world_point_ekf.py`）
- [ ] 同一测试视频，跟踪距离序列与 P0 前一致（误差 < 5%）
- [ ] 卡尔曼滤波后序列方差 ≤ 滤波前方差
- [ ] 浅俯角测试视频不出现滤波发散

---

**当前推荐：批准 P0 全套 4 任务，按 P0.1 → P0.2/P0.3/P0.4 并行的顺序启动。** P0 是后续所有工作的地基，单独交付就能立竿见影。
