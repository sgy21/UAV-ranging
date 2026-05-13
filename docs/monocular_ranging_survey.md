# 单目视觉测距技术调研

## 1. 概述

本文档调研当前单目视觉测距/深度估计的主流技术路线，评估各方法在无人机选点测距场景下的适用性。场景特征：无人机 50~500m 高度、单目下视相机、已知姿态（IMU）和高度（气压计）、平坦地面、用户交互式选点。

---

## 2. 技术路线分类

```
单目测距技术
├── 2.1 几何方法（基于传感器融合）
│   ├── 射线-地平面求交（我们当前的方法）
│   ├── 多帧三角化 / DLT
│   ├── 已知尺寸目标法 (PnP)
│   └── 地面单应性约束 (Ground-VIO类)
│
├── 2.2 深度学习深度估计 (MDE)
│   ├── 相对深度：Depth Anything v2、MiDaS、Marigold
│   ├── 度量深度：Metric3D v2、ZoeDepth
│   ├── 自监督：MonoDepth2、SC-DepthV2
│   └── UAV专用：TanDepth、RMTDepth
│
├── 2.3 SfM / SLAM
│   ├── 稀疏：ORB-SLAM3、VINS-Mono
│   ├── 稠密+SLAM：DroidSLAM、CodeMapping
│   └── 离线：COLMAP
│
└── 2.4 混合方法
    ├── MDE + SLAM尺度恢复
    ├── MDE + DEM尺度恢复 (TanDepth)
    └── 几何方法 + MDE校验
```

---

## 3. 几何方法

### 3.1 射线-地平面求交（我们当前的方法）

**原理**：像素 → 畸变校正 → 相机射线 → 世界射线 → 地平面交点 → 距离。

**代表文献**：
- LOS-based one-shot geolocation（无人机目标定位标准方法）
- Ground-VIO (2023)：在线标定相机-地面几何参数，地平面约束提升 VIO 精度

**精度**：
- 近距离（< 1km）：相对误差 1~5%，主要受姿态测量精度影响
- 1° 姿态误差在 150m 高度约产生 13m 水平位置偏差
- 论文 Improving Target Geolocation (2024)：对 50km 远目标，单帧 LOS 方法误差很大，多帧方法可提升 60%

**优点**：
- 实现简单，计算量极小（< 1ms）
- 无需 GPU，无需训练数据
- 直接输出度量距离（非相对值）
- 充分利用已有传感器数据（IMU + 气压计）

**局限**：
- 平坦地面假设（不平坦地形引入系统误差）
- 远距离时姿态误差放大显著
- 单帧无冗余校验

**我们的定位**：属于此方法的工程实现，且做了以下增强：
- 相机-机体坐标系对齐（R_x(-120°) 外参）
- 高度误差传播到不确定度估算
- 畸变校正（5参数模型）

### 3.2 多帧三角化 / DLT

**原理**：同一目标在多帧中被观测，利用相机位移形成基线，DLT 或中点法三角化恢复 3D 坐标。

**代表文献**：
- Monocular-Vision-Based Moving Target Geolocation (2023)：2/4/6 帧联合最小二乘，比单帧提升 30-60%
- 特征匹配 + 多帧观测 → 抗姿态误差能力显著增强

**精度**：
- 基线 10m、目标 500m（基线比 2%）→ 三角化可行
- 帧数从 2→4→6，误差单调递减，6 帧后趋于饱和
- 比单帧 LOS 方法提升约 60%（远距离场景）

**优点**：
- 不依赖地面假设
- 帧数越多精度越高
- 可校验单帧地平面法的系统偏差

**局限**：
- 需要可靠的帧间特征跟踪
- 纯旋转或悬停时基线为零，退化
- 运动目标导致三角化失败

**我们的计划**：作为视频模式下地平面法的条件校验器（基线 ≥ 10m 时触发）。

### 3.3 已知尺寸目标法 (PnP)

**原理**：已知目标物理尺寸（如汽车 4.5m、门 2m），检测目标在图像中的像素尺寸，利用相似三角形估算距离。

**代表文献**：
- 基于 YOLO + 类别先验尺寸的距离估算
- Gate detection + attitude fusion for drone racing (2018)

**精度**：依赖检测框精度和目标尺寸先验，误差通常 10-30%。

**优点**：无需姿态数据，纯视觉。**局限**：需要已知目标尺寸，检测框不准时误差大。

**适用性**：不适用于通用选点场景（用户可点任意目标）。

---

## 4. 深度学习深度估计

### 4.1 相对深度估计

| 模型 | 参数量 | 推理速度 | 精度 (KITTI AbsRel) | 零样本泛化 |
|------|:--:|:--:|:--:|:--:|
| MiDaS v3.1 BEiT-L | 345M | 20ms (V100) | 0.127 | 强 |
| Depth Anything v1 ViT-L | 335M | 20ms (V100) | 0.076 | 很强 |
| Depth Anything v2 ViT-S | 25M | 3ms (RTX4090) | — | 很强 |
| Depth Anything v2 ViT-L | 335M | 12ms (RTX4090) | — | 最强 |
| Marigold (扩散模型) | — | 比 DA 慢 10× | — | 细节最强 |

**关键发现**：
- Depth Anything v2 是当前 SOTA 基础模型，但输出的是**相对深度**（up-to-scale），不包含度量信息
- MoNA Bench（2024，UAV 专用评测）表明 MiDaS 在 UAV 场景表现很差：近距障碍物 ARE 达 55-125%，深度图呈不合理的 "V" 形结构
- SC-DepthV2 在 MoNA Bench 上表现最优：GPU 占用 32-34%，近距 ARE 2.5%
- 在 Jetson Nano 嵌入端：MiDaS-Small FP16 推理 56ms，Depth Anything v2-Small FP16 60ms
- RMTDepth (2025)：针对倾斜 UAV 视频的自监督方法，在城市 UAV 数据集上超过 7 种 SOTA 方法

**核心问题**：所有这些模型输出的是像素级深度图（整张图的每个像素一个深度值），而非"用户点哪里就测哪里"。此外，结果为相对深度，需要尺度恢复才能得到米制距离。

### 4.2 度量深度估计

| 模型 | 方法 | 特点 |
|------|------|------|
| ZoeDepth | ViT + 度量头 | 零样本度量深度，NYU/KITTI 微调 |
| Metric3D v2 | 1600 万标注图像训练 | 当前度量精度最高 |
| ZeroDepth | 变分推断 | 尺度感知，适合 UAV |

**局限**：仍需要 GPU，且域迁移到无人机高空视角时精度下降。未在 100m+ 距离上充分验证。

### 4.3 尺度恢复方法

任何相对深度模型 → 度量深度的关键难题。主流方法：

| 方法 | 实现 | 精度 |
|------|------|------|
| 地面真值点对齐 | 最少 1 个已知距离点 | 取决于参考点精度 |
| 高度归一化 | 用已知飞行高度缩放 | MoNA Bench 使用，效果一般 |
| DEM 投影 | TanDepth (2024)：GDEM 投影到相机视图 | UAV 专用，效果好 |
| SLAM 稀疏点 | 用 ORB-SLAM 稀疏深度校准 MDE | Habib et al. 2024 |

**TanDepth 的启示**：利用全球 DEM 数据（如 SRTM 30m）投影到相机视图，提取地面点与估计深度图对齐，恢复度量尺度。适合我们的场景——如果我们未来需要处理不平坦地形。

---

## 5. SfM / SLAM 方法

| 系统 | 类型 | 实时性 | 度量 | 适用性 |
|------|------|:--:|:--:|------|
| ORB-SLAM3 | 稀疏 SLAM | ✓ | ✓ (VI模式) | 定位优秀，但不适合"点测距" |
| VINS-Mono | VIO | ✓ | ✓ | 尺度可观测，需要足够激励 |
| COLMAP | 离线 SfM | ✗ | ✓ (有参考) | 精度高，可做真值生成 |
| DROID-SLAM | 深度学习 SLAM | ~ | ✗ | 需要 GPU |
| Habib et al. 2024 | MDE + SLAM 稠密建图 | ✓ 嵌入端 | ✓ | 松耦合，UAV 专用 |

**关键发现**：
- SLAM 系统擅长定位（相机在哪），不适合交互式选点测距（目标在哪）
- 稀疏 SLAM 的特征点未必在用户关心的目标上
- 但 SLAM 的稀疏深度点可作为 MDE 尺度恢复的参考

---

## 6. 各类方法的精度对比

| 方法 | 典型精度 | 距离范围 | GPU需求 | 交互选点 |
|------|:--:|:--:|:--:|:--:|
| 射线-地平面（我们）| 1-5% 相对误差 | 50m-5km | 无 | ✓ 原生支持 |
| 多帧三角化 | 0.5-3% | 50m-2km | 无 | ✓ 需跟踪 |
| 深度学习 MDE | 10-30% AbsRel | 0-50m（验证范围）| 需要 | ✗ 输出全图深度 |
| ORB-SLAM3 | ~1% 轨迹误差 | — | 无 | ✗ 定位非测距 |
| 已知尺寸 PnP | 10-30% | 0-50m | 无 | ✗ 需已知目标 |

---

## 7. 我们的方法在技术图谱中的位置

```
                         度量输出
                           │
          ┌────────────────┼────────────────┐
          │                │                │
      几何方法          混合方法         深度学习方法
    (无GPU, 直接度量)  (DL+MDE+传感器)  (需GPU, 相对深度)
          │                │                │
    ┌─────┴─────┐    ┌────┴────┐      ┌────┴────┐
    │           │    │         │      │         │
 射线-地平面  多帧   MDE+    MDE+   Depth    Metric3D
 (我们当前)  三角化  SLAM    DEM   Anything   v2
              (我们     尺度恢复 尺度恢复
              计划)
```

**我们的方法属于左下象限——几何方法中的射线-地平面求交**。这是无人机目标定位的经典方法，大量文献验证了其有效性。

### 我们的方法在文献中的定位

1. **LOS-based one-shot geolocation**：标准 UAV 目标定位方法，带 GPS/IMU 的单目相机 → 图像坐标 + 姿态 → 地平面交点。多个论文将此作为 baseline 对比。

2. **与深度学习方法的本质区别**：
   - 深度学习：输出全图像素级相对深度 → 需要尺度恢复 → 需要 GPU → 不适用交互选点场景
   - 我们：输入用户选点 + 传感器数据 → 输出精确度量距离 → 轻量无 GPU → 天然适配交互场景

3. **被文献验证的改进方向**：
   - 多帧观测：从 1 帧到 4 帧，精度提升 30-60%（多篇论文一致结论）
   - 多帧 + 最小二乘：比 EKF 滤波更准确地处理姿态误差
   - DEM 集成：消除平坦地面假设

---

## 8. 结论与建议

### 8.1 我们的技术路线是正确的

射线-地平面求交 + 姿态/高度传感器融合是无人机单目测距的**标准工程方法**。在当前场景（50-500m 高度、平坦地面、交互选点）下，它比深度学习方法更适合，因为：
- 直接度量，无需尺度恢复
- 无需 GPU
- 精度可控（1-5%，主要由姿态传感器精度决定）
- 交互选点是原生操作模式

### 8.2 文献验证的改进优先级

| 优先级 | 改进方向 | 文献支撑 | 预期提升 |
|:--:|------|------|:--:|
| P0 | 多帧三角化校验（已在方案中） | 多篇论文：2-6 帧提升 30-60% | 系统偏差检测 |
| P1 | 卡尔曼滤波时序平滑（已在方案中） | EKF-based geolocation 提升 ~50% | 降低随机噪声 |
| P1 | 多帧联合最小二乘 | 比单帧 LOS 提升 60%（远距） | 精度显著提升 |
| P2 | DEM 集成（TanDepth 思路） | SRTM/GDEM → 替代平面假设 | 处理不平坦地形 |
| P2 | 在线相机-地面参数标定 | Ground-VIO 思路 | 减少外参标定依赖 |

### 8.3 不建议引入的

- **深度学习方法作为主路径**：输出模式不匹配（全图 vs 选点）、需要尺度恢复、需要 GPU
- **纯 SLAM 方法**：解决定位问题，不是测距问题
- **扩散模型（Marigold）**：精度最高但速度慢 10×，不适合交互场景

---

## 9. 参考文献

1. Yang et al., "Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data", CVPR 2024
2. Yang et al., "Depth Anything V2", arXiv 2024
3. Ranftl et al., "Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-Shot Cross-Dataset Transfer" (MiDaS), TPAMI 2022
4. Habib et al., "Real-time Dense UAV Mapping by Leveraging Monocular Depth Prediction with Monocular-Inertial SLAM", 2024
5. "MoNA Bench: A Benchmark for Monocular Depth Estimation in Navigation of Autonomous UAS", Drones 2024
6. "TanDepth: Leveraging Global DEMs for Metric Monocular Depth Estimation in UAVs", IEEE JSTARS 2025
7. "Edge-Aware Monocular Depth Estimation for UAVs: Deployment of MiDaS-Small and DepthAnythingV2 on NVIDIA Jetson Nano", 2026
8. "RMTDepth: Retentive Vision Transformer for Self-Supervised MDE from Oblique UAV Videos", Remote Sensing 2025
9. "Ground-VIO: Monocular Visual-Inertial Odometry with Online Calibration of Camera-Ground Geometric Parameters", arXiv 2023
10. "Monocular-Vision-Based Moving Target Geolocation Using UAV", Drones 2023
11. "Improving Target Geolocation Accuracy with Multi-View Aerial Images in Long-Range Oblique Photography", Drones 2024
12. "Range-Visual-Inertial Odometry with Coarse-to-Fine Image Registration Fusion for UAV Localization", Drones 2023
13. "Structure-Invariant Range-Visual-Inertial Odometry" (NASA JPL xVIO), IROS 2024
14. Campos et al., "ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map SLAM", T-RO 2021
