"""OSD 文字自动提取 — RapidOCR (ONNX Runtime GPU) 识别 DYT 地面站视频叠加文字

主管线：底部状态栏（不透明深色背景）→ OTSU 二值化 → OCR
备用管线：左上角 E/N/H（半透明叠加）→ R 通道反转 + CLAHE → OCR（保留，未接入主流程）

底部 Row2 右侧的纬度/经度/高度数值**已知错误**，绝对不使用。
"""

import os
import re
import logging
import numpy as np
import cv2
from pathlib import Path
from typing import Optional
from PySide6.QtCore import QObject, Signal, Slot

from src.pose.pose_model import DronePose
from src.utils.logger import get_logger, log_event

logger = get_logger(__name__)

# 确保 ONNX Runtime GPU 能找到 CUDA/cuDNN DLL
# 三层覆盖: 1) pip 装的 nvidia-*-cu12 包; 2) 系统 CUDA Toolkit 12.x
# 注意: 仅 os.add_dll_directory 在某些 Windows 进程模型下不生效 (onnxruntime 内部用
# 标准 LoadLibrary, 只看 PATH/cwd), 所以同时也把这些 bin 加到 PATH 前面。
# 另: cuDNN 9 graph runtime 与已初始化的 CUDA 上下文 (如 PyTorch 留下的) 冲突,
# 报 cudaErrorStreamCaptureUnsupported。必须 ORT_DISABLE_CUDA_GRAPH=1 关掉 graph capture。
os.environ.setdefault("ORT_DISABLE_CUDA_GRAPH", "1")
os.environ.setdefault("ONNXRUNTIME_DISABLE_AOT", "0")
_NVIDIA_PIP = Path(r'C:\Users\27695\Desktop\66\venv\Lib\site-packages\nvidia')
_CUDA_SYS = Path(r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA')
_extra_paths: list[str] = []
for _d in [
    _NVIDIA_PIP / "cudnn" / "bin",
    _NVIDIA_PIP / "cublas" / "bin",
    _NVIDIA_PIP / "cuda_runtime" / "bin",
    _NVIDIA_PIP / "cuda_nvrtc" / "bin",
    _NVIDIA_PIP / "cufft" / "bin",
    _NVIDIA_PIP / "curand" / "bin",
    _NVIDIA_PIP / "cusolver" / "bin",
    _NVIDIA_PIP / "cusparse" / "bin",
    _NVIDIA_PIP / "nvjitlink" / "bin",
]:
    if _d.is_dir():
        _extra_paths.append(str(_d))
        try:
            os.add_dll_directory(str(_d))
        except (OSError, AttributeError):
            pass

if _CUDA_SYS.is_dir():
    for _v in sorted([p for p in _CUDA_SYS.iterdir() if p.is_dir()], reverse=True):
        _bindir = _v / "bin"
        if _bindir.is_dir():
            _extra_paths.append(str(_bindir))
            try:
                os.add_dll_directory(str(_bindir))
            except (OSError, AttributeError):
                pass

if _extra_paths:
    # 前置插入 PATH (DLL 搜索优先级最高)
    new_path = ";".join(_extra_paths) + ";" + os.environ.get("PATH", "")
    os.environ["PATH"] = new_path


class OSDExtractor:
    """从 DYT 地面站录屏视频帧中提取 OSD 姿态数据。

    底部状态栏 3 行布局（1920×1080 基准）：
      Row1 (y≈87-90%): 方位角度 | … | 变焦倍数 | …
      Row2 (y≈90-93%): 俯仰角度 | … | 激光测距 | …
      Row3 (y≈93-95.5%): 横滚角度 | …

    左上角半透明叠加（cols≈5-250, rows≈130-215）：
      E: <longitude> / N: <latitude> / H: <height>
    """

    def __init__(self, frame_width: int = 1920, frame_height: int = 1080):
        self._fw = frame_width
        self._fh = frame_height
        self._ocr = None

    def _get_ocr(self):
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR
            self._ocr = RapidOCR()
        return self._ocr

    # ── ROI 计算 ────────────────────────────────────────────

    def _roi(self, x1_pct: float, y1_pct: float,
             x2_pct: float, y2_pct: float) -> tuple[int, int, int, int]:
        return (
            int(self._fw * x1_pct / 100),
            int(self._fh * y1_pct / 100),
            int(self._fw * x2_pct / 100),
            int(self._fh * y2_pct / 100),
        )

    # ── 预处理：底部状态栏（不透明深色背景 → OTSU） ──────────

    def _preprocess_bottom_bar(self, roi: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        edge_mean = np.mean(binary[:4, :])
        if edge_mean < 128:
            binary = cv2.bitwise_not(binary)

        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    # ── 预处理：左上角半透明叠加 → R 通道反转 + CLAHE ────────

    def _preprocess_top_left(self, roi: np.ndarray) -> np.ndarray:
        """R 通道反转 + CLAHE — 针对半透明白字在深色半透明背景上的场景。"""
        r_inv = 255 - roi[:, :, 2]
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(6, 6))
        enhanced = clahe.apply(r_inv)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    # ── OCR 文本提取 ────────────────────────────────────────

    def _ocr_texts(self, img: np.ndarray) -> list[tuple[str, float]]:
        """对预处理后的图像运行 RapidOCR，返回 [(text, score), ...]"""
        ocr = self._get_ocr()
        result, _elapse = ocr(img)

        if not result:
            return []

        return [(text.strip(), float(score)) for _box, text, score in result
                if score >= 0.35 and text.strip()]

    def _extract_number(self, texts: list[tuple[str, float]]) -> Optional[float]:
        """从 OCR 文本列表中提取数值（取最后一个匹配的数值）"""
        full = ' '.join(t for t, _ in texts)
        numbers = re.findall(r'([+-]?\d+\.?\d*)', full)
        return float(numbers[-1]) if numbers else None

    # ── 左上角 GPS/高度提取 ─────────────────────────────────

    def _extract_top_left_values(self, frame: np.ndarray) -> dict:
        """从左上角半透明 OSD 区域提取 E/N/H 数值。

        返回 {"longitude": float|None, "latitude": float|None, "height": float|None}
        使用数值范围启发式分类（不依赖 OCR 标签，因中英文模型可能混淆 E/N/H 标签）。
        A6: ROI 改为相对帧尺寸的百分比, 适配 4K/任意分辨率。
        """
        h, w = frame.shape[:2]
        x1, y1 = int(w * 0.003), int(h * 0.120)
        x2, y2 = int(w * 0.130), int(h * 0.199)
        roi = frame[y1:y2, x1:x2]
        proc = self._preprocess_top_left(roi)
        texts = self._ocr_texts(proc)

        result = {"longitude": None, "latitude": None, "height": None}

        for text, score in texts:
            numbers = re.findall(r'([+-]?\d+\.?\d+)', text)
            if not numbers:
                continue
            val = float(numbers[0])

            # 数值范围启发式分类（中国区域）：
            #   经度 73°E ~ 135°E / 纬度 18°N ~ 54°N / 高度 100m ~ 5000m
            if 73 <= val <= 135:
                result["longitude"] = val
            elif 18 <= val <= 54:
                result["latitude"] = val
            elif 100 <= val <= 5000:
                result["height"] = val

        return result

    # ── P0.1 位置锚定 ENH 提取 ────────────────────────────────

    def _ocr_texts_with_box(self, img: np.ndarray) -> list[tuple[str, float, float]]:
        """返回 [(text, score, cy)], cy 是文本框中心 Y 坐标（用于按行分组）。"""
        ocr = self._get_ocr()
        result, _elapse = ocr(img)
        if not result:
            return []
        out = []
        for box, text, score in result:
            if score < 0.35:
                continue
            text = text.strip()
            if not text:
                continue
            cy = sum(p[1] for p in box) / 4.0
            out.append((text, float(score), cy))
        return out

    def _cluster_by_row(self, items: list[tuple[str, float, float]],
                        row_tol_px: int = 8) -> list[list[tuple[str, float, float]]]:
        """按 Y 坐标聚类成行（同一行文本 cy 差 < row_tol_px）。"""
        if not items:
            return []
        sorted_items = sorted(items, key=lambda x: x[2])
        rows: list[list] = []
        current: list = [sorted_items[0]]
        for it in sorted_items[1:]:
            if abs(it[2] - current[-1][2]) <= row_tol_px:
                current.append(it)
            else:
                rows.append(current)
                current = [it]
        rows.append(current)
        return rows

    def _first_number_in_row(self, row: list[tuple[str, float, float]]) -> float | None:
        """从一行 OCR 文本中取第一个有效浮点数。"""
        for text, _, _ in row:
            nums = re.findall(r'[+-]?\d+\.\d+|[+-]?\d+', text)
            if nums:
                try:
                    return float(nums[0])
                except ValueError:
                    continue
        return None

    def extract_top_left_anchored(self, frame: np.ndarray) -> dict:
        """P0.1 位置锚定 ENH 提取。

        假设 DYT OSD 布局固定（从顶到底）:
          Row 1: VL-MAG ... (忽略)
          Row 2: E <lat_value>  → 经度 (DYT 标签是 E, 实际是 longitude, 见下面说明)
          Row 3: N <lon_value>  → 纬度
          Row 4: H <alt_value>  → 海拔

        DYT 地面站使用 E/N/H 指代 WGS84 经纬高, 但与地图学标准约定相反:
          OSD "E" = Longitude (经度)
          OSD "N" = Latitude (纬度)
          OSD "H" = Altitude (海拔)
        本函数按位置绑定语义, 不依赖 OCR 正确读出字母标签。

        Returns:
            {longitude, latitude, height, _confidence}
        """
        h, w = frame.shape[:2]
        x1, y1 = int(w * 0.003), int(h * 0.120)
        x2, y2 = int(w * 0.130), int(h * 0.199)
        roi = frame[y1:y2, x1:x2]
        proc = self._preprocess_top_left(roi)
        items = self._ocr_texts_with_box(proc)
        rows = self._cluster_by_row(items)

        result: dict = {"longitude": None, "latitude": None,
                        "height": None, "_confidence": 0.0}

        # 跳过 Row 1 (VL-MAG 等), 取 Row 2/3/4 → lat/lon/h
        # DYT 地面站标签: E = latitude, N = longitude, H = altitude
        if len(rows) >= 4:
            result["latitude"] = self._first_number_in_row(rows[1])   # OSD "E" (实际是纬度)
            result["longitude"] = self._first_number_in_row(rows[2])  # OSD "N" (实际是经度)
            result["height"] = self._first_number_in_row(rows[3])     # OSD "H" (海拔)
            # 范围宽松验证 (避免中国专属启发式; 仅排除明显错误)
            def ok(v, lo, hi): return v is not None and -1000 <= v <= 100000
            n_ok = sum(1 for v in (result["longitude"], result["latitude"], result["height"])
                       if ok(v, 0, 10000))
            result["_confidence"] = n_ok / 3.0
        elif len(rows) >= 3:
            # 退化: 只有 3 行, 视为 Row 1=VL-MAG, Row 2/3 = ?
            result["latitude"] = self._first_number_in_row(rows[1])
            result["height"] = self._first_number_in_row(rows[2])
            result["_confidence"] = 0.4
        return result

    def extract_top_left_multiframe(self, frames: list[np.ndarray],
                                    min_valid: int = 3) -> dict:
        """P0.1 多帧中值: 对 N 帧独立提取 ENH, 范围验证 + 取每字段中值。

        容错能力: 容忍 <50% 帧单字段失败, 输出仍稳定。
        min_valid: 至少需要几帧"全字段都成功"才输出 (默认 3 帧)。

        范围验证 (全球合法范围, 排除明显 OCR 拼贴错误):
          longitude: 0 < x < 180
          latitude:  0 < y < 90
          height:    -500 < z < 10000 (m, 覆盖商用无人机)
        """
        import numpy as np
        if not frames:
            return {"longitude": None, "latitude": None, "height": None, "_confidence": 0.0}

        def valid(key: str, v: float | None) -> bool:
            if v is None:
                return False
            if key == "longitude":
                return 0.0 <= v <= 180.0
            if key == "latitude":
                return 0.0 <= v <= 90.0
            if key == "height":
                return -500.0 <= v <= 10000.0
            return True

        per_frame = [self.extract_top_left_anchored(f) for f in frames]
        # 先按字段做范围验证, 排除明显错误
        clean: list[dict] = []
        for r in per_frame:
            clean_r = {**r}
            for k in ("longitude", "latitude", "height"):
                if not valid(k, r.get(k)):
                    clean_r[k] = None
            clean_r["_confidence"] = (
                sum(1 for k in ("longitude", "latitude", "height") if clean_r[k] is not None) / 3.0
            )
            clean.append(clean_r)

        full_frames = [r for r in clean if r["_confidence"] >= 2 / 3]
        if len(full_frames) < min_valid:
            return {"longitude": None, "latitude": None, "height": None,
                    "_confidence": len(full_frames) / max(min_valid, 1) * 0.5}

        def median_field(key: str) -> float | None:
            vals = [r[key] for r in full_frames if r[key] is not None]
            if not vals:
                return None
            return float(np.median(vals))

        return {
            "longitude": median_field("longitude"),
            "latitude": median_field("latitude"),
            "height": median_field("height"),
            "_confidence": min(1.0, len(full_frames) / len(frames)),
        }

    # ── 底部状态栏 Row1 (y≈87-90%) ──────────────────────────

    # ── 底部状态栏批量提取（单次 OCR） ──────────────────────

    def _extract_bottom_bar(self, frame: np.ndarray) -> dict[str, Optional[float]]:
        """单次 OCR 覆盖左半底栏，按标签名解析方位角/俯仰角/横滚角/变焦倍数。"""
        h, w = frame.shape[:2]
        # 覆盖左半底栏（角度区 + 变焦区），y≈86-96%
        x1, y1, x2, y2 = 0, int(h * 0.86), int(w * 0.50), int(h * 0.96)
        roi = frame[y1:y2, x1:x2]
        proc = self._preprocess_bottom_bar(roi)
        texts = self._ocr_texts(proc)

        # 将所有文本按 y 坐标分行拼接
        full_text = ' '.join(t for t, _ in texts)

        results: dict[str, Optional[float]] = {
            "azimuth": None, "pitch": None, "roll": None, "zoom": None,
        }

        labels = [
            ("azimuth", "方位角度"),
            ("pitch", "俯仰角度"),
            ("roll", "横滚角度"),
            ("zoom", "变焦倍数"),
        ]
        for key, label in labels:
            if label in full_text:
                # 从标签后提取数值
                idx = full_text.index(label)
                after = full_text[idx + len(label):]
                numbers = re.findall(r'([+-]?\d+\.?\d*)', after)
                if numbers:
                    results[key] = float(numbers[0])

        # 变焦 >100 修正为小数
        if results["zoom"] is not None and results["zoom"] > 100:
            results["zoom"] = results["zoom"] / 100.0

        return results

    # ── 主入口 ──────────────────────────────────────────────

    def extract(self, frame: np.ndarray) -> dict:
        """从单帧提取 OSD 数据（仅底部状态栏角度+变焦，不含 GPS/位置）。

        Returns:
            {
                "姿态": {"azimuth_angle": float|None, "pitch_angle": float|None,
                         "roll_angle": float|None, "height": 0.0},
                "参数": {"变焦倍数": float|None},
                "_ocr_success": bool,  # A6: 显式标记 OCR 是否成功
            }
        """
        bar = self._extract_bottom_bar(frame)
        ocr_success = any(bar[k] is not None for k in ("azimuth", "pitch", "roll", "zoom"))

        return {
            "姿态": {
                "azimuth_angle": bar["azimuth"],
                "pitch_angle": bar["pitch"],
                "roll_angle": bar["roll"],
                "height": 0.0,
            },
            "参数": {
                "变焦倍数": bar["zoom"],
            },
            "_ocr_success": ocr_success,
        }

    def extract_full(self, frame: np.ndarray) -> dict:
        """提取全部 OSD 数据（含左上角 GPS/高度，用于未来 GPS 关联功能）。

        Returns:
            {
                "姿态": {..., "height": float},
                "参数": {"变焦倍数": float},
                "相机GPS": {"纬度": float, "经度": float},
            }
        """
        data = self.extract(frame)
        top_left = self._extract_top_left_values(frame)
        data["姿态"]["height"] = top_left["height"] if top_left["height"] is not None else 0.0
        data["相机GPS"] = {
            "纬度": top_left["latitude"] if top_left["latitude"] is not None else 0.0,
            "经度": top_left["longitude"] if top_left["longitude"] is not None else 0.0,
        }
        return data


# ════════════════════════════════════════════════════════════════════
# P0.2 预处理器 + 查表器: .npz 二进制格式, O(log N) 随机访问
#
# 设计原则:
#   1. 视频加载 → 全字段预提取 (角度+变焦+ENH) → 写入 .osd.npz
#   2. 所有后续操作 (暂停/选点/跟踪) 只读缓存, 不触发任何 OCR
#   3. float32 数组 + NaN 标记缺失 + searchsorted 插值
# ════════════════════════════════════════════════════════════════════

import json
import time
import io
from pathlib import Path


# ── 预处理器 ──────────────────────────────────────────────────────

class OSDPreprocessor(QObject):
    """全视频高质量预提取 → .osd.npz 二进制缓存。

    每 stride 帧采一个采样点:
      - 底栏 (角度+变焦): 中心帧单次 OCR (值稳定, 多帧收益小)
      - 左上角 ENH: window 帧多帧中值 (值波动大, 需要多帧稳定)
      - 全部字段写入 float32 数组 (NaN = 缺失)

    精度优先默认值 (28 分钟 30fps 视频):
      stride=30 (1 采样/秒, ~1700 点), window=5 (5 帧中值)
      预计 6 OCR/采样 × 1.5s × 1700 ≈ 4.2 小时

    QObject 子类: 支持在 QThread 中运行 (moveToThread)
    """

    # 完成后由 worker 自己 emit, 主线程会触发后续加载流程
    # (不依赖 QThread.finished, 因为 moveToThread + 普通方法 run 模式下
    #  QThread.finished 不可靠 — worker 是 moveToThread 进去的, 不是 QThread 子类)
    finished = Signal(str, object)  # cache_path, worker

    CACHE_VERSION = 4  # 4: +RTS 平滑协方差输出
    DEFAULT_STRIDE = 30
    DEFAULT_WINDOW = 5

    def __init__(self, video_path: str,
                 stride: int = DEFAULT_STRIDE,
                 window: int = DEFAULT_WINDOW,
                 progress_cb: "callable | None" = None,
                 parent=None):
        super().__init__(parent)
        self._path = video_path
        self._stride = stride
        self._window = window
        self._running = False
        self._cancelled = False
        self._progress_cb = progress_cb

    @staticmethod
    def cache_path_for(video_path: str) -> str:
        return str(Path(video_path).with_suffix(Path(video_path).suffix + ".osd.npz"))

    @staticmethod
    def has_cache(video_path: str) -> bool:
        return Path(OSDPreprocessor.cache_path_for(video_path)).exists()

    def cancel(self):
        self._cancelled = True
        self._running = False

    def is_running(self) -> bool:
        return self._running

    @Slot()
    def run(self) -> str:  # Qt slot (QObject 子类, 跨线程调用)
        """扫描整段视频, 全字段提取, 写入 .osd.npz。"""
        self._running = True
        self._cancelled = False
        def _report(cur: int, tot: int, phase: str = "scanning"):
            if self._progress_cb:
                try:
                    self._progress_cb(cur, tot, phase)
                except TypeError:
                    # 兼容旧 (cur, tot) 签名
                    try:
                        self._progress_cb(cur, tot)
                    except Exception:
                        pass
        # 立即回调 → UI 立刻看到 "启动中"
        _report(0, 1, "warming_up")
        cap = cv2.VideoCapture(self._path)
        if not cap.isOpened():
            logger.error("video open failed: %s", self._path)
            self._running = False
            raise RuntimeError(f"无法打开视频: {self._path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ext = OSDExtractor(frame_width=w, frame_height=h)
        ext._get_ocr()  # 预热模型
        cache_path = self.cache_path_for(self._path)
        sample_count = total // self._stride + 1
        # 用 sample_count 更新 UI 总数（之前是 1 占位）
        _report(0, sample_count, "scanning")
        t0 = time.time()
        processed = 0

        # 预分配 float32 数组 (NaN = 缺失)
        frame_indices = np.zeros(sample_count, dtype=np.int32)
        azimuth = np.full(sample_count, np.nan, dtype=np.float32)
        pitch = np.full(sample_count, np.nan, dtype=np.float32)
        roll = np.full(sample_count, np.nan, dtype=np.float32)
        zoom = np.full(sample_count, np.nan, dtype=np.float32)
        longitude = np.full(sample_count, np.nan, dtype=np.float32)
        latitude = np.full(sample_count, np.nan, dtype=np.float32)
        height = np.full(sample_count, np.nan, dtype=np.float32)
        confidence = np.zeros(sample_count, dtype=np.float32)

        try:
            for sample_idx in range(sample_count):
                if self._cancelled:
                    logger.info("osd preprocessing cancelled at %d/%d",
                                sample_idx, sample_count)
                    break

                center = sample_idx * self._stride
                frame_indices[sample_idx] = center

                # 收集 window 帧 (用于 ENH 多帧中值)
                start = max(0, center - self._window // 2)
                window_frames: list[np.ndarray] = []
                for f_idx in range(start, start + self._window):
                    if f_idx >= total:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ret, frame = cap.read()
                    if ret:
                        window_frames.append(frame)

                if not window_frames:
                    continue

                # 底栏 (角度+变焦): 中心帧单次 OCR
                cap.set(cv2.CAP_PROP_POS_FRAMES, center)
                ret, center_frame = cap.read()
                if ret and center_frame is not None:
                    bar = ext.extract(center_frame)
                    pd = bar.get("姿态", {})
                    pm = bar.get("参数", {})
                    if pd.get("azimuth_angle") is not None:
                        azimuth[sample_idx] = pd["azimuth_angle"]
                    if pd.get("pitch_angle") is not None:
                        pitch[sample_idx] = pd["pitch_angle"]
                    if pd.get("roll_angle") is not None:
                        roll[sample_idx] = pd["roll_angle"]
                    zv = pm.get("变焦倍数")
                    if zv is not None and zv > 0:
                        zoom[sample_idx] = zv

                # 左上角 ENH: window 帧多帧中值
                enh = ext.extract_top_left_multiframe(window_frames, min_valid=2)
                if enh.get("longitude") is not None:
                    longitude[sample_idx] = enh["longitude"]
                if enh.get("latitude") is not None:
                    latitude[sample_idx] = enh["latitude"]
                if enh.get("height") is not None:
                    height[sample_idx] = enh["height"]
                confidence[sample_idx] = enh.get("_confidence", 0.0)

                processed += 1
                if self._progress_cb:
                    # 子进度: 报 0..2*sample_count, 底栏OCR+ENH多帧分两步, 让 UI 数字连续动
                    sub = processed * 2 - 1
                    try:
                        self._progress_cb(sub, sample_count * 2, "scanning")
                    except TypeError:
                        try:
                            self._progress_cb(sub, sample_count * 2)
                        except Exception:
                            pass

            elapsed = round(time.time() - t0, 1)

            # 裁剪到实际处理量
            if processed < sample_count:
                frame_indices = frame_indices[:processed]
                azimuth, pitch, roll, zoom = (
                    azimuth[:processed], pitch[:processed],
                    roll[:processed], zoom[:processed])
                longitude, latitude, height, confidence = (
                    longitude[:processed], latitude[:processed],
                    height[:processed], confidence[:processed])

            # P2: RTS Kalman 时域平滑 — 利用完整序列消除 OCR 随机噪声
            if processed >= 3:
                from src.pose.pose_smoother import smooth_pose_arrays_with_cov
                smooth_dt = self._stride / max(fps, 1.0)
                (azimuth, pitch, roll, zoom, longitude, latitude, height,
                 azimuth_cov, pitch_cov, roll_cov, zoom_cov,
                 longitude_cov, latitude_cov, height_cov,
                 ) = smooth_pose_arrays_with_cov(
                    azimuth, pitch, roll, zoom,
                    longitude, latitude, height,
                    dt=smooth_dt)
            else:
                azimuth_cov = pitch_cov = roll_cov = zoom_cov = \
                    longitude_cov = latitude_cov = height_cov = \
                    np.full(processed, np.nan, dtype=np.float32)

            meta_json = json.dumps({
                "version": self.CACHE_VERSION,
                "video": Path(self._path).name,
                "video_path": self._path,
                "video_fps": fps,
                "total_frames": total,
                "video_width": w,
                "video_height": h,
                "stride": self._stride,
                "window": self._window,
                "extracted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "elapsed_seconds": elapsed,
                "samples_extracted": processed,
                "cancelled": self._cancelled,
                "smoothed": True,
            }, ensure_ascii=False)

            # atomic write: 用 zipfile 直接写, 避免 np.savez_compressed 自动加 .npz 后缀
            # 写到临时路径, rename 到最终路径 (Windows 上 os.replace 覆盖目标)
            tmp_path = cache_path + ".incomplete"
            arrays = {
                "frame_indices": frame_indices,
                "azimuth": azimuth, "pitch": pitch, "roll": roll, "zoom": zoom,
                "longitude": longitude, "latitude": latitude, "height": height,
                "azimuth_cov": azimuth_cov, "pitch_cov": pitch_cov,
                "roll_cov": roll_cov, "zoom_cov": zoom_cov,
                "longitude_cov": longitude_cov, "latitude_cov": latitude_cov,
                "height_cov": height_cov,
                "confidence": confidence,
                "meta": meta_json,
            }
            # np.load() 读 npz 时, key 对应 zip 内的 "<key>.npy" 文件
            # (不是 "<key>.npy.npy" — np.savez_compressed 内部就是这个约定)
            # meta 是字符串, 存为 0-d 字节数组 (用 np.array(meta, dtype='S') 存为 .npy)
            import zipfile
            with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for name, arr in arrays.items():
                    if isinstance(arr, str):
                        # meta 字符串: 存为 numpy unicode 数组 (dtype <U...)
                        # 这种 allow_pickle=False 能读, 不需要 pickle
                        buf = io.BytesIO()
                        np.save(buf, np.array(arr))
                        zf.writestr(f"{name}.npy", buf.getvalue())
                    else:
                        # numpy array 存为 .npy 格式
                        with io.BytesIO() as buf:
                            np.save(buf, arr)
                            zf.writestr(f"{name}.npy", buf.getvalue())
            # atomic rename
            if Path(tmp_path).exists():
                os.replace(tmp_path, cache_path)

            log_event(logger, logging.INFO, "osd_cache_written",
                      path=cache_path, samples=processed,
                      cancelled=self._cancelled, elapsed_s=elapsed)
            return cache_path
        finally:
            try:
                cap.release()
            except (NameError, UnboundLocalError):
                pass  # cap 还没初始化好
            self._running = False
            # 清理可能残留的临时文件 (写失败时)
            try:
                cache_path_tmp = OSDPreprocessor.cache_path_for(self._path)
                for suffix in (".incomplete", ".incomplete.npz", ".tmp", ".tmp.npz"):
                    p = Path(cache_path_tmp + suffix)
                    if p.exists():
                        p.unlink()
            except Exception:
                pass
            # 显式 emit finished, 让主线程进入加载流程
            # (不依赖 QThread.finished, 见类注释)
            try:
                self.finished.emit(cache_path, self)
            except (NameError, AttributeError):
                # cache_path 还没定义 (视频打开失败) — emit 空路径
                self.finished.emit("", self)


# ── 查表器 ────────────────────────────────────────────────────────

class OSDLookup:
    """查表 — 从 .osd.npz 加载, searchsorted + 线性插值。

    加载:  OSDLookup(path_to_npz)
    使用:  pose = lookup.get_pose_at(frame_idx)  # < 0.1ms (numpy C 层)
    """

    def __init__(self, cache_path: str):
        data = np.load(cache_path, allow_pickle=False)
        self._frame_indices = data["frame_indices"]  # int32[N]
        self._n = len(self._frame_indices)
        self._azimuth = data["azimuth"]               # float32[N]
        self._pitch = data["pitch"]
        self._roll = data["roll"]
        self._zoom = data["zoom"]
        self._longitude = data["longitude"]
        self._latitude = data["latitude"]
        self._height = data["height"]
        self._confidence = data["confidence"]          # float32[N]
        # RTS 平滑协方差 (v4 cache), 旧版 cache 降级为 NaN
        for cov_key in ["azimuth_cov", "pitch_cov", "roll_cov",
                        "zoom_cov", "longitude_cov", "latitude_cov", "height_cov"]:
            setattr(self, "_" + cov_key,
                    data[cov_key] if cov_key in data
                    else np.full(self._n, np.nan, dtype=np.float32))
        self._meta: dict = json.loads(str(data["meta"]))
        data.close()

    @property
    def meta(self) -> dict:
        return self._meta

    def has_data(self) -> bool:
        return self._n > 0

    def get_gps_at(self, frame_idx: int) -> dict:
        """获取逐帧 GPS 信息（用于误差评估）。

        Returns:
            {'longitude': float|None, 'latitude': float|None, 'height': float|None}
        """
        pose = self.get_pose_at(frame_idx)
        if pose is None:
            return {"longitude": None, "latitude": None, "height": None}
        return {
            "longitude": pose.get("longitude"),
            "latitude": pose.get("latitude"),
            "height": pose.get("height"),
        }

    def get_pose_cov_at(self, frame_idx: int) -> dict:
        """获取逐帧姿态协方差（RTS 平滑后验方差）。

        Returns:
            dict with keys azimuth_cov, pitch_cov, roll_cov, zoom_cov,
            longitude_cov, latitude_cov, height_cov.
            值为 float32 或 NaN（旧版 cache / 缺失）。
        """
        keys = ["azimuth_cov", "pitch_cov", "roll_cov",
                "zoom_cov", "longitude_cov", "latitude_cov", "height_cov"]
        if self._n == 0:
            return {k: float('nan') for k in keys}

        idxs = self._frame_indices
        if frame_idx <= idxs[0]:
            return self._cov_entry_at(0, keys)
        if frame_idx >= idxs[-1]:
            return self._cov_entry_at(self._n - 1, keys)

        hi = int(np.searchsorted(idxs, frame_idx))
        lo = hi - 1
        f_lo, f_hi = idxs[lo], idxs[hi]
        if f_hi == f_lo:
            return self._cov_entry_at(lo, keys)

        t = (frame_idx - f_lo) / (f_hi - f_lo)
        result = {}
        for key in keys:
            arr = getattr(self, "_" + key)
            v_lo, v_hi = arr[lo], arr[hi]
            lo_ok = not np.isnan(v_lo)
            hi_ok = not np.isnan(v_hi)
            if lo_ok and hi_ok:
                result[key] = float(v_lo + (v_hi - v_lo) * t)
            elif lo_ok:
                result[key] = float(v_lo)
            elif hi_ok:
                result[key] = float(v_hi)
            else:
                result[key] = float('nan')
        return result

    def _cov_entry_at(self, idx: int, keys: list) -> dict:
        return {k: float(getattr(self, "_" + k)[idx]) for k in keys}

    @staticmethod
    def _angle_lerp(a: float, b: float, t: float) -> float:
        """带 ±180° 环绕的角度线性插值"""
        diff = b - a
        if diff > 180:
            diff -= 360
        elif diff < -180:
            diff += 360
        result = a + diff * t
        if result > 180:
            result -= 360
        elif result < -180:
            result += 360
        return result

    def get_pose_at(self, frame_idx: int) -> dict | None:
        """查 frame_idx 的姿态, 缺失字段线性插值。角度字段用环绕感知插值。"""
        if self._n == 0:
            return None

        idxs = self._frame_indices

        # 边界
        if frame_idx <= idxs[0]:
            return self._entry_at(0)
        if frame_idx >= idxs[-1]:
            return self._entry_at(self._n - 1)

        # searchsorted: 第一个 > frame_idx 的位置
        hi = int(np.searchsorted(idxs, frame_idx))
        lo = hi - 1

        f_lo, f_hi = idxs[lo], idxs[hi]
        if f_hi == f_lo:
            return self._entry_at(lo)

        t = (frame_idx - f_lo) / (f_hi - f_lo)
        result: dict = {"frame_idx": frame_idx}
        confs: list[float] = []

        pairs = [
            ("azimuth_angle", self._azimuth, True),
            ("pitch_angle", self._pitch, True),
            ("roll_angle", self._roll, True),
            ("zoom", self._zoom, False),
            ("longitude", self._longitude, False),
            ("latitude", self._latitude, False),
            ("height", self._height, False),
        ]
        for key, arr, is_angle in pairs:
            v_lo, v_hi = arr[lo], arr[hi]
            lo_ok = not np.isnan(v_lo)
            hi_ok = not np.isnan(v_hi)

            if not lo_ok and not hi_ok:
                result[key] = None
            elif not lo_ok:
                result[key] = float(v_hi)
                confs.append(float(self._confidence[hi]))
            elif not hi_ok:
                result[key] = float(v_lo)
                confs.append(float(self._confidence[lo]))
            else:
                if is_angle:
                    result[key] = self._angle_lerp(float(v_lo), float(v_hi), t)
                else:
                    result[key] = float(v_lo + (v_hi - v_lo) * t)
                c_lo, c_hi = float(self._confidence[lo]), float(self._confidence[hi])
                if c_lo + c_hi > 0:
                    confs.append(c_lo * (1 - t) + c_hi * t)

        result["confidence"] = round(sum(confs) / len(confs), 3) if confs else 0.0
        return result

    def _entry_at(self, i: int) -> dict:
        """按数组索引读取单条记录, NaN → None。"""
        def v(arr):
            val = arr[i]
            return None if np.isnan(val) else float(val)

        return {
            "frame_idx": int(self._frame_indices[i]),
            "azimuth_angle": v(self._azimuth),
            "pitch_angle": v(self._pitch),
            "roll_angle": v(self._roll),
            "zoom": v(self._zoom),
            "longitude": v(self._longitude),
            "latitude": v(self._latitude),
            "height": v(self._height),
            "confidence": float(self._confidence[i])
            if not np.isnan(self._confidence[i]) else 0.0,
        }
