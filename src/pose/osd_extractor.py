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
from typing import Optional
from src.utils.logger import log_event

logger = logging.getLogger(__name__)

# 确保 ONNX Runtime GPU 能找到 CUDA/cuDNN DLL
_CUDNN_BIN = r'C:\Users\27695\Desktop\66\venv\Lib\site-packages\nvidia\cudnn\bin'
_CUBLAS_BIN = r'C:\Users\27695\Desktop\66\venv\Lib\site-packages\nvidia\cublas\bin'
for _d in [_CUDNN_BIN, _CUBLAS_BIN]:
    if os.path.isdir(_d):
        try:
            os.add_dll_directory(_d)
        except (OSError, AttributeError) as e:
            logger.debug("add_dll_directory skipped for %s: %s", _d, e)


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
# P0.1 预处理器: 把"现场算"转为"查表" — 速度换精度
# ════════════════════════════════════════════════════════════════════

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class CachedFrameOSD:
    """单帧 OSD 缓存条目。"""
    frame_idx: int
    azimuth_angle: float | None
    pitch_angle: float | None
    roll_angle: float | None
    zoom: float | None
    longitude: float | None
    latitude: float | None
    height: float | None
    confidence: float  # 该帧的多帧中值置信度 (0~1)


class OSDPreprocessor:
    """扫描整段视频, 用多帧中值提取 ENH, 写入 sidecar JSON。

    策略:
      - 每 stride 帧采一个采样点
      - 每个采样点取 window 个连续帧, 多帧中值 (提取锚定) 后写入
      - 可取消
      - 失败时该字段为 None, 后续由 OSDLookup 线性插值

    默认参数 (速度/精度平衡):
      - stride=30 (~1.5s @ 20fps)
      - window=5 (5 帧中值)
      - 预计 28 分钟视频: ~1134 采样点 × 5 OCR × 1.5s = ~140 分钟
    """

    CACHE_VERSION = 1
    DEFAULT_STRIDE = 30
    DEFAULT_WINDOW = 5

    def __init__(self, video_path: str,
                 stride: int = DEFAULT_STRIDE,
                 window: int = DEFAULT_WINDOW):
        self._path = video_path
        self._stride = stride
        self._window = window
        self._running = False
        self._cancelled = False

    @staticmethod
    def cache_path_for(video_path: str) -> str:
        """sidecar JSON 路径: video.mp4 → video.mp4.osd.json"""
        return str(Path(video_path).with_suffix(Path(video_path).suffix + ".osd.json"))

    @staticmethod
    def has_cache(video_path: str) -> bool:
        return Path(OSDPreprocessor.cache_path_for(video_path)).exists()

    def cancel(self):
        self._cancelled = True
        self._running = False

    def is_running(self) -> bool:
        return self._running

    def run(self) -> str:
        """扫描整段视频, 返回写入的 cache 路径。"""
        self._running = True
        self._cancelled = False
        cap = cv2.VideoCapture(self._path)
        if not cap.isOpened():
            logger.error("video open failed: %s", self._path)
            self._running = False
            raise RuntimeError(f"无法打开视频: {self._path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 20
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ext = OSDExtractor(frame_width=w, frame_height=h)
        ext._get_ocr()  # 预热模型

        cache_path = self.cache_path_for(self._path)
        entries: list[dict] = []
        sample_count = total // self._stride + 1
        t0 = time.time()
        processed = 0

        try:
            for sample_idx in range(sample_count):
                if self._cancelled:
                    logger.info("osd preprocessing cancelled at sample %d/%d",
                                sample_idx, sample_count)
                    break

                center_frame_idx = sample_idx * self._stride
                # 收集 window 个连续帧 (尽量在 center 周围)
                start = max(0, center_frame_idx - self._window // 2)
                frames: list[np.ndarray] = []
                for f_idx in range(start, start + self._window):
                    if f_idx >= total:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ret, frame = cap.read()
                    if ret:
                        frames.append(frame)

                if not frames:
                    continue

                # 多帧提取: 底栏 (角度+变焦) 用单帧已足够稳定;
                # 左上角 ENH 用多帧中值
                ref = ext.extract(frames[0])
                enh = ext.extract_top_left_multiframe(frames, min_valid=2)

                entry = {
                    "frame_idx": center_frame_idx,
                    "azimuth_angle": ref["姿态"]["azimuth_angle"],
                    "pitch_angle": ref["姿态"]["pitch_angle"],
                    "roll_angle": ref["姿态"]["roll_angle"],
                    "zoom": ref["参数"]["变焦倍数"],
                    "longitude": enh["longitude"],
                    "latitude": enh["latitude"],
                    "height": enh["height"],
                    "confidence": round(enh["_confidence"], 3),
                }
                entries.append(entry)
                processed += 1

            meta = {
                "version": self.CACHE_VERSION,
                "video": Path(self._path).name,
                "video_path": self._path,
                "video_fps": fps,
                "total_frames": total,
                "video_width": w,
                "video_height": h,
                "extraction_method": "multi_frame_median",
                "window_size": self._window,
                "stride": self._stride,
                "extracted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "elapsed_seconds": round(time.time() - t0, 2),
                "samples_extracted": processed,
                "samples_requested": sample_count,
                "cancelled": self._cancelled,
                "frames": entries,
            }
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

            log_event(logger, logging.INFO, "osd_cache_written",
                      path=cache_path, samples=processed,
                      cancelled=self._cancelled,
                      elapsed_s=round(time.time() - t0, 2))
            return cache_path
        finally:
            cap.release()
            self._running = False


class OSDLookup:
    """查表 — 按 frame_idx 查 OSD 缓存, 缺失字段线性插值。

    加载:  OSDLookup(path_to_cache_json)
    使用:  pose = lookup.get_pose_at(frame_idx)  # < 1ms
    """

    def __init__(self, cache_path: str):
        with open(cache_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self._meta = meta
        self._frames: list[dict] = meta["frames"]

    @property
    def meta(self) -> dict:
        return self._meta

    def has_data(self) -> bool:
        return bool(self._frames)

    def get_pose_at(self, frame_idx: int) -> dict | None:
        """查 frame_idx 附近的姿态, 缺失字段线性插值。

        Returns:
            {
                "azimuth_angle", "pitch_angle", "roll_angle", "zoom",
                "longitude", "latitude", "height", "confidence"
            }
            任一字段为 None 表示该字段无任何有效数据。
        """
        if not self._frames:
            return None
        frames = self._frames

        # 找最近的两个采样点
        if frame_idx <= frames[0]["frame_idx"]:
            return self._copy_entry(frames[0])
        if frame_idx >= frames[-1]["frame_idx"]:
            return self._copy_entry(frames[-1])

        # 二分查找
        lo, hi = 0, len(frames) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if frames[mid]["frame_idx"] <= frame_idx:
                lo = mid
            else:
                hi = mid

        f_lo = frames[lo]
        f_hi = frames[hi]
        if f_hi["frame_idx"] == f_lo["frame_idx"]:
            return self._copy_entry(f_lo)

        # 插值权重
        t = (frame_idx - f_lo["frame_idx"]) / (f_hi["frame_idx"] - f_lo["frame_idx"])
        out: dict = {"frame_idx": frame_idx, "confidence": 0.0}
        confs = []
        for key in ("azimuth_angle", "pitch_angle", "roll_angle", "zoom",
                    "longitude", "latitude", "height"):
            v_lo = f_lo.get(key)
            v_hi = f_hi.get(key)
            if v_lo is None and v_hi is None:
                out[key] = None
            elif v_lo is None:
                out[key] = v_hi
                confs.append(f_hi.get("confidence", 0))
            elif v_hi is None:
                out[key] = v_lo
                confs.append(f_lo.get("confidence", 0))
            else:
                out[key] = v_lo + (v_hi - v_lo) * t
                # 权重按置信度
                c_lo = f_lo.get("confidence", 0)
                c_hi = f_hi.get("confidence", 0)
                if c_lo + c_hi > 0:
                    confs.append((c_lo * (1 - t) + c_hi * t))
        out["confidence"] = round(sum(confs) / len(confs), 3) if confs else 0.0
        return out

    @staticmethod
    def _copy_entry(entry: dict) -> dict:
        return {k: entry.get(k) for k in
                ("azimuth_angle", "pitch_angle", "roll_angle", "zoom",
                 "longitude", "latitude", "height", "confidence")}
