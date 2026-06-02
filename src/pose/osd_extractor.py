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
