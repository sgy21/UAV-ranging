"""后台线程 — 从视频批量提取 OSD 姿态数据"""
import logging
from PySide6.QtCore import QThread, Signal
import cv2
import time
from src.pose.osd_extractor import OSDExtractor
from src.utils.logger import get_logger, log_event, bind_context

logger = get_logger(__name__)


class OSDWorker(QThread):
    """后台逐帧采样提取 OSD 文字，通过信号报告进度和结果"""

    progress = Signal(int, int)   # (current_frame, total_samples)
    finished = Signal(list)       # results: [{"frame_idx": int, "姿态":..., "参数":..., "相机GPS":...}, ...]
    error = Signal(str)

    def __init__(self, video_path: str, interval: int = 5,
                 start_frame: int = 0, end_frame: int = -1, parent=None):
        super().__init__(parent)
        self._path = video_path
        self._interval = interval
        self._start = start_frame
        self._end = end_frame
        self._running = False

    def run(self):
        bind_context(worker="osd", video=self._path)
        cap = cv2.VideoCapture(self._path)
        if not cap.isOpened():
            logger.error("event=video_open_failed path=%s", self._path)
            self.error.emit(f"无法打开视频: {self._path}")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        end = self._end if self._end >= 0 else total_frames - 1
        end = min(end, total_frames - 1)

        total_samples = (end - self._start) // self._interval + 1
        log_event(logger, logging.INFO, "osd_extraction_start",
                  total_frames=total_frames, width=w, height=h,
                  interval=self._interval, samples=total_samples)

        extractor = OSDExtractor(frame_width=w, frame_height=h)
        self._running = True
        results = []
        processed = 0
        t0 = time.time()

        frame_idx = self._start
        while self._running and frame_idx <= end:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                frame_idx += self._interval
                continue

            try:
                data = extractor.extract(frame)
                data["frame_idx"] = frame_idx
                results.append(data)
            except Exception as e:
                logger.warning("OSD 提取失败 frame=%d: %s", frame_idx, e)

            processed += 1
            self.progress.emit(processed, total_samples)
            frame_idx += self._interval

        cap.release()

        if self._running:
            log_event(logger, logging.INFO, "osd_extraction_done",
                      extracted=len(results), elapsed_s=round(time.time() - t0, 2),
                      total_samples=total_samples)
            self.finished.emit(results)

    def cancel(self):
        self._running = False
