"""视频帧读取后台线程"""
import logging
from PySide6.QtCore import QThread, Signal
import cv2
import numpy as np
import time

from src.utils.logger import get_logger, log_event, bind_context

logger = get_logger(__name__)


class VideoWorker(QThread):
    """后台逐帧读取视频，通过信号发送帧"""

    frame_ready = Signal(np.ndarray, int)   # (frame, frame_index)
    finished = Signal()
    error = Signal(str)

    def __init__(self, video_path: str, parent=None):
        super().__init__(parent)
        self._path = video_path
        self._running = False
        self._paused = False
        self._fps = 30
        self._seek_frame = -1
        self._speed = 1.0  # 播放速度倍率 (1.0 = 正常)

    def run(self):
        bind_context(worker="video", path=self._path)
        cap = cv2.VideoCapture(self._path)
        if not cap.isOpened():
            logger.error("event=video_open_failed path=%s", self._path)
            self.error.emit(f"无法打开视频: {self._path}")
            return

        self._fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        log_event(logger, logging.INFO, "video_decode_start",
                  total_frames=total, fps=round(self._fps, 2), width=w, height=h)
        self._running = True
        idx = 0
        t0 = time.time()

        while self._running and idx < total:
            if self._seek_frame >= 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, self._seek_frame)
                idx = self._seek_frame
                self._seek_frame = -1

            if self._paused:
                time.sleep(0.05)
                continue

            ret, frame = cap.read()
            if not ret:
                break

            self.frame_ready.emit(frame, idx)
            idx += 1
            # 变速: speed=1.0 → sleep 1/fps (1 帧/秒); speed=2.0 → sleep 1/(2*fps) (2 帧/秒)
            time.sleep(1.0 / (self._fps * self._speed))

        cap.release()
        elapsed = round(time.time() - t0, 2)
        log_event(logger, logging.INFO, "video_decode_done",
                  frames_decoded=idx, elapsed_s=elapsed, fps_avg=round(idx / elapsed, 2) if elapsed > 0 else 0)
        self.finished.emit()

    def pause(self):
        self._paused = True

    def resume(self):
        self._paused = False

    def seek(self, frame_idx: int):
        self._seek_frame = frame_idx

    def stop(self):
        self._running = False
        self._paused = False

    @property
    def fps(self) -> float:
        return self._fps

    def is_playing(self) -> bool:
        return self._running and not self._paused

    def toggle_pause(self):
        self._paused = not self._paused
        return self._paused

    def set_speed(self, speed: float):
        """设置播放速度倍率 (0.25, 0.5, 1, 1.5, 2, 4)。"""
        self._speed = max(0.1, min(speed, 8.0))
