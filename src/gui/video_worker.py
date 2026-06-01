"""视频帧读取后台线程"""
from PySide6.QtCore import QThread, Signal
import cv2
import numpy as np
import time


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

    def run(self):
        cap = cv2.VideoCapture(self._path)
        if not cap.isOpened():
            self.error.emit(f"无法打开视频: {self._path}")
            return

        self._fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._running = True
        idx = 0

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
            time.sleep(1.0 / self._fps)

        cap.release()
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
