"""
实时视频检测与测距处理器（框架）
通过依赖注入接入目标检测器（如 YOLO 跑道检测），实现实时检测+测距流水线。

扩展方式：实现一个检测器类，满足以下接口后传入 initialize_models()：

    class MyDetector:
        def detect(self, frame: np.ndarray) -> list[dict]:
            '''
            对单帧进行目标检测
            :param frame: BGR图像 (H,W,3)
            :return: 检测结果列表，每项为 dict:
                {'bbox': [x1,y1,x2,y2], 'confidence': float, 'class': str}
            '''
            ...
"""

import cv2
import numpy as np
import time
import threading
import queue
from typing import Optional, Dict, Any, Protocol
import logging
from pathlib import Path

from ..distance.distance_estimator import DistanceEstimator
from ..utils.config_loader import ConfigLoader
from ..utils.performance_monitor import PerformanceMonitor, TimingContext


class DetectorProtocol(Protocol):
    """检测器接口协议，用于依赖注入"""
    def detect(self, frame: np.ndarray) -> list[dict]: ...


class MainProcessor:
    """
    实时检测与测距处理流水线。

    使用方式:
        processor = MainProcessor()
        processor.initialize_models(detector=my_runway_detector)
        processor.start_processing(source="video.mp4")
    """

    def __init__(self, config_dir: str = "config"):
        self.config_dir = Path(config_dir)
        self.logger = logging.getLogger(__name__)

        self.config_loader = ConfigLoader(config_dir)
        self.distance_config = self.config_loader.get_distance_config()
        self.camera_config = self.config_loader.get_camera_config()

        self.detector: Optional[DetectorProtocol] = None
        self.distance_estimator: Optional[DistanceEstimator] = None
        self.performance_monitor = PerformanceMonitor()

        self.is_running = False
        self.frame_queue = queue.Queue(maxsize=10)
        self.result_queue = queue.Queue(maxsize=10)
        self.processing_thread: Optional[threading.Thread] = None

        self.show_visualization = True
        self.save_results = False
        self.output_dir = Path("output")

        self.max_processing_time = 0.5
        self.target_fps = 30

    def initialize_models(self, detector: DetectorProtocol, altitude: float = 100.0) -> bool:
        """
        初始化检测器和测距估算器。

        :param detector: 满足 DetectorProtocol 的目标检测器实例
        :param altitude: 无人机飞行高度（米），后续每帧可通过 set_altitude() 更新
        """
        try:
            self.logger.info("Initializing models...")
            self.detector = detector
            self.distance_estimator = DistanceEstimator(str(self.config_dir))
            self.distance_estimator.set_altitude(altitude)
            self.logger.info("Models initialized successfully")
            return True
        except Exception as e:
            self.logger.error(f"Failed to initialize models: {e}")
            return False

    def set_altitude(self, altitude: float):
        """更新无人机高度"""
        if self.distance_estimator:
            self.distance_estimator.set_altitude(altitude)

    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        处理单帧：检测 + 测距。
        """
        start_time = time.time()

        try:
            # 检测
            detections = self.detector.detect(frame) if self.detector else []
            detection_time = time.time() - start_time

            # 测距
            distance_start = time.time()
            distances = []
            if self.distance_estimator:
                for det in detections:
                    result = self.distance_estimator.estimate_distance(
                        det, altitude=self.distance_estimator.current_altitude
                    )
                    distances.append(result)
            distance_time = time.time() - distance_start

            total_time = time.time() - start_time
            self.performance_monitor.processing_times.append(total_time)

            return {
                'detections': detections,
                'distances': distances,
                'timing': {
                    'detection_time': detection_time,
                    'distance_time': distance_time,
                    'total_time': total_time
                },
                'timestamp': time.time()
            }
        except Exception as e:
            self.logger.error(f"Error processing frame: {e}")
            return {
                'detections': [],
                'distances': [],
                'timing': {'total_time': time.time() - start_time},
                'error': str(e),
                'timestamp': time.time()
            }

    def _processing_worker(self):
        """异步帧处理工作线程"""
        while self.is_running:
            try:
                frame = self.frame_queue.get(timeout=1.0)
                results = self.process_frame(frame)
                try:
                    self.result_queue.put_nowait(results)
                except queue.Full:
                    try:
                        self.result_queue.get_nowait()
                        self.result_queue.put_nowait(results)
                    except queue.Empty:
                        pass
                self.frame_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Error in processing worker: {e}")

    def start_processing(self, source: Any = 0, async_mode: bool = True):
        """
        开始实时处理。

        :param source: 视频源（摄像头索引、视频文件路径或流 URL）
        :param async_mode: 是否使用异步处理
        """
        if not self.detector or not self.distance_estimator:
            self.logger.error("Models not initialized — call initialize_models(detector) first")
            return

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            self.logger.error(f"Failed to open video source: {source}")
            return

        width = self.camera_config.get('camera_params', {}).get('resolution', {}).get('width', 640)
        height = self.camera_config.get('camera_params', {}).get('resolution', {}).get('height', 480)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)

        self.is_running = True
        if async_mode:
            self.processing_thread = threading.Thread(target=self._processing_worker, daemon=True)
            self.processing_thread.start()

        self.logger.info(f"Started processing from source: {source}")

        try:
            while self.is_running:
                ret, frame = cap.read()
                if not ret:
                    break

                if async_mode:
                    try:
                        self.frame_queue.put_nowait(frame)
                    except queue.Full:
                        continue
                    try:
                        results = self.result_queue.get_nowait()
                        self._handle_results(frame, results)
                    except queue.Empty:
                        if self.show_visualization:
                            cv2.imshow('Drone Detection', frame)
                else:
                    results = self.process_frame(frame)
                    self._handle_results(frame, results)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self.save_results = not self.save_results
                elif key == ord('v'):
                    self.show_visualization = not self.show_visualization
        finally:
            self.stop_processing()
            cap.release()
            cv2.destroyAllWindows()

    def _handle_results(self, frame: np.ndarray, results: Dict[str, Any]):
        """处理结果：可视化和日志"""
        if 'error' in results:
            self.logger.error(f"Processing error: {results['error']}")
            return

        if self.show_visualization:
            vis_frame = self._create_visualization(frame, results)
            cv2.imshow('Drone Detection', vis_frame)

        timing = results.get('timing', {})
        total_time = timing.get('total_time', 0)
        if total_time > self.max_processing_time:
            self.logger.warning(f"Processing time {total_time:.3f}s exceeds threshold")

    def _create_visualization(self, frame: np.ndarray, results: dict) -> np.ndarray:
        """可视化检测和测距结果"""
        vis = frame.copy()
        detections = results.get('detections', [])
        distances = results.get('distances', [])

        for i, det in enumerate(detections):
            x1, y1, x2, y2 = map(int, det['bbox'])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{det.get('class', 'obj')}: {det.get('confidence', 0):.2f}"
            cv2.putText(vis, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if i < len(distances) and distances[i].get('valid'):
                dist_text = f"{distances[i]['distance']:.1f}m"
                cv2.putText(vis, dist_text, (x1, y1 - 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        timing = results.get('timing', {})
        total_time = timing.get('total_time', 0)
        fps = 1.0 / total_time if total_time > 0 else 0
        cv2.putText(vis, f"FPS: {fps:.1f} | {total_time*1000:.1f}ms", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        status = "REAL-TIME" if total_time < self.max_processing_time else "DELAYED"
        color = (0, 255, 0) if total_time < self.max_processing_time else (0, 0, 255)
        cv2.putText(vis, status, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        return vis

    def stop_processing(self):
        self.is_running = False
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=2.0)
        self.logger.info("Processing stopped")

    def get_performance_stats(self) -> Dict[str, Any]:
        return self.performance_monitor.get_performance_summary()
