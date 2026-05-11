"""
距离估算器
实现基于几何的单目测距算法
"""

import numpy as np
import cv2
import math
from typing import List, Dict, Tuple, Optional, Union
from collections import deque

from .kalman_filter import KalmanFilter, AdaptiveKalmanFilter
from ..utils.config_loader import ConfigLoader
from ..utils.geometry_utils import GeometryCalculator
from ..utils.performance_monitor import PerformanceMonitor, TimingContext
from ..ranging import CameraParams


class DistanceEstimator:
    """距离估算器"""
    
    def __init__(self, config_path: str = "config"):
        """
        初始化距离估算器
        
        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        self.config_loader = ConfigLoader(config_path)
        self.distance_config = self.config_loader.get_distance_config()
        self.camera_config = self.config_loader.get_camera_config()
        
        # 初始化几何计算器
        self.geometry_calc = GeometryCalculator()
        
        # 初始化性能监控器
        self.performance_monitor = PerformanceMonitor()
        
        # 相机参数
        self._setup_camera_parameters()
        
        # 跑道参数
        self._setup_runway_parameters()
        
        # 距离估算参数
        self._setup_distance_parameters()
        
        # 滤波器
        self._setup_filters()
        
        # 历史记录
        self.distance_history = deque(maxlen=50)
        self.confidence_history = deque(maxlen=50)
        
    def _setup_camera_parameters(self) -> None:
        """从 camera.yaml 加载相机参数（使用规范 CameraParams）"""
        camera_params = self.camera_config.get('camera_params', {})
        intrinsic = camera_params.get('intrinsic', {})
        resolution = camera_params.get('resolution', {})

        self.fx = intrinsic.get('fx', 800.0)
        self.fy = intrinsic.get('fy', 800.0)
        self.cx = intrinsic.get('cx', 320.0)
        self.cy = intrinsic.get('cy', 240.0)
        self.width = resolution.get('width', 640)
        self.height = resolution.get('height', 480)

        dist_coeffs = np.array(camera_params.get('distortion', [0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float32)

        extrinsic = camera_params.get('extrinsic', {})
        rot = np.array(extrinsic.get('rotation_matrix', [[1,0,0],[0,1,0],[0,0,1]]), dtype=np.float32)
        trans = np.array(extrinsic.get('translation', [0.0, 0.0, 0.0]), dtype=np.float32)

        self.camera_params = CameraParams(
            fx=self.fx, fy=self.fy, cx=self.cx, cy=self.cy,
            width=self.width, height=self.height,
            distortion=dist_coeffs,
            extrinsic_rotation=rot,
            extrinsic_translation=trans,
        )
        self.camera_matrix = self.camera_params.camera_matrix
        self.dist_coeffs = dist_coeffs

        # 无人机参数
        drone_params = self.camera_config.get('drone_params', {})
        altitude_range = drone_params.get('altitude_range', {})
        camera_mount = drone_params.get('camera_mount', {})

        self.min_altitude = altitude_range.get('min', 50.0)
        self.max_altitude = altitude_range.get('max', 500.0)
        self.camera_pitch = math.radians(camera_mount.get('pitch', -30.0))
        self.camera_roll = math.radians(camera_mount.get('roll', 0.0))
        self.camera_yaw = math.radians(camera_mount.get('yaw', 0.0))
        
    def _setup_runway_parameters(self) -> None:
        """设置跑道参数"""
        runway_config = self.distance_config.get('runway', {})
        
        self.runway_width = runway_config.get('width', 45.0)
        self.runway_length = runway_config.get('length', 3000.0)
        self.marking_width = runway_config.get('marking_width', 0.9)
        
    def _setup_distance_parameters(self) -> None:
        """设置距离估算参数"""
        distance_config = self.distance_config.get('distance_estimation', {})
        
        self.estimation_method = distance_config.get('method', 'perspective_transform')
        
        # 几何参数
        geometric_config = distance_config.get('geometric', {})
        self.max_distance = geometric_config.get('max_distance', 5000.0)
        self.min_distance = geometric_config.get('min_distance', 10.0)
        self.confidence_threshold = geometric_config.get('confidence_threshold', 0.7)
        
    def _setup_filters(self) -> None:
        """设置滤波器"""
        filter_config = self.distance_config.get('filtering', {})
        
        # 卡尔曼滤波器
        kalman_config = filter_config.get('kalman_filter', {})
        if kalman_config.get('enabled', True):
            process_noise = kalman_config.get('process_noise', 0.1)
            measurement_noise = kalman_config.get('measurement_noise', 1.0)
            initial_uncertainty = kalman_config.get('initial_uncertainty', 10.0)
            
            self.kalman_filter = AdaptiveKalmanFilter(
                process_noise=process_noise,
                measurement_noise=measurement_noise,
                initial_uncertainty=initial_uncertainty
            )
        else:
            self.kalman_filter = None
        
        # 移动平均滤波
        ma_config = filter_config.get('moving_average', {})
        self.use_moving_average = ma_config.get('enabled', True)
        self.ma_window_size = ma_config.get('window_size', 5)
        
        # 异常值检测
        outlier_config = filter_config.get('outlier_detection', {})
        self.use_outlier_detection = outlier_config.get('enabled', True)
        self.outlier_threshold = outlier_config.get('threshold', 3.0)
        
    def estimate_distance(self, detection: Dict, altitude: float = 100.0, 
                         timestamp: Optional[float] = None) -> Dict:
        """
        估算到跑道的距离
        
        Args:
            detection: 跑道检测结果
            altitude: 无人机高度
            timestamp: 时间戳
            
        Returns:
            距离估算结果
        """
        with TimingContext(self.performance_monitor, "distance_estimation"):
            # 获取检测边界框
            bbox = detection.get('bbox', [])
            if len(bbox) != 4:
                return self._create_error_result("无效的边界框")
            
            confidence = detection.get('confidence', 0.0)
            if confidence < self.confidence_threshold:
                return self._create_error_result("检测置信度过低")
            
            # 多种方法估算距离
            distances = []
            methods = []
            
            # 方法1: 透视几何
            try:
                dist_perspective = self._estimate_distance_perspective(bbox, altitude)
                if self._is_valid_distance(dist_perspective):
                    distances.append(dist_perspective)
                    methods.append("perspective")
            except Exception as e:
                print(f"透视几何方法失败: {e}")
            
            # 方法2: 基于跑道宽度
            try:
                dist_width = self._estimate_distance_from_width(bbox)
                if self._is_valid_distance(dist_width):
                    distances.append(dist_width)
                    methods.append("width_based")
            except Exception as e:
                print(f"宽度方法失败: {e}")
            
            # 方法3: 基于面积
            try:
                dist_area = self._estimate_distance_from_area(bbox, altitude)
                if self._is_valid_distance(dist_area):
                    distances.append(dist_area)
                    methods.append("area_based")
            except Exception as e:
                print(f"面积方法失败: {e}")
            
            if not distances:
                return self._create_error_result("所有距离估算方法都失败")
            
            # 融合多种方法的结果
            raw_distance = self._fuse_distance_estimates(distances, methods)
            
            # 应用滤波
            filtered_distance = self._apply_filtering(raw_distance, timestamp)
            
            # 计算置信度
            estimation_confidence = self._calculate_confidence(distances, confidence)
            
            # 更新历史记录
            self.distance_history.append(filtered_distance)
            self.confidence_history.append(estimation_confidence)
            
            # 创建结果
            result = {
                'distance': filtered_distance,
                'raw_distance': raw_distance,
                'confidence': estimation_confidence,
                'methods_used': methods,
                'individual_distances': dict(zip(methods, distances)),
                'altitude': altitude,
                'processing_time': self.performance_monitor.get_average_processing_time(),
                'valid': True,
                'error': None
            }
            
            return result
    
    def _estimate_distance_perspective(self, bbox: List[float], altitude: float) -> float:
        """
        基于透视几何估算距离
        
        Args:
            bbox: 边界框 [x1, y1, x2, y2]
            altitude: 高度
            
        Returns:
            距离估算值
        """
        x1, y1, x2, y2 = bbox
        
        # 计算跑道中心点
        center_u = (x1 + x2) / 2
        center_v = (y1 + y2) / 2
        
        # 使用透视几何计算距离
        distance = self.geometry_calc.calculate_perspective_distance(
            np.array([center_u, center_v]),
            self.camera_matrix,
            altitude,
            self.camera_pitch
        )
        
        return distance
    
    def _estimate_distance_from_width(self, bbox: List[float]) -> float:
        """
        基于跑道宽度估算距离
        
        Args:
            bbox: 边界框 [x1, y1, x2, y2]
            
        Returns:
            距离估算值
        """
        x1, y1, x2, y2 = bbox
        
        # 计算像素宽度
        pixel_width = x2 - x1
        
        # 基于相似三角形原理
        # distance = (real_width * focal_length) / pixel_width
        distance = (self.runway_width * self.fx) / pixel_width
        
        return distance
    
    def _estimate_distance_from_area(self, bbox: List[float], altitude: float) -> float:
        """
        基于跑道面积估算距离
        
        Args:
            bbox: 边界框 [x1, y1, x2, y2]
            altitude: 高度
            
        Returns:
            距离估算值
        """
        x1, y1, x2, y2 = bbox
        
        # 计算像素面积
        pixel_area = (x2 - x1) * (y2 - y1)
        
        # 估算实际面积（基于高度和视角）
        # 这是一个简化的模型，实际应用中可能需要更复杂的计算
        view_angle = abs(self.camera_pitch)
        area_scale = altitude * math.tan(view_angle)
        
        # 估算距离
        distance = math.sqrt(pixel_area * area_scale)
        
        return distance
    
    def _fuse_distance_estimates(self, distances: List[float], methods: List[str]) -> float:
        """
        融合多种方法的距离估算结果
        
        Args:
            distances: 距离列表
            methods: 方法列表
            
        Returns:
            融合后的距离
        """
        if len(distances) == 1:
            return distances[0]
        
        # 定义方法权重
        method_weights = {
            'perspective': 0.5,
            'width_based': 0.3,
            'area_based': 0.2
        }
        
        # 计算加权平均
        total_weight = 0
        weighted_sum = 0
        
        for distance, method in zip(distances, methods):
            weight = method_weights.get(method, 0.1)
            weighted_sum += distance * weight
            total_weight += weight
        
        if total_weight > 0:
            return weighted_sum / total_weight
        else:
            return np.mean(distances)
    
    def _apply_filtering(self, distance: float, timestamp: Optional[float] = None) -> float:
        """
        应用滤波算法
        
        Args:
            distance: 原始距离
            timestamp: 时间戳
            
        Returns:
            滤波后的距离
        """
        # 异常值检测
        if self.use_outlier_detection and len(self.distance_history) > 3:
            recent_distances = list(self.distance_history)[-5:]
            mean_dist = np.mean(recent_distances)
            std_dist = np.std(recent_distances)
            
            if abs(distance - mean_dist) > self.outlier_threshold * std_dist:
                # 异常值，使用历史平均值
                distance = mean_dist
        
        # 卡尔曼滤波
        if self.kalman_filter is not None:
            dt = 1.0  # 默认时间步长
            if timestamp is not None and len(self.distance_history) > 0:
                # 计算实际时间步长
                dt = min(timestamp - getattr(self, '_last_timestamp', timestamp), 1.0)
            
            filtered_distance, _ = self.kalman_filter.filter(distance, dt)
            self._last_timestamp = timestamp
            return filtered_distance
        
        # 移动平均滤波
        if self.use_moving_average and len(self.distance_history) > 0:
            recent_distances = list(self.distance_history)[-self.ma_window_size:]
            recent_distances.append(distance)
            return np.mean(recent_distances)
        
        return distance
    
    def _calculate_confidence(self, distances: List[float], detection_confidence: float) -> float:
        """
        计算距离估算的置信度
        
        Args:
            distances: 距离列表
            detection_confidence: 检测置信度
            
        Returns:
            估算置信度
        """
        # 基础置信度来自检测
        base_confidence = detection_confidence
        
        # 如果有多个方法，检查一致性
        if len(distances) > 1:
            std_dev = np.std(distances)
            mean_dist = np.mean(distances)
            
            # 相对标准差
            relative_std = std_dev / mean_dist if mean_dist > 0 else 1.0
            
            # 一致性越高，置信度越高
            consistency_factor = max(0.1, 1.0 - relative_std)
            base_confidence *= consistency_factor
        
        # 历史一致性
        if len(self.distance_history) > 3:
            recent_distances = list(self.distance_history)[-5:]
            current_distance = np.mean(distances)
            
            # 与历史的一致性
            hist_mean = np.mean(recent_distances)
            hist_std = np.std(recent_distances)
            
            if hist_std > 0:
                z_score = abs(current_distance - hist_mean) / hist_std
                history_factor = max(0.1, 1.0 - z_score / 3.0)
                base_confidence *= history_factor
        
        return min(1.0, max(0.0, base_confidence))
    
    def _is_valid_distance(self, distance: float) -> bool:
        """
        检查距离是否有效
        
        Args:
            distance: 距离值
            
        Returns:
            是否有效
        """
        return (self.min_distance <= distance <= self.max_distance and 
                not math.isnan(distance) and 
                not math.isinf(distance))
    
    def _create_error_result(self, error_message: str) -> Dict:
        """
        创建错误结果
        
        Args:
            error_message: 错误信息
            
        Returns:
            错误结果字典
        """
        return {
            'distance': 0.0,
            'raw_distance': 0.0,
            'confidence': 0.0,
            'methods_used': [],
            'individual_distances': {},
            'altitude': 0.0,
            'processing_time': 0.0,
            'valid': False,
            'error': error_message
        }
    
    def estimate_batch_distances(self, detections: List[Dict], 
                                altitudes: List[float]) -> List[Dict]:
        """
        批量估算距离
        
        Args:
            detections: 检测结果列表
            altitudes: 高度列表
            
        Returns:
            距离估算结果列表
        """
        results = []
        
        for detection, altitude in zip(detections, altitudes):
            result = self.estimate_distance(detection, altitude)
            results.append(result)
        
        return results
    
    def get_distance_statistics(self) -> Dict:
        """
        获取距离统计信息
        
        Returns:
            统计信息字典
        """
        if not self.distance_history:
            return {}
        
        distances = list(self.distance_history)
        confidences = list(self.confidence_history)
        
        stats = {
            'mean_distance': np.mean(distances),
            'std_distance': np.std(distances),
            'min_distance': np.min(distances),
            'max_distance': np.max(distances),
            'median_distance': np.median(distances),
            'mean_confidence': np.mean(confidences) if confidences else 0.0,
            'num_measurements': len(distances)
        }
        
        return stats
    
    def reset_filters(self) -> None:
        """重置滤波器"""
        if self.kalman_filter is not None:
            self.kalman_filter.reset()
        
        self.distance_history.clear()
        self.confidence_history.clear()
    
    def update_camera_parameters(self, camera_matrix: np.ndarray, 
                                dist_coeffs: np.ndarray) -> None:
        """
        更新相机参数
        
        Args:
            camera_matrix: 相机内参矩阵
            dist_coeffs: 畸变系数
        """
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        
        # 更新内参
        self.fx = camera_matrix[0, 0]
        self.fy = camera_matrix[1, 1]
        self.cx = camera_matrix[0, 2]
        self.cy = camera_matrix[1, 2]
    
    def set_altitude(self, altitude: float) -> None:
        """
        设置当前高度
        
        Args:
            altitude: 高度值
        """
        self.current_altitude = altitude
    
    def get_performance_stats(self) -> Dict:
        """
        获取性能统计信息
        
        Returns:
            性能统计字典
        """
        return self.performance_monitor.get_performance_summary() 