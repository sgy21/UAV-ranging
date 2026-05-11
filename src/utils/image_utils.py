"""
图像处理工具
包含图像预处理、后处理和可视化功能
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional, Union
from PIL import Image
import matplotlib.pyplot as plt


class ImageProcessor:
    """图像处理器"""
    
    def __init__(self):
        """初始化图像处理器"""
        pass
    
    @staticmethod
    def resize_image(image: np.ndarray, target_size: Tuple[int, int], 
                    keep_aspect_ratio: bool = True) -> Tuple[np.ndarray, float]:
        """
        调整图像大小
        
        Args:
            image: 输入图像
            target_size: 目标尺寸 (width, height)
            keep_aspect_ratio: 是否保持宽高比
            
        Returns:
            调整后的图像和缩放比例
        """
        h, w = image.shape[:2]
        target_w, target_h = target_size
        
        if keep_aspect_ratio:
            # 计算缩放比例
            scale = min(target_w / w, target_h / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            
            # 调整大小
            resized = cv2.resize(image, (new_w, new_h))
            
            # 创建目标尺寸的图像并居中放置
            result = np.zeros((target_h, target_w, 3), dtype=image.dtype)
            y_offset = (target_h - new_h) // 2
            x_offset = (target_w - new_w) // 2
            result[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
            
            return result, scale
        else:
            resized = cv2.resize(image, target_size)
            scale_x = target_w / w
            scale_y = target_h / h
            return resized, (scale_x, scale_y)
    
    @staticmethod
    def normalize_image(image: np.ndarray, mean: List[float] = [0.485, 0.456, 0.406],
                       std: List[float] = [0.229, 0.224, 0.225]) -> np.ndarray:
        """
        标准化图像
        
        Args:
            image: 输入图像 (0-255)
            mean: 均值
            std: 标准差
            
        Returns:
            标准化后的图像
        """
        image = image.astype(np.float32) / 255.0
        
        for i in range(3):
            image[:, :, i] = (image[:, :, i] - mean[i]) / std[i]
        
        return image
    
    @staticmethod
    def denormalize_image(image: np.ndarray, mean: List[float] = [0.485, 0.456, 0.406],
                         std: List[float] = [0.229, 0.224, 0.225]) -> np.ndarray:
        """
        反标准化图像
        
        Args:
            image: 标准化的图像
            mean: 均值
            std: 标准差
            
        Returns:
            反标准化后的图像 (0-255)
        """
        for i in range(3):
            image[:, :, i] = image[:, :, i] * std[i] + mean[i]
        
        image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
        return image
    
    @staticmethod
    def undistort_image(image: np.ndarray, camera_matrix: np.ndarray, 
                       dist_coeffs: np.ndarray) -> np.ndarray:
        """
        去畸变
        
        Args:
            image: 输入图像
            camera_matrix: 相机内参矩阵
            dist_coeffs: 畸变系数
            
        Returns:
            去畸变后的图像
        """
        return cv2.undistort(image, camera_matrix, dist_coeffs)
    
    @staticmethod
    def draw_detections(image: np.ndarray, detections: List[dict], 
                       class_names: List[str], colors: Optional[List[Tuple[int, int, int]]] = None) -> np.ndarray:
        """
        在图像上绘制检测结果
        
        Args:
            image: 输入图像
            detections: 检测结果列表
            class_names: 类别名称列表
            colors: 颜色列表
            
        Returns:
            绘制后的图像
        """
        result = image.copy()
        
        if colors is None:
            colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
        
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            class_id = detection['class_id']
            confidence = detection['confidence']
            
            # 选择颜色
            color = colors[class_id % len(colors)]
            
            # 绘制边界框
            cv2.rectangle(result, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            
            # 绘制标签
            label = f"{class_names[class_id]}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            cv2.rectangle(result, (int(x1), int(y1) - label_size[1] - 10),
                         (int(x1) + label_size[0], int(y1)), color, -1)
            cv2.putText(result, label, (int(x1), int(y1) - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return result
    
    @staticmethod
    def draw_distance_info(image: np.ndarray, distance: float, 
                          position: Tuple[int, int] = (10, 30)) -> np.ndarray:
        """
        在图像上绘制距离信息
        
        Args:
            image: 输入图像
            distance: 距离值
            position: 文字位置
            
        Returns:
            绘制后的图像
        """
        result = image.copy()
        
        # 绘制距离信息
        distance_text = f"Distance: {distance:.1f}m"
        cv2.putText(result, distance_text, position,
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        
        return result
    
    @staticmethod
    def create_bird_eye_view(image: np.ndarray, src_points: np.ndarray, 
                           dst_points: np.ndarray, output_size: Tuple[int, int]) -> np.ndarray:
        """
        创建鸟瞰图
        
        Args:
            image: 输入图像
            src_points: 源点坐标
            dst_points: 目标点坐标
            output_size: 输出尺寸
            
        Returns:
            鸟瞰图
        """
        # 计算透视变换矩阵
        M = cv2.getPerspectiveTransform(src_points.astype(np.float32), 
                                       dst_points.astype(np.float32))
        
        # 应用透视变换
        bird_eye = cv2.warpPerspective(image, M, output_size)
        
        return bird_eye
    
    @staticmethod
    def enhance_contrast(image: np.ndarray, alpha: float = 1.5, beta: int = 0) -> np.ndarray:
        """
        增强对比度
        
        Args:
            image: 输入图像
            alpha: 对比度控制参数
            beta: 亮度控制参数
            
        Returns:
            增强后的图像
        """
        return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    
    @staticmethod
    def apply_gaussian_blur(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """
        应用高斯模糊
        
        Args:
            image: 输入图像
            kernel_size: 核大小
            
        Returns:
            模糊后的图像
        """
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0) 