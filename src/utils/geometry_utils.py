"""
几何计算工具
包含单目测距所需的几何计算函数
"""

from typing import List, Optional
import numpy as np
import cv2
import math


class GeometryCalculator:
    """几何计算器"""
    
    def __init__(self):
        """初始化几何计算器"""
        pass
    
    @staticmethod
    def create_camera_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
        """
        创建相机内参矩阵
        
        Args:
            fx, fy: 焦距
            cx, cy: 主点坐标
            
        Returns:
            相机内参矩阵
        """
        return np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float32)
    
    @staticmethod
    def pixel_to_camera_coords(pixel_coords: np.ndarray, camera_matrix: np.ndarray, 
                              depth: float = 1.0) -> np.ndarray:
        """
        像素坐标转相机坐标
        
        Args:
            pixel_coords: 像素坐标 [u, v]
            camera_matrix: 相机内参矩阵
            depth: 深度值
            
        Returns:
            相机坐标 [x, y, z]
        """
        fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
        cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
        
        u, v = pixel_coords
        x = (u - cx) * depth / fx
        y = (v - cy) * depth / fy
        z = depth
        
        return np.array([x, y, z])
    
    @staticmethod
    def camera_to_world_coords(camera_coords: np.ndarray, rotation_matrix: np.ndarray,
                              translation_vector: np.ndarray) -> np.ndarray:
        """
        相机坐标转世界坐标
        
        Args:
            camera_coords: 相机坐标
            rotation_matrix: 旋转矩阵
            translation_vector: 平移向量
            
        Returns:
            世界坐标
        """
        return rotation_matrix @ camera_coords + translation_vector
    
    @staticmethod
    def calculate_distance_to_plane(point: np.ndarray, plane_normal: np.ndarray,
                                   plane_point: np.ndarray) -> float:
        """
        计算点到平面的距离
        
        Args:
            point: 点坐标
            plane_normal: 平面法向量
            plane_point: 平面上一点
            
        Returns:
            距离
        """
        # 平面方程: n·(p - p0) = 0
        # 点到平面距离: |n·(point - plane_point)| / |n|
        diff = point - plane_point
        distance = abs(np.dot(plane_normal, diff)) / np.linalg.norm(plane_normal)
        return distance
    
    @staticmethod
    def intersect_ray_with_plane(ray_origin: np.ndarray, ray_direction: np.ndarray,
                                plane_normal: np.ndarray, plane_point: np.ndarray) -> Optional[np.ndarray]:
        """
        计算射线与平面的交点
        
        Args:
            ray_origin: 射线起点
            ray_direction: 射线方向
            plane_normal: 平面法向量
            plane_point: 平面上一点
            
        Returns:
            交点坐标，如果平行则返回None
        """
        # 射线方程: p = ray_origin + t * ray_direction
        # 平面方程: plane_normal · (p - plane_point) = 0
        
        denominator = np.dot(plane_normal, ray_direction)
        
        if abs(denominator) < 1e-6:  # 射线与平面平行
            return None
        
        t = np.dot(plane_normal, plane_point - ray_origin) / denominator
        
        if t < 0:  # 交点在射线起点后方
            return None
        
        intersection = ray_origin + t * ray_direction
        return intersection
    
    @staticmethod
    def calculate_perspective_distance(pixel_coords: np.ndarray, camera_matrix: np.ndarray,
                                     camera_height: float, camera_pitch: float) -> float:
        """
        基于透视几何计算距离
        
        Args:
            pixel_coords: 像素坐标 [u, v]
            camera_matrix: 相机内参矩阵
            camera_height: 相机高度
            camera_pitch: 相机俯仰角（弧度）
            
        Returns:
            距离
        """
        fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
        cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
        
        u, v = pixel_coords
        
        # 计算射线方向
        x_cam = (u - cx) / fx
        y_cam = (v - cy) / fy
        z_cam = 1.0
        
        # 考虑相机俯仰角
        cos_pitch = math.cos(camera_pitch)
        sin_pitch = math.sin(camera_pitch)
        
        # 旋转到世界坐标系
        x_world = x_cam
        y_world = y_cam * cos_pitch - z_cam * sin_pitch
        z_world = y_cam * sin_pitch + z_cam * cos_pitch
        
        # 计算与地面的交点
        if z_world >= 0:  # 射线向上，不会与地面相交
            return float('inf')
        
        # 地面高度为0，相机高度为camera_height
        t = -camera_height / z_world
        
        # 计算地面交点
        ground_x = x_world * t
        ground_y = y_world * t
        
        # 计算距离
        distance = math.sqrt(ground_x**2 + ground_y**2)
        return distance
    
    
