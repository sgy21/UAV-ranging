"""
卡尔曼滤波器
用于平滑距离测量结果
"""

import numpy as np
from typing import Optional, Tuple


class KalmanFilter:
    """一维卡尔曼滤波器，用于距离测量平滑"""
    
    def __init__(self, process_noise: float = 0.1, measurement_noise: float = 1.0,
                 initial_estimate: float = 100.0, initial_uncertainty: float = 10.0):
        """
        初始化卡尔曼滤波器
        
        Args:
            process_noise: 过程噪声方差
            measurement_noise: 测量噪声方差
            initial_estimate: 初始状态估计
            initial_uncertainty: 初始不确定性
        """
        # 状态变量 [位置, 速度]
        self.x = np.array([initial_estimate, 0.0])  # 状态向量
        
        # 状态协方差矩阵
        self.P = np.array([
            [initial_uncertainty, 0.0],
            [0.0, 1.0]
        ])
        
        # 状态转移矩阵 (假设匀速运动模型)
        self.F = np.array([
            [1.0, 1.0],  # dt = 1 (单位时间步长)
            [0.0, 1.0]
        ])
        
        # 过程噪声协方差矩阵
        self.Q = np.array([
            [process_noise, 0.0],
            [0.0, process_noise]
        ])
        
        # 观测矩阵 (只观测位置)
        self.H = np.array([[1.0, 0.0]])
        
        # 测量噪声协方差
        self.R = np.array([[measurement_noise]])
        
        # 单位矩阵
        self.I = np.eye(2)
        
        self.initialized = False
    
    def predict(self, dt: float = 1.0) -> Tuple[float, float]:
        """
        预测步骤
        
        Args:
            dt: 时间步长
            
        Returns:
            预测的位置和不确定性
        """
        # 更新状态转移矩阵的时间步长
        self.F[0, 1] = dt
        
        # 状态预测
        self.x = self.F @ self.x
        
        # 协方差预测
        self.P = self.F @ self.P @ self.F.T + self.Q
        
        return self.x[0], self.P[0, 0]
    
    def update(self, measurement: float) -> Tuple[float, float]:
        """
        更新步骤
        
        Args:
            measurement: 测量值
            
        Returns:
            更新后的位置和不确定性
        """
        if not self.initialized:
            # 第一次测量，初始化状态
            self.x[0] = measurement
            self.initialized = True
            return self.x[0], self.P[0, 0]
        
        # 计算卡尔曼增益
        S = self.H @ self.P @ self.H.T + self.R  # 创新协方差
        K = self.P @ self.H.T @ np.linalg.inv(S)  # 卡尔曼增益
        
        # 计算创新 (测量残差)
        y = measurement - self.H @ self.x
        
        # 状态更新
        self.x = self.x + K @ y
        
        # 协方差更新
        self.P = (self.I - K @ self.H) @ self.P
        
        return self.x[0], self.P[0, 0]
    
    def filter(self, measurement: float, dt: float = 1.0) -> Tuple[float, float]:
        """
        完整的滤波步骤（预测 + 更新）
        
        Args:
            measurement: 测量值
            dt: 时间步长
            
        Returns:
            滤波后的位置和不确定性
        """
        # 预测步骤
        self.predict(dt)
        
        # 更新步骤
        return self.update(measurement)
    
    def get_state(self) -> Tuple[float, float, float]:
        """
        获取当前状态
        
        Returns:
            位置、速度和不确定性
        """
        return self.x[0], self.x[1], self.P[0, 0]
    
    def get_position(self) -> float:
        """获取当前位置估计"""
        return self.x[0]
    
    def get_velocity(self) -> float:
        """获取当前速度估计"""
        return self.x[1]
    
    def get_uncertainty(self) -> float:
        """获取当前位置不确定性"""
        return self.P[0, 0]
    
    def reset(self, initial_estimate: float = 100.0, initial_uncertainty: float = 10.0) -> None:
        """
        重置滤波器
        
        Args:
            initial_estimate: 初始状态估计
            initial_uncertainty: 初始不确定性
        """
        self.x = np.array([initial_estimate, 0.0])
        self.P = np.array([
            [initial_uncertainty, 0.0],
            [0.0, 1.0]
        ])
        self.initialized = False
    
    def set_process_noise(self, process_noise: float) -> None:
        """
        设置过程噪声
        
        Args:
            process_noise: 过程噪声方差
        """
        self.Q = np.array([
            [process_noise, 0.0],
            [0.0, process_noise]
        ])
    
    def set_measurement_noise(self, measurement_noise: float) -> None:
        """
        设置测量噪声
        
        Args:
            measurement_noise: 测量噪声方差
        """
        self.R = np.array([[measurement_noise]])
    
    def is_stable(self, threshold: float = 0.1) -> bool:
        """
        检查滤波器是否稳定
        
        Args:
            threshold: 稳定性阈值
            
        Returns:
            是否稳定
        """
        return self.get_uncertainty() < threshold


class AdaptiveKalmanFilter(KalmanFilter):
    """自适应卡尔曼滤波器"""
    
    def __init__(self, process_noise: float = 0.1, measurement_noise: float = 1.0,
                 initial_estimate: float = 100.0, initial_uncertainty: float = 10.0,
                 adaptation_rate: float = 0.1):
        """
        初始化自适应卡尔曼滤波器
        
        Args:
            process_noise: 初始过程噪声方差
            measurement_noise: 初始测量噪声方差
            initial_estimate: 初始状态估计
            initial_uncertainty: 初始不确定性
            adaptation_rate: 自适应速率
        """
        super().__init__(process_noise, measurement_noise, initial_estimate, initial_uncertainty)
        
        self.adaptation_rate = adaptation_rate
        self.innovation_history = []
        self.max_history = 10
        
        # 自适应参数
        self.base_process_noise = process_noise
        self.base_measurement_noise = measurement_noise
    
    def update(self, measurement: float) -> Tuple[float, float]:
        """
        自适应更新步骤
        
        Args:
            measurement: 测量值
            
        Returns:
            更新后的位置和不确定性
        """
        if not self.initialized:
            return super().update(measurement)
        
        # 计算创新
        innovation = measurement - self.H @ self.x
        self.innovation_history.append(abs(innovation[0]))
        
        # 保持历史记录长度
        if len(self.innovation_history) > self.max_history:
            self.innovation_history.pop(0)
        
        # 自适应调整噪声参数
        if len(self.innovation_history) >= 3:
            avg_innovation = np.mean(self.innovation_history)
            
            # 根据创新大小调整测量噪声
            if avg_innovation > 2.0:  # 测量不稳定
                self.R[0, 0] = self.base_measurement_noise * (1 + avg_innovation * self.adaptation_rate)
            else:
                self.R[0, 0] = self.base_measurement_noise
        
        return super().update(measurement)


class MultiModelKalmanFilter:
    """多模型卡尔曼滤波器，用于处理不同运动模式"""
    
    def __init__(self, models: list = None):
        """
        初始化多模型卡尔曼滤波器
        
        Args:
            models: 模型列表，每个模型是一个KalmanFilter实例
        """
        if models is None:
            # 默认创建三个模型：静止、慢速、快速
            self.models = [
                KalmanFilter(process_noise=0.01, measurement_noise=1.0),  # 静止模型
                KalmanFilter(process_noise=0.1, measurement_noise=1.0),   # 慢速模型
                KalmanFilter(process_noise=1.0, measurement_noise=1.0)    # 快速模型
            ]
        else:
            self.models = models
        
        # 模型概率
        self.model_probabilities = np.ones(len(self.models)) / len(self.models)
        
        # 模型转移矩阵
        n_models = len(self.models)
        self.transition_matrix = np.ones((n_models, n_models)) * 0.05
        np.fill_diagonal(self.transition_matrix, 0.9)  # 保持当前模型的概率
        
        self.current_best_model = 0
    
    def filter(self, measurement: float, dt: float = 1.0) -> Tuple[float, float]:
        """
        多模型滤波
        
        Args:
            measurement: 测量值
            dt: 时间步长
            
        Returns:
            融合后的位置和不确定性
        """
        # 对每个模型进行滤波
        estimates = []
        uncertainties = []
        likelihoods = []
        
        for i, model in enumerate(self.models):
            # 预测
            pred_pos, pred_unc = model.predict(dt)
            
            # 计算似然度
            innovation = measurement - pred_pos
            likelihood = np.exp(-0.5 * innovation**2 / (pred_unc + model.R[0, 0]))
            likelihoods.append(likelihood)
            
            # 更新
            est_pos, est_unc = model.update(measurement)
            estimates.append(est_pos)
            uncertainties.append(est_unc)
        
        # 更新模型概率
        likelihoods = np.array(likelihoods)
        self.model_probabilities = self.model_probabilities * likelihoods
        self.model_probabilities /= np.sum(self.model_probabilities)
        
        # 选择最佳模型
        self.current_best_model = np.argmax(self.model_probabilities)
        
        # 融合估计结果
        estimates = np.array(estimates)
        uncertainties = np.array(uncertainties)
        
        fused_estimate = np.sum(estimates * self.model_probabilities)
        fused_uncertainty = np.sum(uncertainties * self.model_probabilities)
        
        return fused_estimate, fused_uncertainty
    
    def get_best_model_estimate(self) -> Tuple[float, float]:
        """
        获取最佳模型的估计
        
        Returns:
            最佳模型的位置和不确定性
        """
        best_model = self.models[self.current_best_model]
        return best_model.get_position(), best_model.get_uncertainty()
    
    def get_model_probabilities(self) -> np.ndarray:
        """获取模型概率"""
        return self.model_probabilities.copy() 