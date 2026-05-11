"""
性能监控工具
用于监控系统性能，确保实时性要求
"""

import time
import psutil
import threading
from typing import Dict, List, Optional, Callable
from collections import deque
import numpy as np


class PerformanceMonitor:
    """性能监控器"""
    
    def __init__(self, max_history: int = 100):
        """
        初始化性能监控器
        
        Args:
            max_history: 最大历史记录数量
        """
        self.max_history = max_history
        self.processing_times = deque(maxlen=max_history)
        self.fps_history = deque(maxlen=max_history)
        self.memory_usage = deque(maxlen=max_history)
        self.cpu_usage = deque(maxlen=max_history)
        
        self._start_time = None
        self._frame_count = 0
        self._last_fps_time = time.time()
        
        # 性能阈值
        self.max_processing_time = 0.5  # 500ms
        self.min_fps = 20
        self.max_memory_usage = 80  # 80%
        self.max_cpu_usage = 80  # 80%
        
        # 监控线程
        self._monitoring = False
        self._monitor_thread = None
    
    def start_timing(self) -> None:
        """开始计时"""
        self._start_time = time.time()
    
    def end_timing(self) -> float:
        """
        结束计时并记录处理时间
        
        Returns:
            处理时间（秒）
        """
        if self._start_time is None:
            return 0.0
        
        processing_time = time.time() - self._start_time
        self.processing_times.append(processing_time)
        self._start_time = None
        
        return processing_time
    
    def update_fps(self) -> float:
        """
        更新FPS计算
        
        Returns:
            当前FPS
        """
        current_time = time.time()
        self._frame_count += 1
        
        time_diff = current_time - self._last_fps_time
        
        if time_diff >= 1.0:  # 每秒更新一次FPS
            fps = self._frame_count / time_diff
            self.fps_history.append(fps)
            
            self._frame_count = 0
            self._last_fps_time = current_time
            
            return fps
        
        return self.get_current_fps()
    
    def get_current_fps(self) -> float:
        """获取当前FPS"""
        if not self.fps_history:
            return 0.0
        return self.fps_history[-1]
    
    def get_average_processing_time(self) -> float:
        """获取平均处理时间"""
        if not self.processing_times:
            return 0.0
        return np.mean(self.processing_times)
    
    def get_average_fps(self) -> float:
        """获取平均FPS"""
        if not self.fps_history:
            return 0.0
        return np.mean(self.fps_history)
    
    def get_system_stats(self) -> Dict[str, float]:
        """
        获取系统统计信息
        
        Returns:
            系统统计字典
        """
        # CPU使用率
        cpu_percent = psutil.cpu_percent(interval=0.1)
        self.cpu_usage.append(cpu_percent)
        
        # 内存使用率
        memory = psutil.virtual_memory()
        memory_percent = memory.percent
        self.memory_usage.append(memory_percent)
        
        return {
            'cpu_usage': cpu_percent,
            'memory_usage': memory_percent,
            'memory_available': memory.available / (1024**3),  # GB
            'memory_total': memory.total / (1024**3),  # GB
        }
    
    def check_performance_thresholds(self) -> Dict[str, bool]:
        """
        检查性能阈值
        
        Returns:
            性能检查结果
        """
        results = {
            'processing_time_ok': True,
            'fps_ok': True,
            'memory_ok': True,
            'cpu_ok': True
        }
        
        # 检查处理时间
        if self.processing_times:
            avg_processing_time = self.get_average_processing_time()
            results['processing_time_ok'] = avg_processing_time <= self.max_processing_time
        
        # 检查FPS
        current_fps = self.get_current_fps()
        results['fps_ok'] = current_fps >= self.min_fps
        
        # 检查内存使用率
        if self.memory_usage:
            current_memory = self.memory_usage[-1]
            results['memory_ok'] = current_memory <= self.max_memory_usage
        
        # 检查CPU使用率
        if self.cpu_usage:
            current_cpu = self.cpu_usage[-1]
            results['cpu_ok'] = current_cpu <= self.max_cpu_usage
        
        return results
    
    def get_performance_summary(self) -> Dict[str, float]:
        """
        获取性能摘要
        
        Returns:
            性能摘要字典
        """
        summary = {
            'avg_processing_time': self.get_average_processing_time(),
            'current_fps': self.get_current_fps(),
            'avg_fps': self.get_average_fps(),
            'current_memory_usage': self.memory_usage[-1] if self.memory_usage else 0.0,
            'current_cpu_usage': self.cpu_usage[-1] if self.cpu_usage else 0.0,
        }
        
        # 添加性能指标
        if self.processing_times:
            summary['min_processing_time'] = min(self.processing_times)
            summary['max_processing_time'] = max(self.processing_times)
            summary['std_processing_time'] = np.std(self.processing_times)
        
        return summary
    
    def start_monitoring(self, interval: float = 1.0) -> None:
        """
        开始后台监控
        
        Args:
            interval: 监控间隔（秒）
        """
        if self._monitoring:
            return
        
        self._monitoring = True
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            args=(interval,),
            daemon=True
        )
        self._monitor_thread.start()
    
    def stop_monitoring(self) -> None:
        """停止后台监控"""
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join()
    
    def _monitor_loop(self, interval: float) -> None:
        """监控循环"""
        while self._monitoring:
            self.get_system_stats()
            time.sleep(interval)
    
    def log_performance_warning(self, callback: Optional[Callable[[str], None]] = None) -> None:
        """
        记录性能警告
        
        Args:
            callback: 警告回调函数
        """
        thresholds = self.check_performance_thresholds()
        warnings = []
        
        if not thresholds['processing_time_ok']:
            avg_time = self.get_average_processing_time()
            warnings.append(f"处理时间过长: {avg_time:.3f}s > {self.max_processing_time}s")
        
        if not thresholds['fps_ok']:
            current_fps = self.get_current_fps()
            warnings.append(f"FPS过低: {current_fps:.1f} < {self.min_fps}")
        
        if not thresholds['memory_ok']:
            current_memory = self.memory_usage[-1] if self.memory_usage else 0
            warnings.append(f"内存使用率过高: {current_memory:.1f}% > {self.max_memory_usage}%")
        
        if not thresholds['cpu_ok']:
            current_cpu = self.cpu_usage[-1] if self.cpu_usage else 0
            warnings.append(f"CPU使用率过高: {current_cpu:.1f}% > {self.max_cpu_usage}%")
        
        for warning in warnings:
            if callback:
                callback(warning)
            else:
                print(f"[性能警告] {warning}")
    
    def reset_statistics(self) -> None:
        """重置统计信息"""
        self.processing_times.clear()
        self.fps_history.clear()
        self.memory_usage.clear()
        self.cpu_usage.clear()
        self._frame_count = 0
        self._last_fps_time = time.time()


class TimingContext:
    """计时上下文管理器"""
    
    def __init__(self, monitor: PerformanceMonitor, name: str = ""):
        """
        初始化计时上下文
        
        Args:
            monitor: 性能监控器
            name: 操作名称
        """
        self.monitor = monitor
        self.name = name
        self.start_time = None
    
    def __enter__(self):
        """进入上下文"""
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出上下文"""
        if self.start_time:
            processing_time = time.time() - self.start_time
            self.monitor.processing_times.append(processing_time)
            
            if self.name:
                print(f"[{self.name}] 处理时间: {processing_time:.3f}s") 