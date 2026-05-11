"""
配置文件加载器
用于加载和管理YAML配置文件
"""

import yaml
from typing import Dict, Any
from pathlib import Path


class ConfigLoader:
    """配置文件加载器"""
    
    def __init__(self, config_dir: str = "config"):
        """
        初始化配置加载器
        
        Args:
            config_dir: 配置文件目录
        """
        self.config_dir = Path(config_dir)
        self._configs = {}
    
    def load_config(self, config_name: str) -> Dict[str, Any]:
        """
        加载指定的配置文件
        
        Args:
            config_name: 配置文件名（不含扩展名）
            
        Returns:
            配置字典
        """
        if config_name in self._configs:
            return self._configs[config_name]
        
        config_path = self.config_dir / f"{config_name}.yaml"
        
        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            self._configs[config_name] = config
            return config
            
        except yaml.YAMLError as e:
            raise ValueError(f"配置文件格式错误: {e}")
    
    def get_detection_config(self) -> Dict[str, Any]:
        """获取检测模型配置"""
        return self.load_config("detection")
    
    def get_distance_config(self) -> Dict[str, Any]:
        """获取测距算法配置"""
        return self.load_config("distance")
    
    def get_camera_config(self) -> Dict[str, Any]:
        """获取相机参数配置"""
        return self.load_config("camera")
    
    def get_nested_value(self, config: Dict[str, Any], key_path: str, default: Any = None) -> Any:
        """
        获取嵌套配置值
        
        Args:
            config: 配置字典
            key_path: 键路径，用点分隔，如 "model.input_size"
            default: 默认值
            
        Returns:
            配置值
        """
        keys = key_path.split('.')
        value = config
        
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default
    
    def update_config(self, config_name: str, updates: Dict[str, Any]) -> None:
        """
        更新配置
        
        Args:
            config_name: 配置文件名
            updates: 更新的配置项
        """
        config = self.load_config(config_name)
        config.update(updates)
        self._configs[config_name] = config
    
    def save_config(self, config_name: str, config: Dict[str, Any]) -> None:
        """
        保存配置到文件
        
        Args:
            config_name: 配置文件名
            config: 配置字典
        """
        config_path = self.config_dir / f"{config_name}.yaml"
        
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        
        self._configs[config_name] = config 