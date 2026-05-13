"""
数据交换相关的数据类型定义。
"""
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum


class CouplingDirection(Enum):
    """
    耦合方向枚举。
    """
    FORWARD = "forward"      # 从前置求解器到后置求解器
    BACKWARD = "backward"    # 从后置求解器到前置求解器
    BIDIRECTIONAL = "bidirectional"  # 双向耦合


@dataclass
class CouplingInterface:
    """
    耦合接口定义。
    
    定义两个求解器之间的耦合关系，包括交换的场、方向和转换函数。
    
    Attributes:
        source_solver (str): 源求解器名称
        target_solver (str): 目标求解器名称
        field_mapping (Dict[str, str]): 场映射关系，{源场名: 目标场名}
        direction (CouplingDirection): 耦合方向
        transform_functions (Dict[str, Callable]): 可选的场转换函数字典
        is_active (bool): 该接口是否激活
    """
    
    source_solver: str
    target_solver: str
    field_mapping: Dict[str, str]
    direction: CouplingDirection = CouplingDirection.FORWARD
    transform_functions: Dict[str, Callable] = field(default_factory=dict)
    is_active: bool = True
    
    def get_source_fields(self) -> List[str]:
        """
        获取源场列表。
        
        Returns:
            List[str]: 源场名列表
        """
        return list(self.field_mapping.keys())
    
    def get_target_fields(self) -> List[str]:
        """
        获取目标场列表。
        
        Returns:
            List[str]: 目标场名列表
        """
        return list(self.field_mapping.values())
    
    def has_transform(self, field_name: str) -> bool:
        """
        检查指定场是否有转换函数。
        
        Args:
            field_name: 源场名
            
        Returns:
            bool: 是否有转换函数
        """
        return field_name in self.transform_functions
    
    def apply_transform(self, field_name: str, data: Any) -> Any:
        """
        应用场转换函数。
        
        Args:
            field_name: 源场名
            data: 原始数据
            
        Returns:
            Any: 转换后的数据
        """
        if self.has_transform(field_name):
            return self.transform_functions[field_name](data)
        return data
