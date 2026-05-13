from abc import ABC, abstractmethod
from typing import Dict, Any, Optional


class ModelBase(ABC):
    """
    所有物理模型的基类。
    
    该类定义了模型的基本接口，用于表示如燃烧模型、蠕变模型等可插拔的物理模型。
    模型可以在求解过程中被调用，提供额外的物理机制。
    
    Attributes:
        name (str): 模型名称
        model_type (str): 模型类型（如 'combustion', 'creep'）
        parameters (Dict[str, Any]): 模型参数
        is_initialized (bool): 是否初始化
    """
    
    def __init__(self, name: str, model_type: str, parameters: Optional[Dict[str, Any]] = None):
        """
        初始化模型基类。
        
        Args:
            name: 模型名称
            model_type: 模型类型
            parameters: 模型参数，默认为空字典
        """
        self.name = name
        self.model_type = model_type
        self.parameters = parameters or {}
        self.is_initialized = False
    
    @abstractmethod
    def initialize(self, solver_state: Dict[str, Any]) -> None:
        """
        初始化模型。
        
        Args:
            solver_state: 求解器状态信息，包含网格、材料属性等
        """
        self.is_initialized = True
    
    @abstractmethod
    def evaluate(self, input_fields: Dict[str, Any]) -> Dict[str, Any]:
        """
        评估模型，根据输入场计算输出。
        
        Args:
            input_fields: 输入场数据字典
            
        Returns:
            Dict[str, Any]: 计算结果字典
        """
        if not self.is_initialized:
            raise RuntimeError(f"Model '{self.name}' not initialized. Call initialize() first.")
        return {}
    
    @abstractmethod
    def get_input_fields(self) -> list:
        """
        返回模型需要的输入场列表。
        
        Returns:
            list: 输入场名称列表
        """
        return []
    
    @abstractmethod
    def get_output_fields(self) -> list:
        """
        返回模型产生的输出场列表。
        
        Returns:
            list: 输出场名称列表
        """
        return []
    
    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name='{self.name}' type='{self.model_type}'>"
