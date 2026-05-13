from abc import ABC, abstractmethod
from typing import Dict, Any, Optional

# 依赖倒置：接口层依赖 types 中的抽象协议，而非 core 中的具体实现
from ..types import FieldManagerProtocol


class SolverBase(ABC):
    """
    所有物理场求解器的基类。
    
    该类定义了求解器的基本接口，包括初始化、求解、更新场数据等方法。
    所有具体的求解器都必须继承该类并实现抽象方法。
    
    Attributes:
        name (str): 求解器名称
        solver_type (str): 求解器类型（如 'heat', 'fluid', 'structure'）
        field_manager (Optional[FieldManagerProtocol]): 场数据管理器
        parameters (Dict[str, Any]): 求解器参数
        is_initialized (bool): 是否初始化
        is_converged (bool): 当前迭代是否收敛
    """
    
    def __init__(self, name: str, solver_type: str, parameters: Optional[Dict[str, Any]] = None):
        """
        初始化求解器基类。
        
        Args:
            name: 求解器名称
            solver_type: 求解器类型
            parameters: 求解器参数，默认为空字典
        """
        self.name = name
        self.solver_type = solver_type
        self.parameters = parameters or {}
        self.field_manager: Optional[FieldManagerProtocol] = None
        self.is_initialized = False
        self.is_converged = False
        self._iteration_count = 0
    
    @abstractmethod
    def initialize(self, field_manager: FieldManagerProtocol) -> None:
        """
        初始化求解器，设置场数据管理器。
        
        Args:
            field_manager: 场数据管理器实例
        """
        self.field_manager = field_manager
        self.is_initialized = True
    
    @abstractmethod
    def solve(self, time_step: float = 0.0) -> bool:
        """
        执行一次求解。
        
        Args:
            time_step: 时间步长，对于稳态问题为0.0
            
        Returns:
            bool: 求解是否成功
        """
        if not self.is_initialized:
            raise RuntimeError(f"Solver '{self.name}' not initialized. Call initialize() first.")
        
        self._iteration_count += 1
        return True
    
    @abstractmethod
    def update_fields(self) -> None:
        """
        将求解结果更新到场数据管理器中。
        
        该方法在求解完成后调用，将求解器计算的场数据同步到全局场管理器。
        """
        pass
    
    @abstractmethod
    def get_field_dependencies(self) -> list:
        """
        返回求解器依赖的场列表。
        
        这些场在求解前需要从全局场管理器获取。
        
        Returns:
            list: 依赖的场名称列表
        """
        return []
    
    @abstractmethod
    def get_produced_fields(self) -> list:
        """
        返回求解器产生的场列表。
        
        这些场在求解后会被更新到全局场管理器。
        
        Returns:
            list: 产生的场名称列表
        """
        return []
    
    def get_iteration_count(self) -> int:
        """
        获取当前求解器的迭代次数。
        
        Returns:
            int: 迭代次数
        """
        return self._iteration_count
    
    def reset_iteration_count(self) -> None:
        """
        重置迭代计数器。
        """
        self._iteration_count = 0
    
    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name='{self.name}' type='{self.solver_type}'>"
