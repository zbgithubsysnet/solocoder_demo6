from typing import Dict, Any, List, Optional, Callable

from .field_manager import FieldManager, FieldData
from ..types.data_exchange_types import (  # 向后兼容别名
    CouplingDirection,
    CouplingInterface,
)


class DataExchange:
    """
    数据交换管理器。
    
    负责在不同求解器之间传递场数据，支持场映射和数据转换。
    该类是耦合协调器的核心组件之一。
    
    Attributes:
        _interfaces (List[CouplingInterface]): 所有注册的耦合接口
        _field_manager (Optional[FieldManager]): 场数据管理器
    """
    
    def __init__(self):
        """
        初始化数据交换管理器。
        """
        self._interfaces: List[CouplingInterface] = []
        self._field_manager: Optional[FieldManager] = None
    
    def initialize(self, field_manager: FieldManager) -> None:
        """
        初始化数据交换管理器，设置场管理器。
        
        Args:
            field_manager: 场数据管理器实例
        """
        self._field_manager = field_manager
    
    def register_interface(self, interface: CouplingInterface) -> None:
        """
        注册一个耦合接口。
        
        Args:
            interface: 耦合接口定义
        """
        self._interfaces.append(interface)
    
    def register_interfaces(self, interfaces: List[CouplingInterface]) -> None:
        """
        批量注册耦合接口。
        
        Args:
            interfaces: 耦合接口列表
        """
        self._interfaces.extend(interfaces)
    
    def get_interfaces(self, source_solver: Optional[str] = None, 
                       target_solver: Optional[str] = None) -> List[CouplingInterface]:
        """
        获取满足条件的耦合接口。
        
        Args:
            source_solver: 源求解器名称过滤，None表示不过滤
            target_solver: 目标求解器名称过滤，None表示不过滤
            
        Returns:
            List[CouplingInterface]: 匹配的接口列表
        """
        result = []
        for interface in self._interfaces:
            if not interface.is_active:
                continue
            if source_solver and interface.source_solver != source_solver:
                continue
            if target_solver and interface.target_solver != target_solver:
                continue
            result.append(interface)
        return result
    
    def transfer_fields(self, source_solver: str, target_solver: str) -> None:
        """
        从源求解器向目标求解器传递场数据。
        
        该方法：
        1. 查找匹配的耦合接口
        2. 从场管理器获取源场数据
        3. 应用转换函数（如果有）
        4. 更新目标场数据
        
        Args:
            source_solver: 源求解器名称
            target_solver: 目标求解器名称
            
        Raises:
            RuntimeError: 如果未初始化场管理器
        """
        if self._field_manager is None:
            raise RuntimeError("DataExchange not initialized. Call initialize() first.")
        
        interfaces = self.get_interfaces(source_solver, target_solver)
        
        for interface in interfaces:
            for source_field, target_field in interface.field_mapping.items():
                if not self._field_manager.has_field(source_field):
                    continue
                
                # 获取源场数据
                field_data = self._field_manager.get_field(source_field)
                
                # 应用转换函数
                transformed_data = interface.apply_transform(source_field, field_data.data)
                
                # 更新目标场
                if self._field_manager.has_field(target_field):
                    self._field_manager.update_field(target_field, transformed_data)
                else:
                    # 如果目标场不存在，创建新的场
                    self._field_manager.register_field(
                        name=target_field,
                        data=transformed_data,
                        units=field_data.units,
                        dtype=field_data.dtype,
                        dimension=field_data.dimension,
                        metadata=field_data.metadata.copy()
                    )
    
    def collect_residual_fields(self, solver_name: str) -> Dict[str, FieldData]:
        """
        收集指定求解器的残差相关场。
        
        残差用于收敛判断。
        
        Args:
            solver_name: 求解器名称
            
        Returns:
            Dict[str, FieldData]: 与该求解器相关的场数据
        """
        if self._field_manager is None:
            return {}
        
        result = {}
        
        # 收集该求解器相关的所有场
        for interface in self._interfaces:
            fields = []
            if interface.source_solver == solver_name:
                fields.extend(interface.get_source_fields())
            if interface.target_solver == solver_name:
                fields.extend(interface.get_target_fields())
            
            for field_name in fields:
                if field_name in self._field_manager and field_name not in result:
                    result[field_name] = self._field_manager.get_field(field_name)
        
        return result
    
    def list_all_interfaces(self) -> List[Dict[str, Any]]:
        """
        列出所有接口信息（用于调试）。
        
        Returns:
            List[Dict[str, Any]]: 接口信息列表
        """
        return [
            {
                "source": i.source_solver,
                "target": i.target_solver,
                "fields": i.field_mapping,
                "direction": i.direction.value,
                "active": i.is_active
            }
            for i in self._interfaces
        ]
    
    def __repr__(self) -> str:
        return f"<DataExchange interfaces={len(self._interfaces)}>"
