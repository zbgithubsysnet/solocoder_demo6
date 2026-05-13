from typing import Dict, Any, Optional, List

from ..types.field_types import FieldData  # 向后兼容别名


class FieldManager:
    """
    统一的物理场管理器。
    
    该类负责管理所有物理场（温度、压力、位移等），提供场的注册、获取、更新等功能。
    所有求解器通过该管理器进行数据交换。
    
    Attributes:
        _fields (Dict[str, FieldData]): 存储所有场数据的字典
        _history (List[Dict[str, FieldData]]): 场数据的历史记录，用于收敛判断
    """
    
    def __init__(self):
        """
        初始化场管理器。
        """
        self._fields: Dict[str, FieldData] = {}
        self._history: List[Dict[str, FieldData]] = []
    
    def register_field(
        self, 
        name: str, 
        data: Any, 
        units: str = "", 
        dtype: str = "",
        dimension: int = 0,
        metadata: Optional[Dict[str, Any]] = None
    ) -> FieldData:
        """
        注册一个新的物理场。
        
        Args:
            name: 场的唯一标识符
            data: 初始场数据
            units: 单位
            dtype: 数据类型
            dimension: 场的维度
            metadata: 附加元数据
            
        Returns:
            FieldData: 创建的场数据对象
            
        Raises:
            ValueError: 如果场名已存在
        """
        if name in self._fields:
            raise ValueError(f"Field '{name}' already exists in FieldManager.")
        
        field = FieldData(
            name=name,
            data=data,
            units=units,
            dtype=dtype,
            dimension=dimension,
            metadata=metadata or {}
        )
        self._fields[name] = field
        return field
    
    def has_field(self, name: str) -> bool:
        """
        检查是否存在指定的场。
        
        Args:
            name: 场名
            
        Returns:
            bool: 是否存在
        """
        return name in self._fields
    
    def get_field(self, name: str) -> FieldData:
        """
        获取指定场的数据。
        
        Args:
            name: 场名
            
        Returns:
            FieldData: 场数据对象的深拷贝
            
        Raises:
            KeyError: 如果场不存在
        """
        if name not in self._fields:
            raise KeyError(f"Field '{name}' not found in FieldManager.")
        
        return self._fields[name].clone()
    
    def update_field(self, name: str, data: Any) -> None:
        """
        更新场数据。
        
        Args:
            name: 场名
            data: 新的场数据
            
        Raises:
            KeyError: 如果场不存在
        """
        if name not in self._fields:
            raise KeyError(f"Field '{name}' not found in FieldManager.")
        
        self._fields[name].data = data
    
    def get_all_fields(self) -> Dict[str, FieldData]:
        """
        获取所有场数据的深拷贝。
        
        Returns:
            Dict[str, FieldData]: 所有场数据
        """
        return {name: field.clone() for name, field in self._fields.items()}
    
    def list_fields(self) -> List[str]:
        """
        列出所有已注册的场名。
        
        Returns:
            List[str]: 场名列表
        """
        return list(self._fields.keys())
    
    def save_snapshot(self) -> None:
        """
        保存当前所有场的快照到历史记录。
        
        用于收敛判断和残差计算。
        """
        snapshot = self.get_all_fields()
        self._history.append(snapshot)
    
    def get_previous_snapshot(self) -> Optional[Dict[str, FieldData]]:
        """
        获取上一个时间步/迭代的场快照。
        
        Returns:
            Optional[Dict[str, FieldData]]: 上一个快照，如果没有历史记录则返回None
        """
        if len(self._history) < 2:
            return None
        return self._history[-2]
    
    def get_current_snapshot(self) -> Dict[str, FieldData]:
        """
        获取当前快照（最后一个保存的快照）。
        
        Returns:
            Dict[str, FieldData]: 当前快照
        """
        if not self._history:
            return self.get_all_fields()
        return self._history[-1]
    
    def clear_history(self) -> None:
        """
        清除历史记录。
        """
        self._history = []
    
    def get_history_length(self) -> int:
        """
        获取历史记录的长度。
        
        Returns:
            int: 历史记录数量
        """
        return len(self._history)
    
    def __contains__(self, name: str) -> bool:
        """
        支持 'in' 操作符。
        """
        return self.has_field(name)
    
    def __getitem__(self, name: str) -> FieldData:
        """
        支持 [] 操作符获取场。
        """
        return self.get_field(name)
    
    def __setitem__(self, name: str, data: Any) -> None:
        """
        支持 [] 操作符更新场数据。
        """
        self.update_field(name, data)
    
    def __repr__(self) -> str:
        return f"<FieldManager fields={self.list_fields()} history_length={self.get_history_length()}>"
