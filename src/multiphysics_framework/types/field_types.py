"""
场相关的数据类型定义。
"""
from typing import Dict, Any
from dataclasses import dataclass, field
import copy


@dataclass
class FieldData:
    """
    物理场数据的封装类。
    
    该类存储单个物理场的所有信息，包括场值、维度、单位等元数据。
    
    Attributes:
        name (str): 场的唯一标识符
        data (Any): 场数据，可以是numpy数组、列表或其他数据结构
        units (str): 单位
        dtype (str): 数据类型描述
        dimension (int): 场的维度（0维标量，1维矢量等）
        metadata (Dict[str, Any]): 附加元数据
    """
    
    name: str
    data: Any
    units: str = ""
    dtype: str = ""
    dimension: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def clone(self) -> 'FieldData':
        """
        创建当前场数据的深拷贝。
        
        Returns:
            FieldData: 深拷贝的场数据对象
        """
        return FieldData(
            name=self.name,
            data=copy.deepcopy(self.data),
            units=self.units,
            dtype=self.dtype,
            dimension=self.dimension,
            metadata=copy.deepcopy(self.metadata)
        )
