"""
协议定义模块。

定义抽象接口协议，实现依赖倒置原则（DIP）。
高层模块（interfaces）依赖这些协议，而非具体实现（core）。

协议是结构化子类型，不需要显式继承，只要实现了相应的方法即可。
"""
from typing import Dict, Any, Optional, List, Protocol, runtime_checkable

from .field_types import FieldData


@runtime_checkable
class FieldManagerProtocol(Protocol):
    """
    场管理器协议。

    定义场管理器的最小必要接口。
    SolverBase 等高层模块依赖此协议，而非具体的 FieldManager 实现。

    这实现了依赖倒置原则：
    - 高层模块 (interfaces) → 依赖抽象 (types.Protocols)
    - 低层模块 (core.FieldManager) → 实现此抽象

    注意：使用 @runtime_checkable 允许 isinstance() 检查。
    """

    def __getitem__(self, field_name: str) -> FieldData:
        """获取场数据。"""
        ...

    def __setitem__(self, field_name: str, field_data: Any) -> None:
        """设置场数据。"""
        ...

    def __contains__(self, field_name: str) -> bool:
        """检查场是否存在。"""
        ...

    def has_field(self, field_name: str) -> bool:
        """检查场是否存在。"""
        ...

    def get_field(self, field_name: str) -> FieldData:
        """获取场数据对象。"""
        ...

    def register_field(
        self,
        name: str,
        data: Any,
        units: str = "",
        dtype: str = "",
        dimension: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> FieldData:
        """注册新场。"""
        ...

    def update_field(self, field_name: str, data: Any) -> None:
        """更新场数据。"""
        ...

    def list_fields(self) -> List[str]:
        """列出所有场名。"""
        ...

    def get_all_fields(self) -> Dict[str, FieldData]:
        """获取所有场的副本。"""
        ...

    def save_snapshot(self) -> None:
        """保存当前状态快照。"""
        ...

    def get_current_snapshot(self) -> Dict[str, FieldData]:
        """获取当前快照。"""
        ...

    def get_previous_snapshot(self) -> Optional[Dict[str, FieldData]]:
        """获取前一个快照。"""
        ...

    def get_history_length(self) -> int:
        """获取历史快照数量。"""
        ...

    def clear_history(self) -> None:
        """清空历史快照。"""
        ...


@runtime_checkable
class DataExchangeProtocol(Protocol):
    """
    数据交换管理器协议。

    定义数据交换的最小必要接口。
    """

    def initialize(self, field_manager: FieldManagerProtocol) -> None:
        """初始化数据交换管理器。"""
        ...

    def register_interface(self, interface: Any) -> None:
        """注册耦合接口。"""
        ...

    def transfer_fields(self, source_solver: str, target_solver: str) -> None:
        """在求解器之间传递场数据。"""
        ...
