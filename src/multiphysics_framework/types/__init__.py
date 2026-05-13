"""
类型定义模块。

存放纯数据类、枚举和协议定义。
这些类型不包含业务逻辑，可被 interfaces 和 core 安全导入。

依赖倒置原则（DIP）实现：
  高层模块（interfaces/） → 依赖抽象（types/ 中的协议）
  低层模块（core/） → 实现这些抽象（Protocol 采用结构子类型，无需显式继承）
"""

from .field_types import FieldData
from .data_exchange_types import CouplingDirection, CouplingInterface
from .convergence_types import (
    NormType,
    RelaxationStrategy,
    ConvergenceCriterion,
    RelaxationParameter,
    ConvergenceState,
)
from .coupling_types import CouplingType, CouplingStep
from .protocols import FieldManagerProtocol, DataExchangeProtocol

__all__ = [
    # field_types
    "FieldData",
    # data_exchange_types
    "CouplingDirection",
    "CouplingInterface",
    # convergence_types
    "NormType",
    "RelaxationStrategy",
    "ConvergenceCriterion",
    "RelaxationParameter",
    "ConvergenceState",
    # coupling_types
    "CouplingType",
    "CouplingStep",
    # protocols (DIP - 抽象层)
    "FieldManagerProtocol",
    "DataExchangeProtocol",
]
