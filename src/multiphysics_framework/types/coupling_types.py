"""
耦合协调器相关的数据类型定义。
"""
from typing import List, Optional
from dataclasses import dataclass, field
from enum import Enum


class CouplingType(Enum):
    """
    耦合类型枚举。
    """
    SEQUENTIAL = "sequential"        # 顺序迭代耦合
    PARALLEL = "parallel"            # 并行耦合
    ITERATIVE = "iterative"          # 迭代耦合
    PARTITIONED = "partitioned"      # 分区耦合


@dataclass
class CouplingStep:
    """
    耦合步定义。
    
    定义耦合流程中的一个步骤，包括要执行的求解器和后续的数据传递。
    
    Attributes:
        step_name (str): 步骤名称
        solver_names (List[str]): 本步骤要执行的求解器名称列表
        transfer_from (Optional[str]): 数据传递的源求解器
        transfer_to (Optional[str]): 数据传递的目标求解器
        models (List[str]): 本步骤要调用的模型列表
        is_parallel (bool): 求解器是否并行执行
    """
    step_name: str
    solver_names: List[str]
    transfer_from: Optional[str] = None
    transfer_to: Optional[str] = None
    models: List[str] = field(default_factory=list)
    is_parallel: bool = False
