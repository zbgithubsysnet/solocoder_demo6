"""
收敛控制相关的数据类型定义。
"""
from typing import Dict, Any, List
from dataclasses import dataclass, field
from enum import Enum


class NormType(Enum):
    """
    范数类型枚举。
    """
    L2 = "l2"                    # L2范数
    L1 = "l1"                    # L1范数
    LINF = "linf"                # 最大范数
    RMS = "rms"                  # 均方根
    RELATIVE = "relative"        # 相对范数


class RelaxationStrategy(Enum):
    """
    松弛策略枚举。
    """
    CONSTANT = "constant"        # 常数松弛因子
    ADAPTIVE = "adaptive"        # 自适应松弛
    UNDER_RELAXATION = "under"   # 欠松弛
    OVER_RELAXATION = "over"     # 超松弛


@dataclass
class ConvergenceCriterion:
    """
    收敛判据定义。
    
    Attributes:
        field_name (str): 监控的场名
        tolerance (float): 收敛容差
        norm_type (NormType): 范数类型
        is_active (bool): 是否启用该判据
    """
    field_name: str
    tolerance: float
    norm_type: NormType = NormType.RELATIVE
    is_active: bool = True


@dataclass
class RelaxationParameter:
    """
    松弛参数定义。
    
    Attributes:
        field_name (str): 应用松弛的场名
        strategy (RelaxationStrategy): 松弛策略
        value (float): 松弛因子值
        min_value (float): 最小松弛因子（自适应时使用）
        max_value (float): 最大松弛因子（自适应时使用）
    """
    field_name: str
    strategy: RelaxationStrategy = RelaxationStrategy.CONSTANT
    value: float = 0.5
    min_value: float = 0.1
    max_value: float = 1.5


@dataclass
class ConvergenceState:
    """
    收敛状态记录。
    
    Attributes:
        iteration (int): 迭代次数
        residuals (Dict[str, float]): 各场的残差值
        max_residual (float): 最大残差
        converged_fields (List[str]): 已收敛的场列表
        all_converged (bool): 是否全部收敛
        relaxation_factors (Dict[str, float]): 各场使用的松弛因子
    """
    iteration: int = 0
    residuals: Dict[str, float] = field(default_factory=dict)
    max_residual: float = float('inf')
    converged_fields: List[str] = field(default_factory=list)
    all_converged: bool = False
    relaxation_factors: Dict[str, float] = field(default_factory=dict)
