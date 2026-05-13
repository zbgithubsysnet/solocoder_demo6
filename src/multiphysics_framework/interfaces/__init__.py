"""
接口层模块。

依赖倒置架构说明：
  本层（interfaces/）→ 依赖 types/ 中的抽象协议
  实现层（core/、solvers/）→ 实现这些抽象

这样确保了：
1. 高层模块不依赖低层模块
2. 抽象不依赖细节
3. 细节依赖抽象
"""

from .solver_base import SolverBase
from .model_base import ModelBase

__all__ = ["ModelBase", "SolverBase"]
