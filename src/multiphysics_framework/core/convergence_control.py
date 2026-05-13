from typing import Dict, Any, List, Optional, Callable
import numpy as np

from .field_manager import FieldManager, FieldData
from ..types.convergence_types import (  # 向后兼容别名
    NormType,
    RelaxationStrategy,
    ConvergenceCriterion,
    RelaxationParameter,
    ConvergenceState,
)


class ConvergenceControl:
    """
    收敛控制器。
    
    负责监控残差、应用松弛因子和判断收敛。
    
    Attributes:
        _criteria (List[ConvergenceCriterion]): 收敛判据列表
        _relaxation_params (Dict[str, RelaxationParameter]): 松弛参数字典
        _history (List[ConvergenceState]): 收敛历史
        _field_manager (Optional[FieldManager]): 场管理器
        _custom_norm_functions (Dict[str, Callable]): 自定义范数函数
        max_iterations (int): 最大迭代次数
    """
    
    def __init__(self, max_iterations: int = 100):
        """
        初始化收敛控制器。
        
        Args:
            max_iterations: 最大迭代次数
        """
        self._criteria: List[ConvergenceCriterion] = []
        self._relaxation_params: Dict[str, RelaxationParameter] = {}
        self._history: List[ConvergenceState] = []
        self._field_manager: Optional[FieldManager] = None
        self._custom_norm_functions: Dict[str, Callable] = {}
        self.max_iterations = max_iterations
    
    def initialize(self, field_manager: FieldManager) -> None:
        """
        初始化收敛控制器。
        
        Args:
            field_manager: 场数据管理器
        """
        self._field_manager = field_manager
        self._history = []
    
    def add_criterion(self, criterion: ConvergenceCriterion) -> None:
        """
        添加收敛判据。
        
        Args:
            criterion: 收敛判据
        """
        self._criteria.append(criterion)
    
    def add_criteria(self, criteria: List[ConvergenceCriterion]) -> None:
        """
        批量添加收敛判据。
        
        Args:
            criteria: 收敛判据列表
        """
        self._criteria.extend(criteria)
    
    def set_relaxation(self, field_name: str, 
                       strategy: RelaxationStrategy = RelaxationStrategy.UNDER_RELAXATION,
                       value: float = 0.5,
                       min_value: float = 0.1,
                       max_value: float = 1.5) -> None:
        """
        设置场的松弛参数。
        
        Args:
            field_name: 场名
            strategy: 松弛策略
            value: 松弛因子值
            min_value: 最小值
            max_value: 最大值
        """
        self._relaxation_params[field_name] = RelaxationParameter(
            field_name=field_name,
            strategy=strategy,
            value=value,
            min_value=min_value,
            max_value=max_value
        )
    
    def register_norm_function(self, name: str, function: Callable) -> None:
        """
        注册自定义范数计算函数。
        
        Args:
            name: 函数名称
            function: 范数计算函数，接收旧数据和新数据，返回范数值
        """
        self._custom_norm_functions[name] = function
    
    def compute_residual(self, field_name: str, old_data: Any, new_data: Any,
                         norm_type: NormType = NormType.RELATIVE) -> float:
        """
        计算残差。
        
        Args:
            field_name: 场名
            old_data: 旧数据
            new_data: 新数据
            norm_type: 范数类型
            
        Returns:
            float: 残差值
        """
        try:
            old_arr = np.asarray(old_data, dtype=np.float64)
            new_arr = np.asarray(new_data, dtype=np.float64)
            
            if norm_type == NormType.L2:
                diff = new_arr - old_arr
                return float(np.sqrt(np.sum(diff**2)))
            elif norm_type == NormType.L1:
                return float(np.sum(np.abs(new_arr - old_arr)))
            elif norm_type == NormType.LINF:
                return float(np.max(np.abs(new_arr - old_arr)))
            elif norm_type == NormType.RMS:
                diff = new_arr - old_arr
                return float(np.sqrt(np.mean(diff**2)))
            elif norm_type == NormType.RELATIVE:
                old_norm = np.sqrt(np.sum(old_arr**2))
                if old_norm < 1e-15:
                    old_norm = 1.0
                diff = new_arr - old_arr
                diff_norm = np.sqrt(np.sum(diff**2))
                return float(diff_norm / old_norm)
            else:
                if field_name in self._custom_norm_functions:
                    return float(self._custom_norm_functions[field_name](old_data, new_data))
                return float(np.sqrt(np.sum((np.asarray(new_data) - np.asarray(old_data))**2)))
        except Exception as e:
            return float('inf')
    
    def check_convergence(self) -> ConvergenceState:
        """
        检查当前迭代的收敛状态。
        
        Returns:
            ConvergenceState: 当前收敛状态
        """
        if self._field_manager is None:
            raise RuntimeError("ConvergenceControl not initialized. Call initialize() first.")
        
        prev_snapshot = self._field_manager.get_previous_snapshot()
        current_snapshot = self._field_manager.get_current_snapshot()
        
        if prev_snapshot is None:
            # 第一次迭代，没有历史数据，不能判断收敛
            state = ConvergenceState(
                iteration=self._field_manager.get_history_length(),
                residuals={},
                max_residual=float('inf'),
                converged_fields=[],
                all_converged=False
            )
            self._history.append(state)
            return state
        
        residuals = {}
        converged_fields = []
        
        for criterion in self._criteria:
            if not criterion.is_active:
                continue
            
            field_name = criterion.field_name
            
            if field_name not in prev_snapshot or field_name not in current_snapshot:
                continue
            
            old_data = prev_snapshot[field_name].data
            new_data = current_snapshot[field_name].data
            
            residual = self.compute_residual(
                field_name, 
                old_data, 
                new_data, 
                criterion.norm_type
            )
            
            residuals[field_name] = residual
            
            if residual <= criterion.tolerance:
                converged_fields.append(field_name)
        
        max_residual = max(residuals.values()) if residuals else float('inf')
        all_converged = (
            len(converged_fields) == len([c for c in self._criteria if c.is_active])
            and len(self._criteria) > 0
        )
        
        state = ConvergenceState(
            iteration=self._field_manager.get_history_length(),
            residuals=residuals,
            max_residual=max_residual,
            converged_fields=converged_fields,
            all_converged=all_converged
        )
        
        self._history.append(state)
        return state
    
    def apply_relaxation(self, field_name: str, old_data: Any, new_data: Any) -> Any:
        """
        对场数据应用松弛。
        
        Args:
            field_name: 场名
            old_data: 旧数据
            new_data: 新数据
            
        Returns:
            Any: 松弛后的数据
        """
        if field_name not in self._relaxation_params:
            return new_data
        
        param = self._relaxation_params[field_name]
        alpha = param.value
        
        try:
            old_arr = np.asarray(old_data, dtype=np.float64)
            new_arr = np.asarray(new_data, dtype=np.float64)
            
            # 自适应松弛策略
            if param.strategy == RelaxationStrategy.ADAPTIVE:
                # 基于残差变化调整松弛因子
                if len(self._history) >= 2:
                    prev_res = self._history[-2].residuals.get(field_name, 1.0)
                    curr_res = self._history[-1].residuals.get(field_name, 1.0)
                    if curr_res < prev_res:
                        alpha = min(alpha * 1.1, param.max_value)
                    else:
                        alpha = max(alpha * 0.7, param.min_value)
                    param.value = alpha
            
            # 应用松弛
            relaxed = old_arr + alpha * (new_arr - old_arr)
            
            # 记录使用的松弛因子
            if self._history:
                self._history[-1].relaxation_factors[field_name] = alpha
            
            # 保持原始数据类型
            if isinstance(old_data, np.ndarray):
                return relaxed
            elif isinstance(old_data, list):
                return relaxed.tolist()
            elif isinstance(old_data, (int, float)):
                return float(relaxed)
            else:
                return relaxed
        except Exception:
            return new_data
    
    def relax_fields(self, field_names: List[str]) -> None:
        """
        对指定场批量应用松弛。
        
        Args:
            field_names: 需要松弛的场名列表
        """
        if self._field_manager is None:
            return
        
        prev_snapshot = self._field_manager.get_previous_snapshot()
        if prev_snapshot is None:
            return
        
        for field_name in field_names:
            if field_name not in self._relaxation_params:
                continue
            if field_name not in prev_snapshot:
                continue
            
            old_data = prev_snapshot[field_name].data
            current_field = self._field_manager.get_field(field_name)
            new_data = current_field.data
            
            relaxed_data = self.apply_relaxation(field_name, old_data, new_data)
            self._field_manager.update_field(field_name, relaxed_data)
    
    def get_history(self) -> List[ConvergenceState]:
        """
        获取收敛历史。
        
        Returns:
            List[ConvergenceState]: 收敛状态历史列表
        """
        return self._history.copy()
    
    def get_history_length(self) -> int:
        """
        获取收敛历史的长度。
        
        Returns:
            int: 历史记录数量
        """
        return len(self._history)
    
    def get_last_state(self) -> Optional[ConvergenceState]:
        """
        获取最后一次的收敛状态。
        
        Returns:
            Optional[ConvergenceState]: 最后一次收敛状态
        """
        if not self._history:
            return None
        return self._history[-1]
    
    def should_continue(self) -> bool:
        """
        判断是否应该继续迭代。
        
        Returns:
            bool: 是否继续
        """
        last_state = self.get_last_state()
        if last_state is None:
            return True
        
        if last_state.all_converged:
            return False
        
        if last_state.iteration >= self.max_iterations:
            return False
        
        return True
    
    def get_residual_history(self, field_name: str) -> List[float]:
        """
        获取指定场的残差历史。
        
        Args:
            field_name: 场名
            
        Returns:
            List[float]: 残差历史列表
        """
        return [state.residuals.get(field_name, float('inf')) for state in self._history]
    
    def __repr__(self) -> str:
        return (
            f"<ConvergenceControl criteria={len(self._criteria)} "
            f"relaxation_fields={len(self._relaxation_params)} "
            f"history_length={len(self._history)}>"
        )
