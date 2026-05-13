from typing import Dict, Any, List, Optional, Callable

from .field_manager import FieldManager
from .data_exchange import DataExchange, CouplingInterface, CouplingDirection
from .convergence_control import ConvergenceControl, ConvergenceCriterion, NormType, RelaxationStrategy
from ..interfaces.solver_base import SolverBase
from ..interfaces.model_base import ModelBase
from ..types.coupling_types import CouplingType, CouplingStep  # 向后兼容别名


class CouplingCoordinator:
    """
    多物理场耦合协调器。
    
    这是框架的核心控制类，负责：
    1. 协调多个求解器的执行顺序
    2. 管理数据交换流程
    3. 控制耦合迭代和收敛
    4. 管理物理模型的生命周期
    
    Attributes:
        field_manager (FieldManager): 场数据管理器
        data_exchange (DataExchange): 数据交换管理器
        convergence_control (ConvergenceControl): 收敛控制器
        _solvers (Dict[str, SolverBase]): 已注册的求解器字典
        _models (Dict[str, ModelBase]): 已注册的模型字典
        _steps (List[CouplingStep]): 耦合流程步骤
        _coupling_type (CouplingType): 耦合类型
        _is_initialized (bool): 是否初始化
    """
    
    def __init__(self, coupling_type: CouplingType = CouplingType.SEQUENTIAL,
                 max_iterations: int = 100):
        """
        初始化耦合协调器。
        
        Args:
            coupling_type: 耦合类型，默认为顺序迭代耦合
            max_iterations: 最大耦合迭代次数
        """
        self._coupling_type = coupling_type
        self.field_manager = FieldManager()
        self.data_exchange = DataExchange()
        self.convergence_control = ConvergenceControl(max_iterations=max_iterations)
        
        self._solvers: Dict[str, SolverBase] = {}
        self._models: Dict[str, ModelBase] = {}
        self._steps: List[CouplingStep] = []
        self._is_initialized = False
        
        self._iteration_callbacks: List[Callable] = []
        self._convergence_callbacks: List[Callable] = []
    
    def register_solver(self, solver: SolverBase) -> None:
        """
        注册求解器。
        
        Args:
            solver: 求解器实例
        """
        if solver.name in self._solvers:
            raise ValueError(f"Solver '{solver.name}' already registered.")
        
        self._solvers[solver.name] = solver
    
    def register_solvers(self, solvers: List[SolverBase]) -> None:
        """
        批量注册求解器。
        
        Args:
            solvers: 求解器列表
        """
        for solver in solvers:
            self.register_solver(solver)
    
    def register_model(self, model: ModelBase) -> None:
        """
        注册物理模型。
        
        Args:
            model: 模型实例
        """
        if model.name in self._models:
            raise ValueError(f"Model '{model.name}' already registered.")
        
        self._models[model.name] = model
    
    def register_models(self, models: List[ModelBase]) -> None:
        """
        批量注册物理模型。
        
        Args:
            models: 模型列表
        """
        for model in models:
            self.register_model(model)
    
    def add_coupling_step(self, step: CouplingStep) -> None:
        """
        添加耦合步骤。
        
        Args:
            step: 耦合步骤定义
        """
        self._steps.append(step)
    
    def add_coupling_steps(self, steps: List[CouplingStep]) -> None:
        """
        批量添加耦合步骤。
        
        Args:
            steps: 耦合步骤列表
        """
        self._steps.extend(steps)
    
    def add_convergence_criterion(self, criterion: ConvergenceCriterion) -> None:
        """
        添加收敛判据。
        
        Args:
            criterion: 收敛判据
        """
        self.convergence_control.add_criterion(criterion)
    
    def set_relaxation(self, field_name: str, 
                       strategy: RelaxationStrategy = RelaxationStrategy.UNDER_RELAXATION,
                       value: float = 0.5,
                       **kwargs) -> None:
        """
        设置场的松弛参数。
        
        Args:
            field_name: 场名
            strategy: 松弛策略
            value: 松弛因子值
            **kwargs: 其他松弛参数
        """
        self.convergence_control.set_relaxation(
            field_name=field_name,
            strategy=strategy,
            value=value,
            **kwargs
        )
    
    def add_iteration_callback(self, callback: Callable) -> None:
        """
        添加迭代完成回调函数。
        
        回调函数签名: callback(coordinator, iteration)
        
        Args:
            callback: 回调函数
        """
        self._iteration_callbacks.append(callback)
    
    def add_convergence_callback(self, callback: Callable) -> None:
        """
        添加收敛完成回调函数。
        
        回调函数签名: callback(coordinator, converged)
        
        Args:
            callback: 回调函数
        """
        self._convergence_callbacks.append(callback)
    
    def initialize(self) -> None:
        """
        初始化所有组件。
        
        按顺序初始化：
        1. 数据交换管理器
        2. 收敛控制器
        3. 所有求解器
        4. 所有模型
        """
        # 初始化数据交换管理器
        self.data_exchange.initialize(self.field_manager)
        
        # 初始化收敛控制器
        self.convergence_control.initialize(self.field_manager)
        
        # 初始化所有求解器
        for solver in self._solvers.values():
            solver.initialize(self.field_manager)
        
        # 初始化所有模型
        solver_state = {
            "field_manager": self.field_manager,
            "solvers": {name: solver.parameters for name, solver in self._solvers.items()}
        }
        for model in self._models.values():
            model.initialize(solver_state)
        
        # 保存初始场快照
        self.field_manager.save_snapshot()
        
        self._is_initialized = True
    
    def _execute_step(self, step: CouplingStep, time_step: float = 0.0) -> bool:
        """
        执行单个耦合步骤。
        
        Args:
            step: 耦合步骤
            time_step: 时间步长
            
        Returns:
            bool: 步骤执行是否成功
        """
        # 1. 执行求解器
        if step.is_parallel:
            # 并行执行（简化实现，实际可根据需要使用多进程/多线程）
            results = []
            for solver_name in step.solver_names:
                if solver_name in self._solvers:
                    solver = self._solvers[solver_name]
                    result = solver.solve(time_step)
                    results.append(result)
                    solver.update_fields()
            
            all_successful = all(results)
        else:
            # 顺序执行
            all_successful = True
            for solver_name in step.solver_names:
                if solver_name not in self._solvers:
                    continue
                solver = self._solvers[solver_name]
                result = solver.solve(time_step)
                if not result:
                    all_successful = False
                solver.update_fields()
        
        if not all_successful:
            return False
        
        # 2. 调用模型
        for model_name in step.models:
            if model_name not in self._models:
                continue
            
            model = self._models[model_name]
            
            # 收集模型所需的输入场
            input_fields = {}
            for field_name in model.get_input_fields():
                if field_name in self.field_manager:
                    input_fields[field_name] = self.field_manager[field_name].data
            
            # 执行模型评估
            outputs = model.evaluate(input_fields)
            
            # 更新输出场
            for field_name, data in outputs.items():
                if field_name in self.field_manager:
                    self.field_manager[field_name] = data
        
        # 3. 执行数据传递
        if step.transfer_from and step.transfer_to:
            self.data_exchange.transfer_fields(step.transfer_from, step.transfer_to)
        
        return True
    
    def _execute_coupling_cycle(self, time_step: float = 0.0) -> bool:
        """
        执行一次完整的耦合循环。
        
        包括：
        1. 执行所有耦合步骤
        2. 保存场快照
        3. 应用松弛
        4. 检查收敛
        
        Args:
            time_step: 时间步长
            
        Returns:
            bool: 耦合循环执行是否成功
        """
        # 执行所有耦合步骤
        for step in self._steps:
            success = self._execute_step(step, time_step)
            if not success:
                return False
        
        # 保存当前场快照
        self.field_manager.save_snapshot()
        
        # 应用松弛到耦合变量
        relax_fields = list(self.convergence_control._relaxation_params.keys())
        if relax_fields:
            self.convergence_control.relax_fields(relax_fields)
        
        return True
    
    def run_steady_state(self) -> Dict[str, Any]:
        """
        运行稳态耦合分析。
        
        顺序迭代直到收敛或达到最大迭代次数。
        
        Returns:
            Dict[str, Any]: 运行结果，包含收敛状态和迭代信息
        """
        if not self._is_initialized:
            raise RuntimeError("CouplingCoordinator not initialized. Call initialize() first.")
        
        iteration = 0
        converged = False
        
        while self.convergence_control.should_continue():
            iteration += 1
            
            # 执行耦合循环
            success = self._execute_coupling_cycle(time_step=0.0)
            if not success:
                return {
                    "success": False,
                    "converged": False,
                    "iterations": iteration,
                    "error": "Coupling cycle execution failed"
                }
            
            # 检查收敛
            state = self.convergence_control.check_convergence()
            converged = state.all_converged
            
            # 调用迭代回调
            for callback in self._iteration_callbacks:
                callback(self, iteration)
            
            if converged:
                break
        
        # 调用收敛回调
        for callback in self._convergence_callbacks:
            callback(self, converged)
        
        last_state = self.convergence_control.get_last_state()
        return {
            "success": True,
            "converged": converged,
            "iterations": iteration,
            "max_residual": last_state.max_residual if last_state else float('inf'),
            "converged_fields": last_state.converged_fields if last_state else [],
            "final_residuals": last_state.residuals if last_state else {}
        }
    
    def run_transient(self, total_time: float, time_step: float,
                      sub_iterations: int = 1) -> Dict[str, Any]:
        """
        运行瞬态耦合分析。
        
        Args:
            total_time: 总计算时间
            time_step: 时间步长
            sub_iterations: 每个时间步的内迭代次数
            
        Returns:
            Dict[str, Any]: 运行结果
        """
        if not self._is_initialized:
            raise RuntimeError("CouplingCoordinator not initialized. Call initialize() first.")
        
        num_time_steps = int(total_time / time_step)
        current_time = 0.0
        time_step_results = []
        
        for time_step_idx in range(num_time_steps):
            current_time += time_step
            
            # 每个时间步的内迭代
            self.convergence_control._history = []  # 清除每步的收敛历史
            
            for sub_iter in range(sub_iterations):
                success = self._execute_coupling_cycle(time_step=time_step)
                if not success:
                    return {
                        "success": False,
                        "time_step": time_step_idx,
                        "current_time": current_time,
                        "error": "Coupling cycle execution failed"
                    }
                
                if sub_iterations > 1:
                    self.convergence_control.check_convergence()
            
            # 记录该时间步结果
            time_step_results.append({
                "time_step": time_step_idx,
                "current_time": current_time,
                "fields_snapshot": self.field_manager.get_current_snapshot()
            })
        
        return {
            "success": True,
            "total_time": total_time,
            "num_time_steps": num_time_steps,
            "time_step_size": time_step,
            "time_steps": time_step_results
        }
    
    def get_solver(self, name: str) -> Optional[SolverBase]:
        """
        获取指定名称的求解器。
        
        Args:
            name: 求解器名称
            
        Returns:
            Optional[SolverBase]: 求解器实例，如果不存在则返回None
        """
        return self._solvers.get(name)
    
    def get_model(self, name: str) -> Optional[ModelBase]:
        """
        获取指定名称的模型。
        
        Args:
            name: 模型名称
            
        Returns:
            Optional[ModelBase]: 模型实例，如果不存在则返回None
        """
        return self._models.get(name)
    
    def list_solvers(self) -> List[str]:
        """
        列出所有已注册的求解器名称。
        
        Returns:
            List[str]: 求解器名称列表
        """
        return list(self._solvers.keys())
    
    def list_models(self) -> List[str]:
        """
        列出所有已注册的模型名称。
        
        Returns:
            List[str]: 模型名称列表
        """
        return list(self._models.keys())
    
    def __repr__(self) -> str:
        return (
            f"<CouplingCoordinator type={self._coupling_type.value} "
            f"solvers={len(self._solvers)} models={len(self._models)} "
            f"steps={len(self._steps)}>"
        )
