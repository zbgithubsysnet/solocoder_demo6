from typing import Dict, Any, List, Optional
import numpy as np
from ..interfaces.field_manager_protocol import FieldManagerProtocol
from ..interfaces.solver_base import SolverBase


class HeatConductionSolver(SolverBase):
    """
    固体热传导求解器。
    
    求解三维固体热传导方程：
    ρc∂T/∂t = ∇·(k∇T) + q
    
    该求解器：
    1. 从流体求解器接收壁面热流密度
    2. 计算固体内部温度分布
    3. 输出固体温度场，供后续耦合使用
    
    Attributes:
        thermal_conductivity (float): 热导率 [W/(m·K)]
        density (float): 密度 [kg/m³]
        specific_heat (float): 比热容 [J/(kg·K)]
        heat_source (Optional[np.ndarray]): 内热源项
    """
    
    def __init__(self, name: str = "heat_conduction", 
                 parameters: Optional[Dict[str, Any]] = None):
        """
        初始化热传导求解器。
        
        Args:
            name: 求解器名称
            parameters: 求解器参数字典，包含:
                - thermal_conductivity: 热导率
                - density: 密度
                - specific_heat: 比热容
                - mesh_size: 网格大小
        """
        super().__init__(name, "heat", parameters)
        
        # 材料属性
        self.thermal_conductivity = self.parameters.get("thermal_conductivity", 20.0)
        self.density = self.parameters.get("density", 7800.0)
        self.specific_heat = self.parameters.get("specific_heat", 500.0)
        
        # 网格信息
        self._mesh_size = self.parameters.get("mesh_size", (10, 10, 10))
        
        # 内部状态
        self._temperature: Optional[np.ndarray] = None
        self._heat_source: Optional[np.ndarray] = None
        self._wall_heat_flux: Optional[np.ndarray] = None
    
    def initialize(self, field_manager: FieldManagerProtocol) -> None:
        """
        初始化求解器。
        
        Args:
            field_manager: 场数据管理器
        """
        super().initialize(field_manager)
        
        # 初始化温度场（如果不存在则创建）
        if "solid_temperature" not in field_manager:
            initial_temp = np.full(self._mesh_size, 300.0)  # 初始300K
            field_manager.register_field(
                name="solid_temperature",
                data=initial_temp,
                units="K",
                dtype="float64",
                dimension=0,
                metadata={"description": "Solid domain temperature"}
            )
        
        self._temperature = field_manager.get_field("solid_temperature").data.copy()
        
        # 确保壁面热流密度场存在（来自流体求解器）
        if "wall_heat_flux" not in field_manager:
            wall_flux = np.zeros(self._mesh_size[0:2])  # 假设壁面在某一平面
            field_manager.register_field(
                name="wall_heat_flux",
                data=wall_flux,
                units="W/m²",
                dtype="float64",
                dimension=0,
                metadata={"description": "Wall heat flux from fluid domain"}
            )
    
    def solve(self, time_step: float = 0.0) -> bool:
        """
        执行热传导求解。
        
        Args:
            time_step: 时间步长，0.0表示稳态
            
        Returns:
            bool: 求解是否成功
        """
        if not self.is_initialized:
            raise RuntimeError(f"Solver '{self.name}' not initialized.")
        
        super().solve(time_step)
        
        # 获取壁面热流密度（来自流体求解器的耦合数据）
        if self.field_manager is not None and "wall_heat_flux" in self.field_manager:
            self._wall_heat_flux = self.field_manager.get_field("wall_heat_flux").data
        
        # 执行简化的热传导计算
        # 实际应用中这里会调用专业的CFD/FEA求解器
        self._temperature = self._compute_heat_conduction(time_step)
        
        return True
    
    def _compute_heat_conduction(self, time_step: float) -> np.ndarray:
        """
        简化的热传导计算（示例实现）。
        
        实际应用中应替换为真实的FEA求解器调用。
        
        Args:
            time_step: 时间步长
            
        Returns:
            np.ndarray: 更新后的温度场
        """
        if self._temperature is None:
            raise RuntimeError("Temperature field not initialized.")
        
        temp = self._temperature.copy()
        
        # 简单的边界条件处理：壁面热流导致温度变化
        if self._wall_heat_flux is not None:
            # 假设壁面热流作用在第一面上
            flux_factor = 0.001  # 简化的转换因子
            for i in range(temp.shape[0]):
                for j in range(temp.shape[1]):
                    if i < self._wall_heat_flux.shape[0] and j < self._wall_heat_flux.shape[1]:
                        temp[i, j, 0] += flux_factor * self._wall_heat_flux[i, j]
        
        # 模拟热扩散（简化）
        if time_step > 0:
            # 瞬态：简化的显式时间步进
            alpha = self.thermal_conductivity / (self.density * self.specific_heat)
            dx = 0.001  # 假设网格间距
            stability_factor = alpha * time_step / (dx * dx)
            
            if stability_factor < 0.125:  # 稳定性限制
                new_temp = temp.copy()
                for i in range(1, temp.shape[0]-1):
                    for j in range(1, temp.shape[1]-1):
                        for k in range(1, temp.shape[2]-1):
                            laplacian = (
                                temp[i+1, j, k] + temp[i-1, j, k] +
                                temp[i, j+1, k] + temp[i, j-1, k] +
                                temp[i, j, k+1] + temp[i, j, k-1] -
                                6 * temp[i, j, k]
                            )
                            new_temp[i, j, k] = temp[i, j, k] + stability_factor * laplacian
                temp = new_temp
        
        return temp
    
    def update_fields(self) -> None:
        """
        将求解结果更新到场管理器。
        """
        if self.field_manager is None or self._temperature is None:
            return
        
        self.field_manager.update_field("solid_temperature", self._temperature)
        
        # 计算壁面温度并提供给流体求解器
        wall_temp = self._temperature[:, :, 0].copy()
        if "wall_temperature" in self.field_manager:
            self.field_manager.update_field("wall_temperature", wall_temp)
        else:
            self.field_manager.register_field(
                name="wall_temperature",
                data=wall_temp,
                units="K",
                dtype="float64",
                dimension=0,
                metadata={"description": "Wall temperature for fluid boundary condition"}
            )
    
    def get_field_dependencies(self) -> List[str]:
        """
        获取依赖的场列表。
        
        Returns:
            List[str]: 依赖场名称
        """
        return ["wall_heat_flux"]
    
    def get_produced_fields(self) -> List[str]:
        """
        获取产生的场列表。
        
        Returns:
            List[str]: 产生场名称
        """
        return ["solid_temperature", "wall_temperature"]
