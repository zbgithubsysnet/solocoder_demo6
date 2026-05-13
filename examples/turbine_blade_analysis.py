# -*- coding: utf-8 -*-
"""
航空发动机涡轮叶片热-流-固耦合分析示例。

该示例演示了如何使用多物理场框架进行涡轮叶片的顺序迭代耦合分析：
1. 流体热求解器计算气动热和压力
2. 热传导求解器计算固体温度分布
3. 结构力学求解器计算热应力和变形
4. 收敛控制确保耦合迭代收敛

注意：求解器实现是简化版本，用于演示框架架构，
实际应用需要替换为专业的CFD/FEA求解器。
"""

import sys
import os
import io

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np

def setup_console_encoding():
    """
    配置控制台输出编码，确保中文在Windows PowerShell下正确显示。
    
    注意：在Windows PowerShell中，强制将stdout改为UTF-8编码可能导致乱码，
    因为控制台代码页仍为GBK。因此本函数采用保守策略：
    1. 优先使用Python默认编码（通常能正确处理中文）
    2. 仅设置环境变量作为备选方案
    """
    if sys.platform == 'win32':
        # 方案1：设置PYTHONIOENCODING环境变量（影响子进程）
        os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
        
        # 方案2：不强制修改sys.stdout编码，让Python使用默认行为
        # 在大多数情况下，Python 3.x在Windows上能自动处理中文输出
        
        # 注意：以下代码会导致乱码，因此注释掉
        # try:
        #     sys.stdout.reconfigure(encoding='utf-8')
        # except Exception:
        #     pass

setup_console_encoding()

from multiphysics_framework import (
    CouplingCoordinator,
    CouplingStep,
    CouplingInterface,
    CouplingDirection,
    CouplingType,
    ConvergenceCriterion,
    NormType,
    RelaxationStrategy,
    FluidThermalSolver,
    HeatConductionSolver,
    StructureMechanicsSolver,
    ModelBase
)


class SimpleCombustionModel(ModelBase):
    """
    简单的燃烧模型示例，演示如何扩展模型。
    
    该模型根据流体温度计算热释放率。
    """
    
    def __init__(self, name: str = "simple_combustion"):
        super().__init__(name, "combustion", {
            "heat_release_coeff": 1e6,
            "ignition_temp": 800.0
        })
    
    def initialize(self, solver_state: dict) -> None:
        super().initialize(solver_state)
        print(f"[{self.name}] 燃烧模型初始化完成")
    
    def evaluate(self, input_fields: dict) -> dict:
        super().evaluate(input_fields)
        
        fluid_temp = input_fields.get("fluid_temperature")
        if fluid_temp is None:
            return {}
        
        # 简化的热释放计算
        ignition_temp = self.parameters["ignition_temp"]
        coeff = self.parameters["heat_release_coeff"]
        
        # 仅在温度超过点火温度时产生热释放
        heat_release = np.where(fluid_temp > ignition_temp, 
                               coeff * (fluid_temp - ignition_temp) * 0.001,
                               0.0)
        
        print(f"[{self.name}] 平均热释放率: {np.mean(heat_release):.2e} W/m^3")
        
        return {"heat_release": heat_release}
    
    def get_input_fields(self) -> list:
        return ["fluid_temperature"]
    
    def get_output_fields(self) -> list:
        return ["heat_release"]


class SimpleCreepModel(ModelBase):
    """
    简单的蠕变模型示例，演示如何扩展模型。
    
    该模型根据温度和应力计算蠕变应变率。
    """
    
    def __init__(self, name: str = "simple_creep"):
        super().__init__(name, "creep", {
            "A": 1e-20,  # 蠕变常数
            "n": 4.0,    # 应力指数
            "Q": 3e5,    # 激活能
            "R": 8.314   # 气体常数
        })
    
    def initialize(self, solver_state: dict) -> None:
        super().initialize(solver_state)
        print(f"[{self.name}] 蠕变模型初始化完成")
    
    def evaluate(self, input_fields: dict) -> dict:
        super().evaluate(input_fields)
        
        temperature = input_fields.get("solid_temperature")
        stress = input_fields.get("stress")
        
        if temperature is None or stress is None:
            return {}
        
        # 简化的Norton蠕变模型
        # creep_strain_rate = A * stress^n * exp(-Q/RT)
        A = self.parameters["A"]
        n = self.parameters["n"]
        Q = self.parameters["Q"]
        R = self.parameters["R"]
        
        # 获取等效von Mises应力（简化：取xx方向正应力）
        if stress.ndim == 4:
            von_mises = stress[:, :, :, 0]
        else:
            von_mises = stress
        
        # 计算蠕变应变率
        creep_strain_rate = A * np.power(np.abs(von_mises) + 1e-10, n) * np.exp(-Q / (R * temperature))
        
        print(f"[{self.name}] 平均蠕变应变率: {np.mean(creep_strain_rate):.2e} 1/s")
        
        return {"creep_strain_rate": creep_strain_rate}
    
    def get_input_fields(self) -> list:
        return ["solid_temperature", "stress"]
    
    def get_output_fields(self) -> list:
        return ["creep_strain_rate"]


def create_turbine_blade_simulation():
    """
    创建涡轮叶片热-流-固耦合仿真配置。
    """
    print("="*60)
    print("航空发动机涡轮叶片热-流-固耦合分析")
    print("="*60)
    print()
    
    # 1. 创建耦合协调器
    print("[1/5] 创建耦合协调器...")
    coordinator = CouplingCoordinator(
        coupling_type=CouplingType.SEQUENTIAL,
        max_iterations=50
    )
    print(f"    协调器类型: {coordinator._coupling_type.value}")
    print(f"    最大迭代次数: {coordinator.convergence_control.max_iterations}")
    print()
    
    # 2. 创建求解器
    print("[2/5] 创建物理场求解器...")
    
    # 流体热求解器
    fluid_solver = FluidThermalSolver(
        name="fluid_solver",
        parameters={
            "inlet_temperature": 1600.0,    # 1600K 燃气温度
            "inlet_pressure": 600000.0,     # 600kPa
            "inlet_mach": 0.85,
            "prandtl_number": 0.7,
            "mesh_size": (20, 10, 10)
        }
    )
    print(f"    流体求解器: {fluid_solver.name}")
    print(f"      进口温度: {fluid_solver.inlet_temperature} K")
    print(f"      进口压力: {fluid_solver.inlet_pressure} Pa")
    
    # 热传导求解器
    heat_solver = HeatConductionSolver(
        name="heat_solver",
        parameters={
            "thermal_conductivity": 25.0,    # 高温合金
            "density": 8200.0,               # 密度
            "specific_heat": 550.0,          # 比热容
            "mesh_size": (10, 10, 10)
        }
    )
    print(f"    热传导求解器: {heat_solver.name}")
    print(f"      热导率: {heat_solver.thermal_conductivity} W/(m·K)")
    
    # 结构力学求解器
    structure_solver = StructureMechanicsSolver(
        name="structure_solver",
        parameters={
            "youngs_modulus": 180e9,         # 高温合金
            "poissons_ratio": 0.31,
            "thermal_expansion": 14e-6,      # 热膨胀系数
            "reference_temperature": 300.0,  # 室温
            "mesh_size": (10, 10, 10)
        }
    )
    print(f"    结构求解器: {structure_solver.name}")
    print(f"      杨氏模量: {structure_solver.youngs_modulus/1e9:.1f} GPa")
    
    # 注册求解器
    coordinator.register_solvers([fluid_solver, heat_solver, structure_solver])
    print()
    
    # 3. 创建物理模型（可选，演示扩展能力）
    print("[3/5] 注册物理模型（可选扩展）...")
    combustion_model = SimpleCombustionModel("combustion_1")
    creep_model = SimpleCreepModel("creep_1")
    coordinator.register_models([combustion_model, creep_model])
    print(f"    已注册模型: {coordinator.list_models()}")
    print()
    
    # 4. 配置数据交换接口
    print("[4/5] 配置耦合接口...")
    
    # 流体 -> 热传导：热流密度
    fluid_to_heat = CouplingInterface(
        source_solver="fluid_solver",
        target_solver="heat_solver",
        field_mapping={
            "wall_heat_flux": "wall_heat_flux",
            "fluid_pressure": "fluid_pressure"
        },
        direction=CouplingDirection.FORWARD
    )
    
    # 热传导 -> 流体：壁面温度
    heat_to_fluid = CouplingInterface(
        source_solver="heat_solver",
        target_solver="fluid_solver",
        field_mapping={
            "wall_temperature": "wall_temperature"
        },
        direction=CouplingDirection.FORWARD
    )
    
    # 热传导 -> 结构：固体温度
    heat_to_structure = CouplingInterface(
        source_solver="heat_solver",
        target_solver="structure_solver",
        field_mapping={
            "solid_temperature": "solid_temperature"
        },
        direction=CouplingDirection.FORWARD
    )
    
    coordinator.data_exchange.register_interfaces([
        fluid_to_heat, heat_to_fluid, heat_to_structure
    ])
    
    print(f"    已注册接口数量: {len(coordinator.data_exchange._interfaces)}")
    for iface in coordinator.data_exchange.list_all_interfaces():
        print(f"      {iface['source']} -> {iface['target']}: {list(iface['fields'].keys())}")
    print()
    
    # 5. 配置耦合步骤
    print("[5/5] 配置耦合流程...")
    
    # 步骤1: 流体求解（可选调用燃烧模型）
    step1 = CouplingStep(
        step_name="fluid_step",
        solver_names=["fluid_solver"],
        models=["combustion_1"],
        transfer_from="fluid_solver",
        transfer_to="heat_solver"
    )
    
    # 步骤2: 热传导求解
    step2 = CouplingStep(
        step_name="heat_step",
        solver_names=["heat_solver"],
        transfer_from="heat_solver",
        transfer_to="fluid_solver"
    )
    
    # 步骤3: 热传导到结构的数据传递
    step3 = CouplingStep(
        step_name="heat_to_structure",
        solver_names=[],
        transfer_from="heat_solver",
        transfer_to="structure_solver"
    )
    
    # 步骤4: 结构求解（调用蠕变模型）
    step4 = CouplingStep(
        step_name="structure_step",
        solver_names=["structure_solver"],
        models=["creep_1"]
    )
    
    coordinator.add_coupling_steps([step1, step2, step3, step4])
    print(f"    耦合步骤数量: {len(coordinator._steps)}")
    for step in coordinator._steps:
        print(f"      [{step.step_name}] 求解器: {step.solver_names}, 模型: {step.models}")
    print()
    
    return coordinator


def configure_convergence(coordinator: CouplingCoordinator):
    """
    配置收敛控制参数。
    """
    print("配置收敛控制...")
    
    # 设置收敛判据
    criteria = [
        ConvergenceCriterion(
            field_name="solid_temperature",
            tolerance=1e-3,
            norm_type=NormType.RELATIVE
        ),
        ConvergenceCriterion(
            field_name="fluid_temperature",
            tolerance=1e-3,
            norm_type=NormType.RELATIVE
        ),
        ConvergenceCriterion(
            field_name="wall_temperature",
            tolerance=1e-4,
            norm_type=NormType.RELATIVE
        )
    ]
    
    for criterion in criteria:
        coordinator.add_convergence_criterion(criterion)
        print(f"  监控场: {criterion.field_name}, 容差: {criterion.tolerance}")
    
    # 设置松弛因子
    coordinator.set_relaxation(
        field_name="solid_temperature",
        strategy=RelaxationStrategy.UNDER_RELAXATION,
        value=0.5
    )
    coordinator.set_relaxation(
        field_name="wall_temperature",
        strategy=RelaxationStrategy.UNDER_RELAXATION,
        value=0.3
    )
    print(f"  松弛场: {list(coordinator.convergence_control._relaxation_params.keys())}")
    print()
    
    # 添加迭代回调
    def on_iteration(coord, iteration):
        state = coord.convergence_control.get_last_state()
        if state and state.residuals:
            max_res = max(state.residuals.values())
            print(f"迭代 {iteration}: 最大残差 = {max_res:.2e}")
    
    coordinator.add_iteration_callback(on_iteration)
    
    def on_convergence(coord, converged):
        if converged:
            print("\n[OK] 耦合迭代已收敛!")
        else:
            print("\n[WARN] 达到最大迭代次数，未完全收敛")
    
    coordinator.add_convergence_callback(on_convergence)


def smart_format_value(value, min_threshold=1e-3, max_threshold=1e4):
    """
    智能格式化数值，根据量级选择合适的显示方式。
    
    Args:
        value: 数值
        min_threshold: 使用科学计数法的最小值阈值
        max_threshold: 使用科学计数法的最大值阈值
        
    Returns:
        str: 格式化后的字符串
    """
    abs_val = abs(value)
    
    if abs_val < 1e-15:
        return "0.00"
    elif abs_val < min_threshold or abs_val >= max_threshold:
        # 小量级或大量级使用科学计数法
        return f"{value:.2e}"
    elif abs_val < 1.0:
        # 0到1之间显示更多小数位
        return f"{value:.6f}"
    elif abs_val < 100.0:
        # 1到100之间显示2位小数
        return f"{value:.2f}"
    elif abs_val < 1000.0:
        # 100到1000之间显示1位小数
        return f"{value:.1f}"
    else:
        # 1000到1e4之间显示整数
        return f"{value:.0f}"


def run_simulation():
    """
    运行仿真。
    """
    # 创建仿真配置
    coordinator = create_turbine_blade_simulation()
    
    # 配置收敛控制
    configure_convergence(coordinator)
    
    # 初始化
    print("初始化所有组件...")
    coordinator.initialize()
    print(f"  已注册场: {coordinator.field_manager.list_fields()}")
    print()
    
    # 运行稳态耦合分析
    print("开始稳态耦合分析...")
    print("-"*60)
    result = coordinator.run_steady_state()
    print("-"*60)
    print()
    
    # 输出结果
    print("仿真结果:")
    print(f"  成功: {result['success']}")
    print(f"  收敛: {result['converged']}")
    print(f"  迭代次数: {result['iterations']}")
    print(f"  最终最大残差: {result['max_residual']:.2e}")
    
    if result['final_residuals']:
        print("  各场残差:")
        for field, res in result['final_residuals'].items():
            print(f"    {field}: {res:.2e}")
    
    # 获取关键结果
    print()
    print("关键场量统计:")
    
    fields_to_check = [
        "solid_temperature", "fluid_temperature", 
        "wall_temperature", "displacement", "stress"
    ]
    
    for field_name in fields_to_check:
        if field_name in coordinator.field_manager:
            field_data = coordinator.field_manager[field_name]
            data = field_data.data
            
            if isinstance(data, np.ndarray):
                print(f"  {field_name}:")
                print(f"    形状: {data.shape}")
                
                # 计算统计量
                data_min = np.min(data)
                data_max = np.max(data)
                data_mean = np.mean(data)
                
                # 根据数据量级选择格式化方式
                data_range = abs(data_max - data_min) if data_max != data_min else abs(data_mean)
                
                if data_range < 1e-3:
                    # 小量级数据（如位移）：使用科学计数法
                    print(f"    范围: [{data_min:.2e}, {data_max:.2e}] {field_data.units}")
                    print(f"    平均值: {data_mean:.2e} {field_data.units}")
                    
                    # 对于位移场，额外说明
                    if field_name == 'displacement':
                        print(f"    说明: 位移量级较小（约{data_mean:.2e} m），"
                              f"简化求解器下热膨胀导致的微米级变形")
                elif data_range > 1e6:
                    # 大量级数据（如应力）：使用科学计数法
                    print(f"    范围: [{data_min:.2e}, {data_max:.2e}] {field_data.units}")
                    print(f"    平均值: {data_mean:.2e} {field_data.units}")
                else:
                    # 中等量级数据（如温度）：使用普通格式化
                    print(f"    范围: [{smart_format_value(data_min)}, {smart_format_value(data_max)}] {field_data.units}")
                    print(f"    平均值: {smart_format_value(data_mean)} {field_data.units}")
    
    print()
    print("="*60)
    print("仿真完成")
    print("="*60)
    
    return coordinator, result


if __name__ == "__main__":
    coordinator, result = run_simulation()
