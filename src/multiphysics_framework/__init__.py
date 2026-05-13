from .core.field_manager import FieldManager
from .core.data_exchange import DataExchange, CouplingInterface, CouplingDirection
from .core.coupling_coordinator import (
    CouplingCoordinator, 
    CouplingType, 
    CouplingStep
)
from .core.convergence_control import (
    ConvergenceControl, 
    RelaxationStrategy,
    ConvergenceCriterion,
    NormType
)

from .solvers.heat_conduction import HeatConductionSolver
from .solvers.fluid_thermal import FluidThermalSolver
from .solvers.structure_mechanics import StructureMechanicsSolver

from .interfaces.field_manager_protocol import FieldManagerProtocol
from .interfaces.model_base import ModelBase
from .interfaces.solver_base import SolverBase

__version__ = "0.1.0"

__all__ = [
    "FieldManager",
    "FieldManagerProtocol",
    "DataExchange",
    "CouplingInterface",
    "CouplingDirection",
    "CouplingCoordinator",
    "CouplingType",
    "CouplingStep",
    "ConvergenceControl",
    "RelaxationStrategy",
    "ConvergenceCriterion",
    "NormType",
    "HeatConductionSolver",
    "FluidThermalSolver",
    "StructureMechanicsSolver",
    "SolverBase",
    "ModelBase",
]
