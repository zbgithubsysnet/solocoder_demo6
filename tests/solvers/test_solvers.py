"""Unit tests for solvers module."""
import numpy as np
import pytest

from multiphysics_framework.core.field_manager import FieldManager
from multiphysics_framework.solvers.fluid_thermal import FluidThermalSolver
from multiphysics_framework.solvers.heat_conduction import HeatConductionSolver
from multiphysics_framework.solvers.structure_mechanics import StructureMechanicsSolver


class TestHeatConductionSolver:
    """Test HeatConductionSolver."""
    
    def setup_method(self):
        """Setup before each test."""
        self.fm = FieldManager()
        
    def test_initialization(self):
        """Test solver initialization."""
        solver = HeatConductionSolver(
            name="test_heat",
            parameters={
                "thermal_conductivity": 25.0,
                "density": 8200.0,
                "specific_heat": 550.0,
                "mesh_size": (5, 5, 5)
            }
        )
        
        assert solver.name == "test_heat"
        assert solver.solver_type == "heat"
        assert solver.thermal_conductivity == 25.0
        assert solver.density == 8200.0
        assert solver.specific_heat == 550.0
        assert not solver.is_initialized
    
    def test_initialize_fields(self):
        """Test field initialization during initialize()."""
        solver = HeatConductionSolver(
            name="test_heat",
            parameters={"mesh_size": (5, 5, 5)}
        )
        
        solver.initialize(self.fm)
        
        assert solver.is_initialized
        assert "solid_temperature" in self.fm
        assert "wall_heat_flux" in self.fm
        
        temp_field = self.fm.get_field("solid_temperature")
        assert temp_field.data.shape == (5, 5, 5)
    
    def test_field_dependencies(self):
        """Test field dependencies."""
        solver = HeatConductionSolver(name="test")
        deps = solver.get_field_dependencies()
        
        assert "wall_heat_flux" in deps
    
    def test_produced_fields(self):
        """Test produced fields."""
        solver = HeatConductionSolver(name="test")
        produced = solver.get_produced_fields()
        
        assert "solid_temperature" in produced
        assert "wall_temperature" in produced


class TestFluidThermalSolver:
    """Test FluidThermalSolver."""
    
    def setup_method(self):
        """Setup before each test."""
        self.fm = FieldManager()
    
    def test_initialization(self):
        """Test solver initialization."""
        solver = FluidThermalSolver(
            name="test_fluid",
            parameters={
                "inlet_temperature": 1600.0,
                "inlet_pressure": 600000.0,
                "inlet_mach": 0.85,
                "prandtl_number": 0.7,
                "mesh_size": (10, 5, 5)
            }
        )
        
        assert solver.name == "test_fluid"
        assert solver.solver_type == "fluid"
        assert solver.inlet_temperature == 1600.0
        assert solver.inlet_pressure == 600000.0
        assert solver.inlet_mach == 0.85
        assert not solver.is_initialized
    
    def test_initialize_fields(self):
        """Test field initialization during initialize()."""
        solver = FluidThermalSolver(
            name="test_fluid",
            parameters={"mesh_size": (5, 5, 5)}
        )
        
        solver.initialize(self.fm)
        
        assert solver.is_initialized
        assert "fluid_temperature" in self.fm
        assert "fluid_pressure" in self.fm
        assert "fluid_velocity" in self.fm
        assert "wall_temperature" in self.fm
        
        temp_field = self.fm.get_field("fluid_temperature")
        assert temp_field.data.shape == (5, 5, 5)
        
        velocity_field = self.fm.get_field("fluid_velocity")
        # Velocity should be 4D: (x, y, z, 3 components)
        assert velocity_field.data.shape == (5, 5, 5, 3)
    
    def test_field_dependencies(self):
        """Test field dependencies."""
        solver = FluidThermalSolver(name="test")
        deps = solver.get_field_dependencies()
        
        assert "wall_temperature" in deps
    
    def test_produced_fields(self):
        """Test produced fields."""
        solver = FluidThermalSolver(name="test")
        produced = solver.get_produced_fields()
        
        assert "fluid_temperature" in produced
        assert "fluid_pressure" in produced
        assert "fluid_velocity" in produced
        assert "wall_heat_flux" in produced


class TestStructureMechanicsSolver:
    """Test StructureMechanicsSolver."""
    
    def setup_method(self):
        """Setup before each test."""
        self.fm = FieldManager()
    
    def test_initialization(self):
        """Test solver initialization."""
        solver = StructureMechanicsSolver(
            name="test_structure",
            parameters={
                "youngs_modulus": 180e9,
                "poissons_ratio": 0.31,
                "thermal_expansion": 14e-6,
                "reference_temperature": 300.0,
                "mesh_size": (5, 5, 5)
            }
        )
        
        assert solver.name == "test_structure"
        assert solver.solver_type == "structure"
        assert solver.youngs_modulus == 180e9
        assert solver.poissons_ratio == 0.31
        assert solver.thermal_expansion == 14e-6
        assert not solver.is_initialized
    
    def test_initialize_fields(self):
        """Test field initialization during initialize()."""
        solver = StructureMechanicsSolver(
            name="test_structure",
            parameters={"mesh_size": (5, 5, 5)}
        )
        
        solver.initialize(self.fm)
        
        assert solver.is_initialized
        assert "displacement" in self.fm
        assert "stress" in self.fm
        assert "solid_temperature" in self.fm
        assert "fluid_pressure" in self.fm
        
        disp_field = self.fm.get_field("displacement")
        # Displacement should be 4D: (x, y, z, 3 components)
        assert disp_field.data.shape == (5, 5, 5, 3)
        
        stress_field = self.fm.get_field("stress")
        # Stress should be 4D: (x, y, z, 6 components)
        assert stress_field.data.shape == (5, 5, 5, 6)
    
    def test_field_dependencies(self):
        """Test field dependencies."""
        solver = StructureMechanicsSolver(name="test")
        deps = solver.get_field_dependencies()
        
        assert "solid_temperature" in deps
        assert "fluid_pressure" in deps
    
    def test_produced_fields(self):
        """Test produced fields."""
        solver = StructureMechanicsSolver(name="test")
        produced = solver.get_produced_fields()
        
        assert "displacement" in produced
        assert "stress" in produced
        assert "strain" in produced


class TestSolverSolveCycle:
    """Test the full solve cycle for all solvers."""
    
    def test_heat_solver_cycle(self):
        """Test heat conduction solver solve cycle."""
        fm = FieldManager()
        solver = HeatConductionSolver(
            name="test_heat",
            parameters={"mesh_size": (5, 5, 5)}
        )
        solver.initialize(fm)
        
        # Provide wall heat flux
        fm["wall_heat_flux"] = np.ones((5, 5)) * 1000.0
        
        # Solve
        result = solver.solve(time_step=0.0)
        assert result
        
        # Update fields
        solver.update_fields()
        
        # Check that fields were updated
        assert "wall_temperature" in fm
        
        # Check iteration count
        assert solver.get_iteration_count() == 1
    
    def test_fluid_solver_cycle(self):
        """Test fluid thermal solver solve cycle."""
        fm = FieldManager()
        solver = FluidThermalSolver(
            name="test_fluid",
            parameters={"mesh_size": (5, 5, 5)}
        )
        solver.initialize(fm)
        
        # Provide wall temperature
        fm["wall_temperature"] = np.ones((5, 5)) * 500.0
        
        # Solve
        result = solver.solve(time_step=0.0)
        assert result
        
        # Update fields
        solver.update_fields()
        
        # Check that fields were updated
        assert "wall_heat_flux" in fm
        
        # Check iteration count
        assert solver.get_iteration_count() == 1
    
    def test_structure_solver_cycle(self):
        """Test structure mechanics solver solve cycle."""
        fm = FieldManager()
        solver = StructureMechanicsSolver(
            name="test_structure",
            parameters={"mesh_size": (5, 5, 5)}
        )
        solver.initialize(fm)
        
        # Provide temperature and pressure
        fm["solid_temperature"] = np.ones((5, 5, 5)) * 600.0
        fm["fluid_pressure"] = np.ones((5, 5, 5)) * 500000.0
        
        # Solve
        result = solver.solve(time_step=0.0)
        assert result
        
        # Update fields
        solver.update_fields()
        
        # Check that fields were updated
        assert "strain" in fm
        
        # Check iteration count
        assert solver.get_iteration_count() == 1
