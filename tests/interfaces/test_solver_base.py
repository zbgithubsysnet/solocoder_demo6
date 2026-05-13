"""Unit tests for SolverBase."""
import numpy as np
import pytest
from typing import Dict, Any, List

from multiphysics_framework.core.field_manager import FieldManager
from multiphysics_framework.interfaces.field_manager_protocol import FieldManagerProtocol
from multiphysics_framework.interfaces.solver_base import SolverBase


class MockSolver(SolverBase):
    """Concrete mock solver for testing."""
    
    def __init__(self, name: str = "mock", params: Dict[str, Any] = None):
        super().__init__(name, "test", params)
        self._solved = False
        self._solve_result = True
    
    def initialize(self, field_manager: FieldManagerProtocol) -> None:
        super().initialize(field_manager)
        # Register a test field
        if "test_field" not in field_manager:
            field_manager.register_field(
                name="test_field",
                data=np.zeros(3),
                units="m"
            )
    
    def solve(self, time_step: float = 0.0) -> bool:
        result = super().solve(time_step)
        self._solved = True
        return result and self._solve_result
    
    def update_fields(self) -> None:
        if self.field_manager is not None:
            self.field_manager["test_field"] = np.array([1.0, 2.0, 3.0])
    
    def get_field_dependencies(self) -> List[str]:
        return ["input_field"]
    
    def get_produced_fields(self) -> List[str]:
        return ["test_field"]


class TestSolverBase:
    """Test SolverBase class."""
    
    def setup_method(self):
        """Setup before each test."""
        self.solver = MockSolver(name="test_solver")
        self.fm = FieldManager()
    
    def test_initialization(self):
        """Test basic initialization."""
        assert self.solver.name == "test_solver"
        assert self.solver.solver_type == "test"
        assert not self.solver.is_initialized
        assert self.solver.get_iteration_count() == 0
    
    def test_initialize(self):
        """Test initialize method."""
        self.solver.initialize(self.fm)
        
        assert self.solver.is_initialized
        assert self.solver.field_manager == self.fm
        assert "test_field" in self.fm
    
    def test_solve(self):
        """Test solve method."""
        self.solver.initialize(self.fm)
        
        result = self.solver.solve(time_step=0.0)
        
        assert result
        assert self.solver._solved
        assert self.solver.get_iteration_count() == 1
    
    def test_solve_not_initialized(self):
        """Test solve without initialization raises error."""
        with pytest.raises(RuntimeError):
            self.solver.solve()
    
    def test_update_fields(self):
        """Test update_fields method."""
        self.solver.initialize(self.fm)
        
        initial = self.fm.get_field("test_field")
        assert np.allclose(initial.data, np.zeros(3))
        
        self.solver.update_fields()
        
        updated = self.fm.get_field("test_field")
        assert np.allclose(updated.data, np.array([1.0, 2.0, 3.0]))
    
    def test_field_dependencies(self):
        """Test field dependencies."""
        deps = self.solver.get_field_dependencies()
        assert deps == ["input_field"]
    
    def test_produced_fields(self):
        """Test produced fields."""
        produced = self.solver.get_produced_fields()
        assert produced == ["test_field"]
    
    def test_iteration_count(self):
        """Test iteration count tracking."""
        self.solver.initialize(self.fm)
        
        assert self.solver.get_iteration_count() == 0
        
        self.solver.solve()
        assert self.solver.get_iteration_count() == 1
        
        self.solver.solve()
        assert self.solver.get_iteration_count() == 2
        
        self.solver.reset_iteration_count()
        assert self.solver.get_iteration_count() == 0
    
    def test_repr(self):
        """Test string representation."""
        repr_str = repr(self.solver)
        assert "test_solver" in repr_str
        assert "test" in repr_str
