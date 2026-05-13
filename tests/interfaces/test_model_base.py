"""Unit tests for ModelBase."""
import numpy as np
import pytest
from typing import Dict, Any, List

from multiphysics_framework.interfaces.model_base import ModelBase


class MockModel(ModelBase):
    """Concrete mock model for testing."""
    
    def __init__(self, name: str = "mock_model"):
        super().__init__(name, "test_model", {"param1": 1.0})
        self._evaluated = False
    
    def initialize(self, solver_state: Dict[str, Any]) -> None:
        super().initialize(solver_state)
        self._solver_state = solver_state
    
    def evaluate(self, input_fields: Dict[str, Any]) -> Dict[str, Any]:
        result = super().evaluate(input_fields)
        self._evaluated = True
        
        temp = input_fields.get("temperature", np.zeros(3))
        output = {"output": temp * 2.0}
        
        result.update(output)
        return result
    
    def get_input_fields(self) -> List[str]:
        return ["temperature"]
    
    def get_output_fields(self) -> List[str]:
        return ["output"]


class TestModelBase:
    """Test ModelBase class."""
    
    def setup_method(self):
        """Setup before each test."""
        self.model = MockModel(name="test_model")
    
    def test_initialization(self):
        """Test basic initialization."""
        assert self.model.name == "test_model"
        assert self.model.model_type == "test_model"
        assert not self.model.is_initialized
        assert "param1" in self.model.parameters
        assert self.model.parameters["param1"] == 1.0
    
    def test_initialize(self):
        """Test initialize method."""
        state = {"field_manager": "test", "solvers": {}}
        self.model.initialize(state)
        
        assert self.model.is_initialized
    
    def test_evaluate(self):
        """Test evaluate method."""
        self.model.initialize({})
        
        input_data = {"temperature": np.array([100.0, 200.0, 300.0])}
        result = self.model.evaluate(input_data)
        
        assert self.model._evaluated
        assert "output" in result
        assert np.allclose(result["output"], np.array([200.0, 400.0, 600.0]))
    
    def test_evaluate_not_initialized(self):
        """Test evaluate without initialization raises error."""
        with pytest.raises(RuntimeError):
            self.model.evaluate({})
    
    def test_input_fields(self):
        """Test input fields declaration."""
        inputs = self.model.get_input_fields()
        assert inputs == ["temperature"]
    
    def test_output_fields(self):
        """Test output fields declaration."""
        outputs = self.model.get_output_fields()
        assert outputs == ["output"]
    
    def test_repr(self):
        """Test string representation."""
        repr_str = repr(self.model)
        assert "test_model" in repr_str
        assert "test_model" in repr_str  # Should contain both name and type
