"""Unit tests for ConvergenceControl."""
import numpy as np
import pytest

from multiphysics_framework.core.convergence_control import (
    ConvergenceControl,
    ConvergenceCriterion,
    NormType,
    RelaxationStrategy,
    RelaxationParameter
)
from multiphysics_framework.core.field_manager import FieldManager


class TestConvergenceCriterion:
    """Test ConvergenceCriterion class."""
    
    def test_create_basic(self):
        """Test creating basic criterion."""
        criterion = ConvergenceCriterion(
            field_name="temperature",
            tolerance=1e-3,
            norm_type=NormType.RELATIVE
        )
        
        assert criterion.field_name == "temperature"
        assert criterion.tolerance == 1e-3
        assert criterion.norm_type == NormType.RELATIVE
        assert criterion.is_active


class TestConvergenceControl:
    """Test ConvergenceControl class."""
    
    def setup_method(self):
        """Setup before each test."""
        self.cc = ConvergenceControl(max_iterations=50)
        self.fm = FieldManager()
        self.cc.initialize(self.fm)
    
    def test_initialization(self):
        """Test initialization."""
        cc = ConvergenceControl(max_iterations=100)
        assert cc.max_iterations == 100
        assert cc.get_history_length() == 0
    
    def test_add_criterion(self):
        """Test adding convergence criterion."""
        criterion = ConvergenceCriterion(
            field_name="temp",
            tolerance=1e-3
        )
        
        self.cc.add_criterion(criterion)
        assert len(self.cc._criteria) == 1
    
    def test_add_criteria(self):
        """Test adding multiple criteria."""
        criteria = [
            ConvergenceCriterion(field_name="a", tolerance=1e-3),
            ConvergenceCriterion(field_name="b", tolerance=1e-4),
        ]
        
        self.cc.add_criteria(criteria)
        assert len(self.cc._criteria) == 2
    
    def test_set_relaxation(self):
        """Test setting relaxation parameters."""
        self.cc.set_relaxation(
            field_name="temperature",
            strategy=RelaxationStrategy.UNDER_RELAXATION,
            value=0.5
        )
        
        assert "temperature" in self.cc._relaxation_params
        param = self.cc._relaxation_params["temperature"]
        assert param.strategy == RelaxationStrategy.UNDER_RELAXATION
        assert param.value == 0.5
    
    def test_compute_residual_l2(self):
        """Test computing L2 norm residual."""
        old = np.array([1.0, 2.0, 3.0])
        new = np.array([1.1, 2.1, 3.1])
        
        residual = self.cc.compute_residual(
            field_name="test",
            old_data=old,
            new_data=new,
            norm_type=NormType.L2
        )
        
        assert residual > 0
        assert np.isclose(residual, np.sqrt(0.03))
    
    def test_compute_residual_relative(self):
        """Test computing relative norm residual."""
        old = np.array([100.0, 200.0, 300.0])
        new = np.array([101.0, 202.0, 303.0])
        
        residual = self.cc.compute_residual(
            field_name="test",
            old_data=old,
            new_data=new,
            norm_type=NormType.RELATIVE
        )
        
        assert 0 < residual < 1  # Should be about 1% relative error
    
    def test_check_convergence_first_iteration(self):
        """Test convergence check on first iteration (no history)."""
        self.fm.register_field("temp", np.array([100.0, 200.0]))
        self.fm.save_snapshot()
        
        self.cc.add_criterion(ConvergenceCriterion(
            field_name="temp",
            tolerance=1e-3
        ))
        
        state = self.cc.check_convergence()
        
        # First iteration should not be converged (no previous data)
        assert not state.all_converged
        assert len(state.converged_fields) == 0
    
    def test_check_convergence_converged(self):
        """Test convergence check when converged."""
        self.fm.register_field("temp", np.array([100.0, 200.0]))
        self.fm.save_snapshot()
        
        self.cc.add_criterion(ConvergenceCriterion(
            field_name="temp",
            tolerance=1e-2,
            norm_type=NormType.L2
        ))
        
        # Small change - should converge
        self.fm["temp"] = np.array([100.001, 200.001])
        self.fm.save_snapshot()
        
        state = self.cc.check_convergence()
        
        assert state.all_converged
        assert "temp" in state.converged_fields
    
    def test_check_convergence_not_converged(self):
        """Test convergence check when not converged."""
        self.fm.register_field("temp", np.array([100.0, 200.0]))
        self.fm.save_snapshot()
        
        self.cc.add_criterion(ConvergenceCriterion(
            field_name="temp",
            tolerance=1e-3,
            norm_type=NormType.L2
        ))
        
        # Large change - should not converge
        self.fm["temp"] = np.array([150.0, 250.0])
        self.fm.save_snapshot()
        
        state = self.cc.check_convergence()
        
        assert not state.all_converged
        assert state.max_residual > 1e-3
    
    def test_apply_relaxation_constant(self):
        """Test applying constant relaxation."""
        self.cc.set_relaxation(
            field_name="test",
            strategy=RelaxationStrategy.CONSTANT,
            value=0.5
        )
        
        old = np.array([0.0, 0.0])
        new = np.array([100.0, 200.0])
        
        relaxed = self.cc.apply_relaxation("test", old, new)
        
        # With alpha=0.5: old + 0.5*(new-old)
        expected = np.array([50.0, 100.0])
        assert np.allclose(relaxed, expected)
    
    def test_apply_relaxation_under(self):
        """Test applying under-relaxation."""
        self.cc.set_relaxation(
            field_name="test",
            strategy=RelaxationStrategy.UNDER_RELAXATION,
            value=0.3
        )
        
        old = np.array([100.0])
        new = np.array([200.0])
        
        relaxed = self.cc.apply_relaxation("test", old, new)
        
        # Under-relaxation with alpha=0.3
        expected = 100.0 + 0.3 * (200.0 - 100.0)
        assert np.isclose(relaxed[0], expected)
    
    def test_should_continue(self):
        """Test should_continue logic."""
        cc = ConvergenceControl(max_iterations=3)
        
        # Before any iterations
        assert cc.should_continue()
    
    def test_get_history(self):
        """Test getting convergence history."""
        history = self.cc.get_history()
        assert isinstance(history, list)
        assert len(history) == 0
    
    def test_register_norm_function(self):
        """Test registering custom norm function."""
        def custom_norm(old, new):
            return np.max(np.abs(new - old))
        
        self.cc.register_norm_function("custom_max", custom_norm)
        assert "custom_max" in self.cc._custom_norm_functions
