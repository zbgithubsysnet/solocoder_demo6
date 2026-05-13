"""Unit tests for FieldManager."""
import numpy as np
import pytest

from multiphysics_framework.core.field_manager import FieldManager, FieldData


class TestFieldData:
    """Test FieldData class."""
    
    def test_create_basic(self):
        """Test creating basic FieldData."""
        data = np.array([1.0, 2.0, 3.0])
        field = FieldData(name="temperature", data=data, units="K")
        
        assert field.name == "temperature"
        assert field.units == "K"
        assert np.array_equal(field.data, data)
    
    def test_clone(self):
        """Test cloning FieldData."""
        data = np.array([1.0, 2.0, 3.0])
        field = FieldData(name="test", data=data, units="m")
        
        cloned = field.clone()
        
        assert cloned.name == field.name
        assert cloned.units == field.units
        assert np.array_equal(cloned.data, field.data)
        
        cloned.data[0] = 100.0
        assert field.data[0] == 1.0  # Original should not change


class TestFieldManager:
    """Test FieldManager class."""
    
    def setup_method(self):
        """Setup before each test."""
        self.fm = FieldManager()
    
    def test_register_field(self):
        """Test registering a field."""
        data = np.zeros((3, 3))
        field = self.fm.register_field(
            name="temperature",
            data=data,
            units="K",
            dtype="float64",
            dimension=0
        )
        
        assert field.name == "temperature"
        assert "temperature" in self.fm
        assert self.fm.has_field("temperature")
    
    def test_register_duplicate_field(self):
        """Test registering duplicate field raises error."""
        self.fm.register_field(name="test", data=np.zeros(3))
        
        with pytest.raises(ValueError):
            self.fm.register_field(name="test", data=np.ones(3))
    
    def test_get_field(self):
        """Test getting a field."""
        original_data = np.array([1.0, 2.0, 3.0])
        self.fm.register_field(name="temp", data=original_data, units="K")
        
        field = self.fm.get_field("temp")
        
        assert field.name == "temp"
        assert field.units == "K"
        assert np.array_equal(field.data, original_data)
        
        field.data[0] = 100.0
        assert self.fm["temp"].data[0] == 1.0  # Should be a copy
    
    def test_get_nonexistent_field(self):
        """Test getting nonexistent field raises KeyError."""
        with pytest.raises(KeyError):
            self.fm.get_field("nonexistent")
    
    def test_update_field(self):
        """Test updating a field."""
        self.fm.register_field(name="temp", data=np.zeros(3), units="K")
        new_data = np.array([100.0, 200.0, 300.0])
        
        self.fm.update_field("temp", new_data)
        
        field = self.fm.get_field("temp")
        assert np.array_equal(field.data, new_data)
    
    def test_list_fields(self):
        """Test listing all fields."""
        self.fm.register_field(name="a", data=np.zeros(3))
        self.fm.register_field(name="b", data=np.zeros(3))
        
        fields = self.fm.list_fields()
        
        assert len(fields) == 2
        assert "a" in fields
        assert "b" in fields
    
    def test_snapshot_history(self):
        """Test snapshot history."""
        self.fm.register_field(name="value", data=np.array([1.0]))
        
        assert self.fm.get_history_length() == 0
        
        self.fm.save_snapshot()
        assert self.fm.get_history_length() == 1
        
        self.fm["value"] = np.array([2.0])
        self.fm.save_snapshot()
        assert self.fm.get_history_length() == 2
        
        prev = self.fm.get_previous_snapshot()
        assert prev is not None
        assert prev["value"].data[0] == 1.0
        
        current = self.fm.get_current_snapshot()
        assert current["value"].data[0] == 2.0
    
    def test_clear_history(self):
        """Test clearing history."""
        self.fm.register_field(name="v", data=np.zeros(3))
        self.fm.save_snapshot()
        self.fm.save_snapshot()
        
        assert self.fm.get_history_length() == 2
        
        self.fm.clear_history()
        assert self.fm.get_history_length() == 0
    
    def test_get_all_fields(self):
        """Test getting all fields."""
        self.fm.register_field(name="t", data=np.array([1.0]), units="K")
        self.fm.register_field(name="p", data=np.array([2.0]), units="Pa")
        
        all_fields = self.fm.get_all_fields()
        
        assert len(all_fields) == 2
        assert "t" in all_fields
        assert "p" in all_fields
        
        all_fields["t"].data[0] = 999.0
        assert self.fm["t"].data[0] == 1.0  # Should be a copy
    
    def test_operator_overloads(self):
        """Test operator overloads."""
        self.fm.register_field(name="test", data=np.array([5.0]))
        
        assert "test" in self.fm
        
        field = self.fm["test"]
        assert field.data[0] == 5.0
        
        self.fm["test"] = np.array([10.0])
        assert self.fm["test"].data[0] == 10.0
