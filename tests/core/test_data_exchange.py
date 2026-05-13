"""Unit tests for DataExchange."""
import numpy as np
import pytest

from multiphysics_framework.core.data_exchange import (
    DataExchange,
    CouplingInterface,
    CouplingDirection
)
from multiphysics_framework.core.field_manager import FieldManager


class TestCouplingInterface:
    """Test CouplingInterface class."""
    
    def test_create_basic(self):
        """Test creating basic interface."""
        interface = CouplingInterface(
            source_solver="fluid",
            target_solver="heat",
            field_mapping={"heat_flux": "wall_heat_flux"},
            direction=CouplingDirection.FORWARD
        )
        
        assert interface.source_solver == "fluid"
        assert interface.target_solver == "heat"
        assert interface.field_mapping == {"heat_flux": "wall_heat_flux"}
        assert interface.direction == CouplingDirection.FORWARD
        assert interface.is_active
    
    def test_get_source_fields(self):
        """Test getting source fields."""
        interface = CouplingInterface(
            source_solver="A",
            target_solver="B",
            field_mapping={"a1": "b1", "a2": "b2"}
        )
        
        sources = interface.get_source_fields()
        assert len(sources) == 2
        assert "a1" in sources
        assert "a2" in sources
    
    def test_get_target_fields(self):
        """Test getting target fields."""
        interface = CouplingInterface(
            source_solver="A",
            target_solver="B",
            field_mapping={"a1": "b1", "a2": "b2"}
        )
        
        targets = interface.get_target_fields()
        assert len(targets) == 2
        assert "b1" in targets
        assert "b2" in targets
    
    def test_transform_function(self):
        """Test field transformation."""
        def celsius_to_kelvin(c):
            return c + 273.15
        
        interface = CouplingInterface(
            source_solver="A",
            target_solver="B",
            field_mapping={"temp_c": "temp_k"},
            transform_functions={"temp_c": celsius_to_kelvin}
        )
        
        assert interface.has_transform("temp_c")
        assert not interface.has_transform("nonexistent")
        
        result = interface.apply_transform("temp_c", 25.0)
        assert np.isclose(result, 298.15)


class TestDataExchange:
    """Test DataExchange class."""
    
    def setup_method(self):
        """Setup before each test."""
        self.de = DataExchange()
        self.fm = FieldManager()
        self.de.initialize(self.fm)
    
    def test_initialization(self):
        """Test initialization."""
        de = DataExchange()
        assert de._field_manager is None
        
        fm = FieldManager()
        de.initialize(fm)
        assert de._field_manager == fm
    
    def test_register_interface(self):
        """Test registering interface."""
        interface = CouplingInterface(
            source_solver="A",
            target_solver="B",
            field_mapping={"x": "y"}
        )
        
        self.de.register_interface(interface)
        assert len(self.de._interfaces) == 1
    
    def test_register_interfaces(self):
        """Test registering multiple interfaces."""
        interfaces = [
            CouplingInterface(source_solver="A", target_solver="B", field_mapping={}),
            CouplingInterface(source_solver="B", target_solver="C", field_mapping={}),
        ]
        
        self.de.register_interfaces(interfaces)
        assert len(self.de._interfaces) == 2
    
    def test_get_interfaces_filtering(self):
        """Test getting interfaces with filtering."""
        self.de.register_interface(CouplingInterface(
            source_solver="fluid", target_solver="heat", field_mapping={}
        ))
        self.de.register_interface(CouplingInterface(
            source_solver="heat", target_solver="structure", field_mapping={}
        ))
        
        # Filter by source
        fluid_interfaces = self.de.get_interfaces(source_solver="fluid")
        assert len(fluid_interfaces) == 1
        
        # Filter by target
        heat_interfaces = self.de.get_interfaces(target_solver="heat")
        assert len(heat_interfaces) == 1
        
        # Filter by both
        both = self.de.get_interfaces(source_solver="fluid", target_solver="heat")
        assert len(both) == 1
    
    def test_get_interfaces_inactive(self):
        """Test that inactive interfaces are filtered out."""
        active = CouplingInterface(
            source_solver="A", target_solver="B", field_mapping={}, is_active=True
        )
        inactive = CouplingInterface(
            source_solver="A", target_solver="B", field_mapping={}, is_active=False
        )
        
        self.de.register_interface(active)
        self.de.register_interface(inactive)
        
        all_active = self.de.get_interfaces()
        assert len(all_active) == 1
    
    def test_transfer_fields(self):
        """Test field transfer."""
        # Setup source data
        source_data = np.array([100.0, 200.0, 300.0])
        self.fm.register_field("source_field", source_data, units="K")
        
        # Register interface
        interface = CouplingInterface(
            source_solver="A",
            target_solver="B",
            field_mapping={"source_field": "target_field"}
        )
        self.de.register_interface(interface)
        
        # Transfer
        self.de.transfer_fields("A", "B")
        
        # Check target was created/updated
        assert "target_field" in self.fm
        target_field = self.fm.get_field("target_field")
        assert np.array_equal(target_field.data, source_data)
    
    def test_transfer_fields_with_transform(self):
        """Test field transfer with transformation."""
        # Setup source data in Celsius
        self.fm.register_field("temp_c", np.array([0.0, 25.0, 100.0]), units="C")
        
        # Register interface with transform
        interface = CouplingInterface(
            source_solver="A",
            target_solver="B",
            field_mapping={"temp_c": "temp_k"},
            transform_functions={"temp_c": lambda c: c + 273.15}
        )
        self.de.register_interface(interface)
        
        # Transfer
        self.de.transfer_fields("A", "B")
        
        # Check conversion
        target = self.fm.get_field("temp_k")
        expected = np.array([273.15, 298.15, 373.15])
        assert np.allclose(target.data, expected)
    
    def test_transfer_fields_update_existing(self):
        """Test transfer updates existing field."""
        # Initial target field
        self.fm.register_field("target", np.zeros(3), units="m")
        
        # Source data
        self.fm.register_field("source", np.array([1.0, 2.0, 3.0]), units="m")
        
        # Interface
        interface = CouplingInterface(
            source_solver="A",
            target_solver="B",
            field_mapping={"source": "target"}
        )
        self.de.register_interface(interface)
        
        # Transfer
        self.de.transfer_fields("A", "B")
        
        # Check target was updated
        target = self.fm.get_field("target")
        assert np.array_equal(target.data, np.array([1.0, 2.0, 3.0]))
    
    def test_transfer_not_initialized(self):
        """Test transfer without initialization raises error."""
        de = DataExchange()  # Not initialized
        
        with pytest.raises(RuntimeError):
            de.transfer_fields("A", "B")
    
    def test_list_all_interfaces(self):
        """Test listing all interfaces."""
        interface = CouplingInterface(
            source_solver="A",
            target_solver="B",
            field_mapping={"x": "y"},
            direction=CouplingDirection.FORWARD,
            is_active=True
        )
        self.de.register_interface(interface)
        
        info_list = self.de.list_all_interfaces()
        assert len(info_list) == 1
        
        info = info_list[0]
        assert info["source"] == "A"
        assert info["target"] == "B"
        assert info["fields"] == {"x": "y"}
        assert info["direction"] == "forward"
        assert info["active"] == True
