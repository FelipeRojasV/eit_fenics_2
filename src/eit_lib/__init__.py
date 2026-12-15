"""Modelos EIT independientes de FEniCS (etapa 1)."""
from .geometry import GeometrySpec, RegionSpec
from .materials import MaterialSpec
from .electrodes import ElectrodeSpec, uniform_electrodes
from .protocols import Protocol, ProtocolBuilder

__version__ = "3.0.2"
from .parameterization import RegionParameters
from .measurements import ForwardResult, extract_measurements
