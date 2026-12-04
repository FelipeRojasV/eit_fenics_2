"""eit_lib: Biblioteca de Tomografía de Impedancia Eléctrica (EIT) 2D.

Este paquete no importa FEniCS al cargarse. El backend FEM se incorpora
a partir de la etapa 2 en el subpaquete ``eit_lib.backends``.
"""

__version__ = "0.1.0"

from .electrodes import ElectrodeSpec
from .geometry import GeometrySpec, MeshData, RegionSpec
from .materials import MaterialSpec

__all__ = [
    "__version__",
    "GeometrySpec",
    "RegionSpec",
    "MeshData",
    "MaterialSpec",
    "ElectrodeSpec",
]
