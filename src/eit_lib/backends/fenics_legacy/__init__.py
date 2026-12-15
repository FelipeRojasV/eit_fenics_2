"""API del backend FEM de la etapa 2A. Requiere DOLFIN Legacy."""
try:
    import dolfin
except ImportError as exc:
    raise ImportError("Etapa 2A requiere FEniCS Legacy (dolfin 2019.1.0). Consulta README.md") from exc
from .context import FEMContext, build_context
from .mesh import generate_mesh
from .markers import (build_cell_markers, discretize_electrodes,
                      build_facet_markers, compute_effective_lengths)
from .spaces import build_function_spaces
from .conductivity import build_conductivity
from .forward import GAPSolver
from .sensitivity import RegionalForwardModel
