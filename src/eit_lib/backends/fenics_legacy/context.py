"""Integra malla, marcadores, espacios y conductividad, sin resolver EDP."""
from dataclasses import dataclass
import dolfin as df
from .mesh import generate_mesh
from .markers import (build_cell_markers, discretize_electrodes,
                      build_facet_markers, compute_effective_lengths)
from .spaces import build_function_spaces
from .conductivity import build_conductivity


@dataclass
class FEMContext:
    mesh: object
    cell_markers: object
    facet_markers: object
    dx: object
    ds: object
    V_cg1: object
    V_dg0: object
    W_mixed: object
    conductivity: object
    electrode_ids: tuple
    electrode_facet_markers: dict
    electrode_effective_lengths_m: dict
    thickness_m: float
    geometry: object
    material: object
    electrodes: object


def build_context(geometry, material, electrodes):
    if df.MPI.size(df.MPI.comm_world) != 1:
        raise RuntimeError("Esta demo es exclusivamente serial")
    mesh = generate_mesh(geometry)
    cells = build_cell_markers(mesh, geometry)
    assigned = discretize_electrodes(mesh, geometry, electrodes)
    facets = build_facet_markers(mesh, electrodes, assigned)
    dx = df.Measure("dx", domain=mesh, subdomain_data=cells)
    ds = df.Measure("ds", domain=mesh, subdomain_data=facets)
    V, Q, W = build_function_spaces(mesh)
    sigma = build_conductivity(Q, cells, material)
    lengths = compute_effective_lengths(ds, electrodes)
    return FEMContext(mesh, cells, facets, dx, ds, V, Q, W,
                      sigma, electrodes.ids, dict(zip(electrodes.ids, range(1, len(electrodes.ids)+1))),
                      lengths, geometry.thickness_m, geometry, material, electrodes)
