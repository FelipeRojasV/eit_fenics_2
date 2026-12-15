"""IDs de celda y faceta; longitud efectiva medida sobre la malla."""
import dolfin as df
import numpy as np
from ...geometry import region_ids_at
from ...electrodes import perimeter, arclength, electrode_arclengths, circular_distance


def build_cell_markers(mesh, geometry):
    markers = df.MeshFunction("size_t", mesh, 2, 0)
    cells = list(df.cells(mesh))
    xy = np.array([[c.midpoint().x(), c.midpoint().y()] for c in cells])
    for c, region in zip(cells, region_ids_at(geometry, xy)):
        markers[c] = int(region)
    missing = {r.id for r in geometry.regions} - set(markers.array())
    if missing:
        raise ValueError(f"Regiones sin celdas: {missing}")
    return markers


def discretize_electrodes(mesh, geometry, electrodes):
    # Asignación por punto medio de facetas exteriores.
    mesh.init(1, 2)
    p = perimeter(geometry)
    centers = electrode_arclengths(geometry, electrodes)
    assigned = {i: [] for i in electrodes.ids}
    for facet in df.facets(mesh):
        if not facet.exterior():
            continue
        midpoint = facet.midpoint()
        s = arclength(geometry, (midpoint.x(), midpoint.y()), boundary_midpoint=True)
        matches = [i for i, (center, length) in enumerate(zip(centers, electrodes.lengths_m))
                   if circular_distance(s, center, p) <= length/2]
        if len(matches) > 1:
            raise ValueError("Faceta asignada a más de un electrodo")
        if matches:
            assigned[electrodes.ids[matches[0]]].append(facet.index())
    if any(not f for f in assigned.values()):
        raise ValueError("Electrodo sin facetas: reduce mesh_size_m o aumenta su longitud")
    return assigned


def build_facet_markers(mesh, electrodes, assigned):
    markers = df.MeshFunction("size_t", mesh, 1, 0)
    mesh.init(1, 2)
    for f in df.facets(mesh):
        if f.exterior():
            markers[f] = len(electrodes.ids)+1  # aislante
    for marker, eid in enumerate(electrodes.ids, 1):
        for index in assigned[eid]:
            markers.array()[index] = marker
    return markers


def compute_effective_lengths(ds, electrodes):
    lengths = {eid: float(df.assemble(df.Constant(1.0)*ds(i)))
               for i, eid in enumerate(electrodes.ids, 1)}
    if any(not np.isfinite(v) or v <= 0 for v in lengths.values()):
        raise ValueError("Longitud efectiva inválida")
    return lengths
