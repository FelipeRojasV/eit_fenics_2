"""Representación de malla triangular 2D independiente del backend FEM.

MeshData almacena nodos, conectividad y marcadores de una malla
triangular. No depende de FEniCS. La generación de malla y la conversión
a objetos DOLFIN ocurren en la etapa 2.

Convenciones:
- Nodos en metros (SI).
- Triángulos con conectividad 0-indexada.
- Arreglos copiados en la construcción y marcados ``writeable=False``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MeshData:
    """Malla triangular 2D independiente del backend FEM.

    Atributos:
        nodes_m: ``(n_nodes, 2)`` coordenadas en metros.
        triangles: ``(n_cells, 3)`` índices enteros en ``[0, n_nodes)``.
        cell_markers: ``(n_cells,)`` marcadores enteros, o ``None``.
        boundary_facets: ``(n_facets, 2)`` índices enteros, o ``None``.
        facet_markers: ``(n_facets,)`` marcadores enteros, o ``None``.
    """

    nodes_m: np.ndarray
    triangles: np.ndarray
    cell_markers: np.ndarray | None = None
    boundary_facets: np.ndarray | None = None
    facet_markers: np.ndarray | None = None

    def __post_init__(self) -> None:
        nodes = _readonly_copy(self.nodes_m, np.float64, "nodes_m")
        tris = _readonly_copy(self.triangles, np.int64, "triangles")
        if nodes.ndim != 2 or nodes.shape[1] != 2:
            raise ValueError(f"nodes_m debe tener shape (N, 2), recibido {nodes.shape}")
        if not np.all(np.isfinite(nodes)):
            raise ValueError("nodes_m contiene NaN o infinito")
        if tris.ndim != 2 or tris.shape[1] != 3:
            raise ValueError(f"triangles debe tener shape (M, 3), recibido {tris.shape}")
        n_nodes = nodes.shape[0]
        if n_nodes == 0:
            raise ValueError("nodes_m está vacío")
        if np.any(tris < 0) or np.any(tris >= n_nodes):
            raise ValueError("triangles contiene índices fuera de [0, n_nodes)")
        for k in range(3):
            for j in range(k + 1, 3):
                if np.any(tris[:, k] == tris[:, j]):
                    raise ValueError("triangles contiene vértices repetidos en un mismo triángulo")

        cm = None
        if self.cell_markers is not None:
            cm = _readonly_copy(self.cell_markers, np.int64, "cell_markers")
            if cm.ndim != 1 or cm.shape[0] != tris.shape[0]:
                raise ValueError(
                    f"cell_markers debe tener shape ({tris.shape[0]},), " f"recibido {cm.shape}"
                )

        bf = None
        if self.boundary_facets is not None:
            bf = _readonly_copy(self.boundary_facets, np.int64, "boundary_facets")
            if bf.ndim != 2 or bf.shape[1] != 2:
                raise ValueError(f"boundary_facets debe tener shape (F, 2), recibido {bf.shape}")
            if np.any(bf < 0) or np.any(bf >= n_nodes):
                raise ValueError("boundary_facets contiene índices fuera de [0, n_nodes)")
            if np.any(bf[:, 0] == bf[:, 1]):
                raise ValueError("boundary_facets contiene facetas con vértices repetidos")

        fm = None
        if self.facet_markers is not None:
            if bf is None:
                raise ValueError("facet_markers requiere boundary_facets")
            fm = _readonly_copy(self.facet_markers, np.int64, "facet_markers")
            if fm.ndim != 1 or fm.shape[0] != bf.shape[0]:
                raise ValueError(
                    f"facet_markers debe tener shape ({bf.shape[0]},), " f"recibido {fm.shape}"
                )

        object.__setattr__(self, "nodes_m", nodes)
        object.__setattr__(self, "triangles", tris)
        object.__setattr__(self, "cell_markers", cm)
        object.__setattr__(self, "boundary_facets", bf)
        object.__setattr__(self, "facet_markers", fm)

    @property
    def n_nodes(self) -> int:
        return int(self.nodes_m.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.triangles.shape[0])

    def __repr__(self) -> str:
        return (
            f"MeshData(n_nodes={self.n_nodes}, n_cells={self.n_cells}, "
            f"cell_markers={'yes' if self.cell_markers is not None else 'no'}, "
            f"boundary_facets={'yes' if self.boundary_facets is not None else 'no'})"
        )


def _readonly_copy(arr: np.ndarray, dtype, name: str) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} debe ser np.ndarray, recibido {type(arr).__name__}")
    out = np.array(arr, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out
