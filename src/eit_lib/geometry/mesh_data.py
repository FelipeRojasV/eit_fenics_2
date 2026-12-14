"""Representación de malla triangular 2D independiente del backend FEM.

MeshData almacena nodos, conectividad y marcadores de una malla
triangular. No depende de FEniCS.

Convenciones:
- Nodos en metros (SI).
- Triángulos con conectividad 0-indexada.
- Arreglos copiados en la construcción y marcados ``writeable=False``.
- Los índices y marcadores deben ser enteros exactos. Se rechazan
  valores fraccionarios, NaN, infinitos y booleanos.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MeshData:
    """Malla triangular 2D independiente del backend FEM."""

    nodes_m: np.ndarray
    triangles: np.ndarray
    cell_markers: np.ndarray | None = None
    boundary_facets: np.ndarray | None = None
    facet_markers: np.ndarray | None = None

    def __post_init__(self) -> None:
        nodes = _readonly_float_array(self.nodes_m, "nodes_m")
        tris = _readonly_int_array(self.triangles, "triangles")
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
            for m in range(k + 1, 3):
                if np.any(tris[:, k] == tris[:, m]):
                    raise ValueError("triangles contiene vértices repetidos en un mismo triángulo")

        cm = None
        if self.cell_markers is not None:
            cm = _readonly_int_array(self.cell_markers, "cell_markers")
            if cm.ndim != 1 or cm.shape[0] != tris.shape[0]:
                raise ValueError(
                    f"cell_markers debe tener shape ({tris.shape[0]},), recibido {cm.shape}"
                )

        bf = None
        if self.boundary_facets is not None:
            bf = _readonly_int_array(self.boundary_facets, "boundary_facets")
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
            fm = _readonly_int_array(self.facet_markers, "facet_markers")
            if fm.ndim != 1 or fm.shape[0] != bf.shape[0]:
                raise ValueError(
                    f"facet_markers debe tener shape ({bf.shape[0]},), recibido {fm.shape}"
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
            f"boundary_facets="
            f"{'yes' if self.boundary_facets is not None else 'no'})"
        )


def _readonly_float_array(arr: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} debe ser np.ndarray, recibido {type(arr).__name__}")
    out = np.array(arr, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


_INT64_MIN = np.iinfo(np.int64).min
_INT64_MAX = np.iinfo(np.int64).max


def _readonly_int_array(arr: np.ndarray, name: str) -> np.ndarray:
    """Valida y convierte a ``int64`` sin truncamiento silencioso."""
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} debe ser np.ndarray, recibido {type(arr).__name__}")
    if arr.dtype == np.bool_:
        raise TypeError(f"{name} no puede ser dtype bool")
    if np.issubdtype(arr.dtype, np.integer):
        if arr.size > 0:
            if int(arr.min()) < _INT64_MIN or int(arr.max()) > _INT64_MAX:
                raise ValueError(f"{name} contiene valores fuera del rango int64")
        out = np.array(arr, dtype=np.int64, copy=True)
    elif np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contiene NaN o infinito")
        if arr.size > 0:
            arr_min = float(arr.min())
            arr_max = float(arr.max())
            if arr_min < _INT64_MIN or arr_max > _INT64_MAX:
                raise ValueError(f"{name} contiene valores fuera del rango int64")
        rounded = np.round(arr)
        if not np.all(arr == rounded):
            raise ValueError(f"{name} contiene valores no enteros (p. ej. {arr.flatten()[0]!r})")
        out = rounded.astype(np.int64)
    else:
        raise TypeError(
            f"{name} debe ser entero o flotante con valores enteros, recibido dtype {arr.dtype}"
        )
    out.setflags(write=False)
    return out
