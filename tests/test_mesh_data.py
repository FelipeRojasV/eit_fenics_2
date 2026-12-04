"""Pruebas de MeshData."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from eit_lib.geometry.mesh_data import MeshData


def _simple_mesh():
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    tris = np.array([[0, 1, 2], [1, 3, 2]])
    return nodes, tris


class TestMeshDataValid:
    def test_minimal(self):
        nodes, tris = _simple_mesh()
        m = MeshData(nodes_m=nodes, triangles=tris)
        assert m.n_nodes == 4
        assert m.n_cells == 2
        assert m.cell_markers is None
        assert m.boundary_facets is None

    def test_with_markers(self):
        nodes, tris = _simple_mesh()
        m = MeshData(
            nodes_m=nodes,
            triangles=tris,
            cell_markers=np.array([1, 2]),
            boundary_facets=np.array([[0, 1], [0, 2]]),
            facet_markers=np.array([10, 20]),
        )
        assert m.cell_markers.tolist() == [1, 2]
        assert m.facet_markers.tolist() == [10, 20]

    def test_defensive_copy(self):
        nodes, tris = _simple_mesh()
        nodes_copy = nodes.copy()
        m = MeshData(nodes_m=nodes, triangles=tris)
        nodes[0, 0] = 99.0  # modifica el original
        assert m.nodes_m[0, 0] == nodes_copy[0, 0]

    def test_arrays_are_readonly(self):
        nodes, tris = _simple_mesh()
        m = MeshData(nodes_m=nodes, triangles=tris)
        with pytest.raises(ValueError):
            m.nodes_m[0, 0] = 5.0
        with pytest.raises(ValueError):
            m.triangles[0, 0] = 99

    def test_frozen_dataclass(self):
        nodes, tris = _simple_mesh()
        m = MeshData(nodes_m=nodes, triangles=tris)
        with pytest.raises(FrozenInstanceError):
            m.nodes_m = None  # type: ignore[misc]


class TestMeshDataInvalid:
    def test_wrong_nodes_shape(self):
        with pytest.raises(ValueError, match="nodes_m"):
            MeshData(
                nodes_m=np.zeros((4, 3)),
                triangles=np.array([[0, 1, 2]]),
            )

    def test_wrong_triangles_shape(self):
        with pytest.raises(ValueError, match="triangles"):
            MeshData(
                nodes_m=np.zeros((3, 2)),
                triangles=np.array([[0, 1, 2, 3]]),
            )

    def test_triangle_index_out_of_range(self):
        with pytest.raises(ValueError, match="fuera de"):
            MeshData(
                nodes_m=np.zeros((3, 2)),
                triangles=np.array([[0, 1, 5]]),
            )

    def test_triangle_negative_index(self):
        with pytest.raises(ValueError, match="fuera de"):
            MeshData(
                nodes_m=np.zeros((3, 2)),
                triangles=np.array([[0, -1, 2]]),
            )

    def test_repeated_vertex(self):
        with pytest.raises(ValueError, match="repetidos"):
            MeshData(
                nodes_m=np.zeros((3, 2)),
                triangles=np.array([[0, 0, 1]]),
            )

    def test_nan_node(self):
        with pytest.raises(ValueError, match="NaN"):
            MeshData(
                nodes_m=np.array([[0.0, 0.0], [float("nan"), 0.0], [1.0, 1.0]]),
                triangles=np.array([[0, 1, 2]]),
            )

    def test_empty_nodes(self):
        with pytest.raises(ValueError, match="vacío"):
            MeshData(
                nodes_m=np.zeros((0, 2)),
                triangles=np.zeros((0, 3), dtype=np.int64),
            )

    def test_cell_markers_wrong_length(self):
        nodes, tris = _simple_mesh()
        with pytest.raises(ValueError, match="cell_markers"):
            MeshData(nodes_m=nodes, triangles=tris, cell_markers=np.array([1, 2, 3]))

    def test_boundary_facet_repeated_vertex(self):
        nodes, tris = _simple_mesh()
        with pytest.raises(ValueError, match="repetidos"):
            MeshData(nodes_m=nodes, triangles=tris, boundary_facets=np.array([[0, 0]]))

    def test_facet_markers_without_boundary(self):
        nodes, tris = _simple_mesh()
        with pytest.raises(ValueError, match="boundary_facets"):
            MeshData(nodes_m=nodes, triangles=tris, facet_markers=np.array([1]))
