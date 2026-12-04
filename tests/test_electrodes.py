"""Pruebas de ElectrodeSpec."""

import numpy as np
import pytest
from eit_lib.electrodes.spec import ElectrodeSpec
from eit_lib.geometry.spec import GeometrySpec


def _circle_geometry(R=0.1):
    return GeometrySpec(kind="circle", dims_m=(R,), mesh_size_m=0.005, thickness_m=0.01)


def _rectangle_geometry(Lx=0.2, Ly=0.1):
    return GeometrySpec(kind="rectangle", dims_m=(Lx, Ly), mesh_size_m=0.005, thickness_m=0.01)


class TestElectrodeSpecValid:
    def test_single(self):
        e = ElectrodeSpec(
            ids=(0,),
            positions_m=np.array([[0.1, 0.0]]),
            lengths_m=np.array([0.01]),
        )
        assert e.n_electrodes == 1

    def test_multiple(self):
        e = ElectrodeSpec(
            ids=(0, 1, 2, 3),
            positions_m=np.array(
                [
                    [0.1, 0.0],
                    [-0.1, 0.0],
                    [0.0, 0.1],
                    [0.0, -0.1],
                ]
            ),
            lengths_m=np.array([0.02, 0.02, 0.02, 0.02]),
            angles_rad=np.array([0.0, np.pi, np.pi / 2, -np.pi / 2]),
        )
        assert e.n_electrodes == 4

    def test_defensive_copy(self):
        pos = np.array([[0.1, 0.0]])
        e = ElectrodeSpec(ids=(0,), positions_m=pos, lengths_m=np.array([0.01]))
        pos[0, 0] = 99.0
        assert e.positions_m[0, 0] == 0.1

    def test_arrays_readonly(self):
        e = ElectrodeSpec(
            ids=(0,),
            positions_m=np.array([[0.1, 0.0]]),
            lengths_m=np.array([0.01]),
        )
        with pytest.raises(ValueError):
            e.positions_m[0, 0] = 99.0
        with pytest.raises(ValueError):
            e.lengths_m[0] = 99.0


class TestElectrodeSpecInvalid:
    def test_empty(self):
        with pytest.raises(ValueError, match="al menos"):
            ElectrodeSpec(
                ids=(),
                positions_m=np.zeros((0, 2)),
                lengths_m=np.zeros((0,)),
            )

    def test_duplicate_ids(self):
        with pytest.raises(ValueError, match="duplicado"):
            ElectrodeSpec(
                ids=(0, 0),
                positions_m=np.array([[0.1, 0.0], [-0.1, 0.0]]),
                lengths_m=np.array([0.01, 0.01]),
            )

    def test_wrong_positions_shape(self):
        with pytest.raises(ValueError, match="shape"):
            ElectrodeSpec(
                ids=(0,),
                positions_m=np.array([0.1, 0.0]),
                lengths_m=np.array([0.01]),
            )

    def test_positions_wrong_length(self):
        with pytest.raises(ValueError, match="filas"):
            ElectrodeSpec(
                ids=(0, 1),
                positions_m=np.array([[0.1, 0.0]]),
                lengths_m=np.array([0.01, 0.01]),
            )

    def test_nan_position(self):
        with pytest.raises(ValueError, match="NaN"):
            ElectrodeSpec(
                ids=(0,),
                positions_m=np.array([[float("nan"), 0.0]]),
                lengths_m=np.array([0.01]),
            )

    def test_negative_length(self):
        with pytest.raises(ValueError, match="positivo"):
            ElectrodeSpec(
                ids=(0,),
                positions_m=np.array([[0.1, 0.0]]),
                lengths_m=np.array([-0.01]),
            )

    def test_zero_length(self):
        with pytest.raises(ValueError, match="positivo"):
            ElectrodeSpec(
                ids=(0,),
                positions_m=np.array([[0.1, 0.0]]),
                lengths_m=np.array([0.0]),
            )

    def test_bool_id(self):
        with pytest.raises(TypeError):
            ElectrodeSpec(
                ids=(True,),  # type: ignore[arg-type]
                positions_m=np.array([[0.1, 0.0]]),
                lengths_m=np.array([0.01]),
            )


class TestElectrodeOverlapCircular:
    def test_no_overlap(self):
        g = _circle_geometry()
        e = ElectrodeSpec(
            ids=(0, 1, 2),
            positions_m=np.array([[0.1, 0.0], [-0.05, 0.0866], [-0.05, -0.0866]]),
            lengths_m=np.array([0.02, 0.02, 0.02]),
            angles_rad=np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3]),
        )
        assert e.check_overlap(g) == []

    def test_overlap(self):
        g = _circle_geometry()
        # Dos electrodos muy próximos angularmente, arcos de 0.5 rad.
        e = ElectrodeSpec(
            ids=(0, 1),
            positions_m=np.array([[0.1, 0.0], [0.1, 0.0]]),
            lengths_m=np.array([0.05, 0.05]),
            angles_rad=np.array([0.0, 0.05]),
        )
        probs = e.check_overlap(g)
        assert len(probs) > 0
        assert "solapados" in probs[0]

    def test_without_angles(self):
        g = _circle_geometry()
        e = ElectrodeSpec(
            ids=(0, 1),
            positions_m=np.array([[0.1, 0.0], [-0.1, 0.0]]),
            lengths_m=np.array([0.02, 0.02]),
        )
        probs = e.check_overlap(g)
        assert len(probs) == 1
        assert "angles_rad" in probs[0]


class TestElectrodeOverlapRectangular:
    def test_no_overlap(self):
        g = _rectangle_geometry()
        # Fondo y=-0.05; dos electrodos separados
        e = ElectrodeSpec(
            ids=(0, 1),
            positions_m=np.array([[-0.08, -0.05], [0.08, -0.05]]),
            lengths_m=np.array([0.02, 0.02]),
        )
        assert e.check_overlap(g) == []

    def test_overlap(self):
        g = _rectangle_geometry()
        e = ElectrodeSpec(
            ids=(0, 1),
            positions_m=np.array([[-0.01, -0.05], [0.01, -0.05]]),
            lengths_m=np.array([0.04, 0.04]),
        )
        probs = e.check_overlap(g)
        assert len(probs) > 0
        assert "solapados" in probs[0]

    def test_interior_electrode(self):
        g = _rectangle_geometry()
        e = ElectrodeSpec(
            ids=(0,),
            positions_m=np.array([[0.0, 0.0]]),
            lengths_m=np.array([0.01]),
        )
        probs = e.check_overlap(g)
        assert any("no superficiales" in p for p in probs)
