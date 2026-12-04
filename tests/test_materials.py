"""Pruebas de MaterialSpec."""

import numpy as np
import pytest
from eit_lib.materials.spec import MaterialSpec


class TestMaterialSpecValid:
    def test_homogeneous(self):
        m = MaterialSpec(kind="homogeneous", value=1.0)
        assert m.value == 1.0

    def test_by_region(self):
        m = MaterialSpec(kind="by_region", value={1: 1.0, 2: 2.5})
        assert m.value[1] == 1.0

    def test_per_element(self):
        arr = np.array([1.0, 1.5, 2.0])
        m = MaterialSpec(kind="per_element", value=arr)
        assert isinstance(m.value, np.ndarray)
        assert m.value.shape == (3,)

    def test_per_element_defensive_copy(self):
        arr = np.array([1.0, 1.5])
        m = MaterialSpec(kind="per_element", value=arr)
        arr[0] = 99.0
        assert m.value[0] == 1.0

    def test_per_element_readonly(self):
        m = MaterialSpec(kind="per_element", value=np.array([1.0, 1.5]))
        with pytest.raises(ValueError):
            m.value[0] = 2.0


class TestMaterialSpecInvalid:
    def test_unknown_kind(self):
        with pytest.raises(ValueError, match="kind"):
            MaterialSpec(kind="linear", value=1.0)

    def test_homogeneous_zero(self):
        with pytest.raises(ValueError, match="> 0"):
            MaterialSpec(kind="homogeneous", value=0.0)

    def test_homogeneous_negative(self):
        with pytest.raises(ValueError, match="> 0"):
            MaterialSpec(kind="homogeneous", value=-1.0)

    def test_homogeneous_nan(self):
        with pytest.raises(ValueError, match="finito"):
            MaterialSpec(kind="homogeneous", value=float("nan"))

    def test_homogeneous_inf(self):
        with pytest.raises(ValueError, match="finito"):
            MaterialSpec(kind="homogeneous", value=float("inf"))

    def test_homogeneous_wrong_type(self):
        with pytest.raises(TypeError):
            MaterialSpec(kind="homogeneous", value=[1.0])

    def test_by_region_empty(self):
        with pytest.raises(ValueError, match="vacío"):
            MaterialSpec(kind="by_region", value={})

    def test_by_region_non_positive(self):
        with pytest.raises(ValueError, match="> 0"):
            MaterialSpec(kind="by_region", value={1: 0.0})

    def test_by_region_wrong_key(self):
        with pytest.raises(TypeError, match="claves"):
            MaterialSpec(kind="by_region", value={"a": 1.0})

    def test_per_element_negative(self):
        with pytest.raises(ValueError, match="no positivos"):
            MaterialSpec(kind="per_element", value=np.array([1.0, -0.5]))

    def test_per_element_nan(self):
        with pytest.raises(ValueError, match="NaN"):
            MaterialSpec(kind="per_element", value=np.array([1.0, float("nan")]))

    def test_per_element_empty(self):
        with pytest.raises(ValueError, match="vacío"):
            MaterialSpec(kind="per_element", value=np.array([]))

    def test_per_element_wrong_shape(self):
        with pytest.raises(ValueError, match="1D"):
            MaterialSpec(kind="per_element", value=np.zeros((2, 2)))

    def test_per_element_wrong_type(self):
        with pytest.raises(TypeError, match="ndarray"):
            MaterialSpec(kind="per_element", value=[1.0, 2.0])

    def test_sigma_min_negative(self):
        with pytest.raises(ValueError, match="sigma_min"):
            MaterialSpec(kind="homogeneous", value=1.0, sigma_min=-1.0)
