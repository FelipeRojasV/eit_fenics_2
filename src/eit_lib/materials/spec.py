"""Especificación de conductividad eléctrica para EIT 2D.

La conductividad es real, escalar, isotrópica y estrictamente positiva.
Unidades: S/m. No se implementa parametrización inversa (etapa 4) ni
generación del campo FEM (etapa 2).

Convenciones:
- homogeneous: campo constante.
- by_region: un valor por ``RegionSpec.id``.
- per_element: arreglo 1D con un valor por celda de la malla (longitud
  validada contra la malla en etapa 2).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

_MATERIAL_KINDS = ("homogeneous", "by_region", "per_element")


@dataclass(frozen=True)
class MaterialSpec:
    """Especificación de conductividad real, positiva y finita.

    Atributos:
        kind: ``homogeneous``, ``by_region`` o ``per_element``.
        value: depende de ``kind``.
            - homogeneous: ``float > 0``.
            - by_region: ``Mapping[int, float]`` (``region_id -> sigma``).
            - per_element: ``np.ndarray 1D`` de valores ``> 0``.
        sigma_min: cota inferior usada en validaciones numéricas futuras.
    """

    kind: str
    value: float | Mapping[int, float] | np.ndarray
    sigma_min: float = 1e-6

    def __post_init__(self) -> None:
        if self.kind not in _MATERIAL_KINDS:
            raise ValueError(
                f"MaterialSpec.kind debe ser uno de {_MATERIAL_KINDS}, recibido {self.kind!r}"
            )
        _validate_positive_finite(self.sigma_min, "MaterialSpec.sigma_min")
        if self.kind == "homogeneous":
            self._validate_homogeneous()
        elif self.kind == "by_region":
            self._validate_by_region()
        else:
            self._validate_per_element()

    def _validate_homogeneous(self) -> None:
        v = self.value
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise TypeError(
                f"MaterialSpec homogeneous: value escalar esperado, recibido {type(v).__name__}"
            )
        v_f = float(v)
        if not math.isfinite(v_f):
            raise ValueError(f"MaterialSpec homogeneous: value no finito ({v_f!r})")
        if v_f <= 0.0:
            raise ValueError(f"MaterialSpec homogeneous: value debe ser > 0 ({v_f!r})")

    def _validate_by_region(self) -> None:
        v = self.value
        if not isinstance(v, Mapping):
            raise TypeError(
                f"MaterialSpec by_region: value debe ser Mapping, recibido {type(v).__name__}"
            )
        if not v:
            raise ValueError("MaterialSpec by_region: value vacío")
        for k, val in v.items():
            if isinstance(k, bool) or not isinstance(k, int):
                raise TypeError(
                    f"MaterialSpec by_region: claves int esperadas, recibida {type(k).__name__}"
                )
            if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
                raise TypeError(f"MaterialSpec by_region[{k}]: valor escalar esperado")
            val_f = float(val)
            if not math.isfinite(val_f) or val_f <= 0.0:
                raise ValueError(f"MaterialSpec by_region[{k}]: debe ser finito y > 0 ({val_f!r})")

    def _validate_per_element(self) -> None:
        v = self.value
        if not isinstance(v, np.ndarray):
            raise TypeError(
                f"MaterialSpec per_element: value debe ser np.ndarray, recibido {type(v).__name__}"
            )
        if v.ndim != 1:
            raise ValueError(
                f"MaterialSpec per_element: value 1D esperado, recibido shape {v.shape}"
            )
        if v.size == 0:
            raise ValueError("MaterialSpec per_element: value vacío")
        arr = np.array(v, dtype=np.float64, copy=True)
        if not np.all(np.isfinite(arr)):
            raise ValueError("MaterialSpec per_element: contiene NaN o infinito")
        if np.any(arr <= 0.0):
            raise ValueError("MaterialSpec per_element: contiene valores no positivos")
        arr.setflags(write=False)
        object.__setattr__(self, "value", arr)


def _validate_positive_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} debe ser float, recibido {type(value).__name__}")
    if not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} debe ser finito y > 0, recibido {value!r}")
