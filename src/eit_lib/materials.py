"""Conductividad escalar real positiva, en S/m."""
from dataclasses import dataclass
from collections.abc import Mapping
import numpy as np


@dataclass(frozen=True)
class MaterialSpec:
    kind: str
    value: object
    sigma_min: float = 1e-6

    def __post_init__(self):
        if not np.isfinite(self.sigma_min) or self.sigma_min <= 0:
            raise ValueError("sigma_min debe ser positivo")
        if self.kind == "homogeneous":
            value = float(self.value)
            self._check([value])
        elif self.kind == "by_region":
            if not isinstance(self.value, Mapping) or 0 not in self.value:
                raise ValueError("by_region requiere un diccionario con fondo 0")
            if any(not isinstance(k, (int, np.integer)) or k < 0 for k in self.value):
                raise ValueError("IDs de material enteros no negativos")
            value = {int(k): float(v) for k, v in self.value.items()}
            self._check(list(value.values()))
        elif self.kind == "function":
            if not callable(self.value):
                raise ValueError("function requiere una función sigma(x, y)")
            value = self.value
        else:
            raise ValueError("Use homogeneous, by_region o function")
        object.__setattr__(self, "value", value)

    def _check(self, values):
        a = np.asarray(values, dtype=float)
        if not np.isfinite(a).all() or np.any(a < self.sigma_min):
            raise ValueError("Conductividad menor que sigma_min o no finita")

    def values_for(self, region_ids):
        if self.kind == "homogeneous":
            return np.full(len(region_ids), self.value)
        if self.kind == "function":
            raise ValueError("Un campo espacial no tiene un valor único por región")
        missing = set(map(int, region_ids)) - self.value.keys()
        if missing:
            raise ValueError(f"Falta conductividad para regiones {missing}")
        return np.array([self.value[int(k)] for k in region_ids])
