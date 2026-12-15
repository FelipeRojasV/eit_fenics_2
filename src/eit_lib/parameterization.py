"""Etapa 4: un parámetro de conductividad por región activa (S/m)."""
from dataclasses import dataclass
import numpy as np
from .materials import MaterialSpec


@dataclass(frozen=True)
class RegionParameters:
    ids: tuple
    sigma_min: float = 1e-6

    def __post_init__(self):
        ids = tuple(self.ids)
        if not ids or len(set(ids)) != len(ids) or any(not isinstance(i, (int, np.integer)) or i < 0 for i in ids):
            raise ValueError('IDs de parámetros inválidos')
        if not np.isfinite(self.sigma_min) or self.sigma_min <= 0:
            raise ValueError('sigma_min inválida')
        object.__setattr__(self, 'ids', ids)

    @classmethod
    def from_context(cls, ctx):
        if ctx.material.kind == "function":
            raise ValueError("Etapas 4/5 requieren parámetros regionales; campo function solo para el directo (1–2B).")
        return cls(tuple(sorted(map(int, set(ctx.cell_markers.array())))), ctx.material.sigma_min)

    def validate(self, values):
        a = np.asarray(values, dtype=float)
        if a.shape != (len(self.ids),) or not np.isfinite(a).all() or np.any(a < self.sigma_min):
            raise ValueError(f'Se requieren {len(self.ids)} conductividades >= {self.sigma_min}')
        return a

    def values_from(self, material):
        return self.validate(material.values_for(self.ids))

    def material(self, values):
        mapping = dict(zip(self.ids, self.validate(values)))
        # MaterialSpec exige una entrada 0 aun si el dominio no tiene fondo.
        mapping.setdefault(0, float(self.sigma_min))
        return MaterialSpec('by_region', mapping, self.sigma_min)
