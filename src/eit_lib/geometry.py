"""Geometría y regiones en metros, sin dependencia de FEniCS."""
from dataclasses import dataclass
import numpy as np


def positive(values, n, name):
    a = np.asarray(values, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError(f"{name}: se requieren {n} valores positivos y finitos")
    return tuple(map(float, a))


@dataclass(frozen=True)
class RegionSpec:
    id: int
    kind: str
    center_m: tuple
    size_m: tuple
    angle_deg: float = 0.0

    def __post_init__(self):
        if not isinstance(self.id, (int, np.integer)) or self.id <= 0:
            raise ValueError("ID de región entero positivo; 0 reservado al fondo")
        if self.kind not in ("rectangle", "circle", "ellipse"):
            raise ValueError("Tipo de región no admitido")
        if not np.isfinite(self.angle_deg):
            raise ValueError("Ángulo inválido")
        c = np.asarray(self.center_m, dtype=float)
        if c.shape != (2,) or not np.isfinite(c).all():
            raise ValueError("Centro inválido")
        size = positive(self.size_m, 2, "size_m")
        if self.kind == "circle" and not np.isclose(size[0], size[1], rtol=1e-10, atol=0):
            raise ValueError("Una región circular requiere dos radios iguales")
        object.__setattr__(self, "center_m", tuple(map(float, c)))
        object.__setattr__(self, "size_m", size)

    def contains(self, points):
        # Rectángulo: ancho y alto completos. Círculo/elipse: semiejes.
        p = np.asarray(points) - self.center_m
        q = np.deg2rad(self.angle_deg)
        # Rotación inversa para evaluar en coordenadas locales.
        p = p @ np.array([[np.cos(q), -np.sin(q)], [np.sin(q), np.cos(q)]])
        if self.kind == "rectangle":
            return np.all(np.abs(p) <= np.asarray(self.size_m) / 2, axis=-1)
        return np.sum((p / self.size_m)**2, axis=-1) <= 1


@dataclass(frozen=True)
class GeometrySpec:
    kind: str
    dims_m: tuple
    mesh_size_m: float
    thickness_m: float
    regions: tuple = ()

    def __post_init__(self):
        if self.kind not in ("rectangle", "circle", "ellipse"):
            raise ValueError("Geometría no admitida")
        dims = positive(self.dims_m, 1 if self.kind == "circle" else 2, "dims_m")
        positive((self.mesh_size_m, self.thickness_m), 2, "malla y espesor")
        regions = tuple(self.regions)
        if not all(isinstance(r, RegionSpec) for r in regions):
            raise ValueError("regions debe contener RegionSpec")
        if len({r.id for r in regions}) != len(regions):
            raise ValueError("IDs de región repetidos")
        # Comprobación geométrica: esquinas del rectángulo o contorno muestreado
        # de la elipse. No es una prueba exacta de intersección entre regiones.
        for r in regions:
            if r.kind == "rectangle":
                a,b = np.asarray(r.size_m)/2
                local = np.array([[-a,-b],[-a,b],[a,b],[a,-b]])
            else:
                q = np.linspace(0,2*np.pi,1024,endpoint=False)
                local = np.column_stack((r.size_m[0]*np.cos(q),r.size_m[1]*np.sin(q)))
            q = np.deg2rad(r.angle_deg)
            boundary = local @ np.array([[np.cos(q),np.sin(q)],[-np.sin(q),np.cos(q)]]) + r.center_m
            if self.kind == "rectangle":
                inside = np.all(np.abs(boundary) <= np.asarray(dims)/2 + 1e-10*max(dims),axis=1)
            else:
                semiaxes = (dims[0],dims[0]) if self.kind == "circle" else dims
                inside = np.sum((boundary/semiaxes)**2,axis=1) <= 1+1e-10
            if not inside.all():
                raise ValueError(f"Región {r.id} fuera del dominio (revisa tamaño, centro y rotación)")
        object.__setattr__(self, "dims_m", dims)
        object.__setattr__(self, "regions", regions)


def region_ids_at(geometry, points):
    ids = np.zeros(len(points), dtype=int)
    for region in geometry.regions:
        mask = region.contains(points)
        if np.any(mask & (ids != 0)):
            raise ValueError("Regiones superpuestas en centroides de malla")
        ids[mask] = region.id
    return ids
