"""Especificaciones de geometría para experimentos EIT 2D.

Este módulo define las estructuras que describen el dominio físico del
experimento y sus regiones internas. Es independiente del backend FEM:
la generación de malla ocurre en la etapa 2.

Convenciones:
- Coordenadas y dimensiones en metros (SI).
- Todos los dominios centrados en el origen:
    - rectángulo: [-Lx/2, Lx/2] × [-Ly/2, Ly/2]
    - círculo:    {x² + y² ≤ R²}
    - elipse:     {x²/a² + y²/b² ≤ 1}
- Espesor efectivo ``thickness_m`` obligatorio, positivo y finito.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

_GEOMETRY_KINDS = ("rectangle", "circle", "ellipse", "external_mesh")
_REGION_KINDS = ("rectangle", "circle", "ellipse")
_EPS = 1e-12


@dataclass(frozen=True)
class RegionSpec:
    """Región interna de una geometría 2D.

    Atributos:
        id: identificador entero único dentro del conjunto de regiones.
        kind: ``rectangle``, ``circle`` o ``ellipse``.
        center_m: centro ``(cx, cy)`` en metros.
        size_m: ``(width, height)`` para rectángulo; ``(r, r)`` para
            círculo; ``(a, b)`` para elipse. Estrictamente positivos.
    """

    id: int
    kind: str
    center_m: tuple[float, float]
    size_m: tuple[float, float]

    def __post_init__(self) -> None:
        _validate_int_id(self.id, "RegionSpec.id")
        if self.kind not in _REGION_KINDS:
            raise ValueError(
                f"RegionSpec.kind debe ser uno de {_REGION_KINDS}, " f"recibido {self.kind!r}"
            )
        cx, cy = self.center_m
        _validate_finite(cx, "RegionSpec.center_m[0]")
        _validate_finite(cy, "RegionSpec.center_m[1]")
        sx, sy = self.size_m
        _validate_positive_finite(sx, "RegionSpec.size_m[0]")
        _validate_positive_finite(sy, "RegionSpec.size_m[1]")
        if self.kind == "circle" and not math.isclose(sx, sy):
            raise ValueError(
                f"RegionSpec circle requiere size_m[0]==size_m[1], " f"recibido {self.size_m}"
            )


@dataclass(frozen=True)
class GeometrySpec:
    """Especificación geométrica del dominio de un experimento EIT 2D.

    Atributos:
        kind: ``rectangle``, ``circle``, ``ellipse`` o ``external_mesh``.
        dims_m: dimensiones características en metros.
            - rectangle: ``(Lx, Ly)``.
            - circle:    ``(R,)``.
            - ellipse:   ``(a, b)`` (semiejes).
            - external_mesh: ``()`` (provienen del archivo).
        mesh_size_m: tamaño característico de elemento. Positivo y finito.
        thickness_m: espesor efectivo 2D. Positivo y finito.
        regions: regiones internas, con ``id`` único.
        boundary_markers: mapeo nombre -> marcador entero.
        mesh_file: ruta al archivo de malla si ``kind=="external_mesh"``.
    """

    kind: str
    dims_m: tuple[float, ...]
    mesh_size_m: float
    thickness_m: float
    regions: tuple[RegionSpec, ...] = ()
    boundary_markers: Mapping[str, int] = field(default_factory=dict)
    mesh_file: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in _GEOMETRY_KINDS:
            raise ValueError(
                f"GeometrySpec.kind debe ser uno de {_GEOMETRY_KINDS}, " f"recibido {self.kind!r}"
            )
        _validate_dims(self.kind, self.dims_m)
        _validate_positive_finite(self.mesh_size_m, "GeometrySpec.mesh_size_m")
        _validate_positive_finite(self.thickness_m, "GeometrySpec.thickness_m")

        if self.kind == "external_mesh":
            if self.mesh_file is None or not isinstance(self.mesh_file, str) or not self.mesh_file:
                raise ValueError("GeometrySpec external_mesh requiere mesh_file no vacío")

        _validate_boundary_markers(self.boundary_markers)

        regions_tuple = tuple(self.regions)
        object.__setattr__(self, "regions", regions_tuple)

        seen_ids: set[int] = set()
        for region in regions_tuple:
            if not isinstance(region, RegionSpec):
                raise TypeError(
                    f"regions debe contener RegionSpec, " f"recibido {type(region).__name__}"
                )
            if region.id in seen_ids:
                raise ValueError(f"RegionSpec.id duplicado: {region.id}")
            seen_ids.add(region.id)
            _validate_region_inside(self, region)


# ---------------------------------------------------------------------------
# Validadores
# ---------------------------------------------------------------------------


def _validate_int_id(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} debe ser int, recibido {type(value).__name__}")


def _validate_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} debe ser float, recibido {type(value).__name__}")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} debe ser finito, recibido {value!r}")


def _validate_positive_finite(value: float, name: str) -> None:
    _validate_finite(value, name)
    if float(value) <= 0.0:
        raise ValueError(f"{name} debe ser estrictamente positivo, recibido {value!r}")


def _validate_dims(kind: str, dims_m: tuple[float, ...]) -> None:
    if not isinstance(dims_m, tuple):
        raise TypeError("dims_m debe ser tuple")
    if kind == "external_mesh":
        for i, d in enumerate(dims_m):
            _validate_positive_finite(d, f"GeometrySpec.dims_m[{i}]")
        return
    expected = {"rectangle": 2, "circle": 1, "ellipse": 2}[kind]
    if len(dims_m) != expected:
        raise ValueError(
            f"GeometrySpec kind={kind!r} requiere {expected} dimensiones, "
            f"recibido {len(dims_m)}"
        )
    for i, d in enumerate(dims_m):
        _validate_positive_finite(d, f"GeometrySpec.dims_m[{i}]")


def _validate_boundary_markers(markers: Mapping[str, int]) -> None:
    if not isinstance(markers, Mapping):
        raise TypeError(
            "GeometrySpec.boundary_markers debe ser Mapping, " f"recibido {type(markers).__name__}"
        )
    for k, v in markers.items():
        if not isinstance(k, str):
            raise TypeError("GeometrySpec.boundary_markers claves deben ser str")
        _validate_int_id(v, f"boundary_markers[{k!r}]")


def _validate_region_inside(geom: GeometrySpec, region: RegionSpec) -> None:
    if geom.kind == "external_mesh":
        return  # sin geometría analítica disponible

    cx, cy = region.center_m
    sx, sy = region.size_m

    if geom.kind == "rectangle":
        Lx, Ly = geom.dims_m
        half_Lx, half_Ly = Lx / 2.0, Ly / 2.0
        half_w, half_h = _region_half_extents(region)
        if (
            cx - half_w < -half_Lx - _EPS
            or cx + half_w > half_Lx + _EPS
            or cy - half_h < -half_Ly - _EPS
            or cy + half_h > half_Ly + _EPS
        ):
            raise ValueError(f"Región {region.id} excede dominio rectangular")
    elif geom.kind == "circle":
        (R,) = geom.dims_m
        if region.kind == "circle":
            radius = sx
        elif region.kind == "rectangle":
            radius = math.hypot(sx / 2.0, sy / 2.0)
        else:  # ellipse
            radius = max(sx, sy)
        if math.hypot(cx, cy) + radius > R + _EPS:
            raise ValueError(f"Región {region.id} excede dominio circular")
    elif geom.kind == "ellipse":
        a, b = geom.dims_m
        half_w, half_h = _region_half_extents(region)
        if (
            cx - half_w < -a - _EPS
            or cx + half_w > a + _EPS
            or cy - half_h < -b - _EPS
            or cy + half_h > b + _EPS
        ):
            raise ValueError(f"Región {region.id} excede dominio elíptico")


def _region_half_extents(region: RegionSpec) -> tuple[float, float]:
    sx, sy = region.size_m
    if region.kind == "rectangle":
        return sx / 2.0, sy / 2.0
    if region.kind == "circle":
        return sx, sy  # ya validado que son iguales
    return sx, sy  # ellipse: semiejes
