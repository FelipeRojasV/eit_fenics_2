"""Especificación de electrodos superficiales para EIT 2D.

Los electrodos se representan por su centro, longitud nominal y
(para dominios con simetría angular) ángulo central. La asignación de
facetas y el modelo GAP se implementan en el backend FEM.

Convenciones:
- ``ids``: enteros únicos.
- ``positions_m``: ``(E, 2)`` centros en metros.
- ``lengths_m``: ``(E,)`` longitud nominal en metros.
- ``angles_rad``: ``(E,)`` opcional, ángulo central (círculo/elipse).

Sin impedancia de contacto. Sin CEM.

Política de extremos compartidos (rectangular): dos electrodos pueden
compartir un extremo sin solaparse en longitud positiva. El
solapamiento se detecta solo si la intersección de sus intervalos
tiene longitud > tolerancia.

Inferencia de ángulos (circular): si ``angles_rad`` es ``None``, los
ángulos se infieren de ``positions_m`` vía ``atan2``, tras validar la
validez radial de todas las posiciones. La ausencia de ángulos no
desactiva la detección de solapamientos.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from eit_lib.geometry.spec import GeometrySpec

# Tolerancia radial relativa (adimensional).
#
# 1e-3 (0.1%): permisiva para coordenadas provistas por el usuario
# (que pueden tener error ~1e-6 por redondeo manual). Mayor que la
# precisión de máquina (~1e-16) pero menor que errores geométricos
# reales (>0.1% indica posición incorrecta).
#
# La tolerancia de asignación de facetas en
# ``backends/fenics_legacy/electrodes.py`` (_GEOM_TOL=1e-9) es mucho
# más estricta porque determina qué facetas pertenecen a qué
# electrodo; un error ahí produce inclusión o exclusión espuria de
# facetas.
_RADIAL_RTOL = 1e-3


@dataclass(frozen=True)
class ElectrodeSpec:
    """Conjunto de electrodos superficiales de un experimento EIT.

    Atributos:
        ids: identificadores enteros únicos.
        positions_m: ``(E, 2)`` centro de cada electrodo en metros.
        lengths_m: ``(E,)`` longitud nominal en metros.
        angles_rad: ``(E,)`` opcional, ángulo central.
    """

    ids: tuple[int, ...]
    positions_m: np.ndarray
    lengths_m: np.ndarray
    angles_rad: np.ndarray | None = None

    def __post_init__(self) -> None:
        ids = tuple(self.ids)
        if not ids:
            raise ValueError("ElectrodeSpec requiere al menos un electrodo")
        seen: set[int] = set()
        for i in ids:
            if isinstance(i, bool) or not isinstance(i, int):
                raise TypeError(f"ElectrodeSpec.ids debe contener int, recibido {type(i).__name__}")
            if i in seen:
                raise ValueError(f"ElectrodeSpec.ids contiene duplicado: {i}")
            seen.add(i)
        object.__setattr__(self, "ids", ids)

        pos = _readonly_float(self.positions_m, "positions_m")
        if pos.ndim != 2 or pos.shape[1] != 2:
            raise ValueError(f"positions_m debe tener shape (E, 2), recibido {pos.shape}")
        if pos.shape[0] != len(ids):
            raise ValueError(f"positions_m debe tener {len(ids)} filas, recibido {pos.shape[0]}")
        if not np.all(np.isfinite(pos)):
            raise ValueError("positions_m contiene NaN o infinito")
        object.__setattr__(self, "positions_m", pos)

        lengths = _readonly_float(self.lengths_m, "lengths_m")
        if lengths.ndim != 1:
            raise ValueError(f"lengths_m debe ser 1D, recibido shape {lengths.shape}")
        if lengths.shape[0] != len(ids):
            raise ValueError(
                f"lengths_m debe tener {len(ids)} elementos, recibido {lengths.shape[0]}"
            )
        if not np.all(np.isfinite(lengths)):
            raise ValueError("lengths_m contiene NaN o infinito")
        if np.any(lengths <= 0.0):
            raise ValueError("lengths_m debe ser estrictamente positivo")
        object.__setattr__(self, "lengths_m", lengths)

        if self.angles_rad is not None:
            angles = _readonly_float(self.angles_rad, "angles_rad")
            if angles.ndim != 1:
                raise ValueError(f"angles_rad debe ser 1D, recibido shape {angles.shape}")
            if angles.shape[0] != len(ids):
                raise ValueError(
                    f"angles_rad debe tener {len(ids)} elementos, recibido {angles.shape[0]}"
                )
            if not np.all(np.isfinite(angles)):
                raise ValueError("angles_rad contiene NaN o infinito")
            object.__setattr__(self, "angles_rad", angles)

    @property
    def n_electrodes(self) -> int:
        return len(self.ids)

    def check_overlap(self, geometry: GeometrySpec) -> list[str]:
        """Detecta problemas geométricos entre electrodos.

        Devuelve lista de descripciones. Vacía si no hay problemas o
        si la geometría no permite verificarlos.

        Política de extremos compartidos (rectangular): dos electrodos
        pueden compartir un extremo sin solaparse en longitud positiva.
        El solapamiento se detecta solo si la intersección de sus
        intervalos tiene longitud > tolerancia.
        """
        if geometry.kind == "circle":
            return self._check_overlap_circular(geometry)
        if geometry.kind == "rectangle":
            return self._check_overlap_rectangular(geometry)
        if geometry.kind == "ellipse":
            return [
                "Dominio elíptico: verificación de solapamiento no "
                "implementada (limitación conocida del Bloque B)"
            ]
        return []

    def check_positions_angles_consistency(self, geometry: GeometrySpec) -> list[str]:
        """Verifica coherencia entre ``positions_m`` y ``angles_rad``.

        Solo aplica si ``angles_rad`` es explícito. Si es ``None``, se
        infiere de ``positions_m`` en ``check_overlap`` y no hay nada
        que comparar aquí.
        """
        problems: list[str] = []
        if self.angles_rad is None:
            return problems
        if geometry.kind != "circle":
            return problems
        R = float(geometry.dims_m[0])
        for i in range(self.n_electrodes):
            cx, cy = self.positions_m[i]
            r = math.hypot(cx, cy)
            if not math.isclose(r, R, rel_tol=_RADIAL_RTOL):
                problems.append(f"Electrodo {self.ids[i]}: radio {r:.6f} != R={R:.6f}")
                continue
            theta_pos = math.atan2(cy, cx)
            theta_ang = self.angles_rad[i]
            delta = abs(theta_pos - theta_ang) % (2 * math.pi)
            delta = min(delta, 2 * math.pi - delta)
            if delta > 1e-6:
                problems.append(
                    f"Electrodo {self.ids[i]}: ángulo declarado "
                    f"{theta_ang:.6f} != posición {theta_pos:.6f} "
                    f"(Δ={delta:.3e} rad)"
                )
        return problems

    def _check_overlap_circular(self, geometry: GeometrySpec) -> list[str]:
        R = float(geometry.dims_m[0])
        problems: list[str] = []

        # 1. Validez radial de todas las posiciones.
        radial_ok = True
        for i in range(self.n_electrodes):
            cx, cy = self.positions_m[i]
            r = math.hypot(cx, cy)
            if not math.isclose(r, R, rel_tol=_RADIAL_RTOL):
                problems.append(f"Electrodo {self.ids[i]}: radio {r:.6f} != R={R:.6f}")
                radial_ok = False
        if not radial_ok:
            return problems

        # 2. Ángulos: explícitos o inferidos.
        if self.angles_rad is not None:
            angles = np.asarray(self.angles_rad, dtype=np.float64)
        else:
            angles = np.array(
                [
                    math.atan2(self.positions_m[i, 1], self.positions_m[i, 0])
                    for i in range(self.n_electrodes)
                ]
            )

        # 3. Longitud total vs perímetro.
        arcs = self.lengths_m / R
        two_pi = 2.0 * math.pi
        total_arc = float(np.sum(arcs))
        if total_arc >= two_pi:
            problems.append(
                f"Suma de arcos {total_arc:.6f} rad >= 2π "
                f"({two_pi:.6f} rad). Los electrodos cubren más que "
                f"el perímetro."
            )
            return problems

        # 4. Solapamiento por pares (periódico).
        for i in range(self.n_electrodes):
            for j in range(i + 1, self.n_electrodes):
                delta = abs(float(angles[i]) - float(angles[j])) % two_pi
                delta = min(delta, two_pi - delta)
                min_sep = 0.5 * (float(arcs[i]) + float(arcs[j]))
                if delta < min_sep - 1e-9:
                    problems.append(
                        f"Electrodos {self.ids[i]} y {self.ids[j]} "
                        f"solapados: separación angular {delta:.6f} rad < "
                        f"{min_sep:.6f} rad"
                    )
        return problems

    def _check_overlap_rectangular(self, geometry: GeometrySpec) -> list[str]:
        Lx, Ly = geometry.dims_m
        half_Lx, half_Ly = Lx / 2.0, Ly / 2.0
        tol = 1e-9 * max(Lx, Ly)

        # Cada electrodo se asigna a un lado; su intervalo 1D en ese lado.
        side_intervals: dict[str, list[tuple[float, float, int]]] = {
            "bottom": [],
            "top": [],
            "left": [],
            "right": [],
        }
        problems: list[str] = []

        for i in range(self.n_electrodes):
            x = float(self.positions_m[i, 0])
            y = float(self.positions_m[i, 1])
            L = float(self.lengths_m[i])

            distances = {
                "bottom": abs(y - (-half_Ly)),
                "top": abs(y - half_Ly),
                "left": abs(x - (-half_Lx)),
                "right": abs(x - half_Lx),
            }
            near_sides = [s for s, d in distances.items() if d <= tol]

            if len(near_sides) == 0:
                problems.append(
                    f"Electrodo {self.ids[i]}: no está sobre la "
                    f"frontera (posición ({x:.6f}, {y:.6f}))"
                )
                continue
            if len(near_sides) > 1:
                problems.append(
                    f"Electrodo {self.ids[i]}: en esquina, asignación ambigua ({near_sides})"
                )
                continue

            side = near_sides[0]
            if side in ("bottom", "top"):
                center_1d = x
                side_extent = Lx
            else:
                center_1d = y
                side_extent = Ly

            start = center_1d - L / 2.0
            end = center_1d + L / 2.0

            # El segmento debe caber en el lado.
            if start < -side_extent / 2.0 - tol or end > side_extent / 2.0 + tol:
                problems.append(
                    f"Electrodo {self.ids[i]}: excede el lado {side} "
                    f"(extensión [{start:.6f}, {end:.6f}], "
                    f"límites [{-side_extent / 2.0:.6f}, "
                    f"{side_extent / 2.0:.6f}])"
                )
                continue

            side_intervals[side].append((start, end, i))

        # Solapamiento dentro de cada lado (no cuenta extremos
        # compartidos: overlap > tol).
        for side, intervals in side_intervals.items():
            if len(intervals) < 2:
                continue
            intervals.sort(key=lambda t: t[0])
            for k in range(len(intervals) - 1):
                s1, e1, i1 = intervals[k]
                s2, e2, i2 = intervals[k + 1]
                overlap = e1 - s2
                if overlap > tol:
                    problems.append(
                        f"Electrodos {self.ids[i1]} y {self.ids[i2]} "
                        f"solapados en {side}: "
                        f"[{s1:.6f}, {e1:.6f}] vs "
                        f"[{s2:.6f}, {e2:.6f}] "
                        f"(overlap={overlap:.6f} m)"
                    )
        return problems


def _readonly_float(arr: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} debe ser np.ndarray, recibido {type(arr).__name__}")
    out = np.array(arr, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out
