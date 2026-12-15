"""Electrodos de frontera: centro, longitud nominal, ID."""
from dataclasses import dataclass
import numpy as np
from functools import lru_cache


@dataclass(frozen=True)
class ElectrodeSpec:
    ids: tuple
    positions_m: object
    lengths_m: object
    angles_rad: object = None

    def __post_init__(self):
        ids = tuple(self.ids)
        if len(ids) < 2 or len(set(ids)) != len(ids):
            raise ValueError("Se requieren al menos dos IDs únicos")
        if any(not isinstance(i, (int, np.integer)) for i in ids):
            raise ValueError("IDs de electrodos deben ser enteros")
        p = np.array(self.positions_m, dtype=float, copy=True)
        l = np.array(self.lengths_m, dtype=float, copy=True)
        if p.shape != (len(ids), 2) or not np.isfinite(p).all():
            raise ValueError("positions_m debe tener forma (E,2)")
        if l.shape != (len(ids),) or not np.isfinite(l).all() or np.any(l <= 0):
            raise ValueError("lengths_m debe contener E longitudes positivas")
        a = None if self.angles_rad is None else np.array(self.angles_rad, dtype=float, copy=True)
        if a is not None and (a.shape != l.shape or not np.isfinite(a).all()):
            raise ValueError("angles_rad inválido")
        for arr in (p, l, a):
            if arr is not None:
                arr.setflags(write=False)
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "positions_m", p)
        object.__setattr__(self, "lengths_m", l)
        object.__setattr__(self, "angles_rad", a)


@lru_cache(maxsize=32)
def _ellipse_table(a, b):
    """Cuadratura trapezoidal acumulada de ds/dtheta; inversión por interpolación."""
    theta = np.linspace(0, 2*np.pi, 16385)
    speed = np.hypot(a*np.sin(theta), b*np.cos(theta))
    arc = np.r_[0., np.cumsum((speed[:-1]+speed[1:])*np.diff(theta)/2)]
    return theta, arc


def perimeter(geometry):
    if geometry.kind == "circle":
        return 2 * np.pi * geometry.dims_m[0]
    if geometry.kind == "rectangle":
        return 2 * sum(geometry.dims_m)
    return float(_ellipse_table(*geometry.dims_m)[1][-1])


def point_at(geometry, s):
    s = s % perimeter(geometry)
    if geometry.kind == "circle":
        r = geometry.dims_m[0]
        return (r * np.cos(s/r), r * np.sin(s/r))
    if geometry.kind == "ellipse":
        a, b = geometry.dims_m
        theta, arc = _ellipse_table(a, b)
        q = np.interp(s, arc, theta)
        return (a*np.cos(q), b*np.sin(q))
    w, h = geometry.dims_m
    if s < w:
        return (-w/2+s, -h/2)
    if s < w+h:
        return (w/2, -h/2+s-w)
    if s < 2*w+h:
        return (w/2-(s-w-h), h/2)
    return (-w/2, h/2-(s-2*w-h))


def arclength(geometry, point, boundary_midpoint=False):
    x, y = point
    if geometry.kind == "circle":
        r = geometry.dims_m[0]
        if not boundary_midpoint and not np.isclose(np.hypot(x, y), r, rtol=1e-7, atol=1e-12):
            raise ValueError("Centro de electrodo fuera de la circunferencia")
        return r * (np.arctan2(y, x) % (2*np.pi))
    if geometry.kind == "ellipse":
        a, b = geometry.dims_m
        if not boundary_midpoint and not np.isclose(np.hypot(x/a,y/b), 1., rtol=1e-7, atol=1e-12):
            raise ValueError("Centro de electrodo fuera de la elipse")
        q = np.arctan2(y/b, x/a) % (2*np.pi)
        theta, arc = _ellipse_table(a,b)
        return float(np.interp(q, theta, arc))
    w, h = geometry.dims_m
    tol = 1e-8 * max(w, h)
    if abs(x) > w/2+tol or abs(y) > h/2+tol:
        raise ValueError("Punto fuera del rectángulo")
    if abs(y+h/2) <= tol:
        return x+w/2
    if abs(x-w/2) <= tol:
        return w+y+h/2
    if abs(y-h/2) <= tol:
        return w+h+w/2-x
    if abs(x+w/2) <= tol:
        return 2*w+h+h/2-y
    raise ValueError("Centro de electrodo fuera de la frontera")


def circular_distance(a, b, p):
    return abs((a-b+p/2) % p-p/2)


def electrode_arclengths(geometry, electrodes):
    p = perimeter(geometry)
    s = np.array([arclength(geometry, xy) for xy in electrodes.positions_m])
    if np.any(electrodes.lengths_m >= p):
        raise ValueError("Longitud de electrodo mayor o igual al perímetro")
    if electrodes.angles_rad is not None:
        if geometry.kind != "circle":
            raise ValueError("angles_rad solo se usa en círculos")
        r = geometry.dims_m[0]
        if any(circular_distance(si, r*a, p) > p*1e-8 for si, a in zip(s, electrodes.angles_rad)):
            raise ValueError("Ángulos y posiciones no coinciden")
    for i in range(len(s)):
        for j in range(i):
            if circular_distance(s[i], s[j], p) <= (electrodes.lengths_m[i]+electrodes.lengths_m[j])/2:
                raise ValueError("Electrodos superpuestos o en contacto")
    return s


def uniform_electrodes(geometry, n_electrodes, length_m, ids=None):
    if not isinstance(n_electrodes, int) or n_electrodes < 2:
        raise ValueError("n_electrodes debe ser entero >= 2")
    p = perimeter(geometry)
    s = (np.arange(n_electrodes) + (0.5 if geometry.kind == "rectangle" else 0)) * p/n_electrodes
    e = ElectrodeSpec(tuple(range(n_electrodes)) if ids is None else tuple(ids),
                      [point_at(geometry, si) for si in s],
                      np.full(n_electrodes, length_m),
                      s/geometry.dims_m[0] if geometry.kind == "circle" else None)
    electrode_arclengths(geometry, e)
    return e
