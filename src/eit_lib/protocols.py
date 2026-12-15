"""Patrones de corriente y de medición; aún no calcula voltajes."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Protocol:
    electrode_index: tuple
    current_patterns_A: object
    measurement_patterns: tuple
    meas_select: object = None
    frequency_Hz: float = 0.0
    pattern_ids: object = None

    def __post_init__(self):
        ids = tuple(self.electrode_index)
        if len(ids) < 2 or len(set(ids)) != len(ids):
            raise ValueError("IDs de electrodos inválidos")
        I = np.array(self.current_patterns_A, dtype=float, copy=True)
        if I.ndim != 2 or I.shape[0] == 0 or I.shape[1] != len(ids) or not np.isfinite(I).all():
            raise ValueError("Corrientes deben tener forma (S,E)")
        scale = np.max(np.abs(I), axis=1)
        if np.any(scale == 0) or np.any(np.abs(I.sum(axis=1)) > 1e-10*scale):
            raise ValueError("Cada estímulo debe ser no nulo y tener suma cero")
        M = tuple(np.array(m, dtype=float, copy=True) for m in self.measurement_patterns)
        if len(M) != len(I):
            raise ValueError("Una matriz de mediciones por estímulo")
        for m in M:
            if m.ndim != 2 or m.shape[1] != len(ids) or len(m) == 0 or not np.isfinite(m).all():
                raise ValueError("M_s debe tener forma (M_s,E), con M_s > 0")
            scale = np.max(np.abs(m), axis=1)
            if np.any(scale == 0) or np.any(np.abs(m.sum(axis=1)) > 1e-10*scale):
                raise ValueError("Cada medición debe ser no nula y sumar cero")
        total = sum(len(m) for m in M)
        select = None
        if self.meas_select is not None:
            select = np.array(self.meas_select, copy=True)
            if select.dtype != bool or select.shape != (total,) or not select.any():
                raise ValueError("meas_select debe ser máscara booleana de longitud M_total")
            select.setflags(write=False)
        if not np.isfinite(self.frequency_Hz) or self.frequency_Hz < 0:
            raise ValueError("frequency_Hz inválida")
        pids = tuple(range(len(I))) if self.pattern_ids is None else tuple(self.pattern_ids)
        if len(pids) != len(I) or len(set(pids)) != len(pids):
            raise ValueError("pattern_ids inválidos")
        I.setflags(write=False)
        for m in M:
            m.setflags(write=False)
        object.__setattr__(self, "electrode_index", ids)
        object.__setattr__(self, "current_patterns_A", I)
        object.__setattr__(self, "measurement_patterns", M)
        object.__setattr__(self, "meas_select", select)
        object.__setattr__(self, "pattern_ids", pids)

    @property
    def n_measurements(self):
        if self.meas_select is not None:
            return int(self.meas_select.sum())
        return sum(len(m) for m in self.measurement_patterns)

    def check_compatible(self, electrodes):
        if self.electrode_index != tuple(electrodes.ids):
            raise ValueError("Orden/IDs de protocolo distintos a los electrodos")


class ProtocolBuilder:
    @staticmethod
    def spacing(n_electrodes, drive_spacing, measurement_spacing=1,
                amplitude_A=1.0, order=None, skip_active=True):
        n = n_electrodes
        if not isinstance(n, int) or n < 2:
            raise ValueError("n_electrodes debe ser entero >= 2")
        if not all(isinstance(s, int) and 1 <= s < n for s in (drive_spacing, measurement_spacing)):
            raise ValueError("Separaciones deben estar entre 1 y E-1")
        if not np.isfinite(amplitude_A) or amplitude_A <= 0:
            raise ValueError("amplitude_A debe ser positiva")
        ids = tuple(range(n)) if order is None else tuple(order)
        if len(ids) != n:
            raise ValueError("order debe tener E IDs")
        I = np.zeros((n, n))
        measurements = []
        for i in range(n):
            j = (i+drive_spacing) % n
            I[i, i], I[i, j] = amplitude_A, -amplitude_A
            rows = []
            for k in range(n):
                l = (k+measurement_spacing) % n
                if skip_active and ({i, j} & {k, l}):
                    continue
                row = np.zeros(n)
                row[k], row[l] = 1, -1
                rows.append(row)
            if not rows:
                raise ValueError("No quedan mediciones válidas; cambia el protocolo")
            measurements.append(np.array(rows))
        return Protocol(ids, I, tuple(measurements))

    @staticmethod
    def adjacent(n_electrodes, amplitude_A=1.0, order=None, skip_active=True):
        return ProtocolBuilder.spacing(n_electrodes, 1, 1, amplitude_A, order, skip_active)

    @staticmethod
    def opposite(n_electrodes, amplitude_A=1.0, order=None, skip_active=True):
        if n_electrodes % 2:
            raise ValueError("opposite requiere un número par de electrodos")
        return ProtocolBuilder.spacing(n_electrodes, n_electrodes//2, 1,
                                       amplitude_A, order, skip_active)
