"""Etapa 2B: de potenciales medios por electrodo a diferencias de potencial."""
from dataclasses import dataclass
import numpy as np


@dataclass
class ForwardResult:
    electrode_voltages_V: np.ndarray  # (estímulos, electrodos)
    measurements_all_V: np.ndarray
    measurements_V: np.ndarray
    potentials: tuple  # funciones CG1, en el mismo orden de estímulos
    multipliers: np.ndarray
    reciprocity_error: float
    energy_W: np.ndarray


def select_measurements(protocol, values):
    values = np.asarray(values)
    if protocol.meas_select is None:
        return values
    return values[protocol.meas_select]


def extract_measurements(protocol, U):
    U = np.asarray(U, dtype=float)
    if U.shape != protocol.current_patterns_A.shape or not np.isfinite(U).all():
        raise ValueError('U debe tener forma (estímulos, electrodos) y ser finita')
    all_values = np.concatenate([M @ u for M, u in zip(protocol.measurement_patterns, U)])
    return all_values, select_measurements(protocol, all_values)


def reciprocity_error(currents, voltages):
    # R[s,k] = U_s · I_k [W], simétrica para el modelo recíproco.
    R = np.asarray(voltages) @ np.asarray(currents).T
    return float(np.linalg.norm(R-R.T) / max(np.linalg.norm(R), np.finfo(float).tiny))
