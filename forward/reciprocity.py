"""Diagnóstico de reciprocidad para el modelo GAP."""

from __future__ import annotations

import numpy as np


def reciprocity_matrix(U: np.ndarray, protocol) -> np.ndarray:
    """``R[p,q] = I_q · U_p = (U I^T)_{pq}``. ``(S, S)`` en W."""
    return U @ protocol.current_patterns_A.T


def reciprocity_error(R: np.ndarray) -> float:
    """``||R - R^T||_F / ||R||_F``. Devuelve 0 si ``R`` es nula."""
    num = float(np.linalg.norm(R - R.T, ord="fro"))
    den = float(np.linalg.norm(R, ord="fro"))
    if den == 0.0:
        return 0.0
    return num / den
