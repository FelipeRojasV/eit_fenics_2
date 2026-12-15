"""Diagnósticos y diferencias finitas, sin dependencia de DOLFIN."""
import numpy as np


def finite_difference_jacobian(forward, sigma, relative_step=1e-4, sigma_min=1e-6):
    x = np.asarray(sigma, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or np.any(x < sigma_min) or not 0 < relative_step < 1:
        raise ValueError('Parámetros o paso de diferencias finitas inválidos')
    columns = []
    for k, value in enumerate(x):
        h = relative_step*value
        plus, minus = x.copy(), x.copy()
        plus[k] += h
        minus[k] = max(sigma_min, value-h)
        columns.append((forward(plus)-forward(minus))/(plus[k]-minus[k]))
    return np.column_stack(columns)


def jacobian_diagnostics(J):
    s = np.linalg.svd(J, compute_uv=False)
    rank = int(np.linalg.matrix_rank(J))
    return s, rank, float(s[0]/s[-1]) if rank == J.shape[1] else float('inf')
