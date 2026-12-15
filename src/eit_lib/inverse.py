"""Etapa 5: mínimos cuadrados linealizados, un solo paso."""
import numpy as np


def linearized_least_squares(J, residual, initial, sigma_min=1e-6, sigma_max=1e6):
    """J respecto a sigma; delta log(sigma) por LS; límites para positividad."""
    J, r, x = np.asarray(J,float), np.asarray(residual,float), np.asarray(initial,float)
    if (J.ndim != 2 or r.shape != (J.shape[0],) or x.shape != (J.shape[1],)
            or not np.isfinite(J).all() or not np.isfinite(r).all() or not np.isfinite(x).all()
            or not 0 < sigma_min < sigma_max or np.any(x < sigma_min) or np.any(x > sigma_max)):
        raise ValueError('Jacobiano, residuo o conductividades iniciales inválidos')
    Jlog = J*x[None,:]
    dp = np.linalg.lstsq(Jlog,r,rcond=None)[0]
    raw = np.log(x)+dp
    bounded = np.clip(raw,np.log(sigma_min),np.log(sigma_max))
    estimate = np.clip(np.exp(bounded),sigma_min,sigma_max)
    return estimate, bool(np.any(raw != bounded))


def add_noise(data, relative, seed=42):
    """Ruido gaussiano reescalado a ||e||/||data|| = relative."""
    y = np.asarray(data, float)
    if not np.isfinite(relative) or relative < 0 or not np.isfinite(y).all():
        raise ValueError('Ruido o datos inválidos')
    e = np.random.default_rng(seed).standard_normal(y.shape)
    return y + relative*np.linalg.norm(y)*e/max(np.linalg.norm(e), np.finfo(float).tiny)

