"""Extracción de potenciales de electrodo y aplicación de mediciones."""

from __future__ import annotations

import numpy as np

from eit_lib.backends.fenics_legacy._check import require_fenics

require_fenics()

from dolfin import assemble  # noqa: E402


def compute_electrode_potentials(ctx, potentials_tuple):
    """``U[s,e] = (1/L_e) * int_{e_l} u_s ds``.

    Args:
        ctx: ``FEMContext``.
        potentials_tuple: tupla de ``Function`` CG1 (una por estímulo).

    Returns:
        ``np.ndarray (S, E)`` con potenciales medios por electrodo (V).
    """
    S = len(potentials_tuple)
    E = len(ctx.electrode_ids)
    U = np.zeros((S, E), dtype=np.float64)
    for s, u_s in enumerate(potentials_tuple):
        for e, eid in enumerate(ctx.electrode_ids):
            marker = ctx.electrode_facet_markers[eid]
            L_e = ctx.electrode_effective_lengths_m[eid]
            integral = float(assemble(u_s * ctx.ds(marker)))
            U[s, e] = integral / L_e
    return U


def apply_measurement_operators(U: np.ndarray, protocol) -> np.ndarray:
    """Aplica ``v_s = M_s U_s`` y concatena respetando offsets.

    Args:
        U: ``(S, E)`` potenciales medios por electrodo.
        protocol: ``Protocol``.

    Returns:
        ``(M_selected,)`` vector de mediciones, con ``meas_select``
        aplicado si existe.
    """
    raw_parts = []
    for s, M_s in enumerate(protocol.measurement_patterns):
        raw_parts.append(M_s @ U[s])
    if not raw_parts:
        raw = np.zeros(0)
    else:
        raw = np.concatenate(raw_parts)
    if protocol.meas_select is not None:
        raw = raw[protocol.meas_select]
    return raw


def compute_g_boundary(ctx, protocol) -> np.ndarray:
    """``g_boundary[s,e] = I_l / L_e`` (A/m), ``(S, E)``."""
    S = protocol.n_stimulations
    E = len(ctx.electrode_ids)
    g = np.zeros((S, E), dtype=np.float64)
    for s in range(S):
        for e, eid in enumerate(ctx.electrode_ids):
            L_e = ctx.electrode_effective_lengths_m[eid]
            g[s, e] = float(protocol.current_patterns_A[s, e]) / L_e
    return g
