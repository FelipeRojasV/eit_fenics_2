"""Solver del problema directo GAP e interfaz pública."""

from .gap import ForwardSolution, solve_gap
from .public import solve_forward
from .reciprocity import reciprocity_error, reciprocity_matrix
from .result import ForwardResult

__all__ = [
    "ForwardResult",
    "ForwardSolution",
    "solve_forward",
    "solve_gap",
    "reciprocity_matrix",
    "reciprocity_error",
]
