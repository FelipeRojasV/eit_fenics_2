"""Modelo regional F(sigma), con el único Jacobiano por diferencias finitas."""
from ...sensitivity import finite_difference_jacobian
from .conductivity import build_conductivity
from .forward import GAPSolver


class RegionalForwardModel:
    def __init__(self, context, protocol, parameters, solver_method="lu"):
        if solver_method not in ("lu", "variacional"):
            raise ValueError("Método directo: lu o variacional")
        self.solver_method = solver_method
        self.ctx, self.protocol, self.parameters = context, protocol, parameters
        protocol.check_compatible(context.electrodes)
        if set(parameters.ids) != set(context.cell_markers.array()):
            raise ValueError('Los parámetros deben cubrir exactamente las regiones de la malla')

    def evaluate(self, sigma):
        field = build_conductivity(self.ctx.V_dg0, self.ctx.cell_markers,
                                   self.parameters.material(sigma))
        return GAPSolver(self.ctx, field, method=self.solver_method).solve(self.protocol).measurements_V

    def jacobian(self, sigma, relative_step=1e-4):
        return finite_difference_jacobian(self.evaluate, sigma, relative_step,
                                          self.parameters.sigma_min)
