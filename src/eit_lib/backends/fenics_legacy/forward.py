"""Etapa 2B. Modelo GAP: flujo uniforme, potencial medio, gauge integral."""
import numpy as np
import dolfin as df
from ...measurements import ForwardResult, extract_measurements, reciprocity_error


class GAPSolver:
    def __init__(self, context, conductivity=None, method="lu"):
        """Conductividad fija por instancia; crear otra si sigma cambia.

        lu: ensamblaje explícito y reutilización del solver.
        variacional: interfaz de alto nivel, también con LU.
        """
        if method not in ("lu", "variacional"):
            raise ValueError("Método directo: lu o variacional")
        self.method = method
        self.ctx = context
        self.sigma = context.conductivity if conductivity is None else conductivity
        vals = self.sigma.vector().get_local()
        if not np.isfinite(vals).all() or np.any(vals <= 0):
            raise ValueError('Conductividad estrictamente positiva y finita requerida')
        # Potencial u y multiplicador lambda; ambos son incógnitas.
        u, lam = df.TrialFunctions(context.W_mixed)
        v, mu = df.TestFunctions(context.W_mixed)
        t = df.Constant(context.thickness_m)
        self.area = float(df.assemble(df.Constant(1.0)*context.dx))
        # Escalar el gauge a la media volumétrica; no modifica u.
        a = (t*self.sigma*df.inner(df.grad(u), df.grad(v))
             + (lam*v + mu*u)/self.area)*context.dx
        self.a = a
        if method == "lu":
            # A depende de sigma y la malla, no de las corrientes.
            # Mantener una referencia a la matriz y al mismo solver.
            self.A = df.assemble(self.a)
            self.solver = df.LUSolver(self.A)
            # b_e(v): vector de carga para 1 A por el electrodo e.
            # Se reutiliza en todos los estímulos del protocolo.
            self.loads = []
            for eid in context.electrode_ids:
                tag = context.electrode_facet_markers[eid]
                length = context.electrode_effective_lengths_m[eid]
                self.loads.append(df.assemble(
                    (v/df.Constant(length))*context.ds(tag)))
        else:
            # Interfaz de alto nivel conservada de v3.0.1.
            self.currents = [df.Constant(0.0) for _ in context.electrode_ids]
            self.L = sum(current*v/df.Constant(context.electrode_effective_lengths_m[eid])
                         *context.ds(context.electrode_facet_markers[eid])
                         for current, eid in zip(self.currents, context.electrode_ids))

    def solve_current(self, currents_A):
        I = np.asarray(currents_A, dtype=float)
        if I.shape != (len(self.ctx.electrode_ids),) or not np.isfinite(I).all():
            raise ValueError('Corrientes inválidas')
        if abs(I.sum()) > 1e-10 * max(np.max(np.abs(I)), 1e-300):
            raise ValueError('La corriente total debe ser cero')
        w = df.Function(self.ctx.W_mixed)
        if self.method == "lu":
            # b = sum_e I_e b_e. No modificar los vectores almacenados.
            b = self.loads[0].copy()
            b.zero()
            for current, load in zip(I, self.loads):
                if current:
                    b.axpy(float(current), load)
            b.apply('insert')
            self.solver.solve(w.vector(), b)
        else:
            for coefficient, current in zip(self.currents, I):
                coefficient.assign(float(current))
            df.solve(self.a == self.L, w, solver_parameters={'linear_solver': 'lu'})
        if not np.isfinite(w.vector().get_local()).all():
            raise RuntimeError('El solver FEM devolvió valores no finitos')
        u, lam = w.split(deepcopy=True)
        multiplier = float(lam.vector().get_local()[0])
        return u, multiplier

    def electrode_voltages(self, u):
        c = self.ctx
        return np.array([df.assemble(u*c.ds(c.electrode_facet_markers[e])) /
                         c.electrode_effective_lengths_m[e] for e in c.electrode_ids])

    def solve(self, protocol):
        protocol.check_compatible(self.ctx.electrodes)
        potentials, multipliers, voltages, energy = [], [], [], []
        for I in protocol.current_patterns_A:
            u, lam = self.solve_current(I)
            potentials.append(u)
            multipliers.append(lam)
            voltages.append(self.electrode_voltages(u))
            energy.append(df.assemble(df.Constant(self.ctx.thickness_m)*self.sigma*
                                      df.inner(df.grad(u), df.grad(u))*self.ctx.dx))
        U = np.asarray(voltages)
        all_v, selected = extract_measurements(protocol, U)
        return ForwardResult(U, all_v, selected, tuple(potentials), np.array(multipliers),
                             reciprocity_error(protocol.current_patterns_A, U), np.array(energy))

