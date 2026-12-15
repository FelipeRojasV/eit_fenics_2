"""Espacios para el problema directo GAP con gauge volumétrico."""
import dolfin as df


def build_function_spaces(mesh):
    V_cg1 = df.FunctionSpace(mesh, "CG", 1)
    V_dg0 = df.FunctionSpace(mesh, "DG", 0)
    real = df.FiniteElement("R", mesh.ufl_cell(), 0)
    W_mixed = df.FunctionSpace(mesh, df.MixedElement([V_cg1.ufl_element(), real]))
    return V_cg1, V_dg0, W_mixed
