"""Conductividad DG0: interpolación nativa."""
import dolfin as df
import numpy as np


class _CellConductivity(df.UserExpression):
    def __init__(self, values, **kwargs):
        super().__init__(**kwargs)
        self.cell_values = values

    def eval_cell(self, value, x, cell):
        value[0] = self.cell_values[cell.index]

    def value_shape(self):
        return ()


class _SpatialConductivity(df.UserExpression):
    def __init__(self, material, **kwargs):
        super().__init__(**kwargs)
        self.material = material

    def eval(self, value, x):
        s = float(self.material.value(float(x[0]), float(x[1])))
        if not np.isfinite(s) or s < self.material.sigma_min:
            raise ValueError("sigma(x,y) debe ser finita y >= sigma_min")
        value[0] = s

    def value_shape(self):
        return ()


def build_conductivity(V_dg0, cell_markers, material):
    if material.kind == 'function':
        sigma = df.interpolate(_SpatialConductivity(material, degree=0), V_dg0)
    elif material.kind == 'homogeneous':
        sigma = df.interpolate(df.Constant(material.value), V_dg0)
    else:
        values = material.values_for(cell_markers.array())
        sigma = df.interpolate(_CellConductivity(values, degree=0), V_dg0)
    values = sigma.vector().get_local()
    if not np.isfinite(values).all() or np.any(values < material.sigma_min):
        raise ValueError('Conductividad DG0 no admisible')
    sigma.rename('Conductividad', 'S/m')
    return sigma
