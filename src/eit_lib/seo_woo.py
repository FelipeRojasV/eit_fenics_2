"""Configuración y tabla publicada del Problema 1.1; sin solver alternativo."""
import numpy as np
from .geometry import GeometrySpec, RegionSpec
from .materials import MaterialSpec
from .electrodes import ElectrodeSpec
from .protocols import Protocol

SEO_REFERENCE = np.array([[-2.0285, -1.3025, -1.0962],
                          [-1.3068, -2.3413, -1.3633],
                          [-1.1053, -1.3724, -2.5987]])
SEO_REFERENCE.setflags(write=False)


def seo_woo_model(sigma=(1., 1., 1., 1.), subdivisions=40, length=0.4):
    """Geometría adoptada del código histórico, no dimensiones publicadas.

    Cuadrado [-1,1]², espesor unitario, cuatro regiones y cuatro electrodos
    E0 abajo, E1 derecha, E2 arriba, E3 izquierda. I=1 A (normalizado).
    """
    if not isinstance(subdivisions, int) or subdivisions < 4 or subdivisions % 2:
        raise ValueError('Subdivisiones pares >= 4')
    if len(sigma) != 4:
        raise ValueError('Cuatro conductividades requeridas')
    regions = tuple(RegionSpec(i+1, 'rectangle', center, (1., 1.))
                    for i, center in enumerate(((-.5,-.5),(.5,-.5),(-.5,.5),(.5,.5))))
    # Evita que ceil(2/h) pase de n a n+1 por redondeo.
    g = GeometrySpec('rectangle', (2., 2.), 2./subdivisions*(1+1e-12), 1., regions)
    m = MaterialSpec('by_region', {0: 1., **{i+1: float(s) for i, s in enumerate(sigma)}})
    e = ElectrodeSpec((0,1,2,3), [(0,-1),(1,0),(0,1),(-1,0)], [length]*4)
    I = np.zeros((3,4)); I[:,0] = 1.; I[:,1:] = -np.eye(3)
    M = -I.copy()  # filas V_k - V_0; las 3 mediciones para cada estímulo
    p = Protocol(e.ids, I, (M, M, M))
    return g, m, e, p
