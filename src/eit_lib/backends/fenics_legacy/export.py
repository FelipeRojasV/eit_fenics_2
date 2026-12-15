"""Exportación nativa VTK/PVD (ParaView)."""
from pathlib import Path
import dolfin as df


def export_fields(context, folder, potential=None, conductivity=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sigma = context.conductivity if conductivity is None else conductivity
    df.File(str(folder/'conductividad.pvd')) << sigma
    df.File(str(folder/'malla.pvd')) << context.mesh
    if potential is not None:
        potential.rename('Potencial', 'V')
        df.File(str(folder/'potencial.pvd')) << potential
    print('VTK/PVD:', folder)
