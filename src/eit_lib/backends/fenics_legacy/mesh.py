"""Malla triangular serial, generada con DOLFIN/mshr."""
import math
import numpy as np
import dolfin as df


def generate_mesh(geometry):
    h = geometry.mesh_size_m
    if geometry.kind == "rectangle":
        w, height = geometry.dims_m
        # h es un objetivo de separación por eje, no el máximo diámetro de celda.
        nx, ny = max(1, math.ceil(w/h)), max(1, math.ceil(height/h))
        mesh = df.RectangleMesh(df.Point(-w/2, -height/2), df.Point(w/2, height/2), nx, ny)
    else:
        try:
            import mshr
        except ImportError as exc:
            raise ImportError("Las mallas de círculo/elipse requieren mshr de FEniCS Legacy") from exc
        a = geometry.dims_m[0]
        b = a if geometry.kind == "circle" else geometry.dims_m[1]
        # Generar un círculo unitario y escalar; la frontera es poligonal.
        resolution = max(8, math.ceil(max(a, b)/h))
        segments = max(32, math.ceil(2*np.pi*max(a, b)/h))
        mesh = mshr.generate_mesh(mshr.Circle(df.Point(0, 0), 1.0, segments), resolution)
        mesh.coordinates()[:] *= [a, b]
    return mesh

