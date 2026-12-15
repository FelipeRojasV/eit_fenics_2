"""Etapas 1A–1C: especificación del modelo y del protocolo, sin DOLFIN."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Ellipse
from matplotlib.transforms import Affine2D
from demo_comun import parser_demo, model_from_args
import eit_lib
from eit_lib.electrodes import electrode_arclengths, point_at
from parametros import CASO, crear_modelo


def dibujar_geometria(ax, g, m, e):
    if g.kind == "circle":
        r = g.dims_m[0]
        patch = Circle((0, 0), r)
    elif g.kind == "ellipse":
        a,b = g.dims_m
        patch = Ellipse((0,0),2*a,2*b)
    else:
        w, h = g.dims_m
        patch = Rectangle((-w/2, -h/2), w, h)
    patch.set(facecolor="#e4edf4", edgecolor="#34495e", linewidth=1.5)
    ax.add_patch(patch)
    if m.kind == "function":
        a = g.dims_m[0]
        b = a if g.kind == "circle" else g.dims_m[1]
        x = np.linspace(-a,a,180); y = np.linspace(-b,b,180)
        X,Y = np.meshgrid(x,y)
        mask = (X/a)**2+(Y/b)**2 <= 1
        Z = np.full(X.shape,np.nan)
        Z[mask] = [m.value(xx,yy) for xx,yy in zip(X[mask],Y[mask])]
        if not np.isfinite(Z[mask]).all() or np.any(Z[mask] < m.sigma_min):
            raise ValueError("Conductividad espacial no admisible en los puntos muestreados")
        im = ax.pcolormesh(X,Y,Z,shading="auto",cmap="viridis")
        ax.figure.colorbar(im,ax=ax,label="S/m")
        patch.set_facecolor("none")
    else:
        fondo = m.value if m.kind == "homogeneous" else m.value[0]
        ax.text(0.02, 0.98, f"Fondo: {fondo:g} S/m", transform=ax.transAxes, va="top")
    for region in g.regions:
        x, y = region.center_m
        a, b = region.size_m
        p = (Rectangle((x-a/2, y-b/2), a, b) if region.kind == "rectangle"
             else Ellipse((x, y), 2*a, 2*b))
        p.set_transform(Affine2D().rotate_deg_around(x,y,region.angle_deg) + ax.transData)
        p.set(facecolor="#efb86c", edgecolor="#9e661c", alpha=.8)
        ax.add_patch(p)
        ax.text(x, y, f"{m.value[region.id]:g} S/m", ha="center", va="center", fontsize=9)
    for i, s, l in zip(e.ids, electrode_arclengths(g, e), e.lengths_m):
        points = np.array([point_at(g, t) for t in np.linspace(s-l/2, s+l/2, 30)])
        ax.plot(*points.T, color="#1b6c58", linewidth=4)
        x, y = point_at(g, s)
        ax.text(1.13*x, 1.13*y, str(i), ha="center", va="center", fontsize=9)
    limit = max(g.dims_m) * (1.25 if g.kind in ("circle","ellipse") else .65)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal", xlabel="x [m]", ylabel="y [m]",
           title="Geometría y electrodos nominales")


def main():
    parser = parser_demo(__doc__)
    args = parser.parse_args()
    g, m, e, p = model_from_args(args)
    print(f"eit_lib {eit_lib.__version__} | etapa 1 | {args.caso}")
    print("Geometría:", g)
    print("Material:", m)
    print("Electrodos (ID, x [m], y [m], longitud [m]):")
    for i, xy, length in zip(e.ids, e.positions_m, e.lengths_m):
        print(f"  {i:2d}  {xy[0]: .5f}  {xy[1]: .5f}  {length:.5f}")
    print("\nCorrientes [mA], filas=estímulos:")
    print(p.current_patterns_A * 1000)
    print("Suma por estímulo [A]:", p.current_patterns_A.sum(axis=1))
    print("Matriz de medición del estímulo 0 (coeficientes, no voltajes):")
    print(p.measurement_patterns[0])
    print("Estímulos:", len(p.current_patterns_A), "| Mediciones seleccionadas:", p.n_measurements)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), constrained_layout=True)
    dibujar_geometria(axes[0], g, m, e)
    I = p.current_patterns_A * 1000
    amp = np.abs(I).max()
    im = axes[1].imshow(I, cmap="RdBu_r", vmin=-amp, vmax=amp, aspect="auto")
    axes[1].set(title="Patrones de corriente [mA]", xlabel="Electrodo (índice)", ylabel="Estímulo")
    fig.colorbar(im, ax=axes[1], shrink=.75)
    im = axes[2].imshow(p.measurement_patterns[0], cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    axes[2].set(title="Mediciones del estímulo 0", xlabel="Electrodo (índice)", ylabel="Par de medición")
    fig.colorbar(im, ax=axes[2], shrink=.75)
    fig.suptitle(f"Etapa 1 | {args.caso} | {len(e.ids)} electrodos")
    folder = Path(__file__).resolve().parent / "resultados"
    folder.mkdir(exist_ok=True)
    out = folder / f"etapa1_{args.caso}.png"
    fig.savefig(out, dpi=160)
    print("Figura:", out)
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
