"""Etapa 2A: contexto FEM real, sin resolver el problema directo."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import LineCollection
import dolfin as df
from eit_lib.backends.fenics_legacy import build_context
from demo_comun import parser_demo, model_from_args
from eit_lib.backends.fenics_legacy.export import export_fields


def main():
    parser = parser_demo(__doc__, export=True)
    args = parser.parse_args()
    g, m, e, p = model_from_args(args)
    ctx = build_context(g, m, e)
    if args.exportar:
        export_fields(ctx, Path(__file__).resolve().parent / "resultados" / ("vtk_2a_"+args.caso))
    mesh = ctx.mesh
    print(f"Etapa 2A | DOLFIN {df.__version__} | {args.caso}")
    print(f"Vértices: {mesh.num_vertices()} | Triángulos: {mesh.num_cells()}")
    print(f"CG1: {ctx.V_cg1.dim()} | DG0: {ctx.V_dg0.dim()} | P1×R: {ctx.W_mixed.dim()}")
    print(f"Espesor [m]: {ctx.thickness_m:g}")
    for rid in sorted(set(ctx.cell_markers.array())):
        area = df.assemble(df.Constant(1.0) * ctx.dx(int(rid)))
        print(f"Región {rid}: {np.count_nonzero(ctx.cell_markers.array()==rid)} celdas, área {area:.6g} m²")
    print("\nElectrodo | marcador | nominal [mm] | efectivo [mm] | diferencia [%]")
    for eid, l in zip(e.ids, e.lengths_m):
        eff = ctx.electrode_effective_lengths_m[eid]
        print(f"{eid:9d} | {ctx.electrode_facet_markers[eid]:8d} | {1000*l:12.3f} | {1000*eff:13.3f} | {100*(eff/l-1):+8.2f}")
    xy = mesh.coordinates()
    # Matplotlib espera triángulos antihorarios; corregir solo la copia gráfica.
    triangles = mesh.cells().copy()
    a, b, c = xy[triangles].transpose(1, 0, 2)
    clockwise = ((b[:,0]-a[:,0])*(c[:,1]-a[:,1]) - (b[:,1]-a[:,1])*(c[:,0]-a[:,0])) < 0
    triangles[clockwise] = triangles[clockwise][:, [0, 2, 1]]
    tri = mtri.Triangulation(xy[:,0], xy[:,1], triangles)
    # Extraer en orden de celdas, no en orden de DOFs.
    vec = ctx.conductivity.vector().get_local()
    cell_sigma = np.array([vec[ctx.V_dg0.dofmap().cell_dofs(c)[0]] for c in range(mesh.num_cells())])
    print("Rango de conductividad [S/m]:", cell_sigma.min(), cell_sigma.max())
    print("El contexto está preparado. No se ha calculado u ni voltajes.")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    ax = axes[0,0]
    ax.triplot(tri, color="#34495e", linewidth=.35)
    ax.set(title=f"Malla FEM: {mesh.num_cells()} triángulos", aspect="equal", xlabel="x [m]", ylabel="y [m]")
    ax = axes[0,1]
    im = ax.tripcolor(tri, facecolors=cell_sigma, shading="flat", cmap="viridis")
    fig.colorbar(im, ax=ax, label="Conductividad [S/m]")
    ax.set(title="Conductividad DG0", aspect="equal", xlabel="x [m]", ylabel="y [m]")
    ax = axes[1,0]
    lines, colors = [], []
    palette = plt.get_cmap("tab20")
    mesh.init(1, 0)
    for f in df.facets(mesh):
        if f.exterior():
            mark = int(ctx.facet_markers[f])
            lines.append(xy[f.entities(0)])
            colors.append("#aab0b6" if mark==len(e.ids)+1 else palette((mark-1)%20))
    ax.add_collection(LineCollection(lines, colors=colors, linewidths=3))
    for eid, (x,y) in zip(e.ids, e.positions_m):
        ax.text(x, y, str(eid), fontsize=8, ha="center", va="center", bbox=dict(fc="white", ec="none", alpha=.75, pad=1))
    ax.autoscale()
    ax.margins(.12)
    ax.set(title="Facetas de electrodos e aislantes", aspect="equal", xlabel="x [m]", ylabel="y [m]")
    ax = axes[1,1]
    indices = np.arange(len(e.ids))
    ax.bar(indices-.18, e.lengths_m*1000, .36, label="Nominal")
    ax.bar(indices+.18, [1000*ctx.electrode_effective_lengths_m[i] for i in e.ids], .36, label="Efectiva")
    ax.set(xticks=indices, xticklabels=e.ids, title="Longitud de electrodo", xlabel="ID", ylabel="mm")
    ax.legend()
    fig.suptitle(f"Etapa 2A | {args.caso} | {len(e.ids)} electrodos")
    folder = Path(__file__).resolve().parent / "resultados"
    folder.mkdir(exist_ok=True)
    out = folder / f"etapa2a_{args.caso}.png"
    fig.savefig(out, dpi=160)
    print("Figura:", out)
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
