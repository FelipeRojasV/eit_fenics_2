"""Utilidades gráficas de las demos, no forman parte del motor de EIT."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from parametros import CASO, CASOS, crear_modelo


def positive_float(x):
    x = float(x)
    if not np.isfinite(x) or x <= 0:
        raise argparse.ArgumentTypeError("Se requiere un número positivo y finito")
    return x


def model_from_args(args, caso=None):
    return crear_modelo(caso or args.caso, electrodos=args.electrodos,
                        malla=args.malla, longitud=args.longitud, protocolo=args.protocolo)


def parser_demo(description, cases=True, export=False):
    parser = argparse.ArgumentParser(description=description)
    if cases:
        parser.add_argument('--caso', choices=CASOS, default=CASO)
        parser.add_argument('--electrodos', type=int)
        parser.add_argument('--longitud', type=positive_float, help='Longitud nominal de electrodo [m]')
        parser.add_argument('--malla', type=positive_float, help='Tamaño objetivo de malla [m]')
        parser.add_argument('--protocolo', choices=['adjacent','opposite','spacing'])
        if export:
            parser.add_argument('--exportar', action='store_true', help='Exporta VTK/PVD en etapas FEM')
    parser.add_argument('--no-show', action='store_true')
    return parser


def add_solver_option(parser):
    """Las dos interfaces resuelven el mismo sistema mixto mediante LU."""
    parser.add_argument("--solver", choices=("lu", "variacional"), default="lu",
                        help="LU con ensamblaje explícito (predeterminado) o solve() de alto nivel")


def mesh_plot(ctx):
    xy, cells = ctx.mesh.coordinates(), ctx.mesh.cells().copy()
    a,b,c = xy[cells].transpose(1,0,2)
    cw = (b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0]) < 0
    cells[cw] = cells[cw][:,[0,2,1]]
    return mtri.Triangulation(xy[:,0], xy[:,1], cells)


def plot_regions(ax, ctx, parameters, sigma, title, vmin=None, vmax=None):
    mapping = dict(zip(parameters.ids, sigma))
    colors = [mapping[int(r)] for r in ctx.cell_markers.array()]
    im = ax.tripcolor(mesh_plot(ctx), facecolors=colors, shading='flat', cmap='viridis', vmin=vmin, vmax=vmax)
    ax.set(title=title, aspect='equal', xlabel='x [m]', ylabel='y [m]')
    return im


def finish(fig, name, no_show):
    folder = Path(__file__).resolve().parent/'resultados'
    folder.mkdir(exist_ok=True)
    out = folder/(name+'.png')
    fig.savefig(out, dpi=160)
    print('Figura:', out)
    if not no_show:
        plt.show()
    plt.close(fig)


def relative_error(a, b):
    return np.linalg.norm(np.asarray(a)-b)/max(np.linalg.norm(b), np.finfo(float).tiny)
