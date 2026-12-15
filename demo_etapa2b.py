"""Resuelve el problema directo GAP y presenta resultados en voltios."""
import numpy as np
import matplotlib.pyplot as plt
import dolfin as df
from eit_lib.backends.fenics_legacy import build_context, GAPSolver
from parametros import ESTIMULO_GRAFICO
from demo_comun import parser_demo, model_from_args, mesh_plot, finish, add_solver_option, relative_error
from eit_lib.backends.fenics_legacy.export import export_fields
from pathlib import Path


def main():
    parser = parser_demo(__doc__, export=True)
    add_solver_option(parser)
    parser.add_argument("--comparar-solvers", "--variacional", action="store_true",
                        help="Compara ambas interfaces para todo el protocolo")
    args = parser.parse_args()
    g,m,e,p = model_from_args(args)
    c = build_context(g,m,e)
    solver = GAPSolver(c, method=args.solver)
    result = solver.solve(p)
    s = ESTIMULO_GRAFICO
    if not 0 <= s < len(p.current_patterns_A):
        raise ValueError('ESTIMULO_GRAFICO fuera de rango')
    u = result.potentials[s]
    U = result.electrode_voltages_V
    if args.exportar:
        export_fields(c,Path(__file__).resolve().parent/"resultados"/("vtk_2b_"+args.caso),potential=u)
    print('Etapa 2B | GAP |', args.caso, '| solver:', args.solver)
    if args.comparar_solvers:
        other_method = "variacional" if args.solver == "lu" else "lu"
        other = GAPSolver(c, method=other_method).solve(p)
        print('Discrepancia relativa entre interfaces, potenciales [%, norma L2]:',
              100*relative_error(U, other.electrode_voltages_V))
        print('Discrepancia relativa entre interfaces, mediciones [%, norma L2]:',
              100*relative_error(result.measurements_V, other.measurements_V))
    print('Potenciales medios por electrodo [mV]:\n', np.round(1000*U, 5))
    print('Mediciones seleccionadas [mV]:\n', np.round(1000*result.measurements_V, 5))
    print("Triángulos:",c.mesh.num_cells())
    print('Cantidad:', len(result.measurements_V))
    print('Error de reciprocidad relativo:', result.reciprocity_error)
    print('Media de u [V] (estímulo elegido):', df.assemble(u*c.dx)/df.assemble(df.Constant(1.)*c.dx))
    print('Multiplicador máximo absoluto [A]:', np.max(np.abs(result.multipliers)))
    print('Potencia FEM [W]:', result.energy_W)
    print('Potencia I·U [W]:', np.sum(p.current_patterns_A*U, axis=1))
    fig, axes = plt.subplots(1, 3, figsize=(14,4.5), constrained_layout=True)
    tri = mesh_plot(c)
    im = axes[0].tripcolor(tri, 1000*u.compute_vertex_values(c.mesh), shading='gouraud', cmap='coolwarm')
    fig.colorbar(im, ax=axes[0], label='mV')
    axes[0].set(title=f'Potencial, estímulo {s}', aspect='equal', xlabel='x [m]', ylabel='y [m]')
    active = p.current_patterns_A[s]
    for eid, pos, current in zip(e.ids, e.positions_m, active):
        axes[0].annotate(str(eid), pos, color='red' if current>0 else 'blue' if current<0 else 'black')
    axes[1].bar(np.arange(len(e.ids)),1000*U[s]); axes[1].set(title='Potenciales de electrodo', xlabel='Electrodo', ylabel='mV', xticks=np.arange(len(e.ids)), xticklabels=e.ids)
    axes[2].plot(1000*result.measurements_V, '.-'); axes[2].set(title='Diferencias de potencial seleccionadas', xlabel='Medición (orden del protocolo)', ylabel='mV')
    finish(fig, 'etapa2b_'+args.caso, args.no_show)

if __name__ == '__main__':
    main()
