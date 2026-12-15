"""Etapa 5: reconstrucción regional por mínimos cuadrados linealizados (un paso)."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from eit_lib import RegionParameters
from eit_lib.backends.fenics_legacy import build_context, RegionalForwardModel
from eit_lib.backends.fenics_legacy.conductivity import build_conductivity
from eit_lib.backends.fenics_legacy.export import export_fields
from eit_lib.inverse import linearized_least_squares, add_noise
from eit_lib.sensitivity import jacobian_diagnostics
from eit_lib.seo_woo import SEO_REFERENCE
from parametros import SIGMA_INICIAL, RUIDO_RELATIVO, SEMILLA_RUIDO, PASO_JACOBIANO
from demo_comun import parser_demo, model_from_args, plot_regions, finish, relative_error, positive_float, add_solver_option


def main():
    parser = parser_demo(__doc__, export=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--seo', action='store_true', help='Ajuste lineal de los datos publicados con GAP')
    group.add_argument('--seo-synthetic', action='store_true', help='Cuatro cuadrantes con datos sintéticos')
    parser.add_argument('--ruido', type=float, default=RUIDO_RELATIVO)
    parser.add_argument('--sigma-inicial', type=positive_float, default=SIGMA_INICIAL)
    parser.add_argument('--paso', type=positive_float, default=PASO_JACOBIANO)
    add_solver_option(parser)
    args = parser.parse_args()
    if not np.isfinite(args.ruido) or args.ruido < 0 or not 0 < args.paso < 1:
        parser.error('Ruido >= 0 y paso relativo entre 0 y 1 (excluidos)')
    case = 'seo' if args.seo or args.seo_synthetic else args.caso
    g,m,e,p = model_from_args(args,case)
    if m.kind == 'function':
        parser.error('Caso funcion solo admite simulación directa; no inverso regional')
    c = build_context(g,m,e)
    par = RegionParameters.from_context(c)
    model = RegionalForwardModel(c,p,par,solver_method=args.solver)
    initial = par.validate(np.full(len(par.ids),args.sigma_inicial))
    if np.any(initial > 1e6): parser.error('sigma-inicial debe ser <= 1e6 S/m')
    true = None if args.seo else par.values_from(m)
    clean = SEO_REFERENCE.ravel().copy() if args.seo else model.evaluate(true)
    y = add_noise(clean,args.ruido,SEMILLA_RUIDO)
    F0 = model.evaluate(initial)
    J = model.jacobian(initial,args.paso)
    if not np.isfinite(y).all() or np.linalg.norm(y) == 0:
        raise ValueError('Datos finitos y no nulos requeridos')
    s,rank,cond = jacobian_diagnostics(J*initial[None,:])
    shown,clipped = linearized_least_squares(J,y-F0,initial,par.sigma_min)
    predicted = model.evaluate(shown)
    before,after = 100*relative_error(F0,y),100*relative_error(predicted,y)
    print('Solver directo:', args.solver)
    print('Etapa 5 | LS de un paso | regiones:',par.ids,'| triángulos:',c.mesh.num_cells())
    print('Datos:', 'Seo-Woo publicado; ajuste con GAP' if args.seo else 'sintéticos, misma malla y regiones (inverse crime)')
    print('Sigma inicial [S/m]:',initial)
    if true is not None: print('Sigma verdadera [S/m]:',true)
    print('Sigma estimada [S/m]:',shown)
    print('Rango del Jacobiano log:',rank,'| condición:',cond,'| valores singulares:',s)
    if rank < len(initial): print('Advertencia: parámetros no identificables linealmente (rango insuficiente).')
    if clipped: print('Advertencia: estimación limitada al intervalo admisible.')
    print('Residuo inicial [%]:',before,'| final [%]:',after)
    if after > before: print('Advertencia: la linealización no redujo el residuo; revisar punto inicial.')
    if true is not None: print('Error sigma [%]:',100*relative_error(shown,true))
    suffix = 'seo' if args.seo else 'seo_synthetic' if case=='seo' else case
    if args.exportar:
        field = build_conductivity(c.V_dg0,c.cell_markers,par.material(shown))
        export_fields(c,Path(__file__).resolve().parent/'resultados'/('vtk_5_'+suffix),conductivity=field)
    fig,ax = plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    reference = initial if true is None else true
    vmin,vmax = min(reference.min(),shown.min()),max(reference.max(),shown.max())
    if vmin==vmax: vmax=vmin+max(.01,.01*vmin)
    plot_regions(ax[0,0],c,par,reference,'Inicial (sin verdad conocida)' if args.seo else 'Verdadera',vmin,vmax)
    im = plot_regions(ax[0,1],c,par,shown,'Mínimos cuadrados (un paso)',vmin,vmax)
    fig.colorbar(im,ax=ax[0,:],label='S/m')
    ax[1,0].plot(range(len(initial)),initial,'o:',label='Inicial')
    ax[1,0].plot(range(len(shown)),shown,'o-',label='LS')
    if true is not None: ax[1,0].plot(range(len(true)),true,'k--',label='Verdadera')
    ax[1,0].set(xticks=range(len(initial)),xticklabels=par.ids,xlabel='Región',ylabel='S/m',title='Conductividades por región')
    ax[1,0].legend(fontsize=8)
    ax[1,1].bar(['Inicial','LS'],[before,after])
    ax[1,1].set(ylabel='Residuo relativo [%]',title='Ajuste de datos (sin iteraciones)')
    finish(fig,'etapa5_'+suffix,args.no_show)

if __name__ == '__main__':
    main()
