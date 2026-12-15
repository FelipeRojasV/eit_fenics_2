"""Etapa 4: Jacobiano regional por diferencias finitas y diagnóstico SVD."""
import numpy as np
import matplotlib.pyplot as plt
from eit_lib import RegionParameters
from eit_lib.backends.fenics_legacy import build_context, RegionalForwardModel
from eit_lib.sensitivity import jacobian_diagnostics
from parametros import PASO_JACOBIANO
from demo_comun import parser_demo, model_from_args, finish, positive_float, add_solver_option


def main():
    parser = parser_demo(__doc__)
    parser.add_argument('--paso', type=positive_float, default=PASO_JACOBIANO)
    add_solver_option(parser)
    args = parser.parse_args()
    if not 0 < args.paso < 1:
        parser.error('paso relativo entre 0 y 1 (excluidos)')
    g,m,e,p = model_from_args(args)
    if m.kind == 'function':
        parser.error('Caso funcion solo admite simulación directa')
    c = build_context(g,m,e)
    par = RegionParameters.from_context(c)
    sigma = par.values_from(m)
    model = RegionalForwardModel(c,p,par,solver_method=args.solver)
    J = model.jacobian(sigma,args.paso)
    s,rank,cond = jacobian_diagnostics(J)
    print('Solver directo:', args.solver)
    print('Etapa 4 | Diferencias finitas | regiones:',par.ids,'| sigma [S/m]:',sigma)
    print('Paso relativo:',args.paso)
    print('J [V/(S/m)]',J.shape,':\n',J)
    print('Valores singulares:',s,'| rango:',rank,'| condición:',cond)
    fig,ax = plt.subplots(1,2,figsize=(10,4.5),constrained_layout=True)
    vmax=max(np.max(abs(J)),1e-20)
    im=ax[0].imshow(J,aspect='auto',cmap='coolwarm',vmin=-vmax,vmax=vmax)
    ax[0].set(xticks=np.arange(len(sigma)),xticklabels=par.ids,xlabel='Región',ylabel='Medición',title='Jacobiano: diferencias finitas')
    fig.colorbar(im,ax=ax[0],label='V/(S/m)')
    ax[1].semilogy(np.arange(1,len(s)+1),np.maximum(s,1e-30),'o-')
    ax[1].set(xlabel='Índice',ylabel='Valor singular',title='Espectro del Jacobiano (diagnóstico)')
    finish(fig,'etapa4_'+args.caso,args.no_show)

if __name__ == '__main__':
    main()
