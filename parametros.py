"""Configuración editable. Los argumentos CLI tienen prioridad en cada ejecución."""
from dataclasses import replace
import math
from eit_lib import (GeometrySpec, RegionSpec, MaterialSpec,
                     uniform_electrodes, ProtocolBuilder)
from eit_lib.seo_woo import seo_woo_model

CASO = 'heterogeneo'  # homogeneo, heterogeneo, rectangulo, elipse, funcion, seo
N_ELECTRODOS = 8
LONGITUD_M = 0.015
MALLA_M = 0.003
ESPESOR_M = 0.05
CORRIENTE_A = 0.001
PROTOCOLO = 'adjacent'  # adjacent, opposite, spacing
SKIP_ACTIVE = True
SEPARACION_INYECCION = 2
SEPARACION_MEDICION = 1
RADIO_M = 0.10
ANCHO_M = 0.20
ALTO_M = 0.12
SEMIEJES_M = (0.10, 0.07)
CENTRO_INCLUSION = (0.035, 0.0)
RADIO_INCLUSION_M = 0.025
SIGMA_FONDO = 1.0
SIGMA_INCLUSION = 3.0

# Lista editable: ID, forma, centro, tamaño, conductividad, rotación en grados.
# Círculo/elipse: semiejes; rectángulo: ancho y alto completos.
INCLUSIONES = [
    (1, 'circle', CENTRO_INCLUSION, (RADIO_INCLUSION_M, RADIO_INCLUSION_M), SIGMA_INCLUSION, 0.),
    # (2, 'ellipse', (-0.04,-0.025), (0.025,0.012), 0.2, 30.),
    # (3, 'rectangle', (0.,0.04), (0.025,0.018), 2., 15.),
]

# Campo espacial para CASO='funcion'. Solo simulación directa, no inverso regional.
# Debe devolver S/m, positivo y finito. x, y en metros.
TIPO_FUNCION = 'gaussiana'  # gaussiana, lineal, sinusoidal, personalizada

def sigma_personalizada(x, y):
    return 1.0 + 0.4*math.cos(30*x)*math.cos(30*y)


def sigma_espacial(x, y):
    if TIPO_FUNCION == 'gaussiana':
        return SIGMA_FONDO + (SIGMA_INCLUSION-SIGMA_FONDO)*math.exp(-((x-CENTRO_INCLUSION[0])**2+(y-CENTRO_INCLUSION[1])**2)/RADIO_INCLUSION_M**2)
    if TIPO_FUNCION == 'lineal':
        return SIGMA_FONDO*(1.0 + 0.5*x/RADIO_M)
    if TIPO_FUNCION == 'sinusoidal':
        return SIGMA_FONDO*(1.0 + 0.5*math.sin(2*math.pi*x/RADIO_M))
    if TIPO_FUNCION == 'personalizada':
        return sigma_personalizada(x,y)
    raise ValueError('TIPO_FUNCION desconocido')

ESTIMULO_GRAFICO = 0
PASO_JACOBIANO = 1e-4
SIGMA_INICIAL = 1.0
RUIDO_RELATIVO = 0.0
SEMILLA_RUIDO = 42
SEO_SIGMA = (1.2, 0.8, 1.0, 0.7)
SEO_SUBDIVISIONES = 40
SEO_LONGITUD = 0.4
CASOS = ('homogeneo','heterogeneo','rectangulo','elipse','funcion','seo')


def crear_modelo(caso=CASO, *, electrodos=None, malla=None, longitud=None, protocolo=None):
    if caso not in CASOS:
        raise ValueError('Caso desconocido')
    if caso == 'seo':
        if electrodos is not None and electrodos != 4:
            raise ValueError('Seo-Woo requiere cuatro electrodos')
        if protocolo is not None:
            raise ValueError('Seo-Woo tiene protocolo fijo de tres estímulos y nueve medidas')
        n = SEO_SUBDIVISIONES if malla is None else max(4, 2*math.ceil(1/malla))
        return seo_woo_model(SEO_SIGMA, n, SEO_LONGITUD if longitud is None else longitud)
    n = N_ELECTRODOS if electrodos is None else electrodos
    h = MALLA_M if malla is None else malla
    l = LONGITUD_M if longitud is None else longitud
    protocol_kind = PROTOCOLO if protocolo is None else protocolo
    regiones = () if caso in ('homogeneo','funcion') else tuple(
        RegionSpec(i,kind,center,size,angle) for i,kind,center,size,sigma,angle in INCLUSIONES)
    tipo, dims = {'rectangulo':('rectangle',(ANCHO_M, ALTO_M)),
                  'elipse':('ellipse',SEMIEJES_M)}.get(caso,('circle',(RADIO_M,)))
    geometria = GeometrySpec(tipo, dims, h, ESPESOR_M, regiones)
    if caso == 'funcion':
        material = MaterialSpec('function', sigma_espacial)
    elif regiones:
        material = MaterialSpec('by_region', {0:SIGMA_FONDO, **{i:s for i,_,_,_,s,_ in INCLUSIONES}})
    else:
        material = MaterialSpec('homogeneous', SIGMA_FONDO)
    e = uniform_electrodes(geometria,n,l)
    if protocol_kind == 'adjacent':
        p = ProtocolBuilder.adjacent(n,CORRIENTE_A,e.ids,SKIP_ACTIVE)
    elif protocol_kind == 'opposite':
        p = ProtocolBuilder.opposite(n,CORRIENTE_A,e.ids,SKIP_ACTIVE)
    elif protocol_kind == 'spacing':
        p = ProtocolBuilder.spacing(n,SEPARACION_INYECCION,SEPARACION_MEDICION,CORRIENTE_A,e.ids,SKIP_ACTIVE)
    else:
        raise ValueError('Protocolo desconocido')
    p.check_compatible(e)
    return geometria,material,e,p
