# EIT FEniCS Legacy 3.0.2 — edición didáctica reducida

Derivada de la versión 3.0.1, con el ensamblaje explícito de LU recuperado de 0.3.0. Conserva las etapas 1, 2A, 2B, 4 y 5. No incluye la etapa 3 de benchmarks, Jacobiano adjunto, TSVD, Tikhonov ni Gauss–Newton iterativo. La configuración Seo–Woo y su tabla publicada se conservan como caso de entrada, no como validación exacta.

## Instalación y ejecución

Linux, Python 3.9/3.10, FEniCS Legacy/DOLFIN 2019.1.0 y mshr. No es FEniCSx. Se requiere ejecución serial. Con un entorno Conda existente:

```bash
conda activate eit-fenics
python -m pip install -e . --no-deps --no-build-isolation
python -c 'import eit_lib, dolfin, mshr; print(eit_lib.__version__, dolfin.__version__, eit_lib.__file__)'
```

Si no tienes entorno, crea uno con `conda env create -f environment.yml` y actívalo con `conda activate eit-demo`.

Desde la carpeta `eit_demo`:

```bash
python demo_etapa1.py
python demo_etapa2a.py
python demo_etapa2b.py
python demo_etapa4.py
python demo_etapa5.py
```

Cada demo funciona independientemente; no necesita archivos generados por las anteriores. Las imágenes quedan en `resultados/`. Usa `--no-show` para no abrir ventanas. En 2A, 2B y 5, `--exportar` genera archivos PVD/VTU. `--help` muestra las opciones. No se requiere suite de tests para ejecutar las demos.

## Procedimientos numéricos conservados

| Etapa | Implementación conservada | Alternativas retiradas |
|---|---|---|
| 1 | Especificación independiente de DOLFIN | Se conservan configuraciones de geometría y protocolo |
| 2A | Malla nativa, marcas por punto medio, CG1/DG0, interpolación nativa | MeshEditor, asignación explícita DOF, refinamiento uniform/local y adapt |
| 2B | GAP con referencia de media cero: `assemble` + `LUSolver` (predeterminado) o `dolfin.solve` con LU | Solvers iterativos FEM y solver histórico a tierra |
| 4 | Diferencias finitas centrales | Adjunto |
| 5 | Mínimos cuadrados linealizados en log-conductividad, un paso | TSVD, Tikhonov y Gauss–Newton iterativo |

### Etapas 1 y 2A

`geometry`, `materials`, `electrodes`, `protocols`: especifican el dominio, las regiones, las conductividades, las corrientes y las mediciones. No resuelven una EDP. `mesh.py` usa RectangleMesh para rectángulos y mshr para discos/elipses; son generadores para geometrías diferentes, no opciones competidoras para un mismo caso. `markers.py` asigna celdas a regiones por sus centroides y facetas exteriores a electrodos por sus puntos medios. `spaces.py` crea CG1 (potencial), DG0 (conductividad) y CG1×R (potencial y multiplicador escalar). `conductivity.py` utiliza `df.interpolate` con Constant o UserExpression. `context.py` reúne estos objetos. Se conserva la misma malla para toda evaluación del directo durante la inversión.

### Etapa 2B

Para espesor t, conductividad sigma positiva y corrientes balanceadas, se busca u de media cero. La forma débil es

    t ∫_Ω sigma grad(u)·grad(v) dA + lambda/area ∫_Ω v dA
        + mu/area ∫_Ω u dA = Σ_e (I_e/L_e) ∫_E_e v ds.

L_e es la longitud efectiva del electrodo sobre la malla. Las zonas no marcadas como electrodos son aislantes. GAP impone flujo uniforme y obtiene el voltaje promedio; no es CEM y no modela impedancia de contacto. Se ofrecen dos interfaces para resolver el mismo sistema algebraico mediante LU:

- `--solver lu` (predeterminado): se ensambla `A = df.assemble(a)` una vez por conductividad fija y se crea `df.LUSolver(A)`. También se ensamblan los vectores de carga unitarios de cada electrodo. Por linealidad se construye `b = sum_e I_e b_e` y se llama a `solver.solve(w.vector(), b)` para cada estímulo. Se reutiliza la matriz y la instancia del solver; el aprovechamiento de la factorización depende del backend LU.
- `--solver variacional`: usa `df.solve(a == L, w, solver_parameters={"linear_solver": "lu"})` por estímulo, como en 3.0.1. Las corrientes son coeficientes `Constant` actualizados mediante `assign`.

Una instancia GAPSolver presupone que no se modifica su conductividad ni el contexto mientras se reutiliza. En diferencias finitas y mínimos cuadrados se crea una nueva instancia por cada nueva conductividad. Ambas interfaces están disponibles en 2B, 4 y 5; no son dos modelos físicos distintos. La opción `--comparar-solvers` (alias `--variacional`) de 2B evalúa ambas interfaces para todo el protocolo e imprime sus discrepancias relativas. No cambia el método de reconstrucción.

```bash
python demo_etapa2b.py --solver lu --no-show
python demo_etapa2b.py --solver variacional --no-show
python demo_etapa2b.py --comparar-solvers --no-show
python demo_etapa4.py --solver lu --no-show
python demo_etapa5.py --solver lu --no-show
```

 No se usa CG para el sistema mixto indefinido. `measurements.py` aplica las matrices de medición a los potenciales medios. Se imprimen reciprocidad, media de u y balance energético como diagnósticos.

### Etapa 4

Para cada región r se perturba su conductividad con h = PASO_JACOBIANO * sigma_r y se resuelve dos veces el problema directo:

    J[:,r] = (F(sigma + h e_r) - F(sigma - h e_r))/(2 h).

Si la perturbación negativa alcanza el límite sigma_min, se recorta y se usa la separación real de los dos puntos (diferencia no simétrica en el límite). La malla, electrodos y protocolo permanecen fijos. Para P regiones hay 2P evaluaciones del modelo directo, cada una con todos los estímulos. La SVD se usa exclusivamente para diagnosticar rango y condicionamiento; no hay reconstrucción TSVD.

### Etapa 5

Con sigma0 inicial, se calcula F0 y J respecto de sigma. Para garantizar positividad se usa p = log(sigma) (valores numéricos en S/m). Por la regla de la cadena Jp = J diag(sigma0). Se realiza un único ajuste:

    delta_p = numpy.linalg.lstsq(Jp, y - F0, rcond=None)[0]
    sigma_est = exp(log(sigma0) + delta_p)

La estimación se limita a [sigma_min, 1e6] S/m para evitar conductividades inadmisibles/desbordamiento. Esto no es regularización Tikhonov ni una solución iterativa ni un ajuste de mínimos cuadrados con restricciones exactas. Se informa si se aplicó el límite o si aumentó el residuo. Se evalúa el directo otra vez con la estimación para calcular el residuo real. El método es local: grandes contrastes o ruido pueden producir errores grandes. Un rango insuficiente implica falta de identificabilidad lineal; un rango completo no garantiza estabilidad. Las regiones tienen forma/posición conocida, no se reconstruye su geometría. Los datos sintéticos se generan con la misma malla y parametrización (inverse crime). No se puede afirmar una validación experimental independiente.

## Entradas editables

`parametros.py`: N_ELECTRODOS, LONGITUD_M, MALLA_M, ESPESOR_M, CORRIENTE_A, INCLUSIONES, SIGMA_FONDO, SIGMA_INCLUSION, PASO_JACOBIANO, SIGMA_INICIAL, RUIDO_RELATIVO y SEMILLA_RUIDO. Los casos `homogeneo`, `heterogeneo`, `rectangulo`, `elipse`, `funcion`, `seo` siguen disponibles. `funcion` solo en etapas 1–2B; las etapas 4 y 5 requieren una conductividad por región. Los argumentos CLI prevalecen sobre los parámetros correspondientes.

```bash
python demo_etapa2b.py --caso homogeneo
python demo_etapa2b.py --caso funcion
python demo_etapa2b.py --caso elipse
python demo_etapa4.py --caso heterogeneo --paso 0.0001
python demo_etapa5.py --caso heterogeneo --sigma-inicial 1.0 --ruido 0.01
python demo_etapa5.py --electrodos 16 --malla 0.003
python demo_etapa2b.py --caso seo
python demo_etapa5.py --seo-synthetic
python demo_etapa5.py --seo
```

`--seo-synthetic` (o `--caso seo` en etapa 5) recupera las cuatro conductividades de ejemplo. `--seo` utiliza la tabla de Seo y Woo, problema 1.1, con la geometría normalizada adoptada y modelo GAP; no se conocen las conductividades verdaderas y no se debe interpretar su residuo como error respecto de una verdad de referencia. Seo fija cuatro electrodos, tres estímulos, nueve mediciones e intensidad de 1 A normalizada. No se compara con el solver histórico a tierra.

Para una primera demostración de LS, conviene elegir contraste moderado (por ejemplo SIGMA_FONDO=1, SIGMA_INCLUSION=1.2, SIGMA_INICIAL=1). También se mantiene el caso original 1 y 3 S/m, que exhibe el error de una linealización de un paso. Usa 8 electrodos y MALLA_M=0.003 antes de aumentar el tamaño.

## Verificación local de la edición

```bash
set -o pipefail
for etapa in 1 2a 2b 4 5; do
    python -u "demo_etapa${etapa}.py" --no-show || exit 1
done 2>&1 | tee verificacion_302.txt
```

Ejecuta también `python demo_etapa2b.py --comparar-solvers --no-show` y comprueba que las discrepancias relativas sean pequeñas (criterio orientativo: < 1e-6 %). Repite las etapas 4 y 5 con `--solver variacional` para contrastar el Jacobiano y la estimación de LS.

Verifica: etapa 1, 8 estímulos y 40 mediciones; 2A, conductividades 1 y 3 S/m y longitudes efectivas positivas; 2B, reciprocidad y media de potencial próximas a cero, potencia positiva y coincidencia FEM/I·U; 4, Jacobiano 40×2 con rango 2 para el caso original; 5, residuo y error impresos (no se espera exactitud de Gauss–Newton). Para el problema homogéneo, duplicar la corriente duplica los voltajes y duplicar sigma los reduce a la mitad. El Jacobiano por diferencias finitas puede compararse cambiando el paso relativo (1e-3, 1e-4, 1e-5). No se incluye otro algoritmo para hacerlo. Las cifras de la 0.3.0/0.2.0 no certifican automáticamente la nueva versión.

## Referencias metodológicas

- Logg, Mardal y Wells (eds.), *Automated Solution of Differential Equations by the Finite Element Method* (2012), cap. 1 (formas variacionales, interpolación, subdominios) y cap. 10 (DOLFIN).
- DOLFIN Legacy 2019.1.0, demo *Poisson equation with pure Neumann boundary conditions*: espacio mixto y restricción de media cero.
- Seo y Woo, problema 1.1 de *Mathematical Modeling in Biomedical Imaging I*: tabla reducida Neumann-to-Dirichlet, cuatro canales.

Estado: sintaxis y núcleo Python comprobados en el entorno de creación; no dispone de DOLFIN/mshr, por lo que las etapas FEM deben ejecutarse localmente. No confundir la ausencia de tests distribuidos con validación científica completa.
