# DEVELOPMENT_STATUS

## Etapas
| Etapa | Estado |
|---|---|
| 0 Auditoría/arquitectura | Cerrada |
| 1A Infraestructura | **Cerrada** (3 tests pytest; ruff OK) |
| 1B Geometría y materiales | En curso |
| 1C Protocolos | Pendiente |
| 2 Forward GAP | Pendiente |
| 3 Benchmarks Seo-Woo | Pendiente |
| 4 Parametrización/Jacobiano | Pendiente |
| 5 Inversos/regularización | Pendiente |
| 6 EITDataset/IO | Pendiente |
| 7 Experimentos/datasets | Pendiente |
| 8 Validación integrada/docs | Pendiente |

## Bloque 1A — Estado de pruebas

| Prueba | Diseñada | Ejecutada | Aprobada |
|---|---|---|---|
| `test_basic_import::test_package_imports` | Sí | Sí | Sí |
| `test_basic_import::test_version_is_string` | Sí | Sí | Sí |
| `test_import_without_fenics::test_import_without_fenics` | Sí | Sí | Sí |
| `ruff check src tests` | — | Sí | Sí (confirmado por el usuario) |

**Resultados confirmados por el usuario:**
- `python -m pytest -q` → `3 passed`.
- `python -m ruff check src tests` → positivo.

**No confirmados por el usuario (no se declaran aprobados):**
- `ruff format --check src tests`.
- `pre-commit run --all-files`.

## Bloque 1B — Estado de pruebas

| Prueba | Diseñada | Ejecutada | Aprobada |
|---|---|---|---|
| (por definir tras entrega) | Pendiente | Pendiente | Pendiente |

El bloque 1B no se declara cerrado hasta que el usuario reporte el resultado de `pytest -q`.

## Compatibilidad de Python
- Módulos de datos: Python 3.9–3.12.
- FEniCS Legacy 2019.1.0 vía conda-forge: **Python 3.9** (última versión con build oficial).
- Anotaciones de tipo: se usa `from __future__ import annotations` para PEP 585 en 3.9.

## Correcciones pendientes para etapa 6 (EITDataset)
1. **Naturaleza vs procedencia:** separar `nature` (qué es) de `provenance` (de dónde viene). `imported` es procedencia, no naturaleza.
2. **Conductividad de referencia experimental:** `reference_conductivity` debe admitirse para datasets experimentales (phantom), no solo sintéticos.
3. **Inmutabilidad efectiva:** `read_only: bool = True` no impone restricciones; implementar `__setattr__` que lance excepción.

## Riesgos abiertos
- FEniCS Legacy 2019.1.0 + gauge volumétrico con multiplicador de Lagrange: verificar en etapa 2.
- Orden de convergencia: la solución lineal no permite estimarlo; usar solución no polinómica o de referencia en etapa 2.
- Interpolación entre mallas no conformes: etapa 5.
- HDF5: subconjunto de Possner et al. sin especificación completa (etapa 6).
