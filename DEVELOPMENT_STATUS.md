# DEVELOPMENT_STATUS

## Etapas
| Etapa | Estado |
|---|---|
| 0 Arquitectura | Cerrada |
| 1A Infraestructura | **Cerrada** |
| 1B Geometría y materiales | **Cerrada** |
| 1C Protocolos | Pendiente |
| 2 Forward GAP | Pendiente |
| 3 Benchmarks Seo-Woo | Pendiente |
| 4 Parametrización/Jacobiano | Pendiente |
| 5 Inversos/regularización | Pendiente |
| 6 EITDataset/IO | Pendiente |
| 7 Experimentos/datasets | Pendiente |
| 8 Validación integrada/docs | Pendiente |

## Bloque 1A — Estado de pruebas


**Resultados confirmados:**
- `python -m pytest -q` → `3 passed`.
- `python -m ruff check src tests` → positivo.

## Bloque 1B — Estado de pruebas

- `python -m pytest -q` → `3 passed`.
- `python -m ruff check src tests` → positivo.

## Compatibilidad de Python
- Módulos de datos: Python 3.9–3.12.
- FEniCS Legacy 2019.1.0 vía conda-forge: **Python 3.9** (última versión con build oficial).
- Anotaciones de tipo: se usa `from __future__ import annotations` para PEP 585 en 3.9.

## Correcciones pendientes para etapa 6 (EITDataset)
1. **Conductividad de referencia experimental:** `reference_conductivity` debe admitirse para datasets experimentales (phantom), no solo sintéticos.

## Riesgos abiertos
- FEniCS Legacy 2019.1.0 + gauge volumétrico con multiplicador de Lagrange: verificar en etapa 2.
- HDF5: subconjunto de Possner et al. sin especificación completa (etapa 6).
