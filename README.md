# eit-lib

Biblioteca modular en Python para diseño, ejecución y evaluación de
experimentos de Tomografía de Impedancia Eléctrica (EIT) 2D sobre FEniCS
Legacy (DOLFIN 2019.1.0).

**Estado:** etapa 1A en desarrollo (infraestructura). No hay solver FEM
todavía.

**Autoría:** pendiente de autorización institucional.
**Licencia:** BSD-3-Clause (propuesta provisional; no concedida).

## Compatibilidad de Python

- Módulos de datos (geometría, materiales, protocolos, datasets): Python 3.9–3.12.
- Pipeline completo con FEniCS Legacy 2019.1.0: **Python 3.9**
  (última versión con build oficial en conda-forge para `fenics=2019.1.0`).

## Instalación

```bash
# Solo el paquete (módulos de datos)
pip install -e .

# Con herramientas de desarrollo
pip install -e ".[dev]"
