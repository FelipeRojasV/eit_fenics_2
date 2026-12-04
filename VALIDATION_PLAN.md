## Solución analítica verificadora (etapa 2)

**Dominio:** rectángulo `[0,L] × [0,H]`, `σ` homogéneo, espesor `t`.
**Electrodos:** dos que cubren íntegramente los lados `x=0` y `x=L`.
**Solución:** `u(x,y) = a·(x − L/2)` (lineal, armónica, gauge volumétrico
nulo: `∫_Ω u dA = 0`).

**Flujo y corrientes:**
- `∂u/∂n = a` en `x=L`; `−a` en `x=0`; `0` en `y=0,H`.
- GAP: `g = t·σ·∂u/∂n` sobre `∂Ω`.
- `g_L = t·σ·a` en `x=L`; `g_0 = −t·σ·a` en `x=0`.
- `I_L = ∫_{x=L} g_L dy = t·σ·a·H`.
- `I_0 = −t·σ·a·H`.
- Conservación: `I_L + I_0 = 0` ✓.
- Asignación por electrodo: `g_l = I_l / |E_l|` con `|E_L| = H`.
  Consistente: `g_L = (t·σ·a·H)/H = t·σ·a`.

**Verificación (etapa 2):**
- El forward CG1 debe reproducir `u(x,y) = a·(x − L/2)` exactamente
  (salvo error de solver, ya que es lineal y CG1 es exacto para
  polinomios de grado ≤ 1).
- Verifica: GAP, gauge, conservación, asignación `g_l = I_l/|E_l|`,
  signo de corriente, dimensiones con `t`.

**Limitación explícita:** al ser exactamente representable por CG1, el
error de discretización es nulo y **no permite estimar el orden de
convergencia**.

**Convergencia (etapa 2, solución separada):**
- Para estimar orden de convergencia se requiere una solución manufacturada
  no polinómica (p. ej. armónica con contenido frecuencial suficiente) o
  una solución numérica de referencia en malla muy fina.
- Decisión diferida a etapa 2. No se fija ahora.
