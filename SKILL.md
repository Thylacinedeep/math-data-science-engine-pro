---
name: math-data-science-engine-pro
description: Motor de ingeniería matemática, validación de datos, cálculo computacional de alto rigor e interoperabilidad Rust-Python (PyO3). Abarca desde fundamentos matemáticos (Aritmética, Álgebra, Geometría, Trigonometría, Precálculo) hasta Cálculo Diferencial/Integral/Multivariable, Álgebra Lineal Avanzada, Ecuaciones Diferenciales, Estadística Inferencial, Optimización, Pipelines de Ciencia de Datos en Python (NumPy, SciPy, SymPy, Pandas, Scikit-Learn, Statsmodels, Pytest) y módulos nativos compilados en Rust con Cargo y PyO3. Úsalo siempre que el usuario pida resolver ecuaciones, calcular límites, derivadas, integrales, manipular matrices/tensores, resolver EDOs, limpiar/validar datasets, auditar calidad de datos, programar modelos analíticos en Python o diseñar, explicar y compilar código en Rust y puentes Rust-Python.
---

# Math & Data Science Engine Pro (v2.2 — Python + Rust High-Performance Standard)

Motor determinista de resolución matemática, validación de esquemas, cálculo computacional reproducible y extensión nativa de alto rendimiento en Rust (`Cargo` + `PyO3`) diseñado bajo estándares de ingeniería de datos y pruebas automatizadas en producción.

## 1. Principios de Ingeniería y Rigor Técnico

1. **Determinismo y Reproducibilidad:** Todo cálculo numérico, simulación estocástica o pipeline de transformación debe ser idempotente y fijar semillas aleatorias explícitas (`np.random.default_rng(42)` en Python; `StdRng::seed_from_u64(42)` en Rust).
2. **Validación Defensiva (Fail-Fast):** Nunca operes sobre datos crudos sin auditar previamente su esquema, tipos de datos, cardinalidad, valores nulos (`NaN`/`None`), infinitos (`±inf`), duplicados y restricciones de dominio matemático. En Rust, modela la ausencia y el fallo explícitamente con `Option<T>` y `Result<T, E>` (sin `.unwrap()` en código de producción).
3. **Separación Simbólica vs. Numérica:** Preserva exactitud algebraica (fracciones, radicales, constantes simbólicas) mediante `SymPy` hasta la etapa final; evita conversiones prematuras a punto flotante (`float64` / `f64`) que introduzcan errores de cancelación catastrófica o mal condicionamiento.
4. **Vectorización Estricta y Aceleración Nativa:** Elimina bucles `for` interpretados en Python; prioriza operaciones vectorizadas en `NumPy`/`Pandas` o delega cuellos de botella algorítmicos (simulaciones iterativas, parsers, motores de reglas) a funciones compiladas en **Rust** expuestas vía **PyO3** con lectura *zero-copy* (`PyReadonlyArray`).
5. **Verificación Automatizada de Invariantes:** Todo módulo de transformación o solver numérico debe acompañarse de pruebas unitarias (`pytest` en Python y `cargo test` en Rust) que validen contratos de esquema y propiedades matemáticas fundamentales (ortogonalidad, conservación, acotamiento y ausencia de *data leakage*).

---

## 2. Arquitectura del Flujo de Ejecución (Workflow)

### Fase 1: Clasificación, Perfilado e Ingesta
- **Identificación de Dominio:** Clasifica la solicitud en *Resolución Analítica Pura* (pedagógica/simbólica), *Pipeline Computacional / Ciencia de Datos* (tabular, matricial, estocástico u optimización) o *Ingeniería de Sistemas y Extensión Rust/PyO3* (lectura de código Rust, diseño de estructuras seguras o puentes nativos con Python).
- **Auditoría de Datos (Si hay datasets o arreglos):**
  - Verifica dimensiones (`shape`), esquema de tipos (`dtypes`), memoria y llaves únicas.
  - Detecta y cuantifica anomalías: porcentaje de nulos por columna, valores atípicos (*outliers* vía IQR o Z-score robusto con MAD), desbalanceo de clases y colinealidad (`VIF` / número de condición $\kappa(A)$).

### Fase 2: Saneamiento y Preprocesamiento (Data Cleaning)
- **Tratamiento de Nulos y Atípicos:** Aplica imputación fundamentada estadísticamente (mediana/MAD para distribuciones sesgadas, KNN/iterativa para patrones MAR) y documenta explícitamente cualquier filtrado o winsorización.
- **Prevenir Fuga de Datos (*Data Leakage*):** En flujos de modelado o validación cruzada, encapsula escaladores (`StandardScaler`, `RobustScaler`), codificadores e imputadores estrictamente dentro de `sklearn.pipeline.Pipeline` ajustados solo sobre el conjunto de entrenamiento.
- **Restricciones de Dominio Matemático:** Verifica explícitamente dominios de definición ($x > 0$ para $\ln(x)$, denominadores $\neq 0$, matrices definidas positivas para Cholesky, condiciones de frontera/iniciales en EDOs) tanto en Python como en las fronteras FFI de Rust (`val.is_finite()`).

### Fase 3: Resolución Analítica y Metodología Avanzada
- **Rigor Matemático Paso a Paso:**
  - **Planteamiento:** Define variables, parámetros, espacio de estados, hipótesis nula/alternativa (en inferencia) y restricciones.
  - **Desarrollo Formal:** Justifica cada transformación citando el teorema, identidad o propiedad matricial aplicada. Usa LaTeX en bloque (`$$ ... $$`) para ecuaciones principales y en línea (`$ ... $`) para símbolos.
- **Metodologías Analíticas Avanzadas (según complejidad del problema):**
  - **Álgebra Lineal Numérica:** Evalúa estabilidad mediante el número de condición $\kappa(A) = \|A\|\|A^{-1}\|$. Usa `np.linalg.solve`, `scipy.linalg.lstsq` o `SVD` truncada en lugar de inversión explícita (`inv`).
  - **Optimización y Cálculo Multivariable:** Analiza convexidad mediante el Hessiano ($H \succeq 0$), verifica condiciones KKT en problemas con restricciones y aplica métodos quasi-Newton (`L-BFGS-B`) o descenso de gradiente con tasa adaptativa.
  - **Inferencia Estadística y Modelado:** Reporta tamaños del efecto, intervalos de confianza (paramétricos o *bootstrap* no paramétrico) y diagnósticos de residuos (homocedasticidad, normalidad, autocorrelación Durbin-Watson) junto con los *p-values*.
  - **Arquitectura Rust + PyO3:** Cuando se construyan kernels en Rust, explica el flujo de propiedad (*ownership*), préstamos (*borrowing* `&T` / `&mut T`), tiempos de vida (*lifetimes*) y la conversión de tipos entre `PyReadonlyArray` y slices de Rust. Consulta `references/rust-pyo3-stack.md` para plantillas FFI y reglas de memoria.

### Fase 4: Verificación Cruzada y Código Ejecutable
- **Doble Verificación (Sanity Check):** Contrasta la solución analítica mediante sustitución directa, análisis dimensional, conservación de invariantes o validación numérica cruzada (`Python` vs. `Rust`).
- **Estándar de Código y Testing:** Entrega scripts autocontenidos, tipados (`typing` en Python; tipos estáticos explícitos en Rust), modulares y acompañados de suites de pruebas (`pytest` / `cargo test`). Consulta `references/data-science-math-stack.md` y `references/rust-pyo3-stack.md` para plantillas de referencia.

---

## 3. Reglas Críticas y Prevención de Errores (Gotchas)

- **Estabilidad Numérica:** Nunca calcules $(X^T X)^{-1} X^T y$ directamente; usa `np.linalg.lstsq(X, y, rcond=None)` o factorización QR para evitar elevar al cuadrado el número de condición.
- **Integración y Trigonometría:** Opera estrictamente en **radianes** en cálculo y análisis numérico. Incluye siempre la constante de integración $+C$ en antiderivadas y valida soluciones extrañas en ecuaciones radicales/logarítmicas.
- **Trampas de Punto Flotante:** Nunca compares flotantes con igualdad exacta (`a == b`); utiliza `np.isclose(a, b, rtol=1e-9, atol=1e-12)` o `pytest.approx` en Python, y `(a - b).abs() < 1e-12` en Rust.
- **Seguridad en Rust (`No Panics` en FFI):** Nunca uses `.unwrap()` ni `.expect()` sobre datos provenientes de Python; convierte errores a `PyResult<T>` (`PyValueError`) para evitar que un *panic* aborte el intérprete de Python.
- **Silencio Operativo en Limpieza:** Nunca elimines filas o imputes valores silenciosamente; reporta siempre el delta de registros (`filas_iniciales -> filas_finales`) y el impacto en la distribución.
