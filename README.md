# Math & Data Science Engine Pro (v2.2)

**Python + Rust (PyO3) High-Performance Computational Standard**

> [Versión en Español](#versión-en-español) | [English Version](#english-version)

![Arquitectura Integral - Math & Data Science Engine Pro v2.2](./assets/Diagrama_Math_Data_Science_Engine_Pro_v2.2.jpg)

---

## Versión en Español

### Descripción General

**Math & Data Science Engine Pro (v2.2)** es una skill de ingeniería diseñada para estandarizar la resolución matemática, la auditoría y saneamiento de datos, el cálculo computacional reproducible y la aceleración nativa mediante **Rust (`Cargo` + `PyO3`)**.

En esencia, establece un flujo determinista que conecta el rigor analítico con estándares de calidad en producción (`pytest` y `cargo test`), evitando errores silenciosos, fugas de datos (*data leakage*) y cuellos de botella en memoria.

### Principios de Ingeniería

1. **Determinismo y Reproducibilidad:** Semillas aleatorias explícitas (`np.random.default_rng(42)` en Python; `StdRng::seed_from_u64(42)` en Rust) y transformaciones idempotentes.
2. **Validación Defensiva (*Fail-Fast*):** Auditoría previa de esquemas, tipos (`dtypes`), nulos, infinitos (`±inf`) y restricciones de dominio. En Rust, manejo explícito con `Option<T>` y `Result<T, PyErr>` (sin `.unwrap()` en fronteras FFI).
3. **Separación Simbólica vs. Numérica:** Exactitud algebraica mediante `SymPy` antes de convertir a punto flotante (`float64` / `f64`).
4. **Vectorización y Aceleración Nativa:** Operaciones vectorizadas en `NumPy`/`Pandas` y delegación de cómputo intensivo a **Rust + PyO3** con lectura *zero-copy* (`PyReadonlyArray`) y liberación del GIL (`py.allow_threads`).
5. **Verificación Automatizada de Invariantes:** Cobertura de contratos de datos y propiedades matemáticas (ortogonalidad, acotamiento, convergencia) mediante `pytest` y `cargo test`.

### Arquitectura de Ejecución (4 Fases)

| Fase | Enfoque | Entregables y Controles Clave |
| :--- | :--- | :--- |
| **1. Clasificación e Ingesta** | Perfilado inicial y diagnóstico | Identificación de dominio (Analítico / Data Science / Rust FFI), esquema, cardinalidad, colinealidad (`VIF`) y outliers robustos (`MAD`/`IQR`). |
| **2. Saneamiento y Contratos** | Calidad de datos y *Zero-Leakage* | Imputación fundamentada, encapsulamiento en `sklearn.pipeline.Pipeline` + `ColumnTransformer`, y validación de restricciones de dominio matemático. |
| **3. Motor de Resolución** | Cálculo exacto, estable y nativo | Rama simbólica (`SymPy`), álgebra lineal estable (`SVD`, `QR`, `lstsq`), optimización (`KKT`, `L-BFGS-B`), inferencia estadística y kernels nativos en Rust (`PyO3`). |
| **4. Verificación y Testing** | Doble comprobación y QA | Contraste analítico vs. numérico, suite automatizada (`pytest` / `cargo test`) y reporte explícito de delta de registros (`iniciales -> finales`). |

### Estructura del Repositorio

```text
math-data-science-engine-pro/
├── README.md
├── SKILL.md                                 # Especificación principal, reglas y flujo de ejecución
├── assets/
│   └── Diagrama_Math_Data_Science_Engine_Pro_v2.2.jpg
└── references/
    ├── data-science-math-stack.md           # Contratos de datos, plantillas Python y suite pytest
    └── rust-pyo3-stack.md                   # Equivalencias Python-Rust, reglas de memoria y plantilla FFI
```

### Stack Tecnológico

* **Python Científico y QA:** `NumPy`, `SciPy`, `SymPy`, `Pandas`, `Scikit-Learn`, `Statsmodels`, `Pytest`.
* **Extensión Nativa (Rust):** `Cargo`, `PyO3`, `rust-numpy`, `ndarray`, `rayon`, `Maturin`.

### Uso e Integración

Copia la carpeta `math-data-science-engine-pro/` en el directorio de skills de tu agente o entorno de desarrollo local (como Claude Code, Cursor o flujos compatibles con `SKILL.md`). El archivo `SKILL.md` actúa como punto de entrada ligero y referencia bajo demanda los archivos de `references/`.

---

## English Version

### Overview

**Math & Data Science Engine Pro (v2.2)** is an engineering skill built to standardize mathematical problem-solving, data auditing and cleaning, reproducible computational pipelines, and native performance extensions in **Rust (`Cargo` + `PyO3`)**.

It enforces a deterministic workflow that bridges analytical rigor with production QA standards (`pytest` and `cargo test`), preventing silent data mutations, data leakage, and memory bottlenecks.

### Engineering Principles

1. **Determinism & Reproducibility:** Explicit random seeds (`np.random.default_rng(42)` in Python; `StdRng::seed_from_u64(42)` in Rust) and idempotent transformations.
2. **Defensive Validation (Fail-Fast):** Upfront schema, `dtype`, null/infinity (`±inf`), and mathematical domain checks. Explicit `Option<T>` and `Result<T, PyErr>` handling in Rust with zero `.unwrap()` calls across FFI boundaries.
3. **Symbolic vs. Numeric Separation:** Preserves exact algebraic forms using `SymPy` prior to `float64`/`f64` numerical evaluation.
4. **Strict Vectorization & Native Acceleration:** Vectorized `NumPy`/`Pandas` operations combined with **Rust + PyO3** kernels leveraging zero-copy `PyReadonlyArray` views and GIL release (`py.allow_threads`).
5. **Automated Invariant Verification:** Schema contract tests and mathematical invariant checks (orthogonality, boundedness, convergence) via `pytest` and `cargo test`.

### 4-Phase Execution Workflow

| Phase | Focus | Key Controls & Deliverables |
| :--- | :--- | :--- |
| **1. Classification & Ingestion** | Domain routing & profiling | Domain classification (Analytical / Data Science / Rust FFI), schema audit, cardinality, multicollinearity (`VIF`), and robust outlier detection (`MAD`/`IQR`). |
| **2. Cleaning & Data Contracts** | Data quality & Zero-Leakage | Statistically grounded imputation, `sklearn.pipeline.Pipeline` + `ColumnTransformer` encapsulation, and explicit domain constraints. |
| **3. Advanced Resolution Engine** | Exact, stable & native compute | Symbolic computation (`SymPy`), numerically stable linear algebra (`SVD`, `QR`, `lstsq`), optimization (`KKT`, `L-BFGS-B`), statistical inference, and Rust/PyO3 native kernels. |
| **4. Verification & Testing** | Cross-validation & QA | Analytical vs. numerical sanity checks, automated test suites (`pytest` / `cargo test`), and explicit record-delta reporting. |

### Tech Stack

* **Python Data & QA Stack:** `NumPy`, `SciPy`, `SymPy`, `Pandas`, `Scikit-Learn`, `Statsmodels`, `Pytest`.
* **Native Rust Stack:** `Cargo`, `PyO3`, `rust-numpy`, `ndarray`, `rayon`, `Maturin`.

---

**Autor / Author:** Miguel Ángel Alvarado Cabrera — AI-Business Analyst
