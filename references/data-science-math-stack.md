# Referencia Técnica: Stack Matemático, Ingeniería de Datos y Testing (Pytest)

## 1. Arquitectura de Validación y Limpieza de Datos (Data Contracts)

Antes de ejecutar cualquier modelo matemático o estadístico sobre datos tabulares o matriciales, aplica este estándar de saneamiento y auditoría:

| Etapa | Verificación / Acción | Implementación Estándar (`Pandas` / `NumPy`) |
| :--- | :--- | :--- |
| **1. Esquema e Integridad** | Tipos de datos, duplicados exactos y llaves primarias | `df.info()`, `assert df.index.is_unique`, `df.drop_duplicates()` |
| **2. Auditoría de Nulos y Finitud** | Detección de `NaN`, `None`, `np.inf`, `-np.inf` | `df.replace([np.inf, -np.inf], np.nan).isna().mean()` |
| **3. Outliers Robustos** | Detección mediante MAD (*Median Absolute Deviation*) | `z_robusto = 0.6745 * (x - np.median(x)) / mad` |
| **4. Condicionamiento Matricial** | Colinealidad y estabilidad numérica antes de invertir/ajustar | `cond = np.linalg.cond(X)` (alertar si $\kappa(X) > 10^4$) |
| **5. Prevención de Data Leakage** | Encapsulamiento de transformaciones en `Pipeline` | `sklearn.pipeline.Pipeline` + `ColumnTransformer` |

---

## 2. Mapa Curricular y Metodologías Analíticas Avanzadas

### Fundamentos y Análisis Matemático
- **Aritmética, Álgebra y Precálculo:** Jerarquía de operaciones, factorización, sistemas lineales/no lineales, desigualdades con valor absoluto, polinomios, funciones exponenciales/logarítmicas, dominio, rango, composición, inversa y análisis asintótico.
- **Geometría y Trigonometría:** Geometría euclidiana y analítica (cónicas, vectores en $\mathbb{R}^2/\mathbb{R}^3$), círculo unitario, identidades trigonométricas, leyes de senos/cosenos y análisis en radianes.
- **Cálculo Diferencial e Integral:** Límites, continuidad, derivación (cadena, implícita, orden superior), optimización, antiderivadas, técnicas de integración (sustitución, partes, fracciones parciales, trigonométrica), integrales impropias, áreas y volúmenes de revolución.
- **Álgebra Lineal Avanzada:** Espacios vectoriales, independencia lineal, rango/nulidad, transformaciones lineales, eigenvalores/eigenvectores, diagonalización, descomposición en valores singulares (**SVD**), factorización **QR** y **Cholesky**.
- **Cálculo Multivariable y Vectorial:** Derivadas parciales, gradiente ($\nabla f$), Jacobiano ($J$), Hessiano ($H$), condiciones **KKT** y multiplicadores de Lagrange, integrales múltiples (cartesianas, polares, cilíndricas, esféricas), divergencia, rotacional y teoremas de Green, Stokes y Gauss.
- **Ecuaciones Diferenciales (EDOs):** EDOs de primer orden (separables, lineales, exactas, Bernoulli), orden superior, transformada de Laplace, sistemas dinámicos y estabilidad de puntos de equilibrio (análisis de retratos de fase).

### Puente hacia Ciencia de Datos e Ingeniería Analítica

| Dominio Matemático | Metodología Analítica Avanzada | Stack de Producción |
| :--- | :--- | :--- |
| **Cálculo Diferencial / Multivariable** | Descenso de gradiente, diferenciación automática, optimización convexa y restringida (L-BFGS-B, SLSQP) | `sympy`, `scipy.optimize`, `jax` |
| **Cálculo Integral** | Cuadratura adaptativa, cálculo de CDFs, esperanza matemática, métricas AUC-ROC / PR-AUC | `scipy.integrate.quad`, `scipy.integrate.trapezoid` |
| **Álgebra Lineal** | Reducción de dimensionalidad (PCA/TruncatedSVD), mínimos cuadrados regularizados (Ridge/Lasso), sistemas dispersos | `numpy.linalg`, `scipy.linalg`, `scipy.sparse` |
| **Ecuaciones Diferenciales** | Sistemas dinámicos rígidos (*stiff*) y no rígidos, modelos compartimentales, Neural ODEs | `scipy.integrate.solve_ivp` (RK45 / BDF) |
| **Estadística Inferencial y Causal** | Pruebas de hipótesis no paramétricas, *bootstrap* estratificado, intervalos de confianza, GLM y análisis de residuos | `scipy.stats`, `statsmodels`, `scikit-learn` |
| **Calidad y Verificación (QA)** | Pruebas unitarias paramétricas, contratos de esquema, validación de invariantes matemáticos y *zero-leakage* | `pytest`, `numpy.testing`, `pandas.testing` |

---

## 3. Plantillas de Producción Reproducibles (Python)

### A. Auditoría, Limpieza y Pipeline Sin Fuga de Datos (*Zero-Leakage*)
```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


def auditar_y_limpiar_dataframe(
    df: pd.DataFrame, cols_numericas: list[str]
) -> pd.DataFrame:
  """Valida esquema, reemplaza infinitos y reporta métricas de calidad."""
  faltantes = set(cols_numericas) - set(df.columns)
  if faltantes:
    raise ValueError(f"Columnas requeridas ausentes en esquema: {faltantes}")

  df_clean = df.copy()
  n_inicial = len(df_clean)

  # 1. Normalizar infinitos a NaN en columnas numéricas
  df_clean[cols_numericas] = df_clean[cols_numericas].replace(
      [np.inf, -np.inf], np.nan
  )

  # 2. Eliminar duplicados exactos
  df_clean = df_clean.drop_duplicates()
  n_final = len(df_clean)

  if n_final == 0:
    raise ValueError("Error crítico: El DataFrame quedó vacío tras la limpieza.")

  # 3. Reporte de auditoría
  nulos_pct = (df_clean[cols_numericas].isna().mean() * 100).round(2)
  print(
      f"[Auditoría] Registros: {n_inicial} -> {n_final} (Eliminados:"
      f" {n_inicial - n_final})"
  )
  print(f"[Auditoría] % Nulos por variable:\n{nulos_pct.to_dict()}")
  return df_clean


def construir_pipeline_preprocesamiento(
    num_cols: list[str], cat_cols: list[str]
) -> ColumnTransformer:
  """Construye un transformador reproducible inmune a data leakage."""
  num_pipe = Pipeline([
      ("imputer", SimpleImputer(strategy="median")),
      ("scaler", RobustScaler()),  # Robusto ante outliers mediante IQR
  ])
  cat_pipe = Pipeline([
      ("imputer", SimpleImputer(strategy="most_frequent")),
      ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
  ])
  return ColumnTransformer([
      ("num", num_pipe, num_cols),
      ("cat", cat_pipe, cat_cols),
  ])
```

### B. Resolución Simbólica, Estabilidad Matricial y Simulación Dinámica
```python
import numpy as np
import sympy as sp
from scipy import integrate, linalg


def resolver_minimos_cuadrados_estable(
    A: np.ndarray, b: np.ndarray, umbral_cond: float = 1e4
) -> tuple[np.ndarray, float]:
  """Resuelve Ax ≈ b vía SVD con diagnóstico de condicionamiento."""
  cond_num = float(np.linalg.cond(A))
  if cond_num > umbral_cond:
    print(f"[Advertencia] Matriz mal condicionada (kappa = {cond_num:.2e}).")
  x_hat, _, _, _ = linalg.lstsq(A, b)
  return x_hat, cond_num


def simular_crecimiento_logistico(
    r: float = 0.15, K: float = 1000.0, p0: float = 10.0, t_max: float = 50.0
) -> integrate._ivp.ivp.OdeResult:
  """Integra la EDO logística dP/dt = rP(1 - P/K) con tolerancia estricta."""
  if K <= 0 or p0 < 0:
    raise ValueError("Capacidad de carga K > 0 y población inicial p0 >= 0 requeridas.")

  def sistema_logistico(t: float, P: np.ndarray) -> np.ndarray:
    return np.array([r * P[0] * (1.0 - P[0] / K)])

  sol = integrate.solve_ivp(
      fun=sistema_logistico,
      t_span=(0.0, t_max),
      y0=np.array([p0]),
      method="RK45",
      rtol=1e-8,
      atol=1e-10,
  )
  if not sol.success:
    raise RuntimeError(f"Fallo en integrador numérico: {sol.message}")
  return sol
```

---

## 4. Suite de Pruebas Automatizadas con Pytest (`test_pipeline_invariants.py`)

Toda implementación en producción debe validar contratos de datos e invariantes matemáticos mediante `pytest`:

```python
import numpy as np
import pandas as pd
import pytest
import sympy as sp
from scipy import linalg


# --- FIXTURES DETERMINISTAS ---
@pytest.fixture
def dataset_sucio() -> pd.DataFrame:
  return pd.DataFrame({
      "id": [1, 1, 2, 3, 4],
      "monto": [100.0, 100.0, np.inf, -np.inf, 250.0],
      "score": [0.85, 0.85, 0.40, np.nan, 0.92],
      "segmento": ["A", "A", "B", "A", "C"],
  })


# --- 1. VALIDACIÓN DE ESQUEMAS Y CONTRATOS DE DATOS ---
def test_auditoria_elimina_duplicados_e_infinitos(dataset_sucio: pd.DataFrame) -> None:
  df_res = auditar_y_limpiar_dataframe(dataset_sucio, ["monto", "score"])
  assert len(df_res) == 4, "Debe eliminar exactamente 1 fila duplicada."
  assert not np.isinf(df_res[["monto", "score"]].to_numpy()).any(), "No deben persistir infinitos."
  assert df_res["id"].is_unique, "La llave primaria debe ser única tras limpieza."


def test_auditoria_falla_con_esquema_invalido(dataset_sucio: pd.DataFrame) -> None:
  with pytest.raises(ValueError, match="Columnas requeridas ausentes"):
    auditar_y_limpiar_dataframe(dataset_sucio, ["columna_inexistente"])


def test_pipeline_zero_leakage() -> None:
  """Verifica que el escalador ajustado en train no absorba estadísticas de test."""
  train = pd.DataFrame({"x": [10.0, 12.0, 14.0], "cat": ["A", "B", "A"]})
  test = pd.DataFrame({"x": [1000.0, 2000.0], "cat": ["A", "C"]})  # Outliers y categoría nueva

  pipe = construir_pipeline_preprocesamiento(["x"], ["cat"])
  pipe.fit(train)
  train_mediana = pipe.named_transformers_["num"].named_steps_["imputer"].statistics_[0]
  _ = pipe.transform(test)
  post_mediana = pipe.named_transformers_["num"].named_steps_["imputer"].statistics_[0]

  assert train_mediana == pytest.approx(12.0)
  assert train_mediana == post_mediana, "Fuga de datos: el estado interno mutó tras transform()."


# --- 2. VALIDACIÓN DE INVARIANTES MATEMÁTICOS ---
def test_ortogonalidad_residuos_minimos_cuadrados() -> None:
  """Invariante: El vector de residuos r = b - Ax_hat debe ser ortogonal a col(A)."""
  rng = np.random.default_rng(42)
  A = rng.normal(size=(50, 4))
  b = rng.normal(size=50)

  x_hat, _ = resolver_minimos_cuadrados_estable(A, b)
  residuos = b - A @ x_hat

  np.testing.assert_allclose(A.T @ residuos, np.zeros(4), atol=1e-10)


@pytest.mark.parametrize("n", [3, 5, 10])
def test_invariante_descomposicion_svd(n: int) -> None:
  """Invariante: A = U @ Sigma @ Vt y ortogonalidad U.T @ U = I."""
  rng = np.random.default_rng(123)
  A = rng.normal(size=(n, n))
  U, s, Vt = linalg.svd(A)

  reconstruccion = U @ np.diag(s) @ Vt
  np.testing.assert_allclose(reconstruccion, A, atol=1e-12)
  np.testing.assert_allclose(U.T @ U, np.eye(n), atol=1e-12)


def test_invariante_acotamiento_edo_logistica() -> None:
  """Invariante: 0 < P(t) <= K para todo t en la trayectoria logística."""
  K = 1000.0
  sol = simular_crecimiento_logistico(r=0.2, K=K, p0=10.0, t_max=100.0)
  trayectoria = sol.y[0]

  assert np.all(trayectoria > 0.0) and np.all(trayectoria <= K + 1e-8)
  assert trayectoria[-1] == pytest.approx(K, rel=1e-3)


def test_equivalencia_simbolica_vs_numerica() -> None:
  """Contrasta integral impropia simbólica (SymPy) contra cuadratura numérica (SciPy)."""
  from scipy import integrate

  x = sp.Symbol("x", real=True, positive=True)
  exacta = float(sp.integrate(sp.log(x) / x**2, (x, 1, sp.oo)))
  numerica, error_est = integrate.quad(lambda t: np.log(t) / t**2, 1.0, np.inf)

  assert numerica == pytest.approx(exacta, abs=1e-9)
  assert error_est < 1e-8
```
