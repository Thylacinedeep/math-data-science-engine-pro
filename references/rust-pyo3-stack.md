# Referencia Técnica: Rust y Extensión Nativa Python (PyO3 + Maturin)

Estándar de ingeniería de alto rendimiento para compilar núcleos numéricos, validación de esquemas y motores de simulación en **Rust** e integrarlos sin copias innecesarias en pipelines de **Python** (`NumPy` / `Pandas`).

---

## 1. Mapa de Equivalencias: Python Científico vs. Rust Idiomático

| Concepto / Operación | Python (Científico / Producción) | Rust (Estándar / `ndarray`) | Invariante de Seguridad |
| :--- | :--- | :--- | :--- |
| **Inmutabilidad por defecto** | `x = 10` (mutable siempre) | `let x: f64 = 10.0;` (`let mut` explícito) | Previene mutación accidental de estado |
| **Nulabilidad / Ausencia** | `None` / `np.nan` (`Optional[float]`) | `Option<f64>` (`Some(v)` / `None`) | El compilador exige cubrir `None` (`match` / `?`) |
| **Manejo de Errores** | `try ... except ValueError:` | `Result<T, E>` (`Ok(v)` / `Err(e)`) | Propagación explícita con `?`; cero excepciones ocultas |
| **Propiedad de Memoria** | Garbage Collector + Conteo de referencias | *Ownership* único + *Borrowing* (`&T`, `&mut T`) | Cero *data races* ni fugas en tiempo de compilación |
| **Vectores y Matrices** | `np.ndarray` (`float64`) | `Vec<f64>` / `ndarray::Array2<f64>` | Validación de dimensiones en tiempo de ejecución/tipo |
| **Pruebas Unitarias** | `pytest` (`assert np.isclose(a, b)`) | `#[cfg(test)]` + `assert!((a - b).abs() < 1e-12)` | Ejecución determinista con `cargo test` |

---

## 2. Reglas de Rigor Numérico y Memoria en Rust

1. **Punto Flotante Determinista (`f64`):** Utiliza `f64` por defecto para paridad bit-a-bit con `np.float64`. Nunca uses `==` entre flotantes; verifica mediante tolerancia relativa/absoluta: `(a - b).abs() <= 1e-12 + 1e-9 * b.abs()`.
2. **Validación Fail-Fast antes del Cómputo:** Verifica `val.is_finite()` (descartando `NaN` e `±inf`) y restricciones de dominio (`n > 0`, dimensiones consistentes) retornando `Result<T, PyErr>` (`PyValueError`) antes de iniciar iteraciones o alojar memoria.
3. **Zero-Copy con `rust-numpy`:** Al recibir arreglos de NumPy desde Python, emplea `PyReadonlyArray1<'py, f64>` o `PyReadonlyArray2<'py, f64>` (`as_slice()` / `as_array()`) para leer el buffer C-contiguo directamente en memoria sin duplicar los datos en tus 8 GB de RAM.
4. **Liberación del GIL en Cómputo Intensivo:** Para simulaciones Monte Carlo, optimización iterativa o procesamiento de lotes grandes, libera el *Global Interpreter Lock* de Python mediante `py.allow_threads(|| { ... })` y paraleliza con `rayon` (`par_iter()`).
5. **Higiene de Disco en Entornos Ajustados:** Ejecuta `cargo check` durante el desarrollo rápido (no genera binarios pesados) y `cargo clean` al archivar proyectos para liberar la carpeta `target/`.

---

## 3. Plantilla Base de Interoperabilidad (`src/lib.rs`)

```rust
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Calcula el Z-score robusto basado en MAD (Median Absolute Deviation) en Rust.
/// Cumple contrato Fail-Fast: rechaza arreglos vacíos, NaN/Inf y MAD == 0.
#[pyfunction]
fn zscore_robusto_rs<'py>(
    py: Python<'py>,
    datos: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = datos.as_slice()?;
    if slice.is_empty() {
        return Err(PyValueError::new_err("El arreglo de entrada está vacío."));
    }
    if slice.iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err("Se detectaron valores NaN o Inf en la entrada."));
    }

    let mut ordenados = slice.to_vec();
    ordenados.sort_by(|a, b| a.total_cmp(b));
    let mediana = calcular_mediana(&ordenados);

    let mut desviaciones: Vec<f64> = slice.iter().map(|x| (x - mediana).abs()).collect();
    desviaciones.sort_by(|a, b| a.total_cmp(b));
    let mad = calcular_mediana(&desviaciones);

    if mad <= 1e-15 {
        return Err(PyValueError::new_err("MAD nulo (varianza robusta cero): división indefinida."));
    }

    let factor = 0.6744897501960817; // Normal(0,1) quantile 0.75
    let resultado: Vec<f64> = slice
        .iter()
        .map(|&x| factor * (x - mediana) / mad)
        .collect();

    Ok(resultado.into_pyarray_bound(py))
}

fn calcular_mediana(ordenados: &[f64]) -> f64 {
    let n = ordenados.len();
    if n % 2 == 1 {
        ordenados[n / 2]
    } else {
        0.5 * (ordenados[n / 2 - 1] + ordenados[n / 2])
    }
}

#[pymodule]
fn motor_numerico_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(zscore_robusto_rs, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mediana_invariante() {
        assert!((calcular_mediana(&[1.0, 2.0, 100.0]) - 2.0).abs() < 1e-12);
        assert!((calcular_mediana(&[1.0, 2.0, 3.0, 4.0]) - 2.5).abs() < 1e-12);
    }
}
```
