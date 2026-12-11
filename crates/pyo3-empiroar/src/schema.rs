//! Expose Rust Arrow schemas as IPC bytes for Python consumers.
//!
//! Python reconstructs `pyarrow.Schema` via `pyarrow.ipc.open_stream`. The
//! schemas are the single source of truth; this module is the only bridge.

use arrow::error::ArrowError;
use arrow::ipc::writer::StreamWriter;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn schema_to_ipc_bytes(schema: &arrow::datatypes::Schema) -> Result<Vec<u8>, ArrowError> {
    let mut buf = Vec::new();
    let mut writer = StreamWriter::try_new(&mut buf, schema)?;
    writer.finish()?;
    Ok(buf)
}

/// Return the variant-qc results Arrow schema serialized as an IPC stream.
///
/// The schema includes `sample_set_id` and `chrom`, which the writer stores in
/// the Hive path and the reader reconstructs from it.
#[pyfunction]
pub fn variant_qc_results_schema_ipc(py: Python<'_>) -> PyResult<Bound<'_, PyBytes>> {
    let schema = empiroar_variant_ops::variant_qc_output::variant_qc_results_schema();
    let bytes = schema_to_ipc_bytes(&schema)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Return the sample-qc results Arrow schema serialized as an IPC stream.
///
/// The schema includes `sample_set_id`, which the writer stores in the Hive
/// path and the reader reconstructs from it.
#[pyfunction]
pub fn sample_qc_results_schema_ipc(py: Python<'_>) -> PyResult<Bound<'_, PyBytes>> {
    let schema = empiroar_variant_ops::sample_qc_output::sample_qc_results_schema();
    let bytes = schema_to_ipc_bytes(&schema)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Return the GWAS results Arrow schema serialized as an IPC stream.
///
/// Reconstruct in Python with:
/// ```python
/// import io, pyarrow as pa
/// schema = pa.ipc.open_stream(io.BytesIO(gwas_results_schema_ipc())).schema_arrow
/// ```
#[pyfunction]
pub fn gwas_results_schema_ipc(py: Python<'_>) -> PyResult<Bound<'_, PyBytes>> {
    let schema = empiroar::gwas::results_repo::gwas_results_schema();
    let bytes = schema_to_ipc_bytes(&schema)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Return the WGR results Arrow schema serialized as an IPC stream.
///
/// Reconstruct in Python with:
/// ```python
/// import io, pyarrow as pa
/// schema = pa.ipc.open_stream(io.BytesIO(wgr_schema_ipc())).schema_arrow
/// ```
#[pyfunction]
pub fn wgr_schema_ipc(py: Python<'_>) -> PyResult<Bound<'_, PyBytes>> {
    let schema = empiroar::wgr::runner::make_wgr_schema();
    let bytes = schema_to_ipc_bytes(&schema)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Return the meta-analysis results Arrow schema serialized as an IPC stream.
///
/// Reconstruct in Python with:
/// ```python
/// import io, pyarrow as pa
/// schema = pa.ipc.open_stream(io.BytesIO(meta_results_schema_ipc())).schema_arrow
/// ```
#[pyfunction]
pub fn meta_results_schema_ipc(py: Python<'_>) -> PyResult<Bound<'_, PyBytes>> {
    let schema = empiroar::gwas::meta::meta_results_schema();
    let bytes = schema_to_ipc_bytes(&schema)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Return the window LD report (pairs) Arrow schema serialized as an IPC
/// stream.
///
/// Exposes the full superset that any run can produce:
/// `variant1, variant2, r2, dprime, r_signed, dprime_signed, phase, aaf1, aaf2,
/// index_variant, neighbor_variant`. Only `variant1`/`variant2`/`r2` are always
/// written; `dprime` appears for `r2,dprime` runs; the signed / phase / aaf
/// columns for `extended_metrics=True`; and the index/neighbor columns only for
/// extended index-variant runs. Every optional column is marked nullable so a
/// single reader schema covers all modes and the record translator surfaces
/// absent columns as `None`.
#[pyfunction]
pub fn ld_pairs_schema_ipc(py: Python<'_>) -> PyResult<Bound<'_, PyBytes>> {
    use arrow::datatypes::{DataType, Field};
    let fields = vec![
        Field::new("variant1", DataType::Utf8, false),
        Field::new("variant2", DataType::Utf8, false),
        Field::new("r2", DataType::Float64, false),
        Field::new("dprime", DataType::Float64, true),
        Field::new("r_signed", DataType::Float64, true),
        Field::new("dprime_signed", DataType::Float64, true),
        Field::new("phase", DataType::Utf8, true),
        Field::new("aaf1", DataType::Float64, true),
        Field::new("aaf2", DataType::Float64, true),
        Field::new("index_variant", DataType::Utf8, true),
        Field::new("neighbor_variant", DataType::Utf8, true),
    ];
    let schema = arrow::datatypes::Schema::new(fields);
    let bytes = schema_to_ipc_bytes(&schema)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Return the LD clump results Arrow schema serialized as an IPC stream.
#[pyfunction]
pub fn ld_clump_schema_ipc(py: Python<'_>) -> PyResult<Bound<'_, PyBytes>> {
    let schema = empiroar::ld::make_ld_clump_schema();
    let bytes = schema_to_ipc_bytes(&schema)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Return the pheno-assoc results Arrow schema serialized as an IPC stream.
#[pyfunction]
pub fn pheno_assoc_results_schema_ipc(py: Python<'_>) -> PyResult<Bound<'_, PyBytes>> {
    let schema = empiroar::pheno_analysis::pheno_assoc_results_schema();
    let bytes = schema_to_ipc_bytes(&schema)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Return the pairwise-MR results Arrow schema serialized as an IPC stream.
///
/// **A prototype schema**: columns may be added, renamed, or removed without a
/// deprecation cycle. See `empiroar-experimental`'s crate docs.
#[cfg(feature = "experimental")]
#[pyfunction]
pub fn mr_results_schema_ipc(py: Python<'_>) -> PyResult<Bound<'_, PyBytes>> {
    let schema = empiroar::experimental::causal_inference::mr_results_schema();
    let bytes = schema_to_ipc_bytes(&schema)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Return the MR per-instrument Arrow schema serialized as an IPC stream.
///
/// **A prototype schema**, as above.
#[cfg(feature = "experimental")]
#[pyfunction]
pub fn mr_instruments_results_schema_ipc(py: Python<'_>) -> PyResult<Bound<'_, PyBytes>> {
    let schema = empiroar::experimental::causal_inference::mr_instruments_results_schema();
    let bytes = schema_to_ipc_bytes(&schema)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Return one `experimental finemap-susiex` table's Arrow schema, with its
/// `phenotype_id` partition column, serialized as an IPC stream.
///
/// **A prototype schema**, as above.
#[cfg(feature = "experimental")]
#[pyfunction]
pub fn finemap_susiex_schema_ipc<'py>(
    py: Python<'py>,
    table: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let schema = empiroar::experimental::finemap::susiex::results::logical_schema(table)
        .ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "unknown finemap-susiex table '{table}'"
            ))
        })?;
    let bytes = schema_to_ipc_bytes(&schema)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Return the multicombo manifest (`_empiroar/multicombo_manifest.parquet`)
/// Arrow schema serialized as an IPC stream.
///
/// **A prototype schema**, as above.
#[cfg(feature = "experimental")]
#[pyfunction]
pub fn multicombo_manifest_schema_ipc(py: Python<'_>) -> PyResult<Bound<'_, PyBytes>> {
    let schema = empiroar::experimental::multicombo::manifest_schema();
    let bytes = schema_to_ipc_bytes(&schema)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &bytes))
}
