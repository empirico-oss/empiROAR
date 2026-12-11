//! Convert `pyarrow.RecordBatch` to typed result records without `to_pylist()`.
//!
//! Rows are built from Arrow column arrays in Rust and materialized as existing
//! Python frozen dataclasses via positional construction (no per-row dict).

use std::sync::OnceLock;

use arrow::array::{
    Array, ArrayRef, BooleanArray, Float32Array, Float64Array, StringArray, UInt16Array,
    UInt32Array,
};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use empiroar::pheno_analysis::pheno_assoc_results_schema;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use pyo3::BoundObject;
use pyo3_arrow::PyRecordBatch;

static GWAS_RECORD_CLS: OnceLock<Py<PyAny>> = OnceLock::new();
static WGR_RECORD_CLS: OnceLock<Py<PyAny>> = OnceLock::new();
static META_RECORD_CLS: OnceLock<Py<PyAny>> = OnceLock::new();
static LD_PAIR_RECORD_CLS: OnceLock<Py<PyAny>> = OnceLock::new();
static LD_CLUMP_RECORD_CLS: OnceLock<Py<PyAny>> = OnceLock::new();
static PHENO_ASSOC_RECORD_CLS: OnceLock<Py<PyAny>> = OnceLock::new();
#[cfg(feature = "experimental")]
static MR_RESULT_RECORD_CLS: OnceLock<Py<PyAny>> = OnceLock::new();
#[cfg(feature = "experimental")]
static MR_INSTRUMENT_RECORD_CLS: OnceLock<Py<PyAny>> = OnceLock::new();

fn missing_column(name: &str) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(format!("record batch missing column '{name}'"))
}

/// Requires canonical UTF-8 columns from `gwas_results_schema` / `make_wgr_schema`.
/// Dictionary-encoded strings from other Parquet paths are not supported here.
fn downcast_string<'a>(array: &'a ArrayRef, name: &str) -> PyResult<&'a StringArray> {
    array.as_any().downcast_ref::<StringArray>().ok_or_else(|| {
        pyo3::exceptions::PyTypeError::new_err(format!("column '{name}' must be utf8"))
    })
}

fn downcast_u32<'a>(array: &'a ArrayRef, name: &str) -> PyResult<&'a UInt32Array> {
    array.as_any().downcast_ref::<UInt32Array>().ok_or_else(|| {
        pyo3::exceptions::PyTypeError::new_err(format!("column '{name}' must be uint32"))
    })
}

fn downcast_u16<'a>(array: &'a ArrayRef, name: &str) -> PyResult<&'a UInt16Array> {
    array.as_any().downcast_ref::<UInt16Array>().ok_or_else(|| {
        pyo3::exceptions::PyTypeError::new_err(format!("column '{name}' must be uint16"))
    })
}

fn downcast_f64<'a>(array: &'a ArrayRef, name: &str) -> PyResult<&'a Float64Array> {
    array
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| {
            pyo3::exceptions::PyTypeError::new_err(format!("column '{name}' must be float64"))
        })
}

fn downcast_f32<'a>(array: &'a ArrayRef, name: &str) -> PyResult<&'a Float32Array> {
    array
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| {
            pyo3::exceptions::PyTypeError::new_err(format!("column '{name}' must be float32"))
        })
}

fn downcast_bool<'a>(array: &'a ArrayRef, name: &str) -> PyResult<&'a BooleanArray> {
    array
        .as_any()
        .downcast_ref::<BooleanArray>()
        .ok_or_else(|| {
            pyo3::exceptions::PyTypeError::new_err(format!("column '{name}' must be boolean"))
        })
}

fn column(batch: &RecordBatch, name: &str) -> PyResult<ArrayRef> {
    batch
        .column_by_name(name)
        .cloned()
        .ok_or_else(|| missing_column(name))
}

fn py_none(py: Python<'_>) -> Py<PyAny> {
    py.None()
}

fn py_str(py: Python<'_>, value: &str) -> PyResult<Py<PyAny>> {
    Ok(value.into_pyobject(py)?.into_any().unbind())
}

fn py_u32(py: Python<'_>, value: u32) -> PyResult<Py<PyAny>> {
    Ok(value.into_pyobject(py)?.into_any().unbind())
}

fn py_u16(py: Python<'_>, value: u16) -> PyResult<Py<PyAny>> {
    Ok(value.into_pyobject(py)?.into_any().unbind())
}

fn py_f64(py: Python<'_>, value: f64) -> PyResult<Py<PyAny>> {
    Ok(value.into_pyobject(py)?.into_any().unbind())
}

fn py_f32(py: Python<'_>, value: f32) -> PyResult<Py<PyAny>> {
    Ok((value as f64).into_pyobject(py)?.into_any().unbind())
}

fn py_bool(py: Python<'_>, value: bool) -> PyResult<Py<PyAny>> {
    Ok(value.into_pyobject(py)?.into_any().unbind())
}

fn py_opt_str(py: Python<'_>, array: &StringArray, row: usize) -> PyResult<Py<PyAny>> {
    if array.is_null(row) {
        Ok(py_none(py))
    } else {
        py_str(py, array.value(row))
    }
}

fn py_opt_f64(py: Python<'_>, array: &Float64Array, row: usize) -> PyResult<Py<PyAny>> {
    if array.is_null(row) {
        Ok(py_none(py))
    } else {
        py_f64(py, array.value(row))
    }
}

fn py_opt_f32(py: Python<'_>, array: &Float32Array, row: usize) -> PyResult<Py<PyAny>> {
    if array.is_null(row) {
        Ok(py_none(py))
    } else {
        py_f32(py, array.value(row))
    }
}

fn py_opt_bool(py: Python<'_>, array: &BooleanArray, row: usize) -> PyResult<Py<PyAny>> {
    if array.is_null(row) {
        Ok(py_none(py))
    } else {
        py_bool(py, array.value(row))
    }
}

fn py_opt_u32(py: Python<'_>, array: &UInt32Array, row: usize) -> PyResult<Py<PyAny>> {
    if array.is_null(row) {
        Ok(py_none(py))
    } else {
        py_u32(py, array.value(row))
    }
}

fn gwas_record_class(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    if let Some(cls) = GWAS_RECORD_CLS.get() {
        return Ok(cls.bind(py));
    }
    let module = py.import("empiroar.results.records.results")?;
    let cls = module.getattr("GwasResultRecord")?.unbind();
    let _ = GWAS_RECORD_CLS.set(cls);
    Ok(GWAS_RECORD_CLS.get().unwrap().bind(py))
}

fn wgr_record_class(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    if let Some(cls) = WGR_RECORD_CLS.get() {
        return Ok(cls.bind(py));
    }
    let module = py.import("empiroar.results.records.results")?;
    let cls = module.getattr("WgrResultRecord")?.unbind();
    let _ = WGR_RECORD_CLS.set(cls);
    Ok(WGR_RECORD_CLS.get().unwrap().bind(py))
}

fn meta_record_class(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    if let Some(cls) = META_RECORD_CLS.get() {
        return Ok(cls.bind(py));
    }
    let module = py.import("empiroar.results.records.results")?;
    let cls = module.getattr("MetaResultRecord")?.unbind();
    let _ = META_RECORD_CLS.set(cls);
    Ok(META_RECORD_CLS.get().unwrap().bind(py))
}

fn ld_pair_record_class(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    if let Some(cls) = LD_PAIR_RECORD_CLS.get() {
        return Ok(cls.bind(py));
    }
    let module = py.import("empiroar.results.records.results")?;
    let cls = module.getattr("LdPairRecord")?.unbind();
    let _ = LD_PAIR_RECORD_CLS.set(cls);
    Ok(LD_PAIR_RECORD_CLS.get().unwrap().bind(py))
}

fn pheno_assoc_record_class(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    if let Some(cls) = PHENO_ASSOC_RECORD_CLS.get() {
        return Ok(cls.bind(py));
    }
    let module = py.import("empiroar.results.records.results")?;
    let cls = module.getattr("PhenoAssocResultRecord")?.unbind();
    let _ = PHENO_ASSOC_RECORD_CLS.set(cls);
    Ok(PHENO_ASSOC_RECORD_CLS.get().unwrap().bind(py))
}

#[cfg(feature = "experimental")]
fn mr_result_record_class(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    if let Some(cls) = MR_RESULT_RECORD_CLS.get() {
        return Ok(cls.bind(py));
    }
    let module = py.import("empiroar.results.records.results")?;
    let cls = module.getattr("MrResultRecord")?.unbind();
    let _ = MR_RESULT_RECORD_CLS.set(cls);
    Ok(MR_RESULT_RECORD_CLS.get().unwrap().bind(py))
}

#[cfg(feature = "experimental")]
fn mr_instrument_record_class(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    if let Some(cls) = MR_INSTRUMENT_RECORD_CLS.get() {
        return Ok(cls.bind(py));
    }
    let module = py.import("empiroar.results.records.results")?;
    let cls = module.getattr("MrInstrumentRecord")?.unbind();
    let _ = MR_INSTRUMENT_RECORD_CLS.set(cls);
    Ok(MR_INSTRUMENT_RECORD_CLS.get().unwrap().bind(py))
}

fn ld_clump_record_class(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    if let Some(cls) = LD_CLUMP_RECORD_CLS.get() {
        return Ok(cls.bind(py));
    }
    let module = py.import("empiroar.results.records.results")?;
    let cls = module.getattr("LdClumpRecord")?.unbind();
    let _ = LD_CLUMP_RECORD_CLS.set(cls);
    Ok(LD_CLUMP_RECORD_CLS.get().unwrap().bind(py))
}

/// Translate a GWAS `pyarrow.RecordBatch` into `GwasResultRecord` instances.
///
/// Columns are resolved by name from [`empiroar::gwas::results_repo::gwas_results_schema`].
/// A column a subset run did not write is `None`. Identity columns
/// (`genetic_entity_id`, `position`) are required and still error when
/// absent. Interpretability columns are required at write time unless
/// `--output-schema-allow-partial` was set; a file that already omitted
/// them still loads, with those fields as `None`. A column added to the
/// schema needs no change here.
#[pyfunction]
pub fn translate_gwas_batch(py: Python<'_>, batch: PyRecordBatch) -> PyResult<Vec<Py<PyAny>>> {
    let batch: RecordBatch = batch.into_inner();
    let schema = empiroar::gwas::results_repo::gwas_results_schema();
    let cls = gwas_record_class(py)?.clone();
    translate_with_absent(
        py,
        &batch,
        &schema,
        "gwas",
        &cls,
        &["genetic_entity_id", "position"],
    )
}

/// Translate a meta-analysis `pyarrow.RecordBatch` into `MetaResultRecord`
/// instances. Every column in `meta_results_schema` is non-nullable, so each
/// field is read positionally without an optional path.
#[pyfunction]
pub fn translate_meta_batch(py: Python<'_>, batch: PyRecordBatch) -> PyResult<Vec<Py<PyAny>>> {
    let batch: RecordBatch = batch.into_inner();
    let n = batch.num_rows();
    if n == 0 {
        return Ok(Vec::new());
    }

    let genetic_entity_id_arr = column(&batch, "genetic_entity_id")?;
    let phenotype_id_arr = column(&batch, "phenotype_id")?;
    let chrom_arr = column(&batch, "chrom")?;
    let position_arr = column(&batch, "position")?;
    let meta_method_arr = column(&batch, "meta_method")?;
    let meta_beta_arr = column(&batch, "meta_beta")?;
    let meta_se_arr = column(&batch, "meta_se")?;
    let meta_z_arr = column(&batch, "meta_z")?;
    let meta_p_value_arr = column(&batch, "meta_p_value")?;
    let meta_q_arr = column(&batch, "meta_q")?;
    let meta_i2_arr = column(&batch, "meta_i2")?;
    let n_studies_arr = column(&batch, "n_studies")?;
    let direction_arr = column(&batch, "direction")?;
    let cohorts_included_arr = column(&batch, "cohorts_included")?;
    let regression_types_arr = column(&batch, "regression_types")?;
    let consistent_test_type_arr = column(&batch, "consistent_test_type")?;
    let meta_mcc_arr = column(&batch, "meta_mcc")?;
    let meta_mac_arr = column(&batch, "meta_mac")?;
    let n_samples_total_arr = column(&batch, "n_samples_total")?;
    let n_cases_total_arr = column(&batch, "n_cases_total")?;
    let n_controls_total_arr = column(&batch, "n_controls_total")?;
    let n_alt_alleles_total_arr = column(&batch, "n_alt_alleles_total")?;
    let n_ref_alleles_total_arr = column(&batch, "n_ref_alleles_total")?;

    let genetic_entity_id = downcast_string(&genetic_entity_id_arr, "genetic_entity_id")?;
    let phenotype_id = downcast_string(&phenotype_id_arr, "phenotype_id")?;
    let chrom = downcast_string(&chrom_arr, "chrom")?;
    let position = downcast_u32(&position_arr, "position")?;
    let meta_method = downcast_string(&meta_method_arr, "meta_method")?;
    let meta_beta = downcast_f32(&meta_beta_arr, "meta_beta")?;
    let meta_se = downcast_f32(&meta_se_arr, "meta_se")?;
    let meta_z = downcast_f32(&meta_z_arr, "meta_z")?;
    let meta_p_value = downcast_f64(&meta_p_value_arr, "meta_p_value")?;
    let meta_q = downcast_f64(&meta_q_arr, "meta_q")?;
    let meta_i2 = downcast_f64(&meta_i2_arr, "meta_i2")?;
    let n_studies = downcast_u16(&n_studies_arr, "n_studies")?;
    let direction = downcast_string(&direction_arr, "direction")?;
    let cohorts_included = downcast_string(&cohorts_included_arr, "cohorts_included")?;
    let regression_types = downcast_string(&regression_types_arr, "regression_types")?;
    let consistent_test_type = downcast_bool(&consistent_test_type_arr, "consistent_test_type")?;
    let meta_mcc = downcast_u32(&meta_mcc_arr, "meta_mcc")?;
    let meta_mac = downcast_u32(&meta_mac_arr, "meta_mac")?;
    let n_samples_total = downcast_u32(&n_samples_total_arr, "n_samples_total")?;
    let n_cases_total = downcast_u32(&n_cases_total_arr, "n_cases_total")?;
    let n_controls_total = downcast_u32(&n_controls_total_arr, "n_controls_total")?;
    let n_alt_alleles_total = downcast_u32(&n_alt_alleles_total_arr, "n_alt_alleles_total")?;
    let n_ref_alleles_total = downcast_u32(&n_ref_alleles_total_arr, "n_ref_alleles_total")?;

    let cls = meta_record_class(py)?;
    let mut out = Vec::with_capacity(n);
    for row in 0..n {
        let args: [Py<PyAny>; 23] = [
            py_str(py, genetic_entity_id.value(row))?,
            py_str(py, phenotype_id.value(row))?,
            py_str(py, chrom.value(row))?,
            py_u32(py, position.value(row))?,
            py_str(py, meta_method.value(row))?,
            py_f32(py, meta_beta.value(row))?,
            py_f32(py, meta_se.value(row))?,
            py_f32(py, meta_z.value(row))?,
            py_f64(py, meta_p_value.value(row))?,
            py_f64(py, meta_q.value(row))?,
            py_f64(py, meta_i2.value(row))?,
            py_u16(py, n_studies.value(row))?,
            py_str(py, direction.value(row))?,
            py_str(py, cohorts_included.value(row))?,
            py_str(py, regression_types.value(row))?,
            py_bool(py, consistent_test_type.value(row))?,
            py_u32(py, meta_mcc.value(row))?,
            py_u32(py, meta_mac.value(row))?,
            py_u32(py, n_samples_total.value(row))?,
            py_u32(py, n_cases_total.value(row))?,
            py_u32(py, n_controls_total.value(row))?,
            py_u32(py, n_alt_alleles_total.value(row))?,
            py_u32(py, n_ref_alleles_total.value(row))?,
        ];
        let tuple = PyTuple::new(py, args)?;
        out.push(cls.call1(tuple)?.unbind());
    }
    Ok(out)
}

/// Translate a WGR `pyarrow.RecordBatch` into `WgrResultRecord` instances.
///
/// `trait_type` is absent from offsets written before the column existed;
/// an absent column maps to `None`.
#[pyfunction]
pub fn translate_wgr_batch(py: Python<'_>, batch: PyRecordBatch) -> PyResult<Vec<Py<PyAny>>> {
    let batch: RecordBatch = batch.into_inner();
    let n = batch.num_rows();
    if n == 0 {
        return Ok(Vec::new());
    }

    let sample_set_id_arr = column(&batch, "sample_set_id")?;
    let sample_id_arr = column(&batch, "sample_id")?;
    let phenotype_id_arr = column(&batch, "phenotype_id")?;
    let chromosome_arr = column(&batch, "chrom")?;
    let loco_offset_arr = column(&batch, "loco_offset")?;

    let sample_set_id = downcast_string(&sample_set_id_arr, "sample_set_id")?;
    let sample_id = downcast_string(&sample_id_arr, "sample_id")?;
    let phenotype_id = downcast_string(&phenotype_id_arr, "phenotype_id")?;
    let chromosome = downcast_string(&chromosome_arr, "chrom")?;
    let loco_offset = downcast_f64(&loco_offset_arr, "loco_offset")?;
    let trait_type_arr = batch.column_by_name("trait_type").cloned();
    let trait_type = match trait_type_arr.as_ref() {
        Some(a) => Some(downcast_string(a, "trait_type")?),
        None => None,
    };

    let cls = wgr_record_class(py)?;
    let mut out = Vec::with_capacity(n);
    for row in 0..n {
        let trait_type_val = match trait_type {
            Some(a) => py_opt_str(py, a, row)?,
            None => py_none(py),
        };
        let args: [Py<PyAny>; 6] = [
            py_str(py, sample_set_id.value(row))?,
            py_str(py, sample_id.value(row))?,
            py_str(py, phenotype_id.value(row))?,
            py_str(py, chromosome.value(row))?,
            py_f64(py, loco_offset.value(row))?,
            trait_type_val,
        ];
        let tuple = PyTuple::new(py, args)?;
        out.push(cls.call1(tuple)?.unbind());
    }
    Ok(out)
}

/// Translate a window LD report `pyarrow.RecordBatch` into `LdPairRecord`
/// instances.
///
/// The base columns (`variant1`, `variant2`, `r2`) are always present.
/// `dprime` is present only for `r2,dprime` runs. The extended-metrics columns
/// (`r_signed`, `dprime_signed`, `phase`, `aaf1`, `aaf2`, `index_variant`,
/// `neighbor_variant`) are present only for `extended_metrics=True` runs; each
/// absent column maps to `None`.
#[pyfunction]
pub fn translate_ld_pair_batch(py: Python<'_>, batch: PyRecordBatch) -> PyResult<Vec<Py<PyAny>>> {
    let batch: RecordBatch = batch.into_inner();
    let n = batch.num_rows();
    if n == 0 {
        return Ok(Vec::new());
    }

    let variant1_arr = column(&batch, "variant1")?;
    let variant2_arr = column(&batch, "variant2")?;
    let r2_arr = column(&batch, "r2")?;

    let variant1 = downcast_string(&variant1_arr, "variant1")?;
    let variant2 = downcast_string(&variant2_arr, "variant2")?;
    let r2 = downcast_f64(&r2_arr, "r2")?;

    let dprime_arr = batch.column_by_name("dprime").cloned();
    let dprime = match dprime_arr.as_ref() {
        Some(a) => Some(downcast_f64(a, "dprime")?),
        None => None,
    };

    // Optional extended-metrics columns.
    let r_signed_arr = batch.column_by_name("r_signed").cloned();
    let r_signed = match r_signed_arr.as_ref() {
        Some(a) => Some(downcast_f64(a, "r_signed")?),
        None => None,
    };
    let dprime_signed_arr = batch.column_by_name("dprime_signed").cloned();
    let dprime_signed = match dprime_signed_arr.as_ref() {
        Some(a) => Some(downcast_f64(a, "dprime_signed")?),
        None => None,
    };
    let phase_arr = batch.column_by_name("phase").cloned();
    let phase = match phase_arr.as_ref() {
        Some(a) => Some(downcast_string(a, "phase")?),
        None => None,
    };
    let aaf1_arr = batch.column_by_name("aaf1").cloned();
    let aaf1 = match aaf1_arr.as_ref() {
        Some(a) => Some(downcast_f64(a, "aaf1")?),
        None => None,
    };
    let aaf2_arr = batch.column_by_name("aaf2").cloned();
    let aaf2 = match aaf2_arr.as_ref() {
        Some(a) => Some(downcast_f64(a, "aaf2")?),
        None => None,
    };
    let index_arr = batch.column_by_name("index_variant").cloned();
    let index_variant = match index_arr.as_ref() {
        Some(a) => Some(downcast_string(a, "index_variant")?),
        None => None,
    };
    let neighbor_arr = batch.column_by_name("neighbor_variant").cloned();
    let neighbor_variant = match neighbor_arr.as_ref() {
        Some(a) => Some(downcast_string(a, "neighbor_variant")?),
        None => None,
    };

    let cls = ld_pair_record_class(py)?;
    let mut out = Vec::with_capacity(n);
    for row in 0..n {
        let dprime_val = match dprime {
            Some(a) => py_opt_f64(py, a, row)?,
            None => py_none(py),
        };
        let r_signed_val = match r_signed {
            Some(a) => py_opt_f64(py, a, row)?,
            None => py_none(py),
        };
        let dprime_signed_val = match dprime_signed {
            Some(a) => py_opt_f64(py, a, row)?,
            None => py_none(py),
        };
        let phase_val = match phase {
            Some(a) => py_opt_str(py, a, row)?,
            None => py_none(py),
        };
        let aaf1_val = match aaf1 {
            Some(a) => py_opt_f64(py, a, row)?,
            None => py_none(py),
        };
        let aaf2_val = match aaf2 {
            Some(a) => py_opt_f64(py, a, row)?,
            None => py_none(py),
        };
        let index_val = match index_variant {
            Some(a) => py_opt_str(py, a, row)?,
            None => py_none(py),
        };
        let neighbor_val = match neighbor_variant {
            Some(a) => py_opt_str(py, a, row)?,
            None => py_none(py),
        };
        let args: [Py<PyAny>; 11] = [
            py_str(py, variant1.value(row))?,
            py_str(py, variant2.value(row))?,
            py_f64(py, r2.value(row))?,
            dprime_val,
            r_signed_val,
            dprime_signed_val,
            phase_val,
            aaf1_val,
            aaf2_val,
            index_val,
            neighbor_val,
        ];
        let tuple = PyTuple::new(py, args)?;
        out.push(cls.call1(tuple)?.unbind());
    }
    Ok(out)
}

/// Translate an LD clump `pyarrow.RecordBatch` into `LdClumpRecord` instances.
/// Every column is non-nullable except `lead_effect_size`, which is `None`
/// unless the p-value source mapped an effect-size column.
#[pyfunction]
pub fn translate_ld_clump_batch(py: Python<'_>, batch: PyRecordBatch) -> PyResult<Vec<Py<PyAny>>> {
    let batch: RecordBatch = batch.into_inner();
    let n = batch.num_rows();
    if n == 0 {
        return Ok(Vec::new());
    }

    let chrom_arr = column(&batch, "chrom")?;
    let lead_variant_id_arr = column(&batch, "lead_variant_id")?;
    let lead_position_arr = column(&batch, "lead_position")?;
    let lead_p_value_arr = column(&batch, "lead_p_value")?;
    let lead_effect_size_arr = column(&batch, "lead_effect_size")?;
    let in_window_candidates_arr = column(&batch, "in_window_candidates")?;
    let n_clumped_arr = column(&batch, "n_clumped")?;
    let nsig_arr = column(&batch, "nsig")?;
    let s05_arr = column(&batch, "s05")?;
    let s01_arr = column(&batch, "s01")?;
    let s001_arr = column(&batch, "s001")?;
    let s0001_arr = column(&batch, "s0001")?;
    let members_arr = column(&batch, "members")?;

    let chrom = downcast_string(&chrom_arr, "chrom")?;
    let lead_variant_id = downcast_string(&lead_variant_id_arr, "lead_variant_id")?;
    let lead_position = downcast_u32(&lead_position_arr, "lead_position")?;
    let lead_p_value = downcast_f64(&lead_p_value_arr, "lead_p_value")?;
    let lead_effect_size = downcast_f64(&lead_effect_size_arr, "lead_effect_size")?;
    let in_window_candidates = downcast_u32(&in_window_candidates_arr, "in_window_candidates")?;
    let n_clumped = downcast_u32(&n_clumped_arr, "n_clumped")?;
    let nsig = downcast_u32(&nsig_arr, "nsig")?;
    let s05 = downcast_u32(&s05_arr, "s05")?;
    let s01 = downcast_u32(&s01_arr, "s01")?;
    let s001 = downcast_u32(&s001_arr, "s001")?;
    let s0001 = downcast_u32(&s0001_arr, "s0001")?;
    let members = downcast_string(&members_arr, "members")?;

    let cls = ld_clump_record_class(py)?;
    let mut out = Vec::with_capacity(n);
    for row in 0..n {
        let args: [Py<PyAny>; 13] = [
            py_str(py, chrom.value(row))?,
            py_str(py, lead_variant_id.value(row))?,
            py_u32(py, lead_position.value(row))?,
            py_f64(py, lead_p_value.value(row))?,
            py_opt_f64(py, lead_effect_size, row)?,
            py_u32(py, in_window_candidates.value(row))?,
            py_u32(py, n_clumped.value(row))?,
            py_u32(py, nsig.value(row))?,
            py_u32(py, s05.value(row))?,
            py_u32(py, s01.value(row))?,
            py_u32(py, s001.value(row))?,
            py_u32(py, s0001.value(row))?,
            py_str(py, members.value(row))?,
        ];
        let tuple = PyTuple::new(py, args)?;
        out.push(cls.call1(tuple)?.unbind());
    }
    Ok(out)
}

/// Translate a pheno-assoc `pyarrow.RecordBatch` into `PhenoAssocResultRecord`
/// instances. Columns are resolved by name from the canonical
/// [`pheno_assoc_results_schema`]; row construction follows that schema's field
/// order so it stays aligned with `PhenoAssocResultRecord` without a hardcoded
/// positional column list.
#[pyfunction]
pub fn translate_pheno_assoc_batch(
    py: Python<'_>,
    batch: PyRecordBatch,
) -> PyResult<Vec<Py<PyAny>>> {
    let batch: RecordBatch = batch.into_inner();
    let schema = pheno_assoc_results_schema();
    let cls = pheno_assoc_record_class(py)?.clone();
    translate_by_schema(py, &batch, &schema, "pheno-assoc", &cls)
}

/// A single column bound to its concrete Arrow array and the per-cell conversion
/// implied by the canonical schema. Arrow arrays are `Arc`-backed, so each accessor
/// holds a cheap clone; the expensive `downcast_ref` and null-path decisions happen
/// once in [`SchemaBatchColumns::from_batch`] rather than per row per field.
enum ColumnAccessor {
    Str(StringArray),
    OptStr(StringArray),
    U32(UInt32Array),
    OptU32(UInt32Array),
    F64(Float64Array),
    OptF64(Float64Array),
    F32(Float32Array),
    OptF32(Float32Array),
    Bool(BooleanArray),
    OptBool(BooleanArray),
    Absent,
}

impl ColumnAccessor {
    fn value(&self, py: Python<'_>, row: usize) -> PyResult<Py<PyAny>> {
        match self {
            ColumnAccessor::Str(a) => py_str(py, a.value(row)),
            ColumnAccessor::OptStr(a) => py_opt_str(py, a, row),
            ColumnAccessor::U32(a) => py_u32(py, a.value(row)),
            ColumnAccessor::OptU32(a) => py_opt_u32(py, a, row),
            ColumnAccessor::F64(a) => py_f64(py, a.value(row)),
            ColumnAccessor::OptF64(a) => py_opt_f64(py, a, row),
            ColumnAccessor::F32(a) => py_f32(py, a.value(row)),
            ColumnAccessor::OptF32(a) => py_opt_f32(py, a, row),
            ColumnAccessor::Bool(a) => py_bool(py, a.value(row)),
            ColumnAccessor::OptBool(a) => py_opt_bool(py, a, row),
            ColumnAccessor::Absent => Ok(py.None()),
        }
    }
}

/// Column accessors in a canonical schema's own field order.
///
/// Schema-driven rather than a hardcoded column list, which is what lets one
/// implementation serve every result table whose record type mirrors its schema
/// field-for-field: `pheno_assoc`, `mr_results`, and `mr_instruments` all go
/// through this. A column added to any of those schemas needs no change here.
struct SchemaBatchColumns {
    accessors: Vec<ColumnAccessor>,
}

impl SchemaBatchColumns {
    /// Resolve, downcast, and classify every schema column once. The conversion
    /// strategy is derived from the field's `DataType` and nullability, so the pyo3
    /// side never re-encodes the column list: it follows whatever the schema
    /// declares. `what` names the table in an error, since the same code serves
    /// several tables.
    fn from_batch(
        batch: &RecordBatch,
        schema: &arrow::datatypes::Schema,
        what: &str,
        fill_missing: bool,
        absent_ok: &[&str],
    ) -> PyResult<Self> {
        let accessors = schema
            .fields()
            .iter()
            .map(|field| {
                let name = field.name();
                let array = if fill_missing {
                    match batch.column_by_name(name) {
                        Some(array) => array.clone(),
                        // A required column has no value to invent.
                        None if absent_ok.contains(&name.as_str()) => {
                            return Err(missing_column(name));
                        }
                        // An allowed absence (a GWAS subset) and a nullable
                        // canonical column both read as None.
                        None if !absent_ok.is_empty() || field.is_nullable() => {
                            return Ok(ColumnAccessor::Absent);
                        }
                        None => return Err(missing_column(name)),
                    }
                } else {
                    column(batch, name)?
                };
                let accessor = match (field.data_type(), field.is_nullable()) {
                    (DataType::Utf8, false) => {
                        ColumnAccessor::Str(downcast_string(&array, name)?.clone())
                    }
                    (DataType::Utf8, true) => {
                        ColumnAccessor::OptStr(downcast_string(&array, name)?.clone())
                    }
                    (DataType::UInt32, false) => {
                        ColumnAccessor::U32(downcast_u32(&array, name)?.clone())
                    }
                    (DataType::UInt32, true) => {
                        ColumnAccessor::OptU32(downcast_u32(&array, name)?.clone())
                    }
                    (DataType::Float64, false) => {
                        ColumnAccessor::F64(downcast_f64(&array, name)?.clone())
                    }
                    (DataType::Float64, true) => {
                        ColumnAccessor::OptF64(downcast_f64(&array, name)?.clone())
                    }
                    (DataType::Float32, false) => {
                        ColumnAccessor::F32(downcast_f32(&array, name)?.clone())
                    }
                    (DataType::Float32, true) => {
                        ColumnAccessor::OptF32(downcast_f32(&array, name)?.clone())
                    }
                    (DataType::Boolean, false) => {
                        ColumnAccessor::Bool(downcast_bool(&array, name)?.clone())
                    }
                    (DataType::Boolean, true) => {
                        ColumnAccessor::OptBool(downcast_bool(&array, name)?.clone())
                    }
                    (other, nullable) => {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "{what} schema field '{name}' has unsupported translator \
                             type {other:?} (nullable={nullable})"
                        )));
                    }
                };
                Ok(accessor)
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self { accessors })
    }

    fn from_batch_strict(
        batch: &RecordBatch,
        schema: &arrow::datatypes::Schema,
        what: &str,
        fill_missing: bool,
    ) -> PyResult<Self> {
        Self::from_batch(batch, schema, what, fill_missing, &[])
    }

    fn len(&self) -> usize {
        self.accessors.len()
    }

    fn iter(&self) -> std::slice::Iter<'_, ColumnAccessor> {
        self.accessors.iter()
    }
}

/// Build one record instance per row by calling `cls` positionally with the
/// schema-ordered cell values.
///
/// The shared body of every schema-driven translator: positional construction is
/// what makes the record type's field order the schema's field order, which is the
/// invariant `verify_schema_alignment` and `test_schema_alignment.py` pin.
fn translate_by_schema(
    py: Python<'_>,
    batch: &RecordBatch,
    schema: &arrow::datatypes::Schema,
    what: &str,
    cls: &Bound<'_, PyAny>,
) -> PyResult<Vec<Py<PyAny>>> {
    let n = batch.num_rows();
    if n == 0 {
        return Ok(Vec::new());
    }
    translate_with(py, batch, schema, what, cls, false)
}

fn translate_with_absent(
    py: Python<'_>,
    batch: &RecordBatch,
    schema: &arrow::datatypes::Schema,
    what: &str,
    cls: &Bound<'_, PyAny>,
    required: &[&str],
) -> PyResult<Vec<Py<PyAny>>> {
    let n = batch.num_rows();
    if n == 0 {
        return Ok(Vec::new());
    }
    let accessors = SchemaBatchColumns::from_batch(batch, schema, what, true, required)?;
    let mut out = Vec::with_capacity(n);
    for row in 0..n {
        let mut args = Vec::with_capacity(accessors.len());
        for accessor in accessors.iter() {
            args.push(accessor.value(py, row)?);
        }
        let tuple = PyTuple::new(py, args)?;
        out.push(cls.call1(tuple)?.unbind());
    }
    Ok(out)
}

fn translate_with(
    py: Python<'_>,
    batch: &RecordBatch,
    schema: &arrow::datatypes::Schema,
    what: &str,
    cls: &Bound<'_, PyAny>,
    fill_missing: bool,
) -> PyResult<Vec<Py<PyAny>>> {
    let n = batch.num_rows();
    if n == 0 {
        return Ok(Vec::new());
    }
    let accessors = SchemaBatchColumns::from_batch_strict(batch, schema, what, fill_missing)?;
    let mut out = Vec::with_capacity(n);
    for row in 0..n {
        let mut args = Vec::with_capacity(accessors.len());
        for accessor in accessors.iter() {
            args.push(accessor.value(py, row)?);
        }
        let tuple = PyTuple::new(py, args)?;
        out.push(cls.call1(tuple)?.unbind());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::translate_gwas_batch;
    use arrow::array::{Float64Array, RecordBatch, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use pyo3::prelude::*;
    use pyo3::types::PyModule;
    use pyo3_arrow::PyRecordBatch;
    use std::sync::Arc;

    /// The dataclass, not the package: importing `empiroar.results` loads
    /// the extension module, which this unit test has not built.
    fn install_gwas_record_class(py: Python<'_>) {
        let source = r#"
import dataclasses

@dataclasses.dataclass(frozen=True)
class GwasResultRecord:
    genetic_entity_id: str
    phenotype_id: str
    sample_set_id: str
    chrom: str
    position: int
    effect_allele: str | None = None
    other_allele: str | None = None
    p_value: float | None = None
    score_p_value: float | None = None
    firth_p_value: float | None = None
    spa_p_value: float | None = None
    fe_p_value: float | None = None
    chi_square: float | None = None
    neg_log10_p_value: float | None = None
    error_details: str | None = None
    error_kind: str | None = None
    score_beta: float | None = None
    firth_beta: float | None = None
    score_odds_ratio: float | None = None
    firth_odds_ratio: float | None = None
    contingency_odds_ratio: float | None = None
    standard_error: float | None = None
    regression_type: str | None = None
    n_alt_cases: int | None = None
    n_alt_controls: int | None = None
    n_ref_cases: int | None = None
    n_ref_controls: int | None = None
    n_samples: int | None = None
    n_cases: int | None = None
    n_controls: int | None = None
    n_alt_alleles: int | None = None
    n_ref_alleles: int | None = None
    aaf: float | None = None
    aaf_cases: float | None = None
    aaf_controls: float | None = None
    min_cell_count: int | None = None
    n_gt_missing: int | None = None
    forced_firth: bool | None = None
    forced_firth_attempted: bool | None = None
    odds_ratio: float | None = None
    beta: float | None = None
"#;
        let records_mod = PyModule::from_code(
            py,
            std::ffi::CString::new(source).unwrap().as_c_str(),
            c"results.py",
            c"empiroar.results.records.results",
        )
        .unwrap();
        let parent = PyModule::new(py, "empiroar").unwrap();
        let results = PyModule::new(py, "empiroar.results").unwrap();
        let records_pkg = PyModule::new(py, "empiroar.results.records").unwrap();
        records_pkg.setattr("results", &records_mod).unwrap();
        results.setattr("records", &records_pkg).unwrap();
        parent.setattr("results", &results).unwrap();
        let modules = PyModule::import(py, "sys")
            .unwrap()
            .getattr("modules")
            .unwrap();
        modules.set_item("empiroar", &parent).unwrap();
        modules.set_item("empiroar.results", &results).unwrap();
        modules
            .set_item("empiroar.results.records", &records_pkg)
            .unwrap();
        modules
            .set_item("empiroar.results.records.results", &records_mod)
            .unwrap();
    }

    /// An older file that predates a canonical nullable column. pyarrow
    /// null-fills a projected missing field; the translator must do the same
    /// rather than refuse the batch.
    #[test]
    fn missing_canonical_column_is_null_filled() {
        Python::initialize();
        let schema = Arc::new(Schema::new(vec![
            Field::new("genetic_entity_id", DataType::Utf8, false),
            Field::new("phenotype_id", DataType::Utf8, false),
            Field::new("sample_set_id", DataType::Utf8, false),
            Field::new("chrom", DataType::Utf8, false),
            Field::new("position", DataType::UInt32, false),
            Field::new("p_value", DataType::Float64, false),
            Field::new("regression_type", DataType::Utf8, false),
            Field::new("n_alt_cases", DataType::UInt32, false),
            Field::new("n_alt_controls", DataType::UInt32, false),
            Field::new("n_ref_cases", DataType::UInt32, false),
            Field::new("n_ref_controls", DataType::UInt32, false),
            Field::new("n_samples", DataType::UInt32, false),
            Field::new("n_cases", DataType::UInt32, false),
            Field::new("n_controls", DataType::UInt32, false),
            Field::new("n_alt_alleles", DataType::UInt32, false),
            Field::new("n_ref_alleles", DataType::UInt32, false),
            Field::new("min_cell_count", DataType::UInt32, false),
            Field::new("n_gt_missing", DataType::UInt32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["chr1:1:A:G"])),
                Arc::new(StringArray::from(vec!["height"])),
                Arc::new(StringArray::from(vec!["eur"])),
                Arc::new(StringArray::from(vec!["chr1"])),
                Arc::new(UInt32Array::from(vec![1])),
                Arc::new(Float64Array::from(vec![0.01])),
                Arc::new(StringArray::from(vec!["ScoreTest"])),
                Arc::new(UInt32Array::from(vec![1])),
                Arc::new(UInt32Array::from(vec![2])),
                Arc::new(UInt32Array::from(vec![3])),
                Arc::new(UInt32Array::from(vec![4])),
                Arc::new(UInt32Array::from(vec![10])),
                Arc::new(UInt32Array::from(vec![2])),
                Arc::new(UInt32Array::from(vec![8])),
                Arc::new(UInt32Array::from(vec![3])),
                Arc::new(UInt32Array::from(vec![7])),
                Arc::new(UInt32Array::from(vec![1])),
                Arc::new(UInt32Array::from(vec![0])),
            ],
        )
        .unwrap();

        Python::attach(|py| {
            install_gwas_record_class(py);
            let wrapped = PyRecordBatch::new(batch);
            let records = translate_gwas_batch(py, wrapped).expect("older file must translate");
            assert_eq!(records.len(), 1);
            let record = records[0].bind(py);
            assert!(record.getattr("beta").unwrap().is_none());
            assert!(record.getattr("aaf").unwrap().is_none());
            assert!(record.getattr("aaf_cases").unwrap().is_none());
            assert!(record.getattr("aaf_controls").unwrap().is_none());
            assert!(record.getattr("error_kind").unwrap().is_none());
            assert_eq!(
                record.getattr("genetic_entity_id").unwrap().to_string(),
                "chr1:1:A:G"
            );
        });
    }

    /// `genetic_entity_id` and `position` have no value to invent. `p_value` is
    /// also absent, so the error must name the required column rather than
    /// filling every gap.
    #[test]
    fn missing_required_column_is_an_error() {
        Python::initialize();
        let schema = Arc::new(Schema::new(vec![
            Field::new("phenotype_id", DataType::Utf8, false),
            Field::new("sample_set_id", DataType::Utf8, false),
            Field::new("chrom", DataType::Utf8, false),
            Field::new("position", DataType::UInt32, false),
            Field::new("regression_type", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["height"])),
                Arc::new(StringArray::from(vec!["eur"])),
                Arc::new(StringArray::from(vec!["chr1"])),
                Arc::new(UInt32Array::from(vec![1])),
                Arc::new(StringArray::from(vec!["ScoreTest"])),
            ],
        )
        .unwrap();

        Python::attach(|py| {
            install_gwas_record_class(py);
            let wrapped = PyRecordBatch::new(batch);
            let err = translate_gwas_batch(py, wrapped)
                .expect_err("a missing required column must not construct a record");
            let message = err.to_string();
            assert!(
                message.contains("genetic_entity_id"),
                "error should name the missing required column: {message}"
            );
        });
    }

    /// A subset file may omit `p_value` and `beta`. Those fields are optional
    /// on the record, so the row translates with both as None.
    #[test]
    fn missing_optional_columns_translate_as_none() {
        Python::initialize();
        let schema = Arc::new(Schema::new(vec![
            Field::new("genetic_entity_id", DataType::Utf8, false),
            Field::new("phenotype_id", DataType::Utf8, false),
            Field::new("sample_set_id", DataType::Utf8, false),
            Field::new("chrom", DataType::Utf8, false),
            Field::new("position", DataType::UInt32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["chr1:1:A:G"])),
                Arc::new(StringArray::from(vec!["height"])),
                Arc::new(StringArray::from(vec!["eur"])),
                Arc::new(StringArray::from(vec!["chr1"])),
                Arc::new(UInt32Array::from(vec![1])),
            ],
        )
        .unwrap();

        Python::attach(|py| {
            install_gwas_record_class(py);
            let wrapped = PyRecordBatch::new(batch);
            let records = translate_gwas_batch(py, wrapped)
                .expect("a subset batch with the required columns must translate");
            assert_eq!(records.len(), 1);
            let record = records[0].bind(py);
            assert!(record.getattr("p_value").unwrap().is_none());
            assert!(record.getattr("beta").unwrap().is_none());
            assert_eq!(
                record
                    .getattr("position")
                    .unwrap()
                    .extract::<u32>()
                    .unwrap(),
                1
            );
        });
    }
}

/// Translate an `mr_results` `pyarrow.RecordBatch` into `MrResultRecord` instances.
///
/// **A prototype table**: the schema may gain, lose, or rename columns without a
/// deprecation cycle. Because this is schema-driven, such a change needs no edit
/// here — only in the Python record type, which `test_schema_alignment.py` pins.
#[cfg(feature = "experimental")]
#[pyfunction]
pub fn translate_mr_batch(py: Python<'_>, batch: PyRecordBatch) -> PyResult<Vec<Py<PyAny>>> {
    let batch: RecordBatch = batch.into_inner();
    let schema = empiroar::experimental::causal_inference::mr_results_schema();
    let cls = mr_result_record_class(py)?.clone();
    translate_by_schema(py, &batch, &schema, "mr-results", &cls)
}

/// Translate an `mr_instruments` `pyarrow.RecordBatch` into `MrInstrumentRecord`
/// instances. Prototype, as above.
#[cfg(feature = "experimental")]
#[pyfunction]
pub fn translate_mr_instruments_batch(
    py: Python<'_>,
    batch: PyRecordBatch,
) -> PyResult<Vec<Py<PyAny>>> {
    let batch: RecordBatch = batch.into_inner();
    let schema = empiroar::experimental::causal_inference::mr_instruments_results_schema();
    let cls = mr_instrument_record_class(py)?.clone();
    translate_by_schema(py, &batch, &schema, "mr-instruments", &cls)
}
