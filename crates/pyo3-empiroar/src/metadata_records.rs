//! Frozen PyO3 payload records for run metadata's `analysis_specific` nests.
//!
//! The engines (`empiroar-ld`, `empiroar-pheno-analysis`,
//! `empiroar-causal-inference`) return a typed summary struct from every run,
//! and the v2 run-metadata envelope persists those structs under
//! `analysis_specific`. This module is the single Python-visible type
//! system for the record payloads:
//!
//! - The six **native records** — `LdChromosomeStats`,
//!   `LdReportSummary`, `LdPruneChromosomeStats`,
//!   `LdPruneSampleSetSummary`, `LdClumpUnitSummary`, and
//!   `PairwiseMrCounts` — each **own their engine value**, so the Rust
//!   serde implementation (field names, defaults, enum spellings) is the
//!   only serialization authority for them. There is deliberately no
//!   second hand-copy of the field list to drift; the Python dataclass
//!   mirrors this module replaced were exactly that, and drifted.
//!
//! Pheno-assoc and MR have no record classes here: their engines' summary
//! structs duplicate the richer fields their envelopes already persist
//! (`total_results_count`, `sample_sets`, `counts`, `inputs`, `outputs`,
//! `error_summary`), so no summary projection is kept for them. The MR
//! envelope's `counts` is the native MR type, `PairwiseMrCounts`.
//!
//! The mapping surface (`from_dict` / `to_dict`) is what `empiroar.results`
//! metadata building rides on, and its contract is the **canonical serde
//! wire shape**, not an echo of the input dictionary:
//!
//! - `to_dict()` serializes the owned engine value through serde, so
//!   defaults may add keys and unknown input keys do not survive.
//! - Engine-only wire fields are preserved even where no individual Python
//!   getter exists (e.g. the report's `skipped_partitions`).
//! - `per_chromosome: Vec<(String, ChromosomeStats)>` serializes as arrays
//!   of two-element arrays, while its Python getter keeps the nested-native
//!   `(str, stats)` tuple shape the old dataclass surface carried.
//! - Returned mappings are detached snapshots: they are rebuilt from the
//!   engine value on every access, so mutating one can never reach the
//!   stored value.
//! - `from_dict` converts JSON-compatible Python values to
//!   `serde_json::Value` and deserializes the engine struct: unknown keys
//!   are ignored, required fields still fail, engine serde defaults fill
//!   omitted fields, and invalid payloads raise a `ValueError` naming the
//!   engine type. See [`py_to_json_value`] for the exactness rules (bool is
//!   never an int, integer precision is never truncated, NaN / infinity
//!   are rejected, and nesting is bounded so cycles fail as errors rather
//!   than stack overflows).
//!
//! `from_json` stays on `LdReportSummary` and `PairwiseMrCounts` as
//! serde-backed conveniences sharing that deserialization.
//!
//! Three conversion decisions are deliberate:
//!
//! - enum-valued engine fields surface as their serde snake_case strings
//!   (`PruneMode::ApproxMis` -> `"approx_mis"`), derived through serde
//!   itself so the enums' rename attributes stay the single source.
//! - `variant_qc` and the error-count maps surface as plain dicts, matching
//!   the old stance of not re-modeling the engine's resolved threshold /
//!   error taxonomy types in Python.
//! - Payload `description` getters stay (they predate the envelope owning
//!   descriptions) but always return `None`, and canonical serialization
//!   never invents a payload `description` key: the envelope owns it.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
// `IntoPyObject` for `bool`/`&str` returns `Borrowed`, whose `into_any` /
// `unbind` live on this trait rather than on an inherent `Bound` method;
// `PyTypeInfo` carries `type_object`, which the prelude does not export.
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyMapping, PyString, PyTuple, PyType};
use pyo3::{BoundObject, PyTypeInfo};

#[cfg(feature = "experimental")]
use empiroar::experimental::causal_inference::runner::CausalCounts as EnginePairwiseMrCounts;
use empiroar::ld::ld_clump::ClumpUnitSummary as EngineClumpUnitSummary;
use empiroar::ld::ld_prune::ChromosomeStats as EnginePruneChromosomeStats;
use empiroar::ld::ld_prune::SampleSetSummary as EngineSampleSetSummary;
use empiroar::ld::parquet_ld::LdChromosomeStats as EngineLdChromosomeStats;
use empiroar::ld::parquet_ld::LdReportSummary as EngineLdReportSummary;

/// The serde-serialized spelling of an enum-valued engine field: the
/// snake_case string the JSON payloads carry (`"r2_dprime"`,
/// `"approx_mis"`, `"on"`).
///
/// Routed through `serde_json` so the enums' `rename_all` attributes remain
/// the single source of these strings — hand-transcribing the variants here
/// is how the config spellings (`"r2,dprime"`) would sneak back in.
fn serde_enum_string<T: serde::Serialize + ?Sized>(value: &T) -> PyResult<String> {
    match serde_json::to_value(value) {
        Ok(serde_json::Value::String(name)) => Ok(name),
        Ok(other) => Err(PyValueError::new_err(format!(
            "engine enum field did not serialize to a string: {other}"
        ))),
        Err(error) => Err(PyValueError::new_err(format!(
            "failed to serialize engine enum field: {error}"
        ))),
    }
}

/// A `serde_json` value as a plain Python object (null / bool / int / float /
/// str / list / dict) — the shape the JSON round trip used to produce.
pub(crate) fn json_array_to_py(py: Python<'_>, value: &serde_json::Value) -> PyResult<Py<PyAny>> {
    json_value_to_py(py, value)
}

fn json_value_to_py(py: Python<'_>, value: &serde_json::Value) -> PyResult<Py<PyAny>> {
    Ok(match value {
        serde_json::Value::Null => py.None(),
        serde_json::Value::Bool(value) => (*value).into_pyobject(py)?.into_any().unbind(),
        serde_json::Value::Number(value) => {
            if let Some(value) = value.as_u64() {
                value.into_pyobject(py)?.into_any().unbind()
            } else if let Some(value) = value.as_i64() {
                value.into_pyobject(py)?.into_any().unbind()
            } else {
                let value = value
                    .as_f64()
                    .expect("a serde_json number is u64, i64, or f64");
                value.into_pyobject(py)?.into_any().unbind()
            }
        }
        serde_json::Value::String(value) => value.into_pyobject(py)?.into_any().unbind(),
        serde_json::Value::Array(values) => {
            let list = PyList::empty(py);
            for item in values {
                list.append(json_value_to_py(py, item)?)?;
            }
            list.into_any().unbind()
        }
        serde_json::Value::Object(map) => {
            let dict = PyDict::new(py);
            for (key, item) in map {
                dict.set_item(key, json_value_to_py(py, item)?)?;
            }
            dict.into_any().unbind()
        }
    })
}

/// A serializable engine mapping field as a Python dict: the JSON object the
/// old round trip produced, key for key.
///
/// Used for `variant_qc` (the resolved QC thresholds, kept as a plain
/// mapping to stay forward-compatible with the engine's config type) and
/// the error-count maps.
fn engine_mapping_to_py_dict<T: serde::Serialize + ?Sized>(
    py: Python<'_>,
    value: &T,
) -> PyResult<Py<PyDict>> {
    match serde_json::to_value(value) {
        Ok(serde_json::Value::Object(map)) => {
            let dict = PyDict::new(py);
            for (key, item) in map {
                dict.set_item(key, json_value_to_py(py, &item)?)?;
            }
            Ok(dict.unbind())
        }
        Ok(other) => Err(PyValueError::new_err(format!(
            "engine mapping field did not serialize to an object: {other}"
        ))),
        Err(error) => Err(PyValueError::new_err(format!(
            "failed to serialize engine mapping field: {error}"
        ))),
    }
}

/// A best-effort human-readable label for a Python value's type, for
/// rejection errors (a type object's name cannot realistically fail).
fn value_type_label(value: &Bound<'_, PyAny>) -> String {
    value
        .get_type()
        .name()
        .map(|name| name.to_string())
        .unwrap_or_else(|_| "<unknown type>".to_string())
}

/// The string key of a JSON object member, or an error naming what arrived.
fn mapping_key_string(key: &Bound<'_, PyAny>) -> PyResult<String> {
    // `String` extraction succeeds only for `str` (subclasses included), so
    // a failure here is precisely a non-string key.
    if let Ok(text) = key.extract::<String>() {
        return Ok(text);
    }
    Err(PyValueError::new_err(format!(
        "mapping keys must be strings, got a key of type {}",
        value_type_label(key)
    )))
}

/// The maximum collection nesting the value walk descends.
///
/// Engine payload records are flat — the deepest legit shape is a prune
/// sample set's `per_chromosome` pair arrays at six levels — so anything
/// beyond this bound is a self-referential collection or an absurd nesting,
/// neither of which is JSON-compatible. The walk's recursion is pure Rust
/// (no Python frame per level), so Python's own recursion limit never
/// fires: unguarded, a cycle overflows the native stack and aborts the
/// process. The bound turns both cases into a useful `ValueError` instead,
/// with ten times the headroom any real payload needs.
const MAX_NESTING_DEPTH: usize = 64;

/// Convert a JSON-compatible Python value to a `serde_json::Value`.
///
/// PyO3's `serde` support is deliberately not enabled (no new dependency
/// surface), so this hand-written bridge is the whole Python-to-serde
/// direction. It accepts what Python's own `json` module accepts: `None`,
/// `bool`, `int`, `float`, `str`, mappings with string keys (plain dicts
/// and anything `collections.abc.Mapping` accepts), and lists / tuples.
/// The checks are subclass-aware (`isinstance`, not exact type), so int /
/// str / mapping protocol implementors behave as their base types.
///
/// Two orderings are exactness requirements, not conveniences:
///
/// - `bool` is checked before `int` because Python's `bool` subclasses
///   `int`; a boolean must never land in a JSON integer field.
/// - integers convert through `i64` then `u64` only: a Python int beyond
///   that range is rejected rather than truncated or coerced to a float,
///   and `serde_json::Number::from_f64` returning `None` rejects the NaN /
///   infinity values Python floats can carry but canonical JSON cannot.
///
/// Collections are walked with a nesting bound ([`MAX_NESTING_DEPTH`]):
/// cycles and absurd nesting fail fast with a `ValueError` rather than
/// overflowing the native stack.
fn py_to_json_value(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    py_to_json_value_at_depth(py, value, 0)
}

/// The bounded worker behind [`py_to_json_value`]; `depth` counts the
/// collection levels already entered.
fn py_to_json_value_at_depth(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    depth: usize,
) -> PyResult<serde_json::Value> {
    if depth > MAX_NESTING_DEPTH {
        return Err(PyValueError::new_err(format!(
            "payload nesting exceeds {MAX_NESTING_DEPTH} levels; a \
             self-referential collection is not JSON-compatible"
        )));
    }
    if value.is_none() {
        return Ok(serde_json::Value::Null);
    }
    // bool before int: `True` is an `int` instance in Python.
    if value.is_instance_of::<PyBool>() {
        return Ok(serde_json::Value::Bool(value.extract::<bool>()?));
    }
    if value.is_instance(&PyInt::type_object(py))? {
        if let Ok(value) = value.extract::<i64>() {
            return Ok(serde_json::Value::Number(value.into()));
        }
        if let Ok(value) = value.extract::<u64>() {
            return Ok(serde_json::Value::Number(value.into()));
        }
        return Err(PyValueError::new_err(
            "integer does not fit in a JSON number (i64/u64 range)",
        ));
    }
    if value.is_instance(&PyFloat::type_object(py))? {
        let value = value.extract::<f64>()?;
        let number = serde_json::Number::from_f64(value).ok_or_else(|| {
            PyValueError::new_err("float is not finite; JSON cannot carry NaN or infinity")
        })?;
        return Ok(serde_json::Value::Number(number));
    }
    if value.is_instance(&PyString::type_object(py))? {
        return Ok(serde_json::Value::String(value.extract::<String>()?));
    }
    // Mappings: plain dicts are the fast path every `json.loads` payload
    // takes; anything registered with `collections.abc.Mapping` goes
    // through the protocol instead.
    if let Ok(dict) = value.cast::<PyDict>() {
        let mut map = serde_json::Map::new();
        for (key, item) in dict.iter() {
            let key = mapping_key_string(&key)?;
            map.insert(key, py_to_json_value_at_depth(py, &item, depth + 1)?);
        }
        return Ok(serde_json::Value::Object(map));
    }
    if value.is_instance_of::<PyMapping>() {
        // `is_type_of` above verified the mapping protocol, so the cast
        // cannot fail.
        let mapping = value
            .cast::<PyMapping>()
            .expect("is_instance_of verified the mapping protocol");
        let mut map = serde_json::Map::new();
        for key in mapping.keys()?.iter() {
            let key = mapping_key_string(&key)?;
            let item = mapping.get_item(&key)?;
            map.insert(key, py_to_json_value_at_depth(py, &item, depth + 1)?);
        }
        return Ok(serde_json::Value::Object(map));
    }
    if value.is_instance(&PyList::type_object(py))?
        || value.is_instance(&PyTuple::type_object(py))?
    {
        let mut items = Vec::new();
        for item in value.try_iter()? {
            items.push(py_to_json_value_at_depth(py, &item?, depth + 1)?);
        }
        return Ok(serde_json::Value::Array(items));
    }
    Err(PyValueError::new_err(format!(
        "unsupported value of type {} in a JSON-compatible payload",
        value_type_label(value)
    )))
}

/// Deserialize an engine payload from a JSON-compatible Python mapping.
///
/// The input must be a mapping (the top-level record shape); nested values
/// are converted by [`py_to_json_value`]. A `ValueError` (the exception
/// Python's own JSON parsing raises, rather than `EmpiroarError`) names the
/// engine type on any failure: this is input validation, not an engine
/// failure.
fn engine_payload_from_py_mapping<T: serde::de::DeserializeOwned>(
    engine_type: &str,
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<T> {
    if !mapping.is_instance_of::<PyMapping>() {
        return Err(PyValueError::new_err(format!(
            "expected a mapping of JSON-compatible values, got {}",
            value_type_label(mapping)
        )));
    }
    let value = py_to_json_value(py, mapping)?;
    serde_json::from_value(value).map_err(|error| payload_error(engine_type, error))
}

/// Serialize an owned engine value to the canonical Python mapping.
fn engine_payload_to_py<T: serde::Serialize + ?Sized>(
    py: Python<'_>,
    engine_type: &str,
    value: &T,
) -> PyResult<Py<PyAny>> {
    match serde_json::to_value(value) {
        Ok(value) => json_value_to_py(py, &value),
        Err(error) => Err(PyValueError::new_err(format!(
            "failed to serialize {engine_type} payload: {error}"
        ))),
    }
}

/// The error for a payload that is not the shape the engine struct
/// serializes. A `ValueError` (the exception Python's own JSON parsing
/// raises) rather than `EmpiroarError`: this is input validation, not an
/// engine failure.
fn payload_error(engine_type: &str, error: serde_json::Error) -> PyErr {
    PyValueError::new_err(format!("failed to parse {engine_type} payload: {error}"))
}

/// Deserialize an engine payload, naming the engine type in the error.
///
/// `DeserializeOwned` keeps the payload from borrowing into the value: the
/// classmethods return `Py<Self>` handles whose lifetime the pymethods
/// machinery anchors at `'static`, which a borrowing `from_str` bound
/// cannot satisfy.
fn parse_engine_payload<T: serde::de::DeserializeOwned>(
    engine_type: &str,
    raw: &str,
) -> PyResult<T> {
    serde_json::from_str(raw).map_err(|error| payload_error(engine_type, error))
}

/// Per-chromosome counters from a window LD report.
///
/// Owns the engine's per-chromosome struct, so `to_dict` serializes it
/// directly; the pre-QC counters (`input`, `dropped_qc`,
/// `unique_variants`) default to 0 on older payloads that predate them.
#[pyclass(frozen, module = "empiroar.core._empiroar")]
pub struct LdChromosomeStats {
    engine: EngineLdChromosomeStats,
}

impl LdChromosomeStats {
    /// Wrap one engine per-chromosome summary.
    pub(crate) fn from_engine(engine: &EngineLdChromosomeStats) -> Self {
        Self {
            engine: engine.clone(),
        }
    }
}

#[pymethods]
impl LdChromosomeStats {
    /// Build one per-chromosome record from a JSON-compatible mapping.
    ///
    /// Args:
    ///     data: the mapping a run's metadata carries for this chromosome.
    ///         Unknown keys are ignored; omitted fields fall back to the
    ///         engine serde defaults (0 for the pre-QC counters).
    #[classmethod]
    fn from_dict<'py>(
        _cls: &Bound<'py, PyType>,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
    ) -> PyResult<Self> {
        let engine: EngineLdChromosomeStats =
            engine_payload_from_py_mapping("LdChromosomeStats", py, data)?;
        Ok(Self::from_engine(&engine))
    }

    /// The canonical serde wire shape, as a detached mapping.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        engine_payload_to_py(py, "LdChromosomeStats", &self.engine)
    }

    /// Chromosome name as written by the engine (`"chr1"`).
    #[getter]
    fn chromosome(&self) -> &str {
        &self.engine.chromosome
    }

    /// Variants on this chromosome that survived QC.
    #[getter]
    fn qc_pass(&self) -> usize {
        self.engine.qc_pass
    }

    /// Pairs this chromosome emitted into the report table.
    #[getter]
    fn pairs_emitted(&self) -> usize {
        self.engine.pairs_emitted
    }

    /// In-window pair evaluations performed on this chromosome.
    #[getter]
    fn comparisons(&self) -> u64 {
        self.engine.comparisons
    }

    /// Pair evaluations that took a packed-plane kernel.
    #[getter]
    fn dense_packed_pairs(&self) -> u64 {
        self.engine.dense_packed_pairs
    }

    /// `dense_packed_pairs` that took the fused has-missing kernel.
    #[getter]
    fn dense_packed_missing_pairs(&self) -> u64 {
        self.engine.dense_packed_missing_pairs
    }

    /// Pair evaluations routed to the bitset-missing fast path.
    #[getter]
    fn bitset_missing_pairs(&self) -> u64 {
        self.engine.bitset_missing_pairs
    }

    /// Pair evaluations that took the canonical croaring path.
    #[getter]
    fn sparse_pairs(&self) -> u64 {
        self.engine.sparse_pairs
    }

    /// Pairs skipped because the genotype r² upper bound was below the gate.
    #[getter]
    fn r2_bound_skipped(&self) -> u64 {
        self.engine.r2_bound_skipped
    }

    /// Pre-QC decoded variants on this chromosome; 0 on older payloads.
    #[getter]
    fn input(&self) -> usize {
        self.engine.input
    }

    /// Variants removed by QC on this chromosome; 0 on older payloads.
    #[getter]
    fn dropped_qc(&self) -> usize {
        self.engine.dropped_qc
    }

    /// Distinct variants in at least one emitted pair; 0 on older payloads.
    #[getter]
    fn unique_variants(&self) -> usize {
        self.engine.unique_variants
    }
}

/// Aggregate summary of a window pairwise LD report (`empiroar ld`).
///
/// Enum-valued fields (`metrics`, `dense_fast_path`, `pack_mode`) carry the
/// engine's serde snake_case spellings, which are **not** always identical to
/// the config kwarg / CLI-flag strings: `metrics="r2,dprime"` (config)
/// surfaces here as `"r2_dprime"`. Single-word variants (`"r2"`, `"auto"`,
/// `"on"`, `"off"`, `"all"`, `"gated"`) coincide with the config strings.
///
/// `to_dict` emits the engine's `skipped_partitions` even though no
/// individual getter exists for it: the canonical wire shape preserves
/// engine-only fields.
#[pyclass(frozen, module = "empiroar.core._empiroar")]
pub struct LdReportSummary {
    engine: EngineLdReportSummary,
}

impl LdReportSummary {
    /// Wrap the engine's run summary.
    pub(crate) fn from_engine(engine: &EngineLdReportSummary) -> Self {
        Self {
            engine: engine.clone(),
        }
    }
}

#[pymethods]
impl LdReportSummary {
    /// Parse one serialized engine `LdReportSummary` payload.
    ///
    /// Accepts the JSON a run returns and records, including older payloads
    /// that predate the defaulted fields; absent fields fall back to the
    /// same defaults the engine serde applies. Unknown keys are ignored.
    #[classmethod]
    fn from_json<'py>(_cls: &Bound<'py, PyType>, _py: Python<'py>, raw: &str) -> PyResult<Self> {
        let engine: EngineLdReportSummary = parse_engine_payload("LdReportSummary", raw)?;
        Ok(Self::from_engine(&engine))
    }

    /// Build the report summary from a JSON-compatible mapping.
    ///
    /// Args:
    ///     data: the `analysis_specific.summary` mapping a run's metadata
    ///         carries. Unknown keys are ignored; omitted fields fall back
    ///         to the engine serde defaults.
    #[classmethod]
    fn from_dict<'py>(
        _cls: &Bound<'py, PyType>,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
    ) -> PyResult<Self> {
        let engine: EngineLdReportSummary =
            engine_payload_from_py_mapping("LdReportSummary", py, data)?;
        Ok(Self::from_engine(&engine))
    }

    /// The canonical serde wire shape, as a detached mapping.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        engine_payload_to_py(py, "LdReportSummary", &self.engine)
    }

    /// Window half-width in kilobases.
    #[getter]
    fn window_kb(&self) -> u32 {
        self.engine.window_kb
    }

    /// Window width in variants.
    #[getter]
    fn window_variants(&self) -> usize {
        self.engine.window_variants
    }

    /// The r² emission gate; `None` when the run gated on D' alone.
    #[getter]
    fn window_r2(&self) -> Option<f64> {
        self.engine.window_r2
    }

    /// The metrics the run computed, as the engine's serde string.
    #[getter]
    fn metrics(&self) -> PyResult<String> {
        serde_enum_string(&self.engine.metrics)
    }

    /// The dense-fast-path policy, as the engine's serde string.
    #[getter]
    fn dense_fast_path(&self) -> PyResult<String> {
        serde_enum_string(&self.engine.dense_fast_path)
    }

    /// Resolved boolean form of the dense-fast-path policy.
    #[getter]
    fn dense_fast_path_enabled(&self) -> bool {
        self.engine.dense_fast_path_enabled
    }

    /// Which variants the run packed when the fast path was on.
    #[getter]
    fn pack_mode(&self) -> PyResult<String> {
        serde_enum_string(&self.engine.pack_mode)
    }

    /// Samples that entered the LD computation.
    #[getter]
    fn sample_count_for_ld(&self) -> u32 {
        self.engine.sample_count_for_ld
    }

    /// Pairs emitted across all chromosomes.
    #[getter]
    fn total_pairs(&self) -> usize {
        self.engine.total_pairs
    }

    /// In-window pair evaluations across all chromosomes.
    #[getter]
    fn total_comparisons(&self) -> u64 {
        self.engine.total_comparisons
    }

    /// Pair evaluations skipped by the genotype r² upper bound.
    #[getter]
    fn total_r2_bound_skipped(&self) -> u64 {
        self.engine.total_r2_bound_skipped
    }

    /// The r² bound skip mode the scan applied (`exact`, `fast` or `off`);
    /// `off` whenever the run emitted D' or had no positive r² gate.
    #[getter]
    fn r2_bound_skip(&self) -> String {
        self.engine.r2_bound_skip.as_str().to_string()
    }

    /// Per-chromosome counters, as fresh nested records.
    ///
    /// Each access rebuilds the wrappers from the owned engine value, so
    /// the returned records are detached snapshots of it.
    #[getter]
    fn per_chromosome(&self, py: Python<'_>) -> PyResult<Vec<Py<LdChromosomeStats>>> {
        self.engine
            .per_chromosome
            .iter()
            .map(|stats| Py::new(py, LdChromosomeStats::from_engine(stats)))
            .collect()
    }

    /// Wall-clock seconds the engine took.
    #[getter]
    fn elapsed_seconds(&self) -> f64 {
        self.engine.elapsed_seconds
    }

    /// Engine package version that produced the run.
    #[getter]
    fn package_version(&self) -> &str {
        &self.engine.package_version
    }

    /// Index variants requested (0 for a classic all-by-all run).
    #[getter]
    fn index_variants_requested(&self) -> usize {
        self.engine.index_variants_requested
    }

    /// Requested index variants that were resident and QC-passing.
    #[getter]
    fn index_variants_matched(&self) -> usize {
        self.engine.index_variants_matched
    }

    /// Requested index variant IDs that never appeared, sorted.
    #[getter]
    fn index_variants_missing(&self) -> Vec<String> {
        self.engine.index_variants_missing.clone()
    }

    /// Pre-QC decoded variants across scanned chromosomes.
    #[getter]
    fn total_input(&self) -> usize {
        self.engine.total_input
    }

    /// Variants removed by QC across scanned chromosomes.
    #[getter]
    fn total_dropped_qc(&self) -> usize {
        self.engine.total_dropped_qc
    }

    /// Variants that survived QC and entered the window scan.
    #[getter]
    fn total_qc_pass(&self) -> usize {
        self.engine.total_qc_pass
    }

    /// Distinct variants appearing in at least one emitted pair.
    #[getter]
    fn total_unique_variants(&self) -> usize {
        self.engine.total_unique_variants
    }

    /// Unsigned `|D'|` OR gate; `None` when unset.
    #[getter]
    fn window_dprime(&self) -> Option<f64> {
        self.engine.window_dprime
    }

    /// Minor-referenced signed `D'` OR gate; `None` when unset.
    #[getter]
    fn window_dprime_minor(&self) -> Option<f64> {
        self.engine.window_dprime_minor
    }

    /// ALT-referenced signed `D'` OR gate; `None` when unset.
    #[getter]
    fn window_dprime_signed(&self) -> Option<f64> {
        self.engine.window_dprime_signed
    }
}

/// Per-chromosome counters from an LD pruning run.
///
/// Owns the engine's per-chromosome struct; every counter except
/// `input`/`qc_pass`/`kept`/`pruned` defaults on older payloads.
#[pyclass(frozen, module = "empiroar.core._empiroar")]
pub struct LdPruneChromosomeStats {
    engine: EnginePruneChromosomeStats,
}

impl LdPruneChromosomeStats {
    /// Wrap one engine per-chromosome prune summary.
    pub(crate) fn from_engine(engine: &EnginePruneChromosomeStats) -> Self {
        Self {
            engine: engine.clone(),
        }
    }
}

#[pymethods]
impl LdPruneChromosomeStats {
    /// Build one per-chromosome record from a JSON-compatible mapping.
    ///
    /// Args:
    ///     data: the chromosome's stats mapping inside a sample set's
    ///         `per_chromosome` pair. Unknown keys are ignored; omitted
    ///         counters fall back to the engine serde defaults.
    #[classmethod]
    fn from_dict<'py>(
        _cls: &Bound<'py, PyType>,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
    ) -> PyResult<Self> {
        let engine: EnginePruneChromosomeStats =
            engine_payload_from_py_mapping("ChromosomeStats", py, data)?;
        Ok(Self::from_engine(&engine))
    }

    /// The canonical serde wire shape, as a detached mapping.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        engine_payload_to_py(py, "ChromosomeStats", &self.engine)
    }

    /// Pre-QC decoded variants on this chromosome.
    #[getter]
    fn input(&self) -> usize {
        self.engine.input
    }

    /// Variants on this chromosome that survived QC.
    #[getter]
    fn qc_pass(&self) -> usize {
        self.engine.qc_pass
    }

    /// Variants the run retained.
    #[getter]
    fn kept(&self) -> usize {
        self.engine.kept
    }

    /// Variants the run pruned.
    #[getter]
    fn pruned(&self) -> usize {
        self.engine.pruned
    }

    /// In-window pair evaluations performed.
    #[getter]
    fn comparisons(&self) -> u64 {
        self.engine.comparisons
    }

    /// Pairs skipped because the partner was already pruned.
    #[getter]
    fn skipped_dead(&self) -> u64 {
        self.engine.skipped_dead
    }

    /// QC-passing variants for which the source built packed bit-planes.
    #[getter]
    fn dense_packed_variants(&self) -> u64 {
        self.engine.dense_packed_variants
    }

    /// Pair evaluations that took a packed-plane kernel.
    #[getter]
    fn dense_packed_pairs(&self) -> u64 {
        self.engine.dense_packed_pairs
    }

    /// `dense_packed_pairs` that took the fused has-missing kernel.
    #[getter]
    fn dense_packed_missing_pairs(&self) -> u64 {
        self.engine.dense_packed_missing_pairs
    }

    /// Pair evaluations that took the canonical croaring path.
    #[getter]
    fn sparse_pairs(&self) -> u64 {
        self.engine.sparse_pairs
    }

    /// QC-passing variants with a dense missings bitset.
    #[getter]
    fn miss_bitset_variants(&self) -> u64 {
        self.engine.miss_bitset_variants
    }

    /// Pair evaluations routed to the bitset-missing fast path.
    #[getter]
    fn bitset_missing_pairs(&self) -> u64 {
        self.engine.bitset_missing_pairs
    }

    /// Priority-MIS rounds to converge (0 for the greedy / parallel engines).
    #[getter]
    fn rounds(&self) -> u64 {
        self.engine.rounds
    }

    /// Pairs skipped by the genotype r² upper bound.
    #[getter]
    fn r2_bound_skipped(&self) -> u64 {
        self.engine.r2_bound_skipped
    }

    /// The `prune.in` this run wrote for the chromosome, forward-slashed
    /// and relative to the run's recorded `output_root`. Empty when this
    /// run wrote nothing here (a write-time skip) and on older payloads.
    #[getter]
    fn prune_in_path(&self) -> &str {
        &self.engine.receipt.prune_in_path
    }

    /// Same contract as [`Self::prune_in_path`], for `prune.out`.
    #[getter]
    fn prune_out_path(&self) -> &str {
        &self.engine.receipt.prune_out_path
    }

    /// Same contract as [`Self::prune_in_path`], for `clusters.tsv`.
    #[getter]
    fn clusters_path(&self) -> &str {
        &self.engine.receipt.clusters_path
    }
}

/// Per-sample-set summary of an LD pruning run (`empiroar ld-prune`).
///
/// Enum-valued fields (`prune_mode`, `dense_fast_path`, `tie_break`) carry
/// the engine's serde snake_case spellings, which are **not** always
/// identical to the config kwarg / CLI-flag strings: `prune_mode="approx-mis"`
/// (config) surfaces here as `"approx_mis"`, and `"parallel-tiling"` as
/// `"parallel_tiling"`. `"parallel"`/`"greedy"` coincide.
///
/// `variant_qc` stays a plain mapping (the resolved QC thresholds) to stay
/// forward-compatible with the engine's config type. `per_chromosome`
/// serializes as arrays of two-element arrays (the engine owns
/// `Vec<(String, ChromosomeStats)>`); the getter keeps the
/// `(name, stats)` nested-native tuple shape.
///
/// `description` is wrapper-only: the v2 envelope owns descriptions, the
/// getter stays for source compatibility and always returns `None`, and
/// canonical serialization never emits a payload `description` key.
#[pyclass(frozen, module = "empiroar.core._empiroar")]
pub struct LdPruneSampleSetSummary {
    engine: EngineSampleSetSummary,
    // Wrapper-only, always `None`: kept so the getter keeps its
    // signature. The engine struct has no such field, so `to_dict` cannot
    // invent one.
    description: Option<String>,
}

impl LdPruneSampleSetSummary {
    /// Wrap one engine per-sample-set summary.
    pub(crate) fn from_engine(engine: &EngineSampleSetSummary) -> Self {
        Self {
            engine: engine.clone(),
            description: None,
        }
    }
}

#[pymethods]
impl LdPruneSampleSetSummary {
    /// Build one sample-set summary from a JSON-compatible mapping.
    ///
    /// Args:
    ///     data: one entry of the `analysis_specific.sample_sets` list a
    ///         run's metadata carries. Unknown keys are ignored (a
    ///         `description` key among them — the envelope owns
    ///         descriptions); omitted fields fall back to the engine serde
    ///         defaults, including `variant_qc` for older payloads.
    #[classmethod]
    fn from_dict<'py>(
        _cls: &Bound<'py, PyType>,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
    ) -> PyResult<Self> {
        let engine: EngineSampleSetSummary =
            engine_payload_from_py_mapping("SampleSetSummary", py, data)?;
        Ok(Self::from_engine(&engine))
    }

    /// The canonical serde wire shape, as a detached mapping.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        engine_payload_to_py(py, "SampleSetSummary", &self.engine)
    }

    /// Sample set identifier the run pruned for.
    #[getter]
    fn sample_set_id(&self) -> &str {
        &self.engine.sample_set_id
    }

    /// r² pruning threshold.
    #[getter]
    fn r2_threshold(&self) -> f64 {
        self.engine.r2_threshold
    }

    /// Window half-width in kilobases.
    #[getter]
    fn window_kb(&self) -> u32 {
        self.engine.window_kb
    }

    /// Window width in variants.
    #[getter]
    fn window_variants(&self) -> usize {
        self.engine.window_variants
    }

    /// Scan strategy, as the engine's serde string.
    #[getter]
    fn prune_mode(&self) -> PyResult<String> {
        serde_enum_string(&self.engine.prune_mode)
    }

    /// Approx-MIS batch size (0 for the other engines).
    #[getter]
    fn prune_batch_size(&self) -> usize {
        self.engine.prune_batch_size
    }

    /// Approx-MIS prefetch depth.
    #[getter]
    fn prune_prefetch_depth(&self) -> usize {
        self.engine.prune_prefetch_depth
    }

    /// Approx-MIS decode width.
    #[getter]
    fn prune_decode_width(&self) -> usize {
        self.engine.prune_decode_width
    }

    /// Parallel-tiling tile block count.
    #[getter]
    fn prune_tile_blocks(&self) -> usize {
        self.engine.prune_tile_blocks
    }

    /// Parallel-tiling halo block count.
    #[getter]
    fn prune_tile_halo_blocks(&self) -> usize {
        self.engine.prune_tile_halo_blocks
    }

    /// Parallel-tiling wave block count.
    #[getter]
    fn prune_wave_blocks(&self) -> usize {
        self.engine.prune_wave_blocks
    }

    /// Dense-fast-path policy, as the engine's serde string.
    #[getter]
    fn dense_fast_path(&self) -> PyResult<String> {
        serde_enum_string(&self.engine.dense_fast_path)
    }

    /// Resolved boolean form of the dense-fast-path policy.
    #[getter]
    fn dense_fast_path_enabled(&self) -> bool {
        self.engine.dense_fast_path_enabled
    }

    /// Tie-break rule the run used, as the engine's string.
    #[getter]
    fn tie_break(&self) -> &str {
        &self.engine.tie_break
    }

    /// Roar dataset the run pruned.
    #[getter]
    fn source_path(&self) -> &str {
        &self.engine.source_path
    }

    /// Samples that entered the LD computation.
    #[getter]
    fn sample_count_for_ld(&self) -> u32 {
        self.engine.sample_count_for_ld
    }

    /// Resolved variant-QC thresholds, as a plain detached mapping.
    #[getter]
    fn variant_qc(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        engine_mapping_to_py_dict(py, &self.engine.variant_qc)
    }

    /// Pre-QC decoded variants.
    #[getter]
    fn total_input(&self) -> usize {
        self.engine.total_input
    }

    /// Variants that survived QC.
    #[getter]
    fn total_qc_pass(&self) -> usize {
        self.engine.total_qc_pass
    }

    /// Variants the run retained.
    #[getter]
    fn total_kept(&self) -> usize {
        self.engine.total_kept
    }

    /// Variants the run pruned.
    #[getter]
    fn total_pruned(&self) -> usize {
        self.engine.total_pruned
    }

    /// `(chromosome name, stats)` pairs in canonical chromosome order, as
    /// fresh nested records.
    ///
    /// Each access rebuilds the tuples and wrappers from the owned engine
    /// value, so the returned pairs are detached snapshots of it.
    #[getter]
    fn per_chromosome(&self, py: Python<'_>) -> PyResult<Vec<Py<PyTuple>>> {
        self.engine
            .per_chromosome
            .iter()
            .map(|(name, stats)| {
                let nested = Py::new(py, LdPruneChromosomeStats::from_engine(stats))?;
                PyTuple::new(
                    py,
                    [
                        name.as_str().into_pyobject(py)?.into_any().unbind(),
                        nested.into_any(),
                    ],
                )
                .map(|pair| pair.unbind())
            })
            .collect()
    }

    /// Wall-clock seconds the engine took.
    #[getter]
    fn elapsed_seconds(&self) -> f64 {
        self.engine.elapsed_seconds
    }

    /// Run description; always `None` (the envelope owns descriptions).
    #[getter]
    fn description(&self) -> Option<&str> {
        self.description.as_deref()
    }

    /// Engine package version that produced the run.
    #[getter]
    fn package_version(&self) -> &str {
        &self.engine.package_version
    }

    /// UTC timestamp the engine stamped the run with.
    #[getter]
    fn pruned_at_utc(&self) -> &str {
        &self.engine.pruned_at_utc
    }
}

/// Per-`(sample_set, phenotype)` summary of a clumping run (`ld-clump`).
///
/// `description` is wrapper-only (always `None`; the envelope owns
/// descriptions) and never serialized; `parquet_path` defaults to `""` on
/// older payloads that predate it.
#[pyclass(frozen, module = "empiroar.core._empiroar")]
pub struct LdClumpUnitSummary {
    engine: EngineClumpUnitSummary,
    // Wrapper-only, always `None`: kept so the getter keeps its
    // signature. The engine struct has no such field, so `to_dict` cannot
    // invent one.
    description: Option<String>,
}

impl LdClumpUnitSummary {
    /// Wrap one engine per-unit clumping summary.
    pub(crate) fn from_engine(engine: &EngineClumpUnitSummary) -> Self {
        Self {
            engine: engine.clone(),
            description: None,
        }
    }
}

#[pymethods]
impl LdClumpUnitSummary {
    /// Build one clumping unit summary from a JSON-compatible mapping.
    ///
    /// Args:
    ///     data: one entry of the `analysis_specific.units` list a run's
    ///         metadata carries. Unknown keys are ignored; an absent
    ///         `parquet_path` defaults to the engine's empty string (older
    ///         runs did not record one).
    #[classmethod]
    fn from_dict<'py>(
        _cls: &Bound<'py, PyType>,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
    ) -> PyResult<Self> {
        let engine: EngineClumpUnitSummary =
            engine_payload_from_py_mapping("ClumpUnitSummary", py, data)?;
        Ok(Self::from_engine(&engine))
    }

    /// The canonical serde wire shape, as a detached mapping.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        engine_payload_to_py(py, "ClumpUnitSummary", &self.engine)
    }

    /// Sample set identifier of the unit.
    #[getter]
    fn sample_set_id(&self) -> &str {
        &self.engine.sample_set_id
    }

    /// Phenotype identifier of the unit.
    #[getter]
    fn phenotype_id(&self) -> &str {
        &self.engine.phenotype_id
    }

    /// Lead-significance p-value bound.
    #[getter]
    fn clump_p1(&self) -> f64 {
        self.engine.clump_p1
    }

    /// Member-significance p-value bound.
    #[getter]
    fn clump_p2(&self) -> f64 {
        self.engine.clump_p2
    }

    /// r² threshold for clump membership.
    #[getter]
    fn clump_r2(&self) -> f64 {
        self.engine.clump_r2
    }

    /// Clump window radius in kilobases.
    #[getter]
    fn clump_kb(&self) -> u32 {
        self.engine.clump_kb
    }

    /// Lead-selection strategy, as the engine's serde string.
    #[getter]
    fn clump_mode(&self) -> PyResult<String> {
        serde_enum_string(&self.engine.clump_mode)
    }

    /// Samples that entered the LD computation.
    #[getter]
    fn sample_count_for_ld(&self) -> u32 {
        self.engine.sample_count_for_ld
    }

    /// Association records the source yielded for this unit.
    #[getter]
    fn significant_records(&self) -> usize {
        self.engine.significant_records
    }

    /// Association variants that matched the LD panel.
    #[getter]
    fn panel_matched_variants(&self) -> usize {
        self.engine.panel_matched_variants
    }

    /// Variants the run actually decoded (the working set).
    #[getter]
    fn working_set_variants(&self) -> usize {
        self.engine.working_set_variants
    }

    /// Clumps the unit produced.
    #[getter]
    fn num_clumps(&self) -> usize {
        self.engine.num_clumps
    }

    /// In-window candidate evaluations summed over leads.
    #[getter]
    fn sum_in_window_candidates(&self) -> u64 {
        self.engine.sum_in_window_candidates
    }

    /// Total clumped members.
    #[getter]
    fn num_members(&self) -> usize {
        self.engine.num_members
    }

    /// `p <= clump_p2` variants that joined no clump.
    #[getter]
    fn num_unassigned(&self) -> usize {
        self.engine.num_unassigned
    }

    /// In-window pair evaluations performed.
    #[getter]
    fn total_comparisons(&self) -> u64 {
        self.engine.total_comparisons
    }

    /// Lead-selection pairs skipped by the MAF r² bound.
    #[getter]
    fn r2_bound_skipped(&self) -> u64 {
        self.engine.r2_bound_skipped
    }

    /// Wall-clock seconds the engine took.
    #[getter]
    fn elapsed_seconds(&self) -> f64 {
        self.engine.elapsed_seconds
    }

    /// Run description; always `None` (the envelope owns descriptions).
    #[getter]
    fn description(&self) -> Option<&str> {
        self.description.as_deref()
    }

    /// Engine package version that produced the run.
    #[getter]
    fn package_version(&self) -> &str {
        &self.engine.package_version
    }

    /// UTC timestamp the engine stamped the unit with.
    #[getter]
    fn clumped_at_utc(&self) -> &str {
        &self.engine.clumped_at_utc
    }

    /// This unit's clump parquet path, relative to the run's recorded
    /// `output_root`; empty on older runs, skipped units, and units that
    /// wrote nothing.
    #[getter]
    fn parquet_path(&self) -> &str {
        &self.engine.parquet_path
    }
}

/// Summary of a pheno-assoc run.
///
/// Not a metadata record yet (the pheno envelope's `analysis_specific`
/// carries richer fields): this projection keeps its pre-record,
/// hand-converted shape until its dispatch retires and the class is
/// removed.
///
/// Pair accounting from a pairwise-MR run.
///
/// `declined` is the only measure of what a screen saved: a declined pair
/// emits no result row, so it is otherwise indistinguishable from a pair
/// never attempted.
#[cfg(feature = "experimental")]
#[pyclass(frozen, module = "empiroar.core._empiroar")]
pub struct PairwiseMrCounts {
    engine: EnginePairwiseMrCounts,
}

#[cfg(feature = "experimental")]
impl PairwiseMrCounts {
    /// Wrap the engine's pair accounting.
    pub(crate) fn from_engine(engine: &EnginePairwiseMrCounts) -> Self {
        Self {
            engine: engine.clone(),
        }
    }
}

#[cfg(feature = "experimental")]
#[pymethods]
impl PairwiseMrCounts {
    /// Parse one serialized engine `CausalCounts` payload (the `counts`
    /// object of a `PairwiseMrSummary`).
    #[classmethod]
    fn from_json(_cls: &Bound<'_, PyType>, raw: &str) -> PyResult<Self> {
        let engine: EnginePairwiseMrCounts = parse_engine_payload("CausalCounts", raw)?;
        Ok(Self::from_engine(&engine))
    }

    /// Build the pair accounting from a JSON-compatible mapping.
    ///
    /// Args:
    ///     data: the `analysis_specific.counts` mapping a run's metadata
    ///         carries. Unknown keys are ignored; the engine struct is
    ///         fully defaulted, so an empty mapping yields all-zero
    ///         counters.
    #[classmethod]
    fn from_dict<'py>(
        _cls: &Bound<'py, PyType>,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
    ) -> PyResult<Self> {
        let engine: EnginePairwiseMrCounts =
            engine_payload_from_py_mapping("CausalCounts", py, data)?;
        Ok(Self::from_engine(&engine))
    }

    /// The canonical serde wire shape, as a detached mapping.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        engine_payload_to_py(py, "CausalCounts", &self.engine)
    }

    /// Fits that produced an estimate, per (pair, method).
    #[getter]
    fn estimates(&self) -> usize {
        self.engine.estimates
    }

    /// Fits that produced a failure row instead, per (pair, method).
    #[getter]
    fn failed_fits(&self) -> usize {
        self.engine.failed_fits
    }

    /// Estimates carrying at least one caveat.
    #[getter]
    fn caveated_fits(&self) -> usize {
        self.engine.caveated_fits
    }

    /// Pairs the screen declined.
    #[getter]
    fn declined(&self) -> usize {
        self.engine.declined
    }

    /// Self pairs skipped.
    #[getter]
    fn self_pairs_skipped(&self) -> usize {
        self.engine.self_pairs_skipped
    }

    /// Exposures that failed before producing any pair.
    #[getter]
    fn failed_exposures(&self) -> usize {
        self.engine.failed_exposures
    }

    /// Exposures with no usable instrument.
    #[getter]
    fn exposures_without_instruments(&self) -> usize {
        self.engine.exposures_without_instruments
    }

    /// Pairs requested for analysis that no fit was attempted on.
    #[getter]
    fn pairs_abandoned(&self) -> usize {
        self.engine.pairs_abandoned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One engine clump summary with distinct values in every field, so a
    /// mis-converted field cannot accidentally match its neighbor.
    fn clump_engine_summary(parquet_path: &str) -> EngineClumpUnitSummary {
        EngineClumpUnitSummary {
            sample_set_id: "all_samples".to_string(),
            phenotype_id: "phen1".to_string(),
            clump_p1: 1e-4,
            clump_p2: 1e-2,
            clump_r2: 0.5,
            clump_kb: 250,
            clump_mode: empiroar::ld::ld_clump::ClumpMode::Greedy,
            sample_count_for_ld: 100,
            significant_records: 6,
            panel_matched_variants: 5,
            working_set_variants: 5,
            num_clumps: 2,
            sum_in_window_candidates: 4,
            num_members: 3,
            num_unassigned: 1,
            total_comparisons: 10,
            r2_bound_skipped: 2,
            elapsed_seconds: 0.2,
            package_version: "0.0.0".to_string(),
            clumped_at_utc: "2024-01-01T00:00:00Z".to_string(),
            parquet_path: parquet_path.to_string(),
        }
    }

    /// A minimal engine prune sample-set payload as JSON: every required
    /// field present, every defaulted field absent.
    fn prune_sample_set_payload() -> serde_json::Value {
        serde_json::json!({
            "sample_set_id": "EUR",
            "r2_threshold": 0.1,
            "window_kb": 500,
            "window_variants": 50,
            "prune_mode": "greedy",
            "tie_break": "lower_position",
            "source_path": "/data/eur.roar",
            "sample_count_for_ld": 30,
            "total_input": 200,
            "total_qc_pass": 180,
            "total_kept": 60,
            "total_pruned": 120,
            "per_chromosome": [],
            "elapsed_seconds": 1.5,
            "package_version": "0.0.0-fixture",
            "pruned_at_utc": "2026-01-01T00:00:01Z"
        })
    }

    /// A direct engine-struct conversion (the path `Tool.run` takes, with
    /// no JSON in between) preserves the recorded clump parquet path and
    /// the serde snake_case clump mode.
    #[test]
    fn clump_conversion_preserves_the_recorded_parquet_path() {
        Python::initialize();
        Python::attach(|py| {
            let engine = clump_engine_summary("all_samples__phen1.clumps.parquet");
            let summary = LdClumpUnitSummary::from_engine(&engine);
            let object = Py::new(py, summary).unwrap();
            assert_eq!(
                object
                    .getattr(py, "parquet_path")
                    .unwrap()
                    .extract::<String>(py)
                    .unwrap(),
                "all_samples__phen1.clumps.parquet"
            );
            assert_eq!(
                object
                    .getattr(py, "clump_mode")
                    .unwrap()
                    .extract::<String>(py)
                    .unwrap(),
                "greedy"
            );
        });
    }

    /// An older clump run JSON predates the recorded `parquet_path`; the
    /// record must load it with the empty-string default, because
    /// `LdClumpResults.from_run` falls back on exactly that for older runs.
    /// Driven through the type object's `from_dict`, the way metadata
    /// building does.
    #[test]
    fn clump_older_payload_defaults_the_parquet_path() {
        Python::initialize();
        Python::attach(|py| {
            // Build the payload from a real engine struct, then strip the
            // recorded path — the exact shape an older engine build wrote.
            let mut payload: serde_json::Value =
                serde_json::to_value(clump_engine_summary("recorded")).unwrap();
            assert!(payload
                .as_object_mut()
                .unwrap()
                .remove("parquet_path")
                .is_some());

            let mapping = json_value_to_py(py, &payload).unwrap();
            let summary = py
                .get_type::<LdClumpUnitSummary>()
                .call_method1("from_dict", (mapping,))
                .unwrap();
            assert_eq!(
                summary
                    .getattr("parquet_path")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                ""
            );
        });
    }

    /// The mapping factories and serializers are one serde round trip:
    /// `to_dict` is a fixed point of `from_dict`, and a non-dict mapping
    /// (the getter's (name, stats) tuple spelling) deserializes the same
    /// as the wire array spelling.
    #[test]
    fn from_dict_to_dict_round_trips_the_engine_payload() {
        Python::initialize();
        Python::attach(|py| {
            let mut payload = prune_sample_set_payload();
            // A chromosome row carrying the write receipts: the round trip
            // must preserve them and the nested record's getters must
            // surface the owned engine values.
            payload["per_chromosome"] = serde_json::json!([[
                "chr21",
                {
                    "input": 200,
                    "qc_pass": 180,
                    "kept": 60,
                    "pruned": 120,
                    "prune_in_path": "sample_set_id=EUR/chrom=chr21/prune.in",
                    "prune_out_path": "sample_set_id=EUR/chrom=chr21/prune.out",
                    "clusters_path": "sample_set_id=EUR/chrom=chr21/clusters.tsv"
                }
            ]]);
            let mapping = json_value_to_py(py, &payload).unwrap();
            let record = py
                .get_type::<LdPruneSampleSetSummary>()
                .call_method1("from_dict", (mapping,))
                .unwrap();

            let wire = record.call_method0("to_dict").unwrap();
            let rebuilt = py
                .get_type::<LdPruneSampleSetSummary>()
                .call_method1("from_dict", (wire.clone(),))
                .unwrap();
            let wire_again = rebuilt.call_method0("to_dict").unwrap();
            let wire_value = py_to_json_value(py, &wire).unwrap();
            let wire_again_value = py_to_json_value(py, &wire_again).unwrap();
            assert_eq!(wire_value, wire_again_value);
            // The canonical wire shape is the engine serialization, not the
            // input echo: the defaulted fields the input omitted are present.
            assert_eq!(wire_value["variant_qc"], serde_json::json!({}));
            assert_eq!(wire_value["prune_batch_size"], 0);
            // No payload `description` key is ever invented.
            assert!(wire_value.get("description").is_none());
            // The receipts survive the round trip on the wire...
            assert_eq!(
                wire_value["per_chromosome"][0][1]["prune_in_path"],
                serde_json::json!("sample_set_id=EUR/chrom=chr21/prune.in")
            );
            assert_eq!(
                wire_value["per_chromosome"][0][1]["clusters_path"],
                serde_json::json!("sample_set_id=EUR/chrom=chr21/clusters.tsv")
            );

            // ...and through the (name, stats) getter spelling.
            let pairs: Vec<(String, Py<LdPruneChromosomeStats>)> =
                record.getattr("per_chromosome").unwrap().extract().unwrap();
            let (name, stats) = &pairs[0];
            assert_eq!(name, "chr21");
            for (attr, expected) in [
                ("prune_in_path", "sample_set_id=EUR/chrom=chr21/prune.in"),
                ("prune_out_path", "sample_set_id=EUR/chrom=chr21/prune.out"),
                (
                    "clusters_path",
                    "sample_set_id=EUR/chrom=chr21/clusters.tsv",
                ),
            ] {
                assert_eq!(
                    stats
                        .getattr(py, attr)
                        .unwrap()
                        .extract::<String>(py)
                        .unwrap(),
                    expected,
                    "{attr}"
                );
            }
        });
    }

    /// Older prune payloads carry chromosome rows without the receipt
    /// keys; the engine serde defaults them to the empty string, the
    /// getters surface that default, and the canonical wire emits the
    /// empty paths. A run-scoped reader treats an all-empty triple as
    /// "nothing recorded", never a directory discovery.
    #[test]
    fn prune_chromosome_stats_default_receipts_for_older_payloads() {
        Python::initialize();
        Python::attach(|py| {
            let payload = serde_json::json!({
                "input": 10,
                "qc_pass": 8,
                "kept": 6,
                "pruned": 2
            });
            let mapping = json_value_to_py(py, &payload).unwrap();
            let stats = py
                .get_type::<LdPruneChromosomeStats>()
                .call_method1("from_dict", (mapping,))
                .unwrap();
            for attr in ["prune_in_path", "prune_out_path", "clusters_path"] {
                assert_eq!(
                    stats.getattr(attr).unwrap().extract::<String>().unwrap(),
                    "",
                    "{attr}"
                );
            }
            let wire = stats.call_method0("to_dict").unwrap();
            let wire_value = py_to_json_value(py, &wire).unwrap();
            assert_eq!(wire_value["prune_in_path"], serde_json::json!(""));
            assert_eq!(wire_value["prune_out_path"], serde_json::json!(""));
            assert_eq!(wire_value["clusters_path"], serde_json::json!(""));
        });
    }

    /// Older prune payloads omit `variant_qc` entirely (the deleted Python
    /// parser defaulted it to `{}`); the engine serde default added in this
    /// refactor keeps those payloads loadable.
    #[test]
    fn prune_payload_missing_variant_qc_defaults_to_empty() {
        let mut payload = prune_sample_set_payload();
        assert!(payload
            .as_object_mut()
            .unwrap()
            .remove("variant_qc")
            .is_none());
        let engine: EngineSampleSetSummary =
            serde_json::from_value(payload).expect("variant_qc defaults");
        assert_eq!(engine.variant_qc, Default::default());

        // The default is symmetric for the wrapper: a mapping without the
        // key yields `{}` from both the getter and `to_dict`.
        Python::initialize();
        Python::attach(|py| {
            let payload = prune_sample_set_payload();
            let mapping = json_value_to_py(py, &payload).unwrap();
            let record = py
                .get_type::<LdPruneSampleSetSummary>()
                .call_method1("from_dict", (mapping,))
                .unwrap();
            let qc = record.getattr("variant_qc").unwrap();
            let qc_value = py_to_json_value(py, &qc).unwrap();
            assert_eq!(qc_value, serde_json::json!({}));
        });
    }

    /// The bridge's exactness rules: bool is not an int, integers beyond
    /// the JSON range are rejected, non-string keys are rejected, and
    /// non-finite floats are rejected.
    #[test]
    fn py_to_json_value_enforces_the_json_compatibility_rules() {
        Python::initialize();
        Python::attach(|py| {
            let bool_value =
                py_to_json_value(py, &true.into_pyobject(py).unwrap().into_any()).unwrap();
            assert_eq!(bool_value, serde_json::Value::Bool(true));

            let big = u64::MAX.into_pyobject(py).unwrap().into_any();
            assert_eq!(
                py_to_json_value(py, &big).unwrap(),
                serde_json::Value::Number(u64::MAX.into())
            );
            let beyond = (u64::MAX as u128 + 1).into_pyobject(py).unwrap().into_any();
            assert!(py_to_json_value(py, &beyond).is_err());

            let nan = f64::NAN.into_pyobject(py).unwrap().into_any();
            assert!(py_to_json_value(py, &nan).is_err());

            // A non-string key is rejected with an error naming the key's
            // type, whichever mapping kind carries it.
            let dict = PyDict::new(py);
            dict.set_item(1, "x").unwrap();
            assert!(py_to_json_value(py, dict.as_any()).is_err());
        });
    }

    /// The walk's nesting bound: cycles and absurd-but-finite nesting fail
    /// as `ValueError`s instead of overflowing the native stack. The walk
    /// recurses in pure Rust, so Python's own recursion limit never fires —
    /// the bound is the only guard.
    #[test]
    fn py_to_json_value_bounds_collection_nesting() {
        Python::initialize();
        Python::attach(|py| {
            // A self-referential mapping: rejected at the bound, quickly.
            let cyclic = PyDict::new(py);
            cyclic.set_item("self", cyclic.as_any()).unwrap();
            assert!(py_to_json_value(py, cyclic.as_any()).is_err());

            // A finite chain deeper than the bound: same useful rejection.
            let deep = PyList::empty(py);
            let mut cursor = deep.clone();
            for _ in 0..(MAX_NESTING_DEPTH + 8) {
                let nested = PyList::empty(py);
                cursor.append(nested.as_any()).unwrap();
                cursor = nested;
            }
            assert!(py_to_json_value(py, deep.as_any()).is_err());

            // A nesting well inside the bound still walks, so the guard
            // rejects only what no engine payload looks like.
            let shallow = PyList::empty(py);
            let mut cursor = shallow.clone();
            for _ in 0..16 {
                let nested = PyList::empty(py);
                cursor.append(nested.as_any()).unwrap();
                cursor = nested;
            }
            assert!(matches!(
                py_to_json_value(py, shallow.as_any()).unwrap(),
                serde_json::Value::Array(_)
            ));
        });
    }

    /// Older Python parsers treated every absent count as zero. Keep those
    /// archived payloads readable without weakening known-field types; the
    /// envelope's `analysis_specific.counts` record carries the same defaulted
    /// parse.
    #[cfg(feature = "experimental")]
    #[test]
    fn mr_counts_json_defaults_absent_tallies_and_rejects_wrong_types() {
        Python::initialize();
        Python::attach(|py| {
            let count_type = py.get_type::<PairwiseMrCounts>();
            let empty = count_type.call_method1("from_json", ("{}",)).unwrap();
            assert_eq!(
                empty
                    .getattr("estimates")
                    .unwrap()
                    .extract::<usize>()
                    .unwrap(),
                0
            );
            assert_eq!(
                empty
                    .getattr("pairs_abandoned")
                    .unwrap()
                    .extract::<usize>()
                    .unwrap(),
                0
            );

            // A partially populated payload: named counters survive and
            // the rest default to zero.
            let partial = count_type
                .call_method1("from_json", (r#"{"estimates": 1}"#,))
                .unwrap();
            assert_eq!(
                partial
                    .getattr("estimates")
                    .unwrap()
                    .extract::<usize>()
                    .unwrap(),
                1
            );
            assert_eq!(
                partial
                    .getattr("declined")
                    .unwrap()
                    .extract::<usize>()
                    .unwrap(),
                0
            );

            assert!(count_type
                .call_method1("from_json", (r#"{"estimates":"many"}"#,))
                .is_err());
        });
    }

    /// Enum spellings come from serde, so the compound variants keep the
    /// snake_case form the JSON payloads carried rather than the config
    /// strings.
    #[test]
    fn enum_fields_carry_the_serde_snake_case_spellings() {
        Python::initialize();
        Python::attach(|py| {
            // Drive the classmethod through its type object, the way Python
            // does, so the dispatch wiring is exercised too.
            let object = py
                .get_type::<LdReportSummary>()
                .call_method1(
                    "from_json",
                    (r#"{
                        "window_kb": 250, "window_variants": 1, "window_r2": null,
                        "metrics": "r2_dprime", "dense_fast_path": "auto",
                        "dense_fast_path_enabled": true, "pack_mode": "gated",
                        "sample_count_for_ld": 1, "total_pairs": 0,
                        "total_comparisons": 0, "total_r2_bound_skipped": 0,
                        "r2_bound_skip": "off", "per_chromosome": [],
                        "elapsed_seconds": 0.0, "package_version": "0.0.0"
                    }"#,),
                )
                .unwrap();
            assert_eq!(
                object
                    .getattr("metrics")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "r2_dprime"
            );
            assert_eq!(
                object
                    .getattr("pack_mode")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "gated"
            );
        });
    }
}
