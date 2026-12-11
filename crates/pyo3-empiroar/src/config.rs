include!("config_generated.rs");

use pyo3::PyTypeInfo;

/// Report keywords that the config constructor does not accept.
fn unexpected_keywords(kwargs: &Bound<'_, PyDict>) -> PyErr {
    let names = kwargs
        .keys()
        .iter()
        .filter_map(|key| key.extract::<String>().ok())
        .collect::<Vec<_>>();
    PyTypeError::new_err(format!(
        "unexpected keyword argument(s): {}",
        names.join(", ")
    ))
}

/// Pickle reduce tuple whose third element is the occurrence set.
///
/// `__getnewargs_ex__` rebuilds every field, so an unpickle that stopped there
/// would mark omitted keywords explicit. `__setstate__` replaces that set.
fn reduce_with_explicit<'py, T>(
    slf: &Bound<'py, T>,
    protocol: i32,
    explicit: std::collections::BTreeSet<String>,
) -> PyResult<Bound<'py, PyTuple>>
where
    T: PyTypeInfo,
{
    let slf = slf.as_any();
    let _ = protocol;
    let py = slf.py();
    let reconstructor = py.import("copyreg")?.getattr("__newobj_ex__")?;
    let (args, kwargs) = slf
        .call_method0("__getnewargs_ex__")?
        .extract::<(Py<PyAny>, Py<PyAny>)>()?;
    let newargs = PyTuple::new(
        py,
        [
            slf.get_type().into_any(),
            args.into_py_any(py)?.bind(py).clone(),
            kwargs.into_py_any(py)?.bind(py).clone(),
        ],
    )?;
    let state = explicit.into_py_any(py)?;
    PyTuple::new(
        py,
        [reconstructor, newargs.into_any(), state.bind(py).clone()],
    )
}

/// Stepwise conditional GWAS is not a direct clap projection: it owns a nested
/// generated `GwasConfig` plus conditional-only controls.
#[pyclass(module = "empiroar.core._empiroar")]
pub struct GwasConditionalConfig {
    #[pyo3(get)]
    pub base: Py<GwasConfig>,
    #[pyo3(get)]
    pub regions: Option<Vec<String>>,
    #[pyo3(get)]
    pub anchor_variants: Option<Vec<String>>,
    #[pyo3(get)]
    pub flank_bp: u32,
    #[pyo3(get)]
    pub p_stop_threshold: f64,
    #[pyo3(get)]
    pub max_rounds: usize,
    #[pyo3(get)]
    pub emit_per_round: bool,
    #[pyo3(get)]
    pub emit_per_round_parquet: bool,
    #[pyo3(get)]
    pub label_ld: bool,
    #[pyo3(get)]
    pub region_label: Option<String>,
    #[pyo3(get)]
    pub variants_of_interest: Option<Vec<String>>,
    explicit: std::collections::BTreeSet<String>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
}

#[pymethods]
impl GwasConditionalConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(base, /, *, regions=None, anchor_variants=None, flank_bp=250000, p_stop_threshold=5e-8, max_rounds=10, emit_per_round=False, emit_per_round_parquet=False, label_ld=False, region_label=None, variants_of_interest=None, threads=None, log=None, no_log=False, quiet=False)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 1 {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "expected at most 1 positional argument, got {}",
                args.len()
            )));
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let base = take_argument(py, args, &kwargs, Some(0), "base", &[])?
            .ok_or_else(|| {
                pyo3::exceptions::PyTypeError::new_err("missing required argument 'base'")
            })?
            .extract::<Py<GwasConfig>>()?;
        let regions = take_argument(py, args, &kwargs, None, "regions", &[])?;
        let anchor_variants = take_argument(py, args, &kwargs, None, "anchor_variants", &[])?;
        let flank_bp = take_argument(py, args, &kwargs, None, "flank_bp", &[])?;
        let p_stop_threshold = take_argument(py, args, &kwargs, None, "p_stop_threshold", &[])?;
        let max_rounds = take_argument(py, args, &kwargs, None, "max_rounds", &[])?;
        let emit_per_round = take_argument(py, args, &kwargs, None, "emit_per_round", &[])?;
        let emit_per_round_parquet =
            take_argument(py, args, &kwargs, None, "emit_per_round_parquet", &[])?;
        let label_ld = take_argument(py, args, &kwargs, None, "label_ld", &[])?;
        let region_label = take_argument(py, args, &kwargs, None, "region_label", &[])?;
        let variants_of_interest =
            take_argument(py, args, &kwargs, None, "variants_of_interest", &[])?;
        let threads = take_argument(py, args, &kwargs, None, "threads", &[])?;
        let log = take_argument(py, args, &kwargs, None, "log", &[])?;
        let no_log = take_argument(py, args, &kwargs, None, "no_log", &[])?;
        let quiet = take_argument(py, args, &kwargs, None, "quiet", &[])?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        let explicit = record_explicit(
            &[
                "base",
                "regions",
                "anchor_variants",
                "flank_bp",
                "p_stop_threshold",
                "max_rounds",
                "emit_per_round",
                "emit_per_round_parquet",
                "label_ld",
                "region_label",
                "variants_of_interest",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                true,
                regions.is_some(),
                anchor_variants.is_some(),
                flank_bp.is_some(),
                p_stop_threshold.is_some(),
                max_rounds.is_some(),
                emit_per_round.is_some(),
                emit_per_round_parquet.is_some(),
                label_ld.is_some(),
                region_label.is_some(),
                variants_of_interest.is_some(),
                threads.is_some(),
                log.is_some(),
                no_log.is_some(),
                quiet.is_some(),
            ],
        );
        Ok(Self {
            base,
            regions: extract_option_vec(regions)?,
            anchor_variants: extract_option_vec(anchor_variants)?,
            flank_bp: extract_u32(flank_bp, 250_000)?,
            p_stop_threshold: extract_f64(p_stop_threshold, 5e-8)?,
            max_rounds: extract_usize(max_rounds, 10)?,
            emit_per_round: extract_bool(emit_per_round, false)?,
            emit_per_round_parquet: extract_bool(emit_per_round_parquet, false)?,
            label_ld: extract_bool(label_ld, false)?,
            region_label: extract_option_string(region_label)?,
            variants_of_interest: extract_option_vec(variants_of_interest)?,
            explicit,
            threads: extract_option_usize(threads)?,
            log: extract_option_string(log)?,
            no_log: extract_bool(no_log, false)?,
            quiet: extract_bool(quiet, false)?,
        })
    }

    /// Canonical names the caller passed. Nested `base` keeps its own set.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }

    fn to_cli_tokens(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        crate::bridge::gwas_conditional_args_from_config(py, self)?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }

    fn to_cli_str(&self, py: Python<'_>) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens(py)?))
    }

    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return and are not converted further, so `base`
    /// stays a `GwasConfig` and the dict feeds straight back into the constructor.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("base", self.base.clone_ref(py))?;
        self.set_keyword_state(&dict)?;
        Ok(dict)
    }

    /// Pickle support, mirroring the generated config classes: every field is
    /// reachable through a getter and the class is immutable, so the constructor
    /// arguments are the whole state.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args = PyTuple::new(py, [self.base.clone_ref(py).into_py_any(py)?])?;
        let kwargs = PyDict::new(py);
        self.set_keyword_state(&kwargs)?;
        Ok((args, kwargs))
    }

    /// `None`, matching the generated configs. The occurrence set travels as
    /// the third element of `__reduce_ex__`, not through this method.
    fn __getstate__(&self) {}

    fn __reduce_ex__<'py>(slf: &Bound<'py, Self>, protocol: i32) -> PyResult<Bound<'py, PyTuple>> {
        reduce_with_explicit(slf, protocol, slf.borrow().explicit.clone())
    }

    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }

    /// The resolved parameter report. Logging flags do not change it.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let args = crate::bridge::gwas_conditional_args_from_config(py, self)?;
        let snapshot =
            crate::settings::resolve_run_process_settings(self.threads, &self.embed_log_flags())?;
        let report =
            empiroar::cli::gwas_conditional_parameter_report(&args, &snapshot.runtime.threads)
                .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        Ok(crate::metadata_records::json_array_to_py(py, &report.to_json())?.into_bound(py))
    }
}

impl GwasConditionalConfig {
    /// Every field except the positional `base`, so `to_dict` and the pickle keywords
    /// share one definition of the state and cannot drift as fields are added.
    fn set_keyword_state(&self, target: &Bound<'_, PyDict>) -> PyResult<()> {
        target.set_item("regions", self.regions.clone())?;
        target.set_item("anchor_variants", self.anchor_variants.clone())?;
        target.set_item("flank_bp", self.flank_bp)?;
        target.set_item("p_stop_threshold", self.p_stop_threshold)?;
        target.set_item("max_rounds", self.max_rounds)?;
        target.set_item("emit_per_round", self.emit_per_round)?;
        target.set_item("emit_per_round_parquet", self.emit_per_round_parquet)?;
        target.set_item("label_ld", self.label_ld)?;
        target.set_item("region_label", self.region_label.clone())?;
        target.set_item("variants_of_interest", self.variants_of_interest.clone())?;
        target.set_item("threads", self.threads)?;
        target.set_item("log", self.log.clone())?;
        target.set_item("no_log", self.no_log)?;
        target.set_item("quiet", self.quiet)
    }

    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }

    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
}

/// Genome-wide conditional loci is likewise a nested, non-direct projection.
#[pyclass(module = "empiroar.core._empiroar")]
pub struct GwasConditionalLociConfig {
    #[pyo3(get)]
    pub base: Py<GwasConfig>,
    #[pyo3(get)]
    pub gwas_output: String,
    #[pyo3(get)]
    pub locus_strategy: String,
    #[pyo3(get)]
    pub buffer_bp: u32,
    #[pyo3(get)]
    pub extend_gap_bp: u32,
    #[pyo3(get)]
    pub max_locus_span_bp: u32,
    #[pyo3(get)]
    pub locus_p_threshold: f64,
    #[pyo3(get)]
    pub p_stop_threshold: f64,
    #[pyo3(get)]
    pub max_rounds: usize,
    #[pyo3(get)]
    pub label_ld: bool,
    #[pyo3(get)]
    pub region_label: Option<String>,
    explicit: std::collections::BTreeSet<String>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
}

#[pymethods]
impl GwasConditionalLociConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(base, gwas_output, /, *, locus_strategy=\"fixed-merge\", buffer_bp=500000, extend_gap_bp=500000, max_locus_span_bp=10000000, locus_p_threshold=5e-8, p_stop_threshold=5e-8, max_rounds=10, label_ld=False, region_label=None, threads=None, log=None, no_log=False, quiet=False)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 2 {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "expected at most 2 positional arguments, got {}",
                args.len()
            )));
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let base = take_argument(py, args, &kwargs, Some(0), "base", &[])?
            .ok_or_else(|| {
                pyo3::exceptions::PyTypeError::new_err("missing required argument 'base'")
            })?
            .extract::<Py<GwasConfig>>()?;
        let gwas_output = take_argument(py, args, &kwargs, Some(1), "gwas_output", &[])?
            .ok_or_else(|| {
                pyo3::exceptions::PyTypeError::new_err("missing required argument 'gwas_output'")
            })?
            .extract::<String>()?;
        let locus_strategy = take_argument(py, args, &kwargs, None, "locus_strategy", &[])?;
        let buffer_bp = take_argument(py, args, &kwargs, None, "buffer_bp", &[])?;
        let extend_gap_bp = take_argument(py, args, &kwargs, None, "extend_gap_bp", &[])?;
        let max_locus_span_bp = take_argument(py, args, &kwargs, None, "max_locus_span_bp", &[])?;
        let locus_p_threshold = take_argument(py, args, &kwargs, None, "locus_p_threshold", &[])?;
        let p_stop_threshold = take_argument(py, args, &kwargs, None, "p_stop_threshold", &[])?;
        let max_rounds = take_argument(py, args, &kwargs, None, "max_rounds", &[])?;
        let label_ld = take_argument(py, args, &kwargs, None, "label_ld", &[])?;
        let region_label = take_argument(py, args, &kwargs, None, "region_label", &[])?;
        let threads = take_argument(py, args, &kwargs, None, "threads", &[])?;
        let log = take_argument(py, args, &kwargs, None, "log", &[])?;
        let no_log = take_argument(py, args, &kwargs, None, "no_log", &[])?;
        let quiet = take_argument(py, args, &kwargs, None, "quiet", &[])?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        let explicit = record_explicit(
            &[
                "base",
                "gwas_output",
                "locus_strategy",
                "buffer_bp",
                "extend_gap_bp",
                "max_locus_span_bp",
                "locus_p_threshold",
                "p_stop_threshold",
                "max_rounds",
                "label_ld",
                "region_label",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                true,
                true,
                locus_strategy.is_some(),
                buffer_bp.is_some(),
                extend_gap_bp.is_some(),
                max_locus_span_bp.is_some(),
                locus_p_threshold.is_some(),
                p_stop_threshold.is_some(),
                max_rounds.is_some(),
                label_ld.is_some(),
                region_label.is_some(),
                threads.is_some(),
                log.is_some(),
                no_log.is_some(),
                quiet.is_some(),
            ],
        );
        let locus_strategy = extract_string(locus_strategy, "fixed-merge")?;
        empiroar::gwas::LocusStrategy::parse(&locus_strategy)
            .map_err(|error| PyValueError::new_err(format!("locus_strategy: {error}")))?;
        Ok(Self {
            base,
            gwas_output,
            locus_strategy,
            buffer_bp: extract_u32(buffer_bp, 500_000)?,
            extend_gap_bp: extract_u32(extend_gap_bp, 500_000)?,
            max_locus_span_bp: extract_u32(max_locus_span_bp, 10_000_000)?,
            locus_p_threshold: extract_f64(locus_p_threshold, 5e-8)?,
            p_stop_threshold: extract_f64(p_stop_threshold, 5e-8)?,
            max_rounds: extract_usize(max_rounds, 10)?,
            label_ld: extract_bool(label_ld, false)?,
            region_label: extract_option_string(region_label)?,
            explicit,
            threads: extract_option_usize(threads)?,
            log: extract_option_string(log)?,
            no_log: extract_bool(no_log, false)?,
            quiet: extract_bool(quiet, false)?,
        })
    }

    /// Canonical names the caller passed. Nested `base` keeps its own set.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }

    fn to_cli_tokens(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        crate::bridge::gwas_conditional_loci_args_from_config(py, self)?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }

    fn to_cli_str(&self, py: Python<'_>) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens(py)?))
    }

    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return and are not converted further, so `base`
    /// stays a `GwasConfig` and the dict feeds straight back into the constructor.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("base", self.base.clone_ref(py))?;
        dict.set_item("gwas_output", self.gwas_output.clone())?;
        self.set_keyword_state(&dict)?;
        Ok(dict)
    }

    /// Pickle support, mirroring the generated config classes: every field is
    /// reachable through a getter and the class is immutable, so the constructor
    /// arguments are the whole state.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args = PyTuple::new(
            py,
            [
                self.base.clone_ref(py).into_py_any(py)?,
                self.gwas_output.clone().into_py_any(py)?,
            ],
        )?;
        let kwargs = PyDict::new(py);
        self.set_keyword_state(&kwargs)?;
        Ok((args, kwargs))
    }

    fn __getstate__(&self) {}

    fn __reduce_ex__<'py>(slf: &Bound<'py, Self>, protocol: i32) -> PyResult<Bound<'py, PyTuple>> {
        reduce_with_explicit(slf, protocol, slf.borrow().explicit.clone())
    }

    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }

    /// The resolved parameter report. Logging flags do not change it.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let args = crate::bridge::gwas_conditional_loci_args_from_config(py, self)?;
        let snapshot =
            crate::settings::resolve_run_process_settings(self.threads, &self.embed_log_flags())?;
        let report =
            empiroar::cli::gwas_conditional_loci_parameter_report(&args, &snapshot.runtime.threads)
                .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        Ok(crate::metadata_records::json_array_to_py(py, &report.to_json())?.into_bound(py))
    }
}

fn extract_bool(value: Option<Bound<'_, PyAny>>, default: bool) -> PyResult<bool> {
    match value {
        Some(value) => value.extract(),
        None => Ok(default),
    }
}

fn extract_u32(value: Option<Bound<'_, PyAny>>, default: u32) -> PyResult<u32> {
    match value {
        Some(value) => value.extract(),
        None => Ok(default),
    }
}

fn extract_usize(value: Option<Bound<'_, PyAny>>, default: usize) -> PyResult<usize> {
    match value {
        Some(value) => value.extract(),
        None => Ok(default),
    }
}

fn extract_f64(value: Option<Bound<'_, PyAny>>, default: f64) -> PyResult<f64> {
    match value {
        Some(value) => value.extract(),
        None => Ok(default),
    }
}

fn extract_string(value: Option<Bound<'_, PyAny>>, default: &str) -> PyResult<String> {
    match value {
        Some(value) => value.extract(),
        None => Ok(default.to_string()),
    }
}

fn extract_option_string(value: Option<Bound<'_, PyAny>>) -> PyResult<Option<String>> {
    match value {
        Some(value) if !value.is_none() => Ok(Some(value.extract()?)),
        _ => Ok(None),
    }
}

fn extract_option_usize(value: Option<Bound<'_, PyAny>>) -> PyResult<Option<usize>> {
    match value {
        Some(value) if !value.is_none() => Ok(Some(value.extract()?)),
        _ => Ok(None),
    }
}

fn extract_option_vec(value: Option<Bound<'_, PyAny>>) -> PyResult<Option<Vec<String>>> {
    match value {
        Some(value) if !value.is_none() => Ok(Some(value.extract()?)),
        _ => Ok(None),
    }
}

impl GwasConditionalLociConfig {
    /// Every field except the positional `base` and `gwas_output`, so `to_dict` and the
    /// pickle keywords share one definition of the state and cannot drift.
    fn set_keyword_state(&self, target: &Bound<'_, PyDict>) -> PyResult<()> {
        target.set_item("locus_strategy", self.locus_strategy.clone())?;
        target.set_item("buffer_bp", self.buffer_bp)?;
        target.set_item("extend_gap_bp", self.extend_gap_bp)?;
        target.set_item("max_locus_span_bp", self.max_locus_span_bp)?;
        target.set_item("locus_p_threshold", self.locus_p_threshold)?;
        target.set_item("p_stop_threshold", self.p_stop_threshold)?;
        target.set_item("max_rounds", self.max_rounds)?;
        target.set_item("label_ld", self.label_ld)?;
        target.set_item("region_label", self.region_label.clone())?;
        target.set_item("threads", self.threads)?;
        target.set_item("log", self.log.clone())?;
        target.set_item("no_log", self.no_log)?;
        target.set_item("quiet", self.quiet)
    }

    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }

    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
}
