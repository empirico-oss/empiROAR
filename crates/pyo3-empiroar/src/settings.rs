//! PyO3 settings surface: the typed process-settings snapshot and the
//! explicit process selection, recorded through the shared low-level owner
//! in `empiroar-settings`.
//!
//! This is the hand-written settings boundary, deliberately outside the
//! generated `*Config` projections (which xtask owns): resolution itself
//! lives in the Rust resolver reached through the facade's
//! [`empiroar::cli::settings`] entry-point helpers, so Python never grows a
//! second implementation of the layering that could drift from the CLI.
//!
//! The Python-facing pieces are:
//!
//! - [`inspect_process_settings`] resolves one request — a selected path plus
//!   typed explicit process fields against the captured environment — and
//!   returns the immutable [`PyProcessSettings`] view with every effective
//!   value and its source. It is pure: no logger, Rayon pool, storage
//!   runtime, or BLAS policy is created, and it neither reads nor mutates the
//!   configured process selection (the CLI `--show-effective-settings` flag
//!   is the same shape of pure query from argv).
//! - [`configure_process_settings`] parses and validates the same typed
//!   request, records it as the process selection for the typed runs
//!   (`config.run()` plus the two conditional-GWAS wrappers),
//!   and returns the recorded view. Recording goes to the shared low-level
//!   owner in `empiroar-settings` ([`ProcessSelection`]/
//!   [`configure_process_selection`]): this extension keeps no private
//!   registry, the captured environment is frozen into the recorded value so
//!   a later `os.environ` change cannot leak into its resolutions, a
//!   replacement affects future resolutions only (an earlier recorded
//!   snapshot stays immutable), and the shared getter returns
//!   already-recorded data without I/O or resolution. No resource is
//!   initialized. `run_cli` keeps the CLI resolution path (argv +
//!   environment), which does not consult this selection.
//! - [`preflight_process_settings`] is the shared step every typed run
//!   (`config.run()` or a conditional-GWAS wrapper) performs
//!   before launching cancellable work: resolve the snapshot (re-resolving
//!   the recorded selection's frozen inputs with the run-level overrides
//!   layered on — the selected file is reloaded per run and derived fields
//!   are recomputed — or, when nothing was configured, resolving the
//!   environment lazily captured at the run), install typed logging,
//!   configure the Rayon pool, and accept the
//!   storage policy at this composition root. A logging request conflicting
//!   with the configuration already applied to the process, or a storage
//!   policy conflicting with the already-accepted one, fails here, by name,
//!   before any work; equivalent effective values from different sources
//!   are idempotent. Python failures surface as [`ProcessSettingsError`],
//!   never a process exit. The resolved budget is returned so the typed run
//!   feeds the same effective count into the facade's command mapping.
//! - [`effective_python_log_level`] is the logger-only query behind Python's
//!   `get_logger`: it resolves only `logging.level` from the recorded
//!   selection's inputs or, when nothing was configured, the lazily
//!   captured environment. Unrelated settings validation is deferred to
//!   inspection and run preflight, and the query initializes no resource.
//!
//! Boundary notes: the Rayon call here has no PyO3-level fast path — every
//! run configures through the shared owner. The installed-budget conflict
//! record is the facade's [`empiroar::cli::configure_thread_pool_checked`]:
//! the preflight feeds it the resolved `runtime.threads` snapshot field, an
//! equal budget from any source is idempotent, a differing budget fails here
//! by name with both counts and both sources before any work, and an
//! externally pre-initialized pool is reported untracked instead of claimed.
//! The resolved budget then flows on into the command mappings: the run-level
//! config `threads` field is the explicit per-run override, layered in as the
//! explicit tier at resolution — what the mapping receives is the *resolved*
//! budget, whatever tier supplied it.
//! The storage policy is **accepted** here through
//! `empiroar_storage::configure_storage_policy` with the resolved
//! `runtime.storage_workers` — an accepted policy is a side-effect-free
//! record, so even a local-only typed run constructs no Tokio runtime (the
//! runtime is built lazily on the first remote acquisition), and a later
//! preflight whose snapshot conflicts with the already-accepted policy
//! fails here with both counts and both sources.
//! The BLAS policy is applied and verified here on the linked
//! backend — idempotent for equal effective requests, a named conflict for
//! a differing supported one, a backend-specific remedy for a request the
//! backend cannot serve — and the run wrapper's worker thread re-applies
//! the recorded policy, so the one thread-local backend (Apple Accelerate)
//! reaches the thread that actually calls BLAS.

use std::path::PathBuf;

use empiroar_settings::{
    configure_process_selection, configured_process_settings, load_selected_log_level,
    resolve_log_level, select_settings_file, BlasThreads, EnvMap, ExplicitSettings, LogFormat,
    LogLevel, LogTarget, ProcessSelection, ResolvedSettings, SettingsError, Source, Sourced,
};
use pyo3::prelude::*;
use pyo3::IntoPyObjectExt;

use crate::error::ProcessSettingsError;

// Expected-shape phrases for the typed explicit inputs. They mirror the
// resolver's own wording so a Python diagnosis reads exactly like the CLI's
// for the same bad value.
const EXPECT_THREADS: &str = "a positive integer";
const EXPECT_BLAS_THREADS: &str = "a positive integer or `auto`";
const EXPECT_LOG_FORMAT: &str = "`plain` or `json`";
const EXPECT_LOG_TARGET: &str = "`stderr` or `stdout`";
const EXPECT_SETTINGS_FILE: &str = "a non-empty path or None";

/// Raise one invalid explicit Python input as a named
/// [`ProcessSettingsError`], reusing the resolver's `InvalidExplicitValue`
/// wording so the message matches the CLI's for the same mistake.
fn explicit_error(field: &'static str, expected: &'static str, found: String) -> PyErr {
    ProcessSettingsError::new_err(
        SettingsError::InvalidExplicitValue {
            field,
            expected,
            found,
        }
        .to_string(),
    )
}

/// Map a resolver failure onto the named Python exception.
fn settings_py_error(error: SettingsError) -> PyErr {
    ProcessSettingsError::new_err(error.to_string())
}

/// Map a `get_logger` level-query failure onto its Python exception.
///
/// The resolver is the single owner of level parsing, but `get_logger`'s
/// historical contract is a `ValueError` for a bad `EMPIROAR_LOG_LEVEL`
/// value — Python callers catching `ValueError` for a misspelled level keep
/// working, and the resolver's message already names the variable and the
/// accepted spellings. Every other resolution failure keeps the settings
/// surface's named `ProcessSettingsError` (for example a missing selected
/// file), so structural settings problems are not disguised as level
/// spelling problems.
fn python_level_query_error(error: SettingsError) -> PyErr {
    match error {
        SettingsError::InvalidEnvValue {
            name: "EMPIROAR_LOG_LEVEL",
            ..
        }
        | SettingsError::EmptyEnvValue {
            name: "EMPIROAR_LOG_LEVEL",
        } => pyo3::exceptions::PyValueError::new_err(error.to_string()),
        error => ProcessSettingsError::new_err(error.to_string()),
    }
}

/// Narrow a Python count (`usize`) to the resolver's `u32` width.
///
/// Positivity is deliberately **not** checked here: the resolver owns that
/// validation (a single "named error, never a silent cap" rule), so a zero
/// reaches the same ``invalid explicit value for `runtime.threads` ``
/// diagnosis the CLI produces for `--threads 0`.
fn explicit_count(field: &'static str, expected: &'static str, count: usize) -> PyResult<u32> {
    u32::try_from(count).map_err(|_| explicit_error(field, expected, count.to_string()))
}

/// Parse the typed `blas_threads` input: a positive `int` or the literal
/// `"auto"`.
///
/// A numeric *string* is rejected on purpose — the typed surface accepts the
/// policy keyword or an integer, and ambiguity would invite silent
/// string-coercion mistakes.
fn parse_blas_threads(value: Option<Bound<'_, PyAny>>) -> PyResult<Option<BlasThreads>> {
    let Some(value) = value else {
        return Ok(None);
    };
    if let Ok(text) = value.extract::<&str>() {
        if text.trim() == "auto" {
            return Ok(Some(BlasThreads::Auto));
        }
        return Err(explicit_error(
            "blas.threads",
            EXPECT_BLAS_THREADS,
            format!("`{text}`"),
        ));
    }
    if let Ok(count) = value.extract::<usize>() {
        return explicit_count("blas.threads", EXPECT_BLAS_THREADS, count)
            .map(BlasThreads::Count)
            .map(Some);
    }
    Err(explicit_error(
        "blas.threads",
        EXPECT_BLAS_THREADS,
        "an int or the string \"auto\"".to_owned(),
    ))
}

/// Parse one optional typed enum input under the shared strict grammar.
///
/// Trimming mirrors the environment tiers. The supplied parser owns the
/// grammar, including case-insensitive unified logging levels.
fn optional_level<T>(
    field: &'static str,
    expected: &'static str,
    raw: Option<String>,
    parse: fn(&str) -> Option<T>,
) -> PyResult<Option<T>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    parse(trimmed)
        .map(Some)
        .ok_or_else(|| explicit_error(field, expected, format!("`{trimmed}`")))
}

/// The Python spelling of the BLAS policy: `"auto"` or the integer count.
fn blas_python_value(py: Python<'_>, policy: BlasThreads) -> PyResult<Py<PyAny>> {
    match policy {
        BlasThreads::Auto => "auto".into_py_any(py),
        BlasThreads::Count(count) => count.into_py_any(py),
    }
}

// ---------------------------------------------------------------------------
// The immutable snapshot view
// ---------------------------------------------------------------------------

/// One resolved field value plus its provenance label.
///
/// The Python shape of the resolver's `Sourced<T>`: ``value`` is the
/// effective value (`int`, `str`, or `None` for an unset file) and ``source``
/// is the provenance grammar string — ``"explicit"``, ``"env(NAME)"``,
/// ``"yaml(path, key)"``, ``"default"``, or ``"derived"``.
#[pyclass(
    name = "SourcedValue",
    module = "empiroar.core._empiroar",
    frozen,
    skip_from_py_object
)]
#[derive(Debug)]
pub struct PySourcedValue {
    value: Py<PyAny>,
    source: String,
}

/// Build one `SourcedValue` view entry from a sourced Rust value.
fn sourced_view<'py, T: IntoPyObject<'py>>(
    py: Python<'py>,
    value: T,
    source: &empiroar_settings::Source,
) -> PyResult<Py<PySourcedValue>> {
    Py::new(
        py,
        PySourcedValue {
            value: value.into_py_any(py)?,
            source: source.to_string(),
        },
    )
}

#[pymethods]
impl PySourcedValue {
    /// The effective value: an `int` count, a `str` level/policy spelling,
    /// or `None` for an unset `logging.file`.
    #[getter]
    fn value(&self, py: Python<'_>) -> Py<PyAny> {
        self.value.clone_ref(py)
    }

    /// Where the value came from, in the provenance grammar:
    /// `"explicit"`, `"env(NAME)"`, `"yaml(path, key)"`, `"default"`, or
    /// `"derived"`.
    #[getter]
    fn source(&self) -> &str {
        &self.source
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let value = self
            .value
            .bind(py)
            .repr()
            .map(|text| text.to_string())
            .unwrap_or_else(|_| "<unrepresentable>".to_owned());
        let source = &self.source;
        format!("SourcedValue({value}, {source:?})")
    }

    fn __eq__(&self, py: Python<'_>, other: &Self) -> bool {
        self.source == other.source
            && self
                .value
                .bind(py)
                .eq(other.value.bind(py))
                .unwrap_or(false)
    }
}

/// The resolved `runtime` section of the process settings snapshot.
#[pyclass(
    name = "RuntimeSettings",
    module = "empiroar.core._empiroar",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Debug, PartialEq, Eq)]
pub struct PyRuntimeSettings {
    threads: Sourced<u32>,
    storage_workers: Sourced<u32>,
}

#[pymethods]
impl PyRuntimeSettings {
    /// Effective `runtime.threads` and its source.
    #[getter]
    fn threads(&self, py: Python<'_>) -> PyResult<Py<PySourcedValue>> {
        sourced_view(py, self.threads.value, &self.threads.source)
    }

    /// Effective `runtime.storage_workers` and its source (the only
    /// `derived` field: `max(1, effective threads)` by default).
    #[getter]
    fn storage_workers(&self, py: Python<'_>) -> PyResult<Py<PySourcedValue>> {
        sourced_view(py, self.storage_workers.value, &self.storage_workers.source)
    }

    fn __repr__(&self) -> String {
        format!(
            "RuntimeSettings(threads={} ({}), storage_workers={} ({}))",
            self.threads.value,
            self.threads.source,
            self.storage_workers.value,
            self.storage_workers.source
        )
    }
}

/// The resolved `blas` policy section of the process settings snapshot.
///
/// The value is the **policy** — `"auto"` or an explicit count — not a
/// backend promise: application and verification belong to the resource owner.
#[pyclass(
    name = "BlasSettings",
    module = "empiroar.core._empiroar",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Debug, PartialEq, Eq)]
pub struct PyBlasSettings {
    threads: Sourced<BlasThreads>,
}

#[pymethods]
impl PyBlasSettings {
    /// Effective `blas.threads` and its source: `"auto"` (a policy keyword,
    /// never a guessed number) or an explicit count.
    #[getter]
    fn threads(&self, py: Python<'_>) -> PyResult<Py<PySourcedValue>> {
        Py::new(
            py,
            PySourcedValue {
                value: blas_python_value(py, self.threads.value)?,
                source: self.threads.source.to_string(),
            },
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "BlasSettings(threads={} ({}))",
            self.threads.value, self.threads.source
        )
    }
}

/// The resolved `logging` section of the process settings snapshot.
#[pyclass(
    name = "LoggingSettings",
    module = "empiroar.core._empiroar",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Debug, PartialEq, Eq)]
pub struct PyLoggingSettings {
    level: Sourced<LogLevel>,
    format: Sourced<LogFormat>,
    target: Sourced<LogTarget>,
    file: Sourced<Option<PathBuf>>,
}

#[pymethods]
impl PyLoggingSettings {
    /// Effective unified `logging.level` and its source.
    #[getter]
    fn level(&self, py: Python<'_>) -> PyResult<Py<PySourcedValue>> {
        sourced_view(py, self.level.value.as_str(), &self.level.source)
    }

    /// Effective `logging.format` (`"plain"` or `"json"`) and its source.
    #[getter]
    fn format(&self, py: Python<'_>) -> PyResult<Py<PySourcedValue>> {
        sourced_view(py, self.format.value.as_str(), &self.format.source)
    }

    /// Effective `logging.target` (`"stderr"` or `"stdout"`) and its source.
    #[getter]
    fn target(&self, py: Python<'_>) -> PyResult<Py<PySourcedValue>> {
        sourced_view(py, self.target.value.as_str(), &self.target.source)
    }

    /// Effective `logging.file` and its source; `None` means no file appender
    /// (auto run-log capture may attach one later).
    #[getter]
    fn file(&self, py: Python<'_>) -> PyResult<Py<PySourcedValue>> {
        let value = self
            .file
            .value
            .as_ref()
            .map(|path| path.display().to_string());
        sourced_view(py, value, &self.file.source)
    }

    fn __repr__(&self) -> String {
        format!(
            "LoggingSettings(level={} ({}), format={} ({}), \
             target={} ({}), file ({}))",
            self.level.value.as_str(),
            self.level.source,
            self.format.value.as_str(),
            self.format.source,
            self.target.value.as_str(),
            self.target.source,
            self.file.source
        )
    }
}

/// The immutable typed view of one resolved process settings snapshot.
///
/// Built by [`inspect_process_settings`] and
/// [`configure_process_settings`]; every field is exposed with its effective
/// value and source — including the `auto` BLAS policy and an unset
/// `logging.file` — and [`Self::to_dict`] renders the exact stable JSON the
/// `empiroar --show-effective-settings` CLI prints, so the Python surface
/// cannot drift from the CLI contract.
///
/// Usage:
///
/// ```python
/// from empiroar.core.settings import inspect_process_settings
///
/// snapshot = inspect_process_settings(threads=8)
/// assert snapshot.runtime.threads.value == 8
/// assert snapshot.runtime.threads.source == "explicit"
/// dict_view = snapshot.to_dict()  # the CLI `--show-effective-settings` JSON
/// ```
#[pyclass(
    name = "ProcessSettings",
    module = "empiroar.core._empiroar",
    frozen,
    skip_from_py_object
)]
#[derive(Debug)]
pub struct PyProcessSettings {
    /// The snapshot this view wraps; the single source for `to_dict`,
    /// equality, and every section value.
    snapshot: ResolvedSettings,
    runtime: Py<PyRuntimeSettings>,
    blas: Py<PyBlasSettings>,
    logging: Py<PyLoggingSettings>,
}

impl PyProcessSettings {
    /// Build the view (and its section objects) from a resolved snapshot.
    fn new(py: Python<'_>, snapshot: ResolvedSettings) -> PyResult<Self> {
        let runtime = Py::new(
            py,
            PyRuntimeSettings {
                threads: snapshot.runtime.threads.clone(),
                storage_workers: snapshot.runtime.storage_workers.clone(),
            },
        )?;
        let blas = Py::new(
            py,
            PyBlasSettings {
                threads: snapshot.blas.threads.clone(),
            },
        )?;
        let logging = Py::new(
            py,
            PyLoggingSettings {
                level: snapshot.logging.level.clone(),
                format: snapshot.logging.format.clone(),
                target: snapshot.logging.target.clone(),
                file: snapshot.logging.file.clone(),
            },
        )?;
        Ok(Self {
            snapshot,
            runtime,
            blas,
            logging,
        })
    }
}

#[pymethods]
impl PyProcessSettings {
    /// Echo of the resolution profile that shaped defaults and fallbacks.
    #[getter]
    fn quiet(&self) -> bool {
        self.snapshot.quiet
    }

    /// The resolved `runtime` section (threads, storage workers).
    #[getter]
    fn runtime(&self, py: Python<'_>) -> Py<PyRuntimeSettings> {
        self.runtime.clone_ref(py)
    }

    /// The resolved `blas` policy section.
    #[getter]
    fn blas(&self, py: Python<'_>) -> Py<PyBlasSettings> {
        self.blas.clone_ref(py)
    }

    /// The resolved `logging` section.
    #[getter]
    fn logging(&self, py: Python<'_>) -> Py<PyLoggingSettings> {
        self.logging.clone_ref(py)
    }

    /// The snapshot as the stable machine-readable dict the
    /// `--show-effective-settings` CLI prints.
    ///
    /// Rendered by the facade's single snapshot renderer, then decoded here,
    /// so the typed view and the CLI JSON are one contract, not two.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let rendered = empiroar::cli::settings::render_snapshot_json(&self.snapshot);
        Ok(py
            .import("json")?
            .call_method1("loads", (rendered,))?
            .into_any())
    }

    fn __repr__(&self) -> String {
        format!(
            "ProcessSettings(quiet={}, threads={} ({}), blas_threads={} ({}), \
             log_level={} ({}))",
            self.snapshot.quiet,
            self.snapshot.runtime.threads.value,
            self.snapshot.runtime.threads.source,
            self.snapshot.blas.threads.value,
            self.snapshot.blas.threads.source,
            self.snapshot.logging.level.value.as_str(),
            self.snapshot.logging.level.source
        )
    }

    /// Two views are equal when the snapshots they wrap are equal — section
    /// objects are projections, not identity.
    fn __eq__(&self, other: &Self) -> bool {
        self.snapshot == other.snapshot
    }
}

// ---------------------------------------------------------------------------
// Request parsing and resolution
// ---------------------------------------------------------------------------

/// The typed Python request kwargs, shared by `inspect` and `configure` and
/// by the tests (`Default` is "no input": resolve purely from the tiers).
#[derive(Default)]
struct TypedRequestArgs<'py> {
    settings_file: Option<String>,
    threads: Option<usize>,
    storage_workers: Option<usize>,
    blas_threads: Option<Bound<'py, PyAny>>,
    log_level: Option<String>,
    log_format: Option<String>,
    log_target: Option<String>,
    log_file: Option<String>,
}

/// One parsed settings request: the captured environment, the selected file,
/// and the typed explicit overrides.
///
/// The un-recorded shape shared by `inspect` (which resolves it as a pure
/// query) and `configure` (which freezes it into a
/// [`ProcessSelection`] — capture validates and resolves once — and records
/// that in the shared low-level owner).
#[derive(Clone)]
struct ParsedRequest {
    env: EnvMap,
    settings_selector: Option<String>,
    explicit: ExplicitSettings,
}

/// Validate the `settings_file` selector.
///
/// An empty selector is a named error, never "no selection" — the same rule
/// as the CLI's `--settings`. (The value is otherwise passed through; the
/// resolver re-applies the empty check against its own grammar.)
fn validate_selector(settings_file: Option<String>) -> PyResult<Option<String>> {
    let Some(selector) = settings_file else {
        return Ok(None);
    };
    if selector.trim().is_empty() {
        return Err(explicit_error(
            "settings_file",
            EXPECT_SETTINGS_FILE,
            "`\"\"`".to_owned(),
        ));
    }
    Ok(Some(selector))
}

/// Parse the typed Python request kwargs into a [`ParsedRequest`].
///
/// All validation that can happen without resolution happens here (narrow
/// integer widths, strict enum spellings, the empty-selector check); the
/// resolver owns positivity and file loading so the messages match the CLI's.
fn parse_request(args: TypedRequestArgs<'_>) -> PyResult<ParsedRequest> {
    let settings_selector = validate_selector(args.settings_file)?;
    let mut explicit = ExplicitSettings::new();
    if let Some(threads) = args.threads {
        explicit =
            explicit.with_threads(explicit_count("runtime.threads", EXPECT_THREADS, threads)?);
    }
    if let Some(workers) = args.storage_workers {
        explicit = explicit.with_storage_workers(explicit_count(
            "runtime.storage_workers",
            EXPECT_THREADS,
            workers,
        )?);
    }
    if let Some(policy) = parse_blas_threads(args.blas_threads)? {
        explicit = explicit.with_blas_threads(policy);
    }
    if let Some(level) = optional_level(
        "logging.level",
        LogLevel::EXPECTED,
        args.log_level,
        LogLevel::parse,
    )? {
        explicit = explicit.with_log_level(level);
    }
    if let Some(format) = optional_level(
        "logging.format",
        EXPECT_LOG_FORMAT,
        args.log_format,
        LogFormat::parse_strict,
    )? {
        explicit = explicit.with_log_format(format);
    }
    if let Some(target) = optional_level(
        "logging.target",
        EXPECT_LOG_TARGET,
        args.log_target,
        LogTarget::parse_strict,
    )? {
        explicit = explicit.with_log_target(target);
    }
    if let Some(path) = args.log_file {
        // Emptiness is named by the resolver (the shared explicit-file rule).
        explicit = explicit.with_log_file(path);
    }
    Ok(ParsedRequest {
        env: empiroar::cli::settings::capture_process_env(),
        settings_selector,
        explicit,
    })
}

/// Resolve one parsed request through the shared facade resolver.
fn resolve_request(request: &ParsedRequest) -> PyResult<ResolvedSettings> {
    empiroar::cli::settings::resolve_process_settings_with_explicit(
        &request.env,
        request.settings_selector.as_deref(),
        request.explicit.clone(),
        false,
    )
    .map_err(settings_py_error)
}

/// Inspect the effective process settings without initializing any resource.
///
/// Resolves one request — the selected `settings_file` path plus typed
/// explicit process fields, layered `explicit > env > YAML > default`
/// against the captured environment — through the Rust resolver only, and
/// returns the immutable `ProcessSettings` view: every effective value and
/// its source, including the `auto` BLAS policy and an unset `logging.file`.
/// The unified logging level is normalized for inspection; language-specific
/// translations are applied only by the logging consumers.
///
/// This is a pure query: it installs no logger or Rayon pool, touches no
/// storage runtime or BLAS policy, and neither reads nor changes the process
/// selection recorded by `configure_process_settings` — the same way the
/// CLI `--show-effective-settings` flag resolves from argv.
///
/// Args:
///     settings_file: The explicitly selected settings document, if any
///         (selection beats `EMPIROAR_SETTINGS_FILE`; an empty value is an
///         error, never "no selection").
///     threads: Explicit `runtime.threads` override (positive).
///     storage_workers: Explicit `runtime.storage_workers` override.
///     blas_threads: Explicit `blas.threads` policy: a positive `int` or the
///         literal `"auto"`.
///     log_level: Explicit `logging.level`, case-insensitive: `"OFF"`,
///         `"ERROR"`, `"WARN"`/`"WARNING"`, `"INFO"`, `"DEBUG"`, `"TRACE"`,
///         or `"CRITICAL"`/`"FATAL"`. `"NOTSET"` is only a per-logger override.
///     log_format: Explicit `logging.format` (`"plain"` or `"json"`).
///     log_target: Explicit `logging.target` (`"stderr"` or `"stdout"`).
///     log_file: Explicit `logging.file` path (non-empty).
///
/// Returns:
///     The immutable `ProcessSettings` view of the resolved snapshot.
///
/// Raises:
///     ProcessSettingsError: Naming the offending input for an empty
///         `settings_file`, a missing or invalid selected document, an
///         unknown YAML key, an invalid typed environment value, an alias
///         conflict, or an invalid explicit value (zero or overflowing
///         counts, unknown level/format/target spellings, an empty
///         `log_file`).
// The argument count is the typed explicit surface itself: one keyword per
// resolvable process field, so the narrow-API lint is allowed here rather
// than collapsing the fields into an untyped dict.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (*, settings_file=None, threads=None, storage_workers=None, blas_threads=None, log_level=None, log_format=None, log_target=None, log_file=None))]
pub(crate) fn inspect_process_settings(
    py: Python<'_>,
    settings_file: Option<String>,
    threads: Option<usize>,
    storage_workers: Option<usize>,
    blas_threads: Option<Bound<'_, PyAny>>,
    log_level: Option<String>,
    log_format: Option<String>,
    log_target: Option<String>,
    log_file: Option<String>,
) -> PyResult<PyProcessSettings> {
    inspect_from(
        py,
        TypedRequestArgs {
            settings_file,
            threads,
            storage_workers,
            blas_threads,
            log_level,
            log_format,
            log_target,
            log_file,
        },
    )
}

/// The shared body of the two pyfunctions, also the tests' entry point.
fn inspect_from(py: Python<'_>, args: TypedRequestArgs<'_>) -> PyResult<PyProcessSettings> {
    let request = parse_request(args)?;
    let snapshot = resolve_request(&request)?;
    PyProcessSettings::new(py, snapshot)
}

/// Record the explicit process selection for the typed runs —
/// `config.run()` plus the two conditional-GWAS wrappers.
///
/// Parses and validates the same typed request as
/// `inspect_process_settings` right away (a bad input is a named
/// `ProcessSettingsError` here, before any run), records it as the process
/// selection, and returns the resolved view of what was recorded. The
/// environment is captured once at this call, so a later `os.environ` change
/// cannot leak into the recorded selection; the next typed run applies
/// it. Existing process-managed Python loggers update immediately, without
/// changing per-logger overrides. No native resource is initialized: the
/// Rust logger, pool, storage runtime, and
/// BLAS policy are created by the runs' preflight, and a request conflicting
/// with the configuration already applied to the process fails there, by
/// name, before work.
///
/// `run_cli` keeps the CLI resolution path (argv plus the current
/// environment) and does not consult this selection; `inspect` is likewise a
/// pure query.
///
/// Args: as `inspect_process_settings` (the same typed request).
///
/// Returns:
///     The resolved view of the recorded selection.
///
/// Raises:
///     ProcessSettingsError: As `inspect_process_settings` — the request is
///         validated here, before anything is recorded.
// Same typed-explicit-surface rationale as `inspect_process_settings`.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (*, settings_file=None, threads=None, storage_workers=None, blas_threads=None, log_level=None, log_format=None, log_target=None, log_file=None))]
pub(crate) fn configure_process_settings(
    py: Python<'_>,
    settings_file: Option<String>,
    threads: Option<usize>,
    storage_workers: Option<usize>,
    blas_threads: Option<Bound<'_, PyAny>>,
    log_level: Option<String>,
    log_format: Option<String>,
    log_target: Option<String>,
    log_file: Option<String>,
) -> PyResult<PyProcessSettings> {
    configure_from(
        py,
        TypedRequestArgs {
            settings_file,
            threads,
            storage_workers,
            blas_threads,
            log_level,
            log_format,
            log_target,
            log_file,
        },
    )
}

/// The shared body of `configure_process_settings`, also the tests' entry
/// point.
fn configure_from(py: Python<'_>, args: TypedRequestArgs<'_>) -> PyResult<PyProcessSettings> {
    let request = parse_request(args)?;
    // Capture validates before publish: the request resolves once here (the
    // shared stages, through the low-level owner), so a bad selection is a
    // named error before anything is recorded. The captured environment is
    // frozen into the value, and the snapshot resolved from it — at the
    // normal profile — is what this call returns.
    let selection = ProcessSelection::capture(
        request.env,
        request.settings_selector,
        request.explicit,
        false,
    )
    .map_err(settings_py_error)?;
    let python_level = selection.snapshot().logging.level.value.as_python_str();
    let view = PyProcessSettings::new(py, selection.snapshot().clone())?;
    // Module-level Python loggers may predate configuration. Update only the
    // process-managed ones before publishing: Python logger methods can raise,
    // and a failed call must not replace the selection used by native runs.
    let logs = py
        .import("sys")?
        .getattr("modules")?
        .call_method1("get", ("empiroar.core.logs",))?;
    if !logs.is_none() {
        logs.call_method1("_refresh_process_loggers", (python_level,))?;
    }
    configure_process_selection(selection);
    Ok(view)
}

// ---------------------------------------------------------------------------
// The recorded process selection and the run preflight
// ---------------------------------------------------------------------------

/// Preflight the process settings for one typed run entry point
/// (`config.run()` or a conditional-GWAS wrapper).
///
/// The shared step every typed run performs **before** launching cancellable
/// work (the typed twin of the CLI funnel's parse → resolve → init order):
///
/// 1. take the recorded process selection from the shared low-level owner,
///    or — when none was configured — lazily capture the process
///    environment at the first native run;
/// 2. the run-level `threads` config field stays the per-run explicit
///    override, so it replaces any configured explicit thread count for this
///    resolution;
/// 3. resolve the snapshot — re-resolving the recorded selection's frozen
///    inputs with the run-level overrides layered onto its recorded explicit
///    set, so the selected file is **reloaded** for this run and derived
///    fields are recomputed from the overridden values;
/// 4. install typed logging from the snapshot — equivalent effective values
///    from any source are idempotent, and a request conflicting with the
///    configuration already applied to the process fails here with both
///    configurations and their sources, before the work starts;
/// 5. configure the Rayon pool through the shared checked owner with the
///    **resolved** `runtime.threads` budget (value and source, whatever tier
///    supplied it — the run-level `threads` field was already layered in as
///    the explicit tier at resolution). There is deliberately no PyO3-level
///    fast path: an equal budget from any source is idempotent, a differing
///    budget fails by name with both counts and both sources before the
///    work starts, and a pool pre-initialized outside empiroar is reported
///    untracked instead of claimed;
/// 6. **accept** the resolved `runtime.storage_workers` policy at this
///    composition root — an accepted policy is a side-effect-free record,
///    so even a local-only run constructs no Tokio runtime (the runtime is
///    built lazily on the first remote acquisition), and a later preflight
///    whose snapshot conflicts with the already-accepted policy fails with
///    both counts and both sources, before the work starts;
/// 7. apply and verify the **resolved** `blas.threads` policy on the linked
///    backend — idempotent for an equal effective request,
///    a named conflict for a differing supported one, and a
///    backend-specific remedy for a request the backend cannot serve —
///    before the work starts (and the run wrapper's worker thread
///    re-applies the recorded policy, so thread-local backends reach the
///    thread that actually calls BLAS).
///
/// The resolved `runtime.threads` budget — value and source — is **returned**
/// as the one execution value the facade still transports: it sizes the
/// command mapping beside the pool this preflight already sized. The
/// storage-workers resolution is deliberately *not* returned: every remote
/// storage creation below the facade — and the run-log session — consumes
/// the policy this step accepted, so there is nothing left to carry. The
/// caller must feed the returned budget into the facade entry point rather
/// than the raw run-level `threads` field, which would silently diverge
/// from the pool whenever an env/YAML tier supplied it.
///
/// # Arguments
///
/// * `run_threads` — the `threads` field of the run's config, the explicit
///   per-run override (layered into the resolution as the explicit tier; the
///   pool and the command mapping are still sized from the *resolved*
///   effective budget).
/// * `flags` — the typed config's `log` / `no_log` / `quiet`. `log` is
///   layered as the explicit tier of `logging.file` (a URI is refused by the
///   engine as a named error) and `quiet` selects the quiet profile, so the
///   snapshot the engine applies is exactly what the typed run requested;
///   `no_log` is not read here — it is the per-run session policy the
///   facade's dispatch log consumes.
/// * `operation` — operation context used to resolve `blas.threads: auto` for
///   BLAS callers. `NoBlas` still validates an explicit count against the linked
///   backend but does not apply, record, or conflict with process BLAS state.
///
/// # Errors
///
/// A [`ProcessSettingsError`] naming the offending input for every
/// resolution failure (invalid typed environment values, a bad recorded
/// selection, a zero or overflowing explicit thread count) and for every
/// typed logging initialization failure (an unopenable log file or an
/// incompatible later request),
/// plus every thread-budget failure of the checked owner (a differing
/// installed budget reporting both counts and both sources; an untracked
/// externally-initialized pool), every storage-policy failure of the owner
/// (a conflicting accepted policy reporting both counts and both sources; a
/// non-positive count), and every BLAS policy
/// failure of the backend-aware owner (a differing supported policy
/// reporting both values and both sources; an unsupported or unverifiable
/// count with the backend-specific remedy) — raised as a Python exception,
/// never a process exit, and always before any work starts.
pub(crate) fn preflight_process_settings(
    run_threads: Option<usize>,
    flags: &empiroar::cli::EmbedLogFlags,
    operation: empiroar::blas::BlasOperation,
) -> PyResult<empiroar_settings::Sourced<u32>> {
    let snapshot = resolve_run_process_settings(run_threads, flags)?;
    apply_run_process_settings(snapshot, operation)
}

/// Resolve the same snapshot as a run without initializing process resources.
pub(crate) fn resolve_run_process_settings(
    run_threads: Option<usize>,
    flags: &empiroar::cli::EmbedLogFlags,
) -> PyResult<ResolvedSettings> {
    // The per-run explicit overrides: the typed config's `threads` field
    // and `log` destination replace the recorded explicit fields for this
    // one resolution; every other recorded field survives.
    let mut overrides = ExplicitSettings::new();
    if let Some(threads) = run_threads {
        overrides =
            overrides.with_threads(explicit_count("runtime.threads", EXPECT_THREADS, threads)?);
    }
    // The typed `log` destination is the explicit tier of `logging.file` and
    // `quiet` selects the quiet profile, mirroring the CLI funnel's
    // `resolve_for_cli`: the snapshot the engine applies is exactly what the
    // typed run requested, with `explicit` provenance.
    if let Some(log) = flags.log.as_deref() {
        overrides = overrides.with_log_file(log);
    }
    // The recorded selection when the caller configured one — re-resolved
    // against its frozen environment and recorded selector, with the run's
    // overrides layered onto its recorded explicit set (the selected file
    // is reloaded and derived fields recomputed) — otherwise the lazy
    // first-native-run resolution: the environment captured at this call,
    // no selector, and the same overrides as the entire explicit tier.
    // Either way the shared stages run, so no second implementation of the
    // layering can drift from the CLI's.
    Ok(match configured_process_settings() {
        Some(selection) => selection
            .resolve_with_overrides(overrides, flags.quiet)
            .map_err(settings_py_error)?,
        None => empiroar::cli::settings::resolve_process_settings_with_explicit(
            &empiroar::cli::settings::capture_process_env(),
            None,
            overrides,
            flags.quiet,
        )
        .map_err(settings_py_error)?,
    })
}

fn apply_run_process_settings(
    snapshot: ResolvedSettings,
    operation: empiroar::blas::BlasOperation,
) -> PyResult<empiroar_settings::Sourced<u32>> {
    if let Err(error) = empiroar::logging::init_logging_with(&snapshot) {
        return Err(ProcessSettingsError::new_err(format!(
            "logging initialization failed: {error}"
        )));
    }
    // The budget is the resolved runtime.threads — value and source — so
    // the process record and the pool always agree with what the settings
    // resolved, and every later run is compared against it.
    empiroar::cli::configure_thread_pool_checked(&snapshot.runtime.threads)
        .map_err(|error| ProcessSettingsError::new_err(error.to_string()))?;
    // The storage policy is ACCEPTED at this composition root: acceptance
    // is a side-effect-free record (even a local-only run accepts it), the
    // Tokio runtime itself stays lazy (built on the first remote
    // acquisition), and a snapshot conflicting with the already-accepted
    // policy fails with both counts and both sources, before the work
    // starts.
    empiroar::storage::configure_storage_policy(&empiroar::storage::StorageWorkers::from_settings(
        &snapshot.runtime.storage_workers,
    ))
    .map_err(|error| ProcessSettingsError::new_err(error.to_string()))?;
    // The resolved `blas.threads` policy is applied and verified on the
    // linked backend before the cancellable work launches:
    // an equal effective policy is idempotent, a differing supported
    // policy fails by name with both values and both sources, and a
    // request the backend cannot serve fails with the backend-specific
    // remedy — always before any work starts. The pyo3 worker thread the
    // run wrapper spawns re-applies the recorded policy itself, because
    // the one thread-local backend (Apple Accelerate) keeps its model per
    // thread. This preflight deliberately skips the Python caller thread:
    // Accelerate's model is thread-local, and changing it here would leak the
    // analysis policy into unrelated NumPy/SciPy calls made by the host.
    empiroar::blas::configure_blas_policy_for_workers_checked(
        &snapshot.blas.threads,
        operation,
        snapshot.runtime.threads.value,
    )
    .map_err(|error| ProcessSettingsError::new_err(error.to_string()))?;
    // Return the resolved thread budget so the caller feeds the same
    // effective value into the facade entry point — never the raw run-level
    // `threads` field, which would silently diverge from the pool whenever
    // an env/YAML tier supplied the budget. The storage-workers resolution
    // is not transported: the policy this step accepted is what the
    // facade and the run-log session consume.
    Ok(snapshot.runtime.threads)
}

// ---------------------------------------------------------------------------
// The get_logger level query
// ---------------------------------------------------------------------------

/// The Python translation of `logging.level` for Python's `get_logger`.
///
/// Uses the same selection the typed run preflight (`config.run()`)
/// would — the process selection recorded by `configure_process_settings`
/// when present, otherwise the lazily captured environment (including the
/// `EMPIROAR_SETTINGS_FILE` selection) — but resolves only the logging level.
/// It returns the translated spelling: `"OFF"`, `"DEBUG"`, `"INFO"`,
/// `"WARNING"`, `"ERROR"`, or `"CRITICAL"`. Resolution itself
/// stays pure: no logger, Rayon pool, storage runtime, or BLAS policy is
/// created, so Python may call this at import time for module-level loggers
/// without initializing anything native.
///
/// The layering is the resolver's single implementation of the Python
/// chain: explicit process selection > `EMPIROAR_LOG_LEVEL` > the selected
/// document's `logging.level` > `INFO`. Removed logging aliases are ignored,
/// and a per-call `get_logger(log_level=...)` override stays
/// on the Python side, skipping this query entirely.
///
/// Returns:
///     The translated spelling (`TRACE` becomes `DEBUG`).
///
/// Raises:
///     ValueError: For an invalid or empty `EMPIROAR_LOG_LEVEL` value — the
///         error `get_logger` raises for that input, named by the resolver.
///     ProcessSettingsError: Naming an invalid selected document's YAML,
///         version, logging section, or `logging.level`. A missing
///         selected path and invalid unrelated process settings are deferred
///         to full inspection or native-run preflight.
#[pyfunction]
pub(crate) fn effective_python_log_level() -> PyResult<String> {
    // The preflight's first step, verbatim: the recorded selection's inputs
    // when the caller configured one (environment frozen at configure,
    // selector and explicit set recorded with it), otherwise the environment
    // captured at *this* call — per-call dynamics (a later `get_logger` sees
    // configuration changes) instead of an import-time freeze.
    let (env, settings_selector, explicit_log_level) = match configured_process_settings() {
        Some(selection) => (
            selection.env().clone(),
            selection.settings_selector().map(str::to_owned),
            selection.explicit().log_level(),
        ),
        None => (empiroar::cli::settings::capture_process_env(), None, None),
    };
    let selected_path = select_settings_file(settings_selector.as_deref(), &env)
        .map_err(python_level_query_error)?;
    let selected_level = load_selected_log_level(selected_path.as_deref())
        .map_err(python_level_query_error)?
        .map(|level| {
            (
                level,
                Source::Yaml {
                    path: selected_path.clone(),
                    key: "logging.level",
                },
            )
        });
    let level = resolve_log_level(&env, explicit_log_level, selected_level, false)
        .map_err(python_level_query_error)?;
    Ok(level.value.as_python_str().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    // The default embed flags for preflight calls in these tests: no explicit
    // log file and the normal (non-quiet) profile, so the resolution inputs
    // match what the lazy-path assertions expect.
    static EMBED_FLAGS: empiroar::cli::EmbedLogFlags = empiroar::cli::EmbedLogFlags {
        log: None,
        no_log: false,
        quiet: false,
    };

    // The tests serialize on one mutex: `configure_process_settings` records
    // into the process-global selection and the preflight applies
    // process-global logging, so parallel tests in this binary would race.
    // A panicked test poisons the lock; recovering is safe because every test
    // re-establishes its own selection at its start.
    static SERIALIZE: Mutex<()> = Mutex::new(());

    fn serialize() -> std::sync::MutexGuard<'static, ()> {
        SERIALIZE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Remove every environment input the resolver consults so the tests are
    /// deterministic on any developer machine (same discipline as the
    /// facade's settings tests; idempotent removals stay safe under the
    /// parallel harness because no test sets these keys).
    fn scrub_resolver_env() {
        for key in [
            "EMPIROAR_SETTINGS_FILE",
            "EMPIROAR_THREADS",
            "EMPIROAR_STORAGE_WORKERS",
            "EMPIROAR_BLAS_THREADS",
            "EMPIROAR_LOG_LEVEL",
            "EMPIROAR_LOG_FORMAT",
            "EMPIROAR_LOG_TARGET",
            "EMPIROAR_LOG_FILE",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ] {
            std::env::remove_var(key);
        }
    }

    /// The error message carried by a failed inspect/configure call.
    fn error_message(py: Python<'_>, error: PyErr) -> String {
        assert!(
            error.is_instance_of::<ProcessSettingsError>(py),
            "settings failures are ProcessSettingsError, got {error:?}"
        );
        error.value(py).to_string()
    }

    /// Borrow a section object out of the view for direct field assertions.
    fn runtime_section<'py>(
        py: Python<'py>,
        view: &PyProcessSettings,
    ) -> pyo3::pycell::PyRef<'py, PyRuntimeSettings> {
        view.runtime.clone_ref(py).bind(py).borrow()
    }

    #[test]
    fn inspect_exposes_every_field_with_defaults() {
        let _guard = serialize();
        scrub_resolver_env();
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let view = inspect_from(py, TypedRequestArgs::default()).expect("resolve defaults");
            assert!(!view.quiet());
            let runtime = runtime_section(py, &view);
            assert!(runtime.threads.value >= 1);
            assert_eq!(runtime.threads.source, empiroar_settings::Source::Default);
            assert_eq!(runtime.storage_workers.value, runtime.threads.value);
            assert_eq!(
                runtime.storage_workers.source,
                empiroar_settings::Source::Derived
            );
            assert_eq!(
                view.blas.clone_ref(py).bind(py).borrow().threads.value,
                BlasThreads::Auto
            );
            let logging = view.logging.clone_ref(py).bind(py).borrow();
            assert_eq!(logging.level.value, LogLevel::Info);
            assert_eq!(logging.format.value, LogFormat::Plain);
            assert_eq!(logging.target.value, LogTarget::Stderr);
            assert!(logging.file.value.is_none());
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn inspect_layers_explicit_over_env_and_selected_file() {
        let _guard = serialize();
        scrub_resolver_env();
        let temp = tempfile::tempdir().expect("tempdir");
        let file = temp.path().join("settings.yaml");
        std::fs::write(
            &file,
            "version: 1\nruntime:\n  storage_workers: 5\nlogging:\n  level: DEBUG\n",
        )
        .expect("write settings document");
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            // Env threads via os.environ is not settable from Rust without
            // std::env::set_var; the layering itself is covered end-to-end by
            // the Python subprocess tests and the facade tests. Here the
            // explicit tier and the selected document are exercised.
            let view = inspect_from(
                py,
                TypedRequestArgs {
                    settings_file: Some(file.to_string_lossy().into_owned()),
                    threads: Some(7),
                    ..Default::default()
                },
            )
            .expect("resolve layered request");
            let runtime = runtime_section(py, &view);
            assert_eq!(runtime.threads.value, 7);
            assert_eq!(runtime.threads.source, empiroar_settings::Source::Explicit);
            assert_eq!(runtime.storage_workers.value, 5);
            let logging = view.logging.clone_ref(py).bind(py).borrow();
            assert_eq!(logging.level.value, LogLevel::Debug);
            assert_eq!(
                logging.level.source,
                empiroar_settings::Source::Yaml {
                    path: Some(file.clone()),
                    key: "logging.level",
                }
            );
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn to_dict_renders_the_cli_snapshot_contract() {
        let _guard = serialize();
        scrub_resolver_env();
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let view = inspect_from(
                py,
                TypedRequestArgs {
                    threads: Some(4),
                    blas_threads: Some(py.eval(c"\"auto\"", None, None).expect("auto literal")),
                    ..Default::default()
                },
            )
            .expect("resolve request");
            let dict = view.to_dict(py).expect("to_dict");
            let rendered = empiroar::cli::settings::render_snapshot_json(&view.snapshot);
            let parsed = py.import("json")?.call_method1("loads", (rendered,))?;
            assert!(
                dict.eq(&parsed).expect("dicts compare"),
                "to_dict must equal the CLI snapshot render"
            );
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn inspect_names_invalid_explicit_inputs() {
        let _guard = serialize();
        scrub_resolver_env();
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let error = inspect_from(
                py,
                TypedRequestArgs {
                    threads: Some(0),
                    ..Default::default()
                },
            )
            .expect_err("zero threads");
            let message = error_message(py, error);
            assert!(message.contains("runtime.threads"), "{message}");

            let error = inspect_from(
                py,
                TypedRequestArgs {
                    threads: Some(usize::MAX),
                    ..Default::default()
                },
            )
            .expect_err("overflowing threads");
            let message = error_message(py, error);
            assert!(message.contains("runtime.threads"), "{message}");

            let error = inspect_from(
                py,
                TypedRequestArgs {
                    log_level: Some("loud".to_owned()),
                    ..Default::default()
                },
            )
            .expect_err("unknown logging level");
            let message = error_message(py, error);
            assert!(message.contains("logging.level"), "{message}");
            assert!(message.contains(LogLevel::EXPECTED), "{message}");

            let error = inspect_from(
                py,
                TypedRequestArgs {
                    log_file: Some("   ".to_owned()),
                    ..Default::default()
                },
            )
            .expect_err("blank log file");
            let message = error_message(py, error);
            assert!(message.contains("logging.file"), "{message}");

            let error = inspect_from(
                py,
                TypedRequestArgs {
                    settings_file: Some("  ".to_owned()),
                    ..Default::default()
                },
            )
            .expect_err("empty selector");
            let message = error_message(py, error);
            assert!(message.contains("settings_file"), "{message}");
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn blas_threads_accepts_the_policy_keyword_and_counts_only() {
        let _guard = serialize();
        scrub_resolver_env();
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let view = inspect_from(
                py,
                TypedRequestArgs {
                    blas_threads: Some(py.eval(c"\"auto\"", None, None).expect("auto literal")),
                    ..Default::default()
                },
            )
            .expect("auto parses");
            assert_eq!(
                view.blas.clone_ref(py).bind(py).borrow().threads.value,
                BlasThreads::Auto
            );

            let view = inspect_from(
                py,
                TypedRequestArgs {
                    blas_threads: Some(py.eval(c"4", None, None).expect("count literal")),
                    ..Default::default()
                },
            )
            .expect("a count parses");
            assert_eq!(
                view.blas.clone_ref(py).bind(py).borrow().threads.value,
                BlasThreads::Count(4)
            );

            let error = inspect_from(
                py,
                TypedRequestArgs {
                    blas_threads: Some(py.eval(c"\"4\"", None, None).expect("string literal")),
                    ..Default::default()
                },
            )
            .expect_err("a numeric string is not typed input");
            let message = error_message(py, error);
            assert!(message.contains("blas.threads"), "{message}");
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn configure_records_the_selection_without_initializing_logging() {
        let _guard = serialize();
        scrub_resolver_env();
        let temp = tempfile::tempdir().expect("tempdir");
        let log_file = temp.path().join("configure-must-not-create.log");
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let recorded = configure_from(
                py,
                TypedRequestArgs {
                    threads: Some(4),
                    log_file: Some(log_file.to_string_lossy().into_owned()),
                    ..Default::default()
                },
            )
            .expect("configure resolves and records");
            let logging = recorded.logging.clone_ref(py).bind(py).borrow();
            assert_eq!(logging.file.value.as_deref(), Some(log_file.as_path()));
            assert_eq!(logging.file.source, empiroar_settings::Source::Explicit);
            assert_eq!(runtime_section(py, &recorded).threads.value, 4);
            let owner = empiroar_settings::configured_process_settings()
                .expect("the shared owner holds the recorded selection");
            assert_eq!(owner.snapshot().runtime.threads.value, 4);
            assert_eq!(
                owner.snapshot().logging.file.value.as_deref(),
                Some(log_file.as_path())
            );
            // configure initializes nothing: an applied logger would have
            // created the file appender's file.
            assert!(!log_file.exists());
            // Leave an empty recorded selection for the other tests (the
            // owner has no clear API by design; empty is the neutral
            // replacement).
            configure_from(py, TypedRequestArgs::default()).expect("reset selection");
            Ok(())
        })
        .unwrap();
    }

    /// The preflight lifecycle, in one serialized test because every step
    /// touches process-global state (the applied logging configuration and
    /// the recorded selection) shared by this whole test binary. The true
    /// lazy path — nothing recorded yet — lives in the fresh-process child
    /// test above; here an empty recorded selection stands in for it,
    /// resolving the (scrubbed) environment captured at record time.
    #[test]
    fn preflight_lifecycle_is_lazy_idempotent_and_conflict_checked() {
        let _guard = serialize();
        scrub_resolver_env();
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            // Replace any selection a prior test recorded with an empty one,
            // so the first step resolves purely from the (scrubbed) captured
            // environment.
            configure_from(py, TypedRequestArgs::default()).expect("reset selection");

            // First run under an empty recorded selection: resolves the
            // (scrubbed) environment and applies it.
            preflight_process_settings(
                None,
                &EMBED_FLAGS,
                empiroar::blas::BlasOperation::BackendDefault,
            )
            .expect("the preflight applies default logging");

            // An equivalent request is idempotent.
            preflight_process_settings(
                None,
                &EMBED_FLAGS,
                empiroar::blas::BlasOperation::BackendDefault,
            )
            .expect("the same request re-applies idempotently");

            // A zero run-level thread count is named before any work.
            let error = preflight_process_settings(
                Some(0),
                &EMBED_FLAGS,
                empiroar::blas::BlasOperation::BackendDefault,
            )
            .expect_err("zero threads");
            let message = error_message(py, error);
            assert!(message.contains("runtime.threads"), "{message}");

            // A bad selection is rejected when it is recorded, not at run
            // time: configure validates the request before storing it.
            let error = configure_from(
                py,
                TypedRequestArgs {
                    settings_file: Some("/nonexistent/empiroar-settings-missing.yaml".to_owned()),
                    ..Default::default()
                },
            )
            .expect_err("a missing selected file fails at configure");
            let message = error_message(py, error);
            assert!(
                message.contains("/nonexistent/empiroar-settings-missing.yaml"),
                "{message}"
            );

            // An equal explicit request re-applies idempotently; a different
            // one fails by name before work — and that conflict is also the
            // proof the recorded selection drives the runs: a lazy
            // environment resolution (scrubbed above) would resolve `info`
            // and succeed.
            configure_from(
                py,
                TypedRequestArgs {
                    log_level: Some("info".to_owned()),
                    ..Default::default()
                },
            )
            .expect("configure an equal level");
            preflight_process_settings(
                None,
                &EMBED_FLAGS,
                empiroar::blas::BlasOperation::BackendDefault,
            )
            .expect("equal explicit level is idempotent");

            configure_from(
                py,
                TypedRequestArgs {
                    log_level: Some("error".to_owned()),
                    ..Default::default()
                },
            )
            .expect("configure the conflicting level");
            let error = preflight_process_settings(
                None,
                &EMBED_FLAGS,
                empiroar::blas::BlasOperation::BackendDefault,
            )
            .expect_err("conflicting request");
            let message = error_message(py, error);
            assert!(
                message.contains("process logging is already initialized"),
                "{message}"
            );
            assert!(message.contains("error"), "{message}");

            // Restore the empty selection for any later test in this binary.
            configure_from(py, TypedRequestArgs::default()).expect("clear selection");
            Ok(())
        })
        .unwrap();
    }

    /// The get_logger level query: the lazy path resolves the
    /// environment captured per call, the recorded selection replaces it, and
    /// the recorded selection's frozen environment beats later process-env
    /// changes. The true lazy path (nothing recorded yet) needs a fresh
    /// process — the shared owner has no reset API by design, and the other
    /// tests in this binary record selections — so it runs as a child of
    /// this test binary (the repo's established process-isolation pattern).
    #[test]
    fn the_lazy_selection_paths_run_in_a_fresh_child_process() {
        if std::env::var_os(LAZY_SELECTION_CHILD).is_some() {
            lazy_selection_paths_child_body();
            return;
        }
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "settings::tests::the_lazy_selection_paths_run_in_a_fresh_child_process",
                "--nocapture",
            ])
            .env(LAZY_SELECTION_CHILD, "1")
            .status()
            .expect("the fresh-process child must start");
        assert!(status.success(), "the fresh-process child failed");
    }

    /// Marker env var distinguishing the fresh-process child run of the lazy
    /// lifecycle test from the parent that spawned it.
    const LAZY_SELECTION_CHILD: &str = "EMPIROAR_TEST_LAZY_SELECTION_CHILD";

    /// The fresh-process body: nothing is recorded yet, so both the level
    /// query and the typed-run preflight resolve the environment captured at
    /// *this* call, and a selection recorded through the shared low-level
    /// owner drives them — the stable extension keeps no private registry.
    fn lazy_selection_paths_child_body() {
        scrub_resolver_env();

        // The lazy level query resolves the captured environment per call.
        assert_eq!(
            effective_python_log_level().expect("lazy resolution"),
            "INFO"
        );
        // Per-call dynamics: a later environment change is visible to the
        // next lazy query, because nothing has been frozen yet.
        std::env::set_var("EMPIROAR_LOG_LEVEL", "DEBUG");
        assert_eq!(
            effective_python_log_level().expect("per-call lazy resolution"),
            "DEBUG"
        );

        // The lazy preflight resolves the captured environment, applies the
        // default logging, and accepts the storage policy at the root
        // without constructing a runtime.
        preflight_process_settings(
            None,
            &EMBED_FLAGS,
            empiroar::blas::BlasOperation::BackendDefault,
        )
        .expect("the lazy preflight applies default settings");
        assert!(
            matches!(
                empiroar::storage::storage_runtime_state(),
                empiroar::storage::StorageRuntimeState::AcceptedOnly(_)
            ),
            "the lazy preflight accepted the storage policy without constructing a runtime"
        );
        std::env::remove_var("EMPIROAR_LOG_LEVEL");

        // Recording through the shared owner drives the bindings: a
        // selection captured and recorded with the low-level API is what
        // the level query and the preflight consume (no duplicated
        // registry in this extension).
        let selection = empiroar_settings::ProcessSelection::capture(
            empiroar::cli::settings::capture_process_env(),
            None,
            empiroar_settings::ExplicitSettings::new()
                .with_log_level(empiroar_settings::LogLevel::Warn),
            false,
        )
        .expect("capture the owner-recorded selection");
        empiroar_settings::configure_process_selection(selection);
        // The query reads the recorded selection: its explicit Python level
        // wins over the environment tier.
        assert_eq!(
            effective_python_log_level().expect("selection-driven resolution"),
            "WARNING"
        );
        // The frozen environment: a later process-env change cannot leak
        // into the recorded selection's resolutions.
        std::env::set_var("EMPIROAR_LOG_LEVEL", "ERROR");
        assert_eq!(
            effective_python_log_level().expect("frozen env beats later changes"),
            "WARNING"
        );
        std::env::remove_var("EMPIROAR_LOG_LEVEL");
    }

    #[test]
    fn python_level_query_failures_keep_the_two_exception_contracts() {
        let _guard = serialize();
        scrub_resolver_env();
        // The env-value spelling failures raise the ValueError get_logger
        // has always raised (message names the variable); every other
        // resolution failure stays the named ProcessSettingsError.
        let invalid_env = python_level_query_error(SettingsError::InvalidEnvValue {
            name: "EMPIROAR_LOG_LEVEL",
            expected: LogLevel::EXPECTED,
            found: "`verbose`".to_owned(),
        });
        let empty_env = python_level_query_error(SettingsError::EmptyEnvValue {
            name: "EMPIROAR_LOG_LEVEL",
        });
        let missing_file = python_level_query_error(SettingsError::SelectedFileMissing {
            path: PathBuf::from("/nonexistent/empiroar-settings-missing.yaml"),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "not found"),
        });
        Python::initialize();
        Python::attach(|py| {
            for error in [invalid_env, empty_env] {
                assert!(
                    error.is_instance_of::<pyo3::exceptions::PyValueError>(py),
                    "a bad EMPIROAR_LOG_LEVEL must surface as ValueError, got {error:?}"
                );
            }
            assert!(
                missing_file.is_instance_of::<ProcessSettingsError>(py),
                "a structural failure must stay ProcessSettingsError, got {missing_file:?}"
            );
        });
    }
}
