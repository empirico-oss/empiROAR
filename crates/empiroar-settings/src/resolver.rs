//! Pure resolution of explicit > canonical environment > YAML > defaults.
//!
//! Entry points supply captured inputs. Resolution installs no resources and
//! never reads the process environment; only the default CPU topology is queried.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use crate::document::SettingsDocument;
use crate::error::SettingsError;
use crate::values::{BlasThreads, LogFormat, LogLevel, LogTarget};

const ENV_THREADS: &str = "EMPIROAR_THREADS";
const ENV_STORAGE_WORKERS: &str = "EMPIROAR_STORAGE_WORKERS";
const ENV_BLAS_THREADS: &str = "EMPIROAR_BLAS_THREADS";
const ENV_LOG_LEVEL: &str = "EMPIROAR_LOG_LEVEL";
const ENV_LOG_FORMAT: &str = "EMPIROAR_LOG_FORMAT";
const ENV_LOG_TARGET: &str = "EMPIROAR_LOG_TARGET";
const ENV_LOG_FILE: &str = "EMPIROAR_LOG_FILE";
const ENV_SETTINGS_FILE: &str = "EMPIROAR_SETTINGS_FILE";
const EXPECT_THREADS: &str = "a positive integer";
const EXPECT_BLAS_THREADS: &str = "a positive integer or `auto`";

// Match the backend actually linked on each target. These inputs are checked
// for conflicts, never used as additional precedence tiers.
#[cfg(target_os = "macos")]
const APPLICABLE_BACKEND_THREAD_INPUTS: &[&str] = &["VECLIB_MAXIMUM_THREADS"];
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const APPLICABLE_BACKEND_THREAD_INPUTS: &[&str] = &["MKL_NUM_THREADS"];
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const APPLICABLE_BACKEND_THREAD_INPUTS: &[&str] = &["OPENBLAS_NUM_THREADS"];
#[cfg(not(any(
    target_os = "macos",
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "aarch64"),
)))]
const APPLICABLE_BACKEND_THREAD_INPUTS: &[&str] = &[];

/// Captured environment inputs; unknown names are never consulted.
///
/// ```
/// use empiroar_settings::EnvMap;
/// let env: EnvMap = [("EMPIROAR_THREADS", "4")].into_iter().collect();
/// assert_eq!(env.get("EMPIROAR_THREADS"), Some("4"));
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EnvMap {
    entries: BTreeMap<String, String>,
}

impl EnvMap {
    /// Look up a supplied input.
    ///
    /// # Arguments
    ///
    /// * `name` — the exact environment variable name.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.entries.get(name).map(String::as_str)
    }
}

impl<K: Into<String>, V: Into<String>> FromIterator<(K, V)> for EnvMap {
    fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> Self {
        Self {
            entries: iter
                .into_iter()
                .map(|(k, v)| (k.into(), v.into()))
                .collect(),
        }
    }
}

/// Provenance of one resolved value, including defaults and derived budgets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    /// An explicit caller override.
    Explicit,
    /// A canonical environment input.
    Env {
        /// The variable supplying the value.
        name: &'static str,
    },
    /// The explicitly selected settings document.
    Yaml {
        /// File origin, absent for in-memory documents.
        path: Option<PathBuf>,
        /// Dotted document field.
        key: &'static str,
    },
    /// The documented fallback.
    Default,
    /// A budget computed from another resolved field.
    Derived,
}

impl fmt::Display for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Explicit => write!(f, "explicit"),
            Self::Env { name } => write!(f, "env({name})"),
            Self::Yaml {
                path: Some(path),
                key,
            } => write!(f, "yaml({}, {})", path.display(), key),
            Self::Yaml { path: None, key } => write!(f, "yaml({key})"),
            Self::Default => write!(f, "default"),
            Self::Derived => write!(f, "derived"),
        }
    }
}

/// One effective setting and the tier that supplied it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sourced<T> {
    /// Effective value.
    pub value: T,
    /// Its provenance.
    pub source: Source,
}

impl<T> Sourced<T> {
    /// Pair a value with its provenance.
    ///
    /// # Arguments
    ///
    /// * `value` — the resolved value.
    /// * `source` — the tier supplying the value.
    pub fn new(value: T, source: Source) -> Self {
        Self { value, source }
    }
}

/// Typed caller overrides; absent fields continue through lower tiers.
///
/// ```
/// use empiroar_settings::{ExplicitSettings, LogLevel};
/// let explicit = ExplicitSettings::new().with_threads(8).with_log_level(LogLevel::Debug);
/// assert_eq!(explicit.log_level(), Some(LogLevel::Debug));
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExplicitSettings {
    threads: Option<u32>,
    storage_workers: Option<u32>,
    blas_threads: Option<BlasThreads>,
    log_level: Option<LogLevel>,
    log_format: Option<LogFormat>,
    log_target: Option<LogTarget>,
    log_file: Option<PathBuf>,
}

impl ExplicitSettings {
    /// Create empty overrides so all fields resolve from lower tiers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the runtime thread budget.
    ///
    /// # Arguments
    ///
    /// * `threads` — count, validated positive at resolution.
    pub fn with_threads(mut self, threads: u32) -> Self {
        self.threads = Some(threads);
        self
    }

    /// Override the storage worker budget.
    ///
    /// # Arguments
    ///
    /// * `workers` — count, validated positive at resolution.
    pub fn with_storage_workers(mut self, workers: u32) -> Self {
        self.storage_workers = Some(workers);
        self
    }

    /// Override the BLAS thread policy.
    ///
    /// # Arguments
    ///
    /// * `threads` — auto policy or a positive count.
    pub fn with_blas_threads(mut self, threads: BlasThreads) -> Self {
        self.blas_threads = Some(threads);
        self
    }

    /// Override the shared process logging policy.
    ///
    /// # Arguments
    ///
    /// * `level` — the root policy applied to both logging backends.
    pub fn with_log_level(mut self, level: LogLevel) -> Self {
        self.log_level = Some(level);
        self
    }

    /// Return the explicit level for a field-local logger query.
    pub fn log_level(&self) -> Option<LogLevel> {
        self.log_level
    }

    /// Override the output format.
    ///
    /// # Arguments
    ///
    /// * `format` — the selected output encoding.
    pub fn with_log_format(mut self, format: LogFormat) -> Self {
        self.log_format = Some(format);
        self
    }

    /// Override the output target.
    ///
    /// # Arguments
    ///
    /// * `target` — the selected console stream.
    pub fn with_log_target(mut self, target: LogTarget) -> Self {
        self.log_target = Some(target);
        self
    }

    /// Override the log destination file.
    ///
    /// # Arguments
    ///
    /// * `path` — a nonempty path, validated at resolution.
    pub fn with_log_file(mut self, path: impl Into<PathBuf>) -> Self {
        self.log_file = Some(path.into());
        self
    }

    /// Preserve recorded fields that a run does not override.
    pub(crate) fn overlay(&self, overrides: &Self) -> Self {
        Self {
            threads: overrides.threads.or(self.threads),
            storage_workers: overrides.storage_workers.or(self.storage_workers),
            blas_threads: overrides.blas_threads.or(self.blas_threads),
            log_level: overrides.log_level.or(self.log_level),
            log_format: overrides.log_format.or(self.log_format),
            log_target: overrides.log_target.or(self.log_target),
            log_file: overrides.log_file.clone().or_else(|| self.log_file.clone()),
        }
    }
}

/// An already-parsed document paired with its optional origin for provenance.
#[derive(Debug, Clone, Copy)]
pub struct SelectedDocument<'a> {
    path: Option<&'a Path>,
    document: &'a SettingsDocument,
}

impl<'a> SelectedDocument<'a> {
    /// Select an in-memory document.
    ///
    /// # Arguments
    ///
    /// * `document` — the validated document.
    pub fn new(document: &'a SettingsDocument) -> Self {
        Self {
            path: None,
            document,
        }
    }

    /// Select a document loaded from a named file.
    ///
    /// # Arguments
    ///
    /// * `path` — the file origin.
    /// * `document` — the validated document.
    pub fn from_file(path: &'a Path, document: &'a SettingsDocument) -> Self {
        Self {
            path: Some(path),
            document,
        }
    }
}

/// All inputs to a deterministic resolution; no process state is captured here.
#[derive(Debug, Clone)]
pub struct ResolveInputs<'a> {
    /// Captured environment.
    pub env: &'a EnvMap,
    /// Explicitly selected, parsed YAML.
    pub selected: Option<SelectedDocument<'a>>,
    /// Typed caller inputs.
    pub explicit: ExplicitSettings,
    /// Default to warning rather than info when no level is supplied.
    pub quiet: bool,
}

/// Resolved parallelism budgets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedRuntime {
    /// Effective runtime thread budget.
    pub threads: Sourced<u32>,
    /// Effective storage worker budget.
    pub storage_workers: Sourced<u32>,
}

/// Resolved BLAS policy; application belongs to the backend owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedBlas {
    /// Effective BLAS thread policy.
    pub threads: Sourced<BlasThreads>,
}

/// Shared logging policy and destinations, resolved once for both backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedLogging {
    /// Effective process root level.
    pub level: Sourced<LogLevel>,
    /// Effective output encoding.
    pub format: Sourced<LogFormat>,
    /// Effective console stream.
    pub target: Sourced<LogTarget>,
    /// Effective explicit file, or unset with default provenance.
    pub file: Sourced<Option<PathBuf>>,
}

/// Immutable, inspectable settings snapshot; constructing it initializes nothing.
///
/// ```
/// use empiroar_settings::{resolve_settings, EnvMap, ExplicitSettings, ResolveInputs, LogLevel};
/// let snapshot = resolve_settings(ResolveInputs {
///     env: &EnvMap::default(), selected: None,
///     explicit: ExplicitSettings::new(), quiet: false,
/// }).unwrap();
/// assert_eq!(snapshot.logging.level.value, LogLevel::Info);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedSettings {
    /// Resolution profile, retained for subsequent resource configuration.
    pub quiet: bool,
    /// Parallelism budgets.
    pub runtime: ResolvedRuntime,
    /// BLAS thread policy.
    pub blas: ResolvedBlas,
    /// Logging policy and outputs.
    pub logging: ResolvedLogging,
}

/// Resolve a complete snapshot in deterministic field order.
///
/// # Arguments
///
/// * `inputs` — captured environment, selected YAML, overrides, and profile.
///
/// # Errors
///
/// Returns a named validation error before any process resource is initialized.
pub fn resolve_settings(inputs: ResolveInputs<'_>) -> Result<ResolvedSettings, SettingsError> {
    let threads = resolve_threads(&inputs)?;
    let storage_workers = resolve_storage_workers(&inputs, threads.value)?;
    let blas = resolve_blas(&inputs)?;
    let selected = logging_field(inputs.selected, |logging| logging.level())
        .map(|level| (level, yaml_source(inputs.selected, "logging.level")));
    let level = resolve_log_level(
        inputs.env,
        inputs.explicit.log_level,
        selected,
        inputs.quiet,
    )?;
    let format = resolve_log_format(&inputs)?;
    let target = resolve_log_target(&inputs)?;
    let file = resolve_log_file(&inputs)?;
    Ok(ResolvedSettings {
        quiet: inputs.quiet,
        runtime: ResolvedRuntime {
            threads,
            storage_workers,
        },
        blas,
        logging: ResolvedLogging {
            level,
            format,
            target,
            file,
        },
    })
}

fn resolve_threads(inputs: &ResolveInputs<'_>) -> Result<Sourced<u32>, SettingsError> {
    if let Some(count) = inputs.explicit.threads {
        return positive_explicit(count, "runtime.threads")
            .map(|count| Sourced::new(count, Source::Explicit));
    }
    if let Some(raw) = inputs.env.get(ENV_THREADS) {
        return positive_env(ENV_THREADS, raw)
            .map(|count| Sourced::new(count, Source::Env { name: ENV_THREADS }));
    }
    if let Some(count) = inputs
        .selected
        .and_then(|s| s.document.runtime())
        .and_then(|r| r.threads())
    {
        return Ok(Sourced::new(
            count,
            yaml_source(inputs.selected, "runtime.threads"),
        ));
    }
    let cpus = u32::try_from(num_cpus::get()).unwrap_or(u32::MAX);
    Ok(Sourced::new(cpus.max(1), Source::Default))
}

fn resolve_storage_workers(
    inputs: &ResolveInputs<'_>,
    effective_threads: u32,
) -> Result<Sourced<u32>, SettingsError> {
    if let Some(count) = inputs.explicit.storage_workers {
        return positive_explicit(count, "runtime.storage_workers")
            .map(|count| Sourced::new(count, Source::Explicit));
    }
    if let Some(raw) = inputs.env.get(ENV_STORAGE_WORKERS) {
        return positive_env(ENV_STORAGE_WORKERS, raw).map(|count| {
            Sourced::new(
                count,
                Source::Env {
                    name: ENV_STORAGE_WORKERS,
                },
            )
        });
    }
    if let Some(count) = inputs
        .selected
        .and_then(|s| s.document.runtime())
        .and_then(|r| r.storage_workers())
    {
        return Ok(Sourced::new(
            count,
            yaml_source(inputs.selected, "runtime.storage_workers"),
        ));
    }
    Ok(Sourced::new(effective_threads.max(1), Source::Derived))
}

fn positive_explicit(count: u32, field: &'static str) -> Result<u32, SettingsError> {
    if count == 0 {
        return Err(SettingsError::InvalidExplicitValue {
            field,
            expected: EXPECT_THREADS,
            found: "0".to_owned(),
        });
    }
    Ok(count)
}

fn positive_env(name: &'static str, raw: &str) -> Result<u32, SettingsError> {
    parse_env(name, raw, EXPECT_THREADS, |text| {
        text.parse::<u32>().ok().filter(|count| *count > 0)
    })
}

fn resolve_blas(inputs: &ResolveInputs<'_>) -> Result<ResolvedBlas, SettingsError> {
    let threads = if let Some(policy) = inputs.explicit.blas_threads {
        let policy = match policy {
            BlasThreads::Auto => BlasThreads::Auto,
            BlasThreads::Count(count) => {
                BlasThreads::Count(positive_explicit(count, "blas.threads")?)
            }
        };
        Sourced::new(policy, Source::Explicit)
    } else if let Some(raw) = inputs.env.get(ENV_BLAS_THREADS) {
        let policy = parse_env(
            ENV_BLAS_THREADS,
            raw,
            EXPECT_BLAS_THREADS,
            BlasThreads::parse_strict,
        )?;
        Sourced::new(
            policy,
            Source::Env {
                name: ENV_BLAS_THREADS,
            },
        )
    } else if let Some(policy) = inputs
        .selected
        .and_then(|s| s.document.blas())
        .and_then(|b| b.threads())
    {
        Sourced::new(policy, yaml_source(inputs.selected, "blas.threads"))
    } else {
        Sourced::new(BlasThreads::Auto, Source::Default)
    };
    if let BlasThreads::Count(count) = threads.value {
        for backend in APPLICABLE_BACKEND_THREAD_INPUTS {
            let Some(backend_value) = inputs
                .env
                .get(backend)
                .and_then(|raw| raw.trim().parse::<u32>().ok())
                .filter(|count| *count > 0)
            else {
                continue;
            };
            if backend_value != count {
                return Err(SettingsError::BlasBackendThreadConflict {
                    canonical_source: format!("blas.threads ({})", threads.source),
                    canonical_value: count,
                    backend,
                    backend_value,
                });
            }
        }
    }
    Ok(ResolvedBlas { threads })
}

/// Resolve only the shared process level without validating unrelated inputs.
///
/// Import-time logger queries use the same precedence and quiet defaults as a
/// full snapshot while deferring unrelated validation until native preflight.
///
/// # Arguments
///
/// * `env` — captured environment; only `EMPIROAR_LOG_LEVEL` is read.
/// * `explicit` — configured explicit process level, if supplied.
/// * `selected` — selected YAML level and provenance, if supplied.
/// * `quiet` — use warning rather than info for an unsupplied level.
///
/// # Errors
///
/// Returns a named error for an empty or invalid canonical environment level.
pub fn resolve_log_level(
    env: &EnvMap,
    explicit: Option<LogLevel>,
    selected: Option<(LogLevel, Source)>,
    quiet: bool,
) -> Result<Sourced<LogLevel>, SettingsError> {
    if let Some(level) = explicit {
        return Ok(Sourced::new(level, Source::Explicit));
    }
    if let Some(raw) = env.get(ENV_LOG_LEVEL) {
        let level = parse_env(ENV_LOG_LEVEL, raw, LogLevel::EXPECTED, LogLevel::parse)?;
        return Ok(Sourced::new(
            level,
            Source::Env {
                name: ENV_LOG_LEVEL,
            },
        ));
    }
    if let Some((level, source)) = selected {
        return Ok(Sourced::new(level, source));
    }
    Ok(Sourced::new(
        if quiet {
            LogLevel::Warn
        } else {
            LogLevel::Info
        },
        Source::Default,
    ))
}

fn resolve_log_format(inputs: &ResolveInputs<'_>) -> Result<Sourced<LogFormat>, SettingsError> {
    if let Some(format) = inputs.explicit.log_format {
        return Ok(Sourced::new(format, Source::Explicit));
    }
    if let Some(raw) = inputs.env.get(ENV_LOG_FORMAT) {
        let format = parse_env(
            ENV_LOG_FORMAT,
            raw,
            "`plain` or `json`",
            LogFormat::parse_strict,
        )?;
        return Ok(Sourced::new(
            format,
            Source::Env {
                name: ENV_LOG_FORMAT,
            },
        ));
    }
    if let Some(format) = logging_field(inputs.selected, |logging| logging.format()) {
        return Ok(Sourced::new(
            format,
            yaml_source(inputs.selected, "logging.format"),
        ));
    }
    Ok(Sourced::new(LogFormat::Plain, Source::Default))
}

fn resolve_log_target(inputs: &ResolveInputs<'_>) -> Result<Sourced<LogTarget>, SettingsError> {
    if let Some(target) = inputs.explicit.log_target {
        return Ok(Sourced::new(target, Source::Explicit));
    }
    if let Some(raw) = inputs.env.get(ENV_LOG_TARGET) {
        let target = parse_env(
            ENV_LOG_TARGET,
            raw,
            "`stderr` or `stdout`",
            LogTarget::parse_strict,
        )?;
        return Ok(Sourced::new(
            target,
            Source::Env {
                name: ENV_LOG_TARGET,
            },
        ));
    }
    if let Some(target) = logging_field(inputs.selected, |logging| logging.target()) {
        return Ok(Sourced::new(
            target,
            yaml_source(inputs.selected, "logging.target"),
        ));
    }
    Ok(Sourced::new(LogTarget::Stderr, Source::Default))
}

/// Canonical typed values reject emptiness rather than treating it as unset.
fn parse_env<T>(
    name: &'static str,
    raw: &str,
    expected: &'static str,
    parse: impl FnOnce(&str) -> Option<T>,
) -> Result<T, SettingsError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SettingsError::EmptyEnvValue { name });
    }
    parse(trimmed).ok_or_else(|| SettingsError::InvalidEnvValue {
        name,
        expected,
        found: format!("`{trimmed}`"),
    })
}

fn resolve_log_file(inputs: &ResolveInputs<'_>) -> Result<Sourced<Option<PathBuf>>, SettingsError> {
    if let Some(path) = inputs.explicit.log_file.clone() {
        if path.as_os_str().is_empty() || path.to_str().is_some_and(|text| text.trim().is_empty()) {
            return Err(SettingsError::InvalidExplicitValue {
                field: "logging.file",
                expected: "a non-empty path",
                found: format!("`{}`", path.display()),
            });
        }
        return Ok(Sourced::new(Some(path), Source::Explicit));
    }
    if let Some(raw) = inputs.env.get(ENV_LOG_FILE) {
        let trimmed = raw.trim();
        // Unlike typed inputs, a blank log file preserves compatibility-unset.
        if !trimmed.is_empty() {
            return Ok(Sourced::new(
                Some(PathBuf::from(trimmed)),
                Source::Env { name: ENV_LOG_FILE },
            ));
        }
    }
    if let Some(path) = inputs
        .selected
        .and_then(|s| s.document.logging())
        .and_then(|l| l.file())
    {
        return Ok(Sourced::new(
            Some(path.to_path_buf()),
            yaml_source(inputs.selected, "logging.file"),
        ));
    }
    Ok(Sourced::new(None, Source::Default))
}

fn logging_field<T>(
    selected: Option<SelectedDocument<'_>>,
    field: fn(&crate::document::Logging) -> Option<T>,
) -> Option<T> {
    selected.and_then(|s| s.document.logging()).and_then(field)
}

fn yaml_source(selected: Option<SelectedDocument<'_>>, key: &'static str) -> Source {
    Source::Yaml {
        path: selected.and_then(|s| s.path).map(Path::to_path_buf),
        key,
    }
}

/// Select a settings file without discovery or filesystem access.
///
/// An explicit selector wins over the environment, even if its file will be
/// missing. Empty selectors are errors, never requests to try a lower tier.
///
/// # Arguments
///
/// * `explicit` — caller-supplied path selector, if present.
/// * `env` — captured environment containing an optional settings-file selector.
pub fn select_settings_file(
    explicit: Option<&str>,
    env: &EnvMap,
) -> Result<Option<PathBuf>, SettingsError> {
    if let Some(selector) = explicit {
        let trimmed = selector.trim();
        if trimmed.is_empty() {
            return Err(SettingsError::EmptySettingsSelector {
                selector: "--settings",
            });
        }
        return Ok(Some(PathBuf::from(trimmed)));
    }
    match env.get(ENV_SETTINGS_FILE) {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(SettingsError::EmptySettingsSelector {
                    selector: ENV_SETTINGS_FILE,
                });
            }
            Ok(Some(PathBuf::from(trimmed)))
        }
        None => Ok(None),
    }
}
