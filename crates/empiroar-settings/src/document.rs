//! The strict versioned settings document and its parser.
//!
//! The document is an optional, explicitly selected YAML file whose shape is
//! pinned by this crate's README contract. Parsing is a deliberate
//! hand-written walk rather than a derive-based deserialize, for two reasons
//! the contract calls out:
//!
//! 1. **Typed errors name the field, section, and path.** `deny_unknown_fields`
//!    would reject unknown keys, but only as a formatted serde message string;
//!    the walk builds [`SettingsError`] variants directly so callers (the CLI,
//!    PyO3 bindings) can render consistent, structured diagnostics.
//! 2. **Explicit `null` is distinguishable from an absent key.** serde maps
//!    `null` onto `Option::None` for optional fields, silently erasing the
//!    difference the contract makes an error.
//!
//! The version gate runs before section parsing (the research note's
//! "hand-written version check"): a document must carry the integer
//! [`CURRENT_SETTINGS_VERSION`] before anything else is interpreted.
//! Duplicate mapping entries are rejected by the YAML parser itself (a
//! malformed-document error naming the duplicated key, pinned by test), so
//! a document can never silently last-win a repeated field.
//!
//! This module never touches the filesystem, environment, or process-global
//! state; the optional file loader in [`crate::loader`] is the only I/O path.

use std::path::{Path, PathBuf};

use serde_yaml_ng::{Mapping, Number, Value};

use crate::error::{document_root_scope, SettingsError};
use crate::values::{BlasThreads, LogFormat, LogLevel, LogTarget};

/// Version of the settings document format this crate parses.
///
/// Version map:
/// - `1` — initial process settings document: `version`, `runtime`
///   (`threads`, `storage_workers`), `blas` (`threads`), `logging`
///   (`level`, `format`, `target`, `file`).
pub const CURRENT_SETTINGS_VERSION: u32 = 1;

/// Keys accepted at the document root, in documented order.
const ROOT_KEYS: &[&str] = &["version", "runtime", "blas", "logging"];
/// Keys accepted in the `runtime` section.
const RUNTIME_KEYS: &[&str] = &["threads", "storage_workers"];
/// Keys accepted in the `blas` section.
const BLAS_KEYS: &[&str] = &["threads"];
/// Keys accepted in the `logging` section.
const LOGGING_KEYS: &[&str] = &["level", "format", "target", "file"];

/// A parsed settings document: the `version` gate echo plus whatever the
/// selected document said, section by section.
///
/// Absent sections and absent fields are `None` here — "nothing at this
/// layer" — never a default; defaults are a resolver concern, which
/// layers `explicit > environment > YAML > default` over exactly this type.
///
/// # Examples
///
/// ```
/// use empiroar_settings::{parse_document, BlasThreads};
///
/// let doc = parse_document("version: 1\nblas:\n  threads: auto\n").unwrap();
/// assert_eq!(doc.version(), 1);
/// assert_eq!(doc.blas().unwrap().threads(), Some(BlasThreads::Auto));
/// assert!(doc.runtime().is_none());
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingsDocument {
    version: u32,
    runtime: Option<Runtime>,
    blas: Option<Blas>,
    logging: Option<Logging>,
}

impl SettingsDocument {
    /// The document's `version` gate value; always
    /// [`CURRENT_SETTINGS_VERSION`] for a document that parsed.
    pub fn version(&self) -> u32 {
        self.version
    }

    /// The `runtime` section, if the document has one.
    pub fn runtime(&self) -> Option<&Runtime> {
        self.runtime.as_ref()
    }

    /// The `blas` section, if the document has one.
    pub fn blas(&self) -> Option<&Blas> {
        self.blas.as_ref()
    }

    /// The `logging` section, if the document has one.
    pub fn logging(&self) -> Option<&Logging> {
        self.logging.as_ref()
    }
}

/// The `runtime` section: process parallelism budgets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Runtime {
    threads: Option<u32>,
    storage_workers: Option<u32>,
}

impl Runtime {
    /// `runtime.threads` — a validated positive count, if the document sets it.
    ///
    /// Effective threads, the `num_cpus` default, and the derived storage
    /// budget are resolver outputs; the document only carries the raw
    /// validated value.
    pub fn threads(&self) -> Option<u32> {
        self.threads
    }

    /// `runtime.storage_workers` — a validated positive count, if set.
    pub fn storage_workers(&self) -> Option<u32> {
        self.storage_workers
    }
}

/// The `blas` section: BLAS threading policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Blas {
    threads: Option<BlasThreads>,
}

impl Blas {
    /// `blas.threads` — an explicit positive count or `auto`, if set.
    ///
    /// This is the policy value; the backend-aware effective value is
    /// computed and verified by the resource-owning layer.
    pub fn threads(&self) -> Option<BlasThreads> {
        self.threads
    }
}

/// The `logging` section: Rust and Python log configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Logging {
    level: Option<LogLevel>,
    format: Option<LogFormat>,
    target: Option<LogTarget>,
    file: Option<PathBuf>,
}

impl Logging {
    /// `logging.level` — the shared process root level, if set.
    pub fn level(&self) -> Option<LogLevel> {
        self.level
    }

    /// `logging.format` — the output format, if set.
    pub fn format(&self) -> Option<LogFormat> {
        self.format
    }

    /// `logging.target` — the output target, if set.
    pub fn target(&self) -> Option<LogTarget> {
        self.target
    }

    /// `logging.file` — a non-empty log file path, if set.
    ///
    /// Note the parser rejects `logging.file: null` — the optional field is
    /// left unset by omitting the key, never by writing `null`.
    pub fn file(&self) -> Option<&Path> {
        self.file.as_deref()
    }
}

/// Parse a settings document from YAML text.
///
/// # Arguments
///
/// * `yaml` — the document text to parse. No file is read and no path is
///   recorded in errors; use [`crate::load_document`] when the text comes
///   from an explicitly selected file so errors name the file.
///
/// # Errors
///
/// Returns a [`SettingsError`] naming the first contract violation: malformed
/// YAML, a non-mapping root, a missing/non-integer/unsupported `version`,
/// an unknown key at the root or in a section (including `tools`, `packages`,
/// `datasets`), an explicit `null` for any field or section, or a value that
/// fails strict typed validation.
pub fn parse_document(yaml: &str) -> Result<SettingsDocument, SettingsError> {
    parse_document_at(yaml, None)
}

/// Parse a settings document whose text came from `path`, so every
/// document-level error names the file.
pub(crate) fn parse_document_at(
    yaml: &str,
    path: Option<&Path>,
) -> Result<SettingsDocument, SettingsError> {
    let root: Value =
        serde_yaml_ng::from_str(yaml).map_err(|error| SettingsError::MalformedYaml {
            path: path.map(Path::to_path_buf),
            message: error.to_string(),
        })?;
    parse_root(&root, path)
}

/// Parse only the shared logging level needed by import-time Python loggers.
///
/// The version gate, YAML syntax, root shape, logging-section shape, and
/// `logging.level` value remain strict. Other fields are deliberately
/// not interpreted: their validation belongs to full inspection and native
/// run preflight, where those settings are actually consumed.
pub(crate) fn parse_log_level_at(
    yaml: &str,
    path: Option<&Path>,
) -> Result<Option<LogLevel>, SettingsError> {
    let root: Value =
        serde_yaml_ng::from_str(yaml).map_err(|error| SettingsError::MalformedYaml {
            path: path.map(Path::to_path_buf),
            message: error.to_string(),
        })?;
    let Some(mapping) = root.as_mapping() else {
        return Err(SettingsError::DocumentNotMapping {
            path: owned(path),
            found: describe_value(&root),
        });
    };
    gate_version(mapping, path)?;
    let Some(logging) = mapping
        .iter()
        .find(|(key, _)| key.as_str() == Some("logging"))
        .map(|(_, value)| value)
    else {
        return Ok(None);
    };
    let logging = match logging {
        Value::Null => return Err(null_value(document_root_scope(), "logging", path)),
        Value::Mapping(logging) => logging,
        other => {
            return Err(SettingsError::SectionNotMapping {
                path: owned(path),
                section: "logging",
                found: describe_value(other),
            })
        }
    };
    logging
        .iter()
        .find(|(key, _)| key.as_str() == Some("level"))
        .map(|(_, value)| parse_log_level(value, path))
        .transpose()
}

/// Walk a parsed YAML value as the document root.
fn parse_root(root: &Value, path: Option<&Path>) -> Result<SettingsDocument, SettingsError> {
    let Some(mapping) = root.as_mapping() else {
        return Err(SettingsError::DocumentNotMapping {
            path: owned(path),
            found: describe_value(root),
        });
    };

    // Version gate first: nothing else in the document is interpreted until
    // the format version is known, mirroring the roar-format gate.
    let version = gate_version(mapping, path)?;

    let mut runtime = None;
    let mut blas = None;
    let mut logging = None;
    for (key, value) in mapping {
        match key.as_str() {
            // Consumed by the version gate above; nothing further to check.
            Some("version") => {}
            Some("runtime") => {
                runtime = Some(parse_section(value, "runtime", path, parse_runtime)?)
            }
            Some("blas") => blas = Some(parse_section(value, "blas", path, parse_blas)?),
            Some("logging") => {
                logging = Some(parse_section(value, "logging", path, parse_logging)?)
            }
            Some(key) => {
                return Err(SettingsError::UnknownKey {
                    path: owned(path),
                    scope: document_root_scope(),
                    key: key.to_owned(),
                    expected: ROOT_KEYS,
                })
            }
            None => {
                // Non-string YAML keys are never part of the format; report
                // them by description rather than silently skipping.
                return Err(SettingsError::UnknownKey {
                    path: owned(path),
                    scope: document_root_scope(),
                    key: describe_value(key),
                    expected: ROOT_KEYS,
                });
            }
        }
    }

    Ok(SettingsDocument {
        version,
        runtime,
        blas,
        logging,
    })
}

/// Validate the required integer `version: 1` gate.
fn gate_version(mapping: &Mapping, path: Option<&Path>) -> Result<u32, SettingsError> {
    let Some(raw) = mapping
        .iter()
        .find(|(key, _)| key.as_str() == Some("version"))
        .map(|(_, value)| value)
    else {
        return Err(SettingsError::MissingVersion { path: owned(path) });
    };

    let Value::Number(number) = raw else {
        return Err(SettingsError::InvalidVersion {
            path: owned(path),
            found: describe_value(raw),
        });
    };
    // `as_u64` is `Some` only for non-negative integers: floats and negative
    // integers fall through to the named error below.
    match number.as_u64() {
        Some(1) => Ok(CURRENT_SETTINGS_VERSION),
        Some(found) if found > u64::from(CURRENT_SETTINGS_VERSION) => {
            Err(SettingsError::UnsupportedVersion {
                path: owned(path),
                found,
                supported: CURRENT_SETTINGS_VERSION,
            })
        }
        Some(found) => Err(SettingsError::InvalidVersion {
            path: owned(path),
            found: format!("integer `{found}`"),
        }),
        None => Err(SettingsError::InvalidVersion {
            path: owned(path),
            found: describe_value(raw),
        }),
    }
}

/// Parse one section: reject `null` (never silently unset), require a
/// mapping, then hand the mapping to the section-specific walker.
///
/// Passing the walker as a function keeps each section's key set and value
/// rules in one place while sharing the null/mapping/unknown-key scaffolding.
fn parse_section<T>(
    value: &Value,
    section: &'static str,
    path: Option<&Path>,
    walk: fn(&Mapping, Option<&Path>) -> Result<T, SettingsError>,
) -> Result<T, SettingsError> {
    match value {
        Value::Null => Err(SettingsError::NullValue {
            path: owned(path),
            scope: document_root_scope(),
            key: section,
        }),
        Value::Mapping(mapping) => walk(mapping, path),
        other => Err(SettingsError::SectionNotMapping {
            path: owned(path),
            section,
            found: describe_value(other),
        }),
    }
}

fn parse_runtime(mapping: &Mapping, path: Option<&Path>) -> Result<Runtime, SettingsError> {
    let mut threads = None;
    let mut storage_workers = None;
    for (key, value) in mapping {
        match key.as_str() {
            Some("threads") => {
                threads = Some(parse_positive_u32(
                    value,
                    "runtime",
                    "threads",
                    "a positive integer",
                    path,
                )?)
            }
            Some("storage_workers") => {
                storage_workers = Some(parse_positive_u32(
                    value,
                    "runtime",
                    "storage_workers",
                    "a positive integer",
                    path,
                )?)
            }
            Some(key) => {
                return Err(unknown_key("runtime", key, RUNTIME_KEYS, path));
            }
            None => {
                return Err(unknown_key(
                    "runtime",
                    &describe_value(key),
                    RUNTIME_KEYS,
                    path,
                ));
            }
        }
    }
    Ok(Runtime {
        threads,
        storage_workers,
    })
}

fn parse_blas(mapping: &Mapping, path: Option<&Path>) -> Result<Blas, SettingsError> {
    let mut threads = None;
    for (key, value) in mapping {
        match key.as_str() {
            Some("threads") => match value {
                Value::Null => {
                    return Err(SettingsError::NullValue {
                        path: owned(path),
                        scope: "blas",
                        key: "threads",
                    })
                }
                Value::String(text) if text == "auto" => threads = Some(BlasThreads::Auto),
                Value::Number(_) => {
                    threads = Some(BlasThreads::Count(parse_positive_u32(
                        value,
                        "blas",
                        "threads",
                        "a positive integer or `auto`",
                        path,
                    )?))
                }
                other => {
                    return Err(SettingsError::InvalidValue {
                        path: owned(path),
                        scope: "blas",
                        key: "threads",
                        expected: "a positive integer or `auto`",
                        found: describe_value(other),
                    })
                }
            },
            Some(key) => return Err(unknown_key("blas", key, BLAS_KEYS, path)),
            None => return Err(unknown_key("blas", &describe_value(key), BLAS_KEYS, path)),
        }
    }
    Ok(Blas { threads })
}

fn parse_logging(mapping: &Mapping, path: Option<&Path>) -> Result<Logging, SettingsError> {
    let mut level = None;
    let mut format = None;
    let mut target = None;
    let mut file = None;
    for (key, value) in mapping {
        match key.as_str() {
            Some("level") => {
                level = Some(parse_log_level(value, path)?);
            }
            Some("format") => match value {
                Value::Null => {
                    return Err(null_value("logging", "format", path));
                }
                Value::String(text) => match text.as_str() {
                    "plain" => format = Some(LogFormat::Plain),
                    "json" => format = Some(LogFormat::Json),
                    _ => {
                        return Err(invalid_value(
                            "logging",
                            "format",
                            "`plain` or `json`",
                            &describe_value(value),
                            path,
                        ))
                    }
                },
                other => {
                    return Err(invalid_value(
                        "logging",
                        "format",
                        "`plain` or `json`",
                        &describe_value(other),
                        path,
                    ))
                }
            },
            Some("target") => match value {
                Value::Null => {
                    return Err(null_value("logging", "target", path));
                }
                Value::String(text) => match text.as_str() {
                    "stderr" => target = Some(LogTarget::Stderr),
                    "stdout" => target = Some(LogTarget::Stdout),
                    _ => {
                        return Err(invalid_value(
                            "logging",
                            "target",
                            "`stderr` or `stdout`",
                            &describe_value(value),
                            path,
                        ))
                    }
                },
                other => {
                    return Err(invalid_value(
                        "logging",
                        "target",
                        "`stderr` or `stdout`",
                        &describe_value(other),
                        path,
                    ))
                }
            },
            Some("file") => match value {
                Value::Null => {
                    return Err(null_value("logging", "file", path));
                }
                Value::String(text) if !text.trim().is_empty() => {
                    file = Some(PathBuf::from(text));
                }
                Value::String(_) => {
                    return Err(invalid_value(
                        "logging",
                        "file",
                        "a non-empty path string",
                        "an empty or whitespace-only string",
                        path,
                    ))
                }
                other => {
                    return Err(invalid_value(
                        "logging",
                        "file",
                        "a non-empty path string",
                        &describe_value(other),
                        path,
                    ))
                }
            },
            Some(key) => return Err(unknown_key("logging", key, LOGGING_KEYS, path)),
            None => {
                return Err(unknown_key(
                    "logging",
                    &describe_value(key),
                    LOGGING_KEYS,
                    path,
                ))
            }
        }
    }
    Ok(Logging {
        level,
        format,
        target,
        file,
    })
}

/// Validate the shared root-only policy without interpreting backend filters.
fn parse_log_level(value: &Value, path: Option<&Path>) -> Result<LogLevel, SettingsError> {
    match value {
        Value::Null => Err(null_value("logging", "level", path)),
        Value::String(text) => LogLevel::parse(text).ok_or_else(|| {
            invalid_value(
                "logging",
                "level",
                LogLevel::EXPECTED,
                &describe_value(value),
                path,
            )
        }),
        other => Err(invalid_value(
            "logging",
            "level",
            LogLevel::EXPECTED,
            &describe_value(other),
            path,
        )),
    }
}

/// A strict positive integer that must fit a thread count.
///
/// Floats (`2.5`), negative numbers, zero, strings, and booleans are named
/// [`SettingsError::InvalidValue`]s — counts are validated positive here,
/// before any pool or runtime is created by the resource owners. `expected`
/// lets the caller state the field's full accepted shape (the BLAS thread
/// count also accepts `auto`).
fn parse_positive_u32(
    value: &Value,
    scope: &'static str,
    key: &'static str,
    expected: &'static str,
    path: Option<&Path>,
) -> Result<u32, SettingsError> {
    match value {
        Value::Null => Err(null_value(scope, key, path)),
        Value::Number(number) => match positive_u32(number) {
            Some(count) => Ok(count),
            None => Err(invalid_value(
                scope,
                key,
                expected,
                &describe_value(value),
                path,
            )),
        },
        other => Err(invalid_value(
            scope,
            key,
            expected,
            &describe_value(other),
            path,
        )),
    }
}

/// Extract a positive `u32` thread count from a YAML number, if it is one.
fn positive_u32(number: &Number) -> Option<u32> {
    let as_u64 = number.as_u64()?;
    u32::try_from(as_u64).ok().filter(|count| *count > 0)
}

/// Build an `UnknownKey` error for a rejected key inside `scope`.
fn unknown_key(
    scope: &'static str,
    key: &str,
    expected: &'static [&'static str],
    path: Option<&Path>,
) -> SettingsError {
    SettingsError::UnknownKey {
        path: owned(path),
        scope,
        key: key.to_owned(),
        expected,
    }
}

/// Build a `NullValue` error for `key` in `scope`.
fn null_value(scope: &'static str, key: &'static str, path: Option<&Path>) -> SettingsError {
    SettingsError::NullValue {
        path: owned(path),
        scope,
        key,
    }
}

/// Build an `InvalidValue` error for `key` in `scope`.
fn invalid_value(
    scope: &'static str,
    key: &'static str,
    expected: &'static str,
    found: &str,
    path: Option<&Path>,
) -> SettingsError {
    SettingsError::InvalidValue {
        path: owned(path),
        scope,
        key,
        expected,
        found: found.to_owned(),
    }
}

/// Copy an optional path into the error-owning form.
fn owned(path: Option<&Path>) -> Option<PathBuf> {
    path.map(Path::to_path_buf)
}

/// Describe a raw YAML value for error messages, including its kind so a
/// `"1"` string reads differently from the integer `1`.
fn describe_value(value: &Value) -> String {
    match value {
        Value::Null => "null".to_owned(),
        Value::Bool(boolean) => format!("boolean `{boolean}`"),
        Value::Number(number) => {
            if number.is_f64() {
                format!("floating-point `{number}`")
            } else {
                format!("integer `{number}`")
            }
        }
        Value::String(text) => format!("string \"{text}\""),
        Value::Sequence(_) => "a sequence".to_owned(),
        Value::Mapping(_) => "a mapping".to_owned(),
        Value::Tagged(_) => "a tagged value".to_owned(),
    }
}
