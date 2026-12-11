//! Typed error taxonomy for settings document loading, parsing, and
//! layered resolution.
//!
//! Every variant names the offending field, input, or path so callers can
//! report a precise remedy before any logger or resource exists — the
//! contract's "name the problem and the remedy" style, modeled on
//! [`IncompatibleRoarFormatVersion`](empiroar_core::roar_format_version::IncompatibleRoarFormatVersion).
//! Variants that carry a `path` were produced by the file loader (the
//! document came from disk); `None` means the document came from a string.
//! Resolver variants name the environment input or explicit field
//! instead of a document path.

use std::fmt;
use std::io;
use std::path::PathBuf;

/// Everything that can go wrong loading or parsing an explicitly selected
/// settings document.
///
/// The type deliberately has no `std::env`, logger, or process-exit surface:
/// producing one of these errors never touches process-global state, so
/// entry points can report failures before initialization.
#[derive(Debug)]
pub enum SettingsError {
    /// The explicitly selected settings file does not exist on disk.
    ///
    /// Selection is not discovery: the environment selector is never a
    /// fallback for a bad explicit selection, so this is terminal.
    SelectedFileMissing {
        /// The path that was explicitly selected.
        path: PathBuf,
        /// The underlying filesystem error (`ErrorKind::NotFound`).
        source: io::Error,
    },
    /// The selected settings file exists but its contents could not be read.
    SelectedFileUnreadable {
        /// The path that was explicitly selected.
        path: PathBuf,
        /// The underlying filesystem error (permissions, EISDIR, ...).
        source: io::Error,
    },
    /// The document is not valid YAML.
    MalformedYaml {
        /// Origin of the document text, when it was loaded from a file.
        path: Option<PathBuf>,
        /// The YAML parser's message, including line/column location.
        message: String,
    },
    /// The document root is not a YAML mapping (empty, scalar, or sequence).
    DocumentNotMapping {
        /// Origin of the document text, when it was loaded from a file.
        path: Option<PathBuf>,
        /// Description of what was found instead of a mapping.
        found: String,
    },
    /// A selected document has no `version` key at all.
    MissingVersion {
        /// Origin of the document text, when it was loaded from a file.
        path: Option<PathBuf>,
    },
    /// `version` is present but is not the integer `1` (wrong type, `null`,
    /// `0`, negative, ...).
    InvalidVersion {
        /// Origin of the document text, when it was loaded from a file.
        path: Option<PathBuf>,
        /// Description of the found value, e.g. `string `"1"``.
        found: String,
    },
    /// `version` is an integer newer than this crate supports.
    UnsupportedVersion {
        /// Origin of the document text, when it was loaded from a file.
        path: Option<PathBuf>,
        /// The version found in the document.
        found: u64,
        /// The newest version this crate can parse.
        supported: u32,
    },
    /// A key that is not part of the format, at the document root or inside
    /// a section. `tools`, `packages`, and `datasets` arrive here: they are
    /// unknown keys so the format can expand intentionally.
    UnknownKey {
        /// Origin of the document text, when it was loaded from a file.
        path: Option<PathBuf>,
        /// Where the key appeared: the document root or a section name.
        scope: &'static str,
        /// The rejected key (a description for non-string YAML keys).
        key: String,
        /// The keys accepted at this location, in document order.
        expected: &'static [&'static str],
    },
    /// A section's value is neither a mapping nor `null` (e.g. a scalar).
    SectionNotMapping {
        /// Origin of the document text, when it was loaded from a file.
        path: Option<PathBuf>,
        /// The section that was expected to be a mapping.
        section: &'static str,
        /// Description of what was found instead.
        found: String,
    },
    /// An explicit YAML `null` where a value is required.
    ///
    /// `null` never means "unset at this layer" — the reader must omit the
    /// key instead; this is the pinned decision for optional fields such as
    /// `logging.file` and for whole sections.
    NullValue {
        /// Origin of the document text, when it was loaded from a file.
        path: Option<PathBuf>,
        /// Where the key appeared: the document root or a section name.
        scope: &'static str,
        /// The key whose value was explicitly `null`.
        key: &'static str,
    },
    /// A value is present but has the wrong type, shape, or range for its
    /// field.
    InvalidValue {
        /// Origin of the document text, when it was loaded from a file.
        path: Option<PathBuf>,
        /// The section containing the field.
        scope: &'static str,
        /// The field whose value was rejected.
        key: &'static str,
        /// What the field accepts, rendered for a human.
        expected: &'static str,
        /// Description of what was found.
        found: String,
    },
    /// An empty value for a canonical typed environment input.
    ///
    /// Empty canonical level/count/format/target values are rejected rather
    /// than treated as unset; the one compatibility exception is
    /// `EMPIROAR_LOG_FILE`, which never takes this error because empty there
    /// means unset.
    EmptyEnvValue {
        /// The environment input whose value was empty.
        name: &'static str,
    },
    /// An environment value that fails its tier's typed validation.
    ///
    /// Canonical names fail here on any parse failure; obsolete logging
    /// environment names are never consulted.
    InvalidEnvValue {
        /// The environment input whose value was rejected.
        name: &'static str,
        /// What the input accepts, rendered for a human.
        expected: &'static str,
        /// The rejected (trimmed) value.
        found: String,
    },
    /// An explicit caller value that fails validation (for example a zero
    /// thread count).
    ///
    /// Counts are validated positive here, before any pool or runtime is
    /// created by the resource-owning layers.
    InvalidExplicitValue {
        /// The field the explicit value was supplied for.
        field: &'static str,
        /// What the field accepts, rendered for a human.
        expected: &'static str,
        /// The rejected value.
        found: String,
    },
    /// A resolved BLAS thread count disagrees with an applicable backend
    /// thread input on the compiled target.
    ///
    /// Backend inputs are conflict-checked against the resolved canonical
    /// policy, never layered; `auto` never conflicts because it defers to
    /// the backend.
    BlasBackendThreadConflict {
        /// Field-aware provenance label of the canonical count, e.g.
        /// `blas.threads (env(EMPIROAR_BLAS_THREADS))` or
        /// `blas.threads (explicit)`.
        canonical_source: String,
        /// The resolved canonical count.
        canonical_value: u32,
        /// The applicable backend input name.
        backend: &'static str,
        /// The count the backend input carries.
        backend_value: u32,
    },
    /// An empty settings-file selector (explicit or from the environment).
    ///
    /// An empty selector is never treated as "unset": the selection table
    /// pins it as a named error so a typo'd `--settings ""` cannot silently
    /// fall back to environment-only resolution.
    EmptySettingsSelector {
        /// Which selector was empty: `--settings` or
        /// `EMPIROAR_SETTINGS_FILE`.
        selector: &'static str,
    },
}

impl SettingsError {
    /// Render the optional document origin as a Display suffix.
    fn path_suffix(path: &Option<PathBuf>) -> String {
        match path {
            Some(path) => format!(" (file: {})", path.display()),
            None => String::new(),
        }
    }

    /// Human phrase for where a key appeared: the root or a named section.
    fn scope_phrase(scope: &str) -> String {
        if scope == document_root_scope() {
            "the document root".to_owned()
        } else {
            format!("section `{scope}`")
        }
    }
}

/// Scope label shared with the parser for root-level keys.
pub(crate) fn document_root_scope() -> &'static str {
    "document root"
}

impl fmt::Display for SettingsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SettingsError::SelectedFileMissing { path, source } => write!(
                f,
                "explicitly selected settings file `{}` does not exist ({source})",
                path.display()
            ),
            SettingsError::SelectedFileUnreadable { path, source } => write!(
                f,
                "explicitly selected settings file `{}` could not be read: {source}",
                path.display()
            ),
            SettingsError::MalformedYaml { path, message } => write!(
                f,
                "malformed YAML in settings document{}: {message}",
                Self::path_suffix(path)
            ),
            SettingsError::DocumentNotMapping { path, found } => write!(
                f,
                "settings document must be a YAML mapping with a `version` key; found {found}{}",
                Self::path_suffix(path)
            ),
            SettingsError::MissingVersion { path } => write!(
                f,
                "selected settings document must carry an integer `version: 1`{}",
                Self::path_suffix(path)
            ),
            SettingsError::InvalidVersion { path, found } => write!(
                f,
                "invalid `version` in settings document: found {found}, expected the integer 1{}",
                Self::path_suffix(path)
            ),
            SettingsError::UnsupportedVersion {
                path,
                found,
                supported,
            } => write!(
                f,
                "unsupported settings document version: document is {found}, this empiroar supports version {supported}; upgrade empiroar{}",
                Self::path_suffix(path)
            ),
            SettingsError::UnknownKey {
                path,
                scope,
                key,
                expected,
            } => {
                write!(
                    f,
                    "unknown key `{key}` in {} (expected one of: {})",
                    Self::scope_phrase(scope),
                    expected.join(", ")
                )?;
                if *scope == document_root_scope() && matches!(key.as_str(), "tools" | "packages" | "datasets") {
                    // Tailored guidance for the sections the format explicitly
                    // rules out, so users do not hunt for a
                    // tool-overlay feature that does not exist.
                    write!(f, "; `{key}` sections are not part of the settings format and are never merged from other documents")?;
                }
                write!(f, "{}", Self::path_suffix(path))
            }
            SettingsError::SectionNotMapping {
                path,
                section,
                found,
            } => write!(
                f,
                "section `{section}` must be a YAML mapping; found {found}{}",
                Self::path_suffix(path)
            ),
            SettingsError::NullValue { path, scope, key } => write!(
                f,
                "explicit `null` for `{key}` in {}: omit the key to leave the field unset{}",
                Self::scope_phrase(scope),
                Self::path_suffix(path)
            ),
            SettingsError::InvalidValue {
                path,
                scope,
                key,
                expected,
                found,
            } => write!(
                f,
                "invalid value for `{key}` in {}: expected {expected}, found {found}{}",
                Self::scope_phrase(scope),
                Self::path_suffix(path)
            ),
            SettingsError::EmptyEnvValue { name } => write!(
                f,
                "empty value for environment variable `{name}`: unset the variable instead — \
                 empty typed values are rejected"
            ),
            SettingsError::InvalidEnvValue {
                name,
                expected,
                found,
            } => write!(
                f,
                "invalid value for environment variable `{name}`: expected {expected}, found {found}"
            ),
            SettingsError::InvalidExplicitValue {
                field,
                expected,
                found,
            } => write!(
                f,
                "invalid explicit value for `{field}`: expected {expected}, found {found}"
            ),
            SettingsError::BlasBackendThreadConflict {
                canonical_source,
                canonical_value,
                backend,
                backend_value,
            } => write!(
                f,
                "BLAS thread count conflict: {canonical_source} resolves to {canonical_value} \
                 threads, but applicable backend input `{backend}` sets {backend_value}; unset \
                 one of them — backend thread inputs are conflict-checked against the resolved \
                 policy, never layered"
            ),
            SettingsError::EmptySettingsSelector { selector } => write!(
                f,
                "empty settings file selector: `{selector}` must be a non-empty path or unset"
            ),
        }
    }
}

impl std::error::Error for SettingsError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SettingsError::SelectedFileMissing { source, .. }
            | SettingsError::SelectedFileUnreadable { source, .. } => Some(source),
            _ => None,
        }
    }
}
