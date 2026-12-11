//! Pure parsing and layered resolution of Empiroar's process settings.
//!
//! This is the low-level settings crate. It owns two pure stages, deliberately
//! separated so each stays independently testable:
//!
//! 1. **Parsing**: reading the strictly typed, version-gated YAML
//!    document an entry point explicitly selected — [`parse_document`] and
//!    the [`loader`] functions. No working-directory discovery, no
//!    `testkit.settings.yaml` interpretation, no environment access.
//! 2. **Resolution**: layering `explicit > environment > YAML >
//!    default` over a supplied env map, explicit caller overrides, and the
//!    optional parsed document into one provenance-bearing
//!    [`ResolvedSettings`] snapshot — [`resolve_settings`] and
//!    [`select_settings_file`].
//!
//! It also owns the one piece of process-global state in the crate: the
//! recorded **process selection** — [`ProcessSelection`],
//! [`configure_process_selection`], [`configured_process_settings`] — the
//! immutable inputs-plus-snapshot record every consumer in the native
//! boundary reads instead of keeping a private registry. Recording and
//! retrieving it initialize no resource and perform no I/O; see the
//! `selection` module's documentation for its lifecycle contract.
//!
//! The full field, default, precedence, and error contract both stages
//! enforce is pinned in this crate's `README.md` and is the acceptance spec for
//! its tests.
//!
//! # Scope rules
//!
//! - **No process-global *resources*.** Neither stage initializes a logger,
//!   thread pool, Tokio runtime, or BLAS policy, and neither writes the
//!   process environment. Entry points capture the environment (into an
//!   [`EnvMap`]) and choose the file; the resolver only layers what it is
//!   handed. The one system read is the pinned default thread count
//!   (`num_cpus::get()`), a side-effect-free topology query.
//! - **Errors are returned, not printed.** Resolution performs no logging.
//! - **Strict by construction.** A selected document must carry integer
//!   `version: 1`; unknown keys (including `tools`, `packages`, `datasets`),
//!   explicit `null` for any field, and malformed or mistyped values are
//!   named [`SettingsError`]s so the format can expand intentionally.
//!   Canonical environment names are validated; obsolete logging environment
//!   names are ignored.
//! - **External dependencies only**: `serde_yaml_ng` (the maintained fork of
//!   the end-of-life `serde_yaml`; the choice is recorded next to the
//!   workspace dependency) and `num_cpus` (the pinned default thread count).
//!   No facade, domain, PyO3, or workflows crate may be pulled in from here,
//!   and none is.
//!
//! # Examples
//!
//! ```
//! use empiroar_settings::{
//!     parse_document, resolve_settings, EnvMap, ExplicitSettings, ResolveInputs,
//!     SelectedDocument, Source,
//! };
//!
//! let document = parse_document(
//!     "version: 1\nlogging:\n  level: DEBUG\nblas:\n  threads: auto\n",
//! )
//! .unwrap();
//! let env: EnvMap = [("EMPIROAR_THREADS", "4")].into_iter().collect();
//! let snapshot = resolve_settings(ResolveInputs {
//!     env: &env,
//!     selected: Some(SelectedDocument::new(&document)),
//!     explicit: ExplicitSettings::new(),
//!     quiet: false,
//! })
//! .unwrap();
//! // Env beats YAML for threads; YAML supplies the shared logging level.
//! assert_eq!(snapshot.runtime.threads.source, Source::Env { name: "EMPIROAR_THREADS" });
//! assert_eq!(
//!     snapshot.logging.level.source,
//!     Source::Yaml { path: None, key: "logging.level" }
//! );
//! ```

mod document;
mod error;
mod loader;
mod resolver;
mod selection;
mod values;

pub use document::{
    parse_document, Blas, Logging, Runtime, SettingsDocument, CURRENT_SETTINGS_VERSION,
};
pub use error::SettingsError;
pub use loader::{load_document, load_selected_document, load_selected_log_level};
pub use resolver::{
    resolve_log_level, resolve_settings, select_settings_file, EnvMap, ExplicitSettings,
    ResolveInputs, ResolvedBlas, ResolvedLogging, ResolvedRuntime, ResolvedSettings,
    SelectedDocument, Source, Sourced,
};
pub use selection::{
    configure_process_selection, configured_process_settings, resolve_selected_settings,
    ProcessSelection,
};
pub use values::{BlasThreads, LogFormat, LogLevel, LogTarget};
