//! Entry-point process settings: capture, selection, resolution, inspection.
//!
//! This module is the shared facade composition point the settings plan calls
//! the "entry-point resolver": every CLI funnel (the `empiroar` binary, the
//! SDK [`run_from_argv`](crate::cli::run_from_argv), and the Python console
//! entry) reaches the process settings snapshot through it, while the pure
//! [`empiroar_settings`] crate below owns parsing and layered resolution.
//! Entry points capture the environment and choose the file; the settings
//! crate reads/parses the explicitly selected document separately from pure
//! field resolution, and owns no process-global state.
//!
//! Every funnel performs a **full clap parse first** and
//! then hands the parsed [`Cli`] root fields to this module, so three
//! operations live here:
//!
//! - [`resolve_process_settings`] composes
//!   [`select_settings_file`](empiroar_settings::select_settings_file) →
//!   [`load_selected_document`](empiroar_settings::load_selected_document) →
//!   [`resolve_settings`](empiroar_settings::resolve_settings) into one call
//!   taking the explicit CLI inputs, a captured env map, and the quiet
//!   profile. It stays side-effect-free: no logger, pool, runtime, or env
//!   writes. The PyO3 snapshot view reuses it; its richer
//!   explicit input set goes through
//!   [`resolve_process_settings_with_explicit`].
//! - [`inspect_effective_settings`] implements the root
//!   `--show-effective-settings` flag (reworked to
//!   read the parsed `Cli` instead of scanning argv). It resolves the
//!   snapshot and prints it as stable JSON — every value and its source,
//!   including `auto` and unset — so the funnels exit *before* the logger,
//!   OTEL, Rayon, storage, and BLAS are ever initialized.
//! - [`resolve_and_init_logging`] is the run path's shared step: resolve the
//!   snapshot from the parsed root flags and
//!   install typed tracing logging via
//!   [`init_logging_with`](empiroar_runtime::logging::init_logging_with).
//!
//! Errors are reported to stderr by the caller-facing functions themselves
//! (prefixed `empiroar:`), because the whole point is that they surface
//! *before any logger exists*, keeping stdout purely the machine-readable
//! snapshot.

use std::path::Path;

use empiroar_settings::{BlasThreads, EnvMap, ExplicitSettings, ResolvedSettings, SettingsError};
use serde_json::json;

use crate::cli::args::Cli;

/// Exit code for input-shaped settings failures on every funnel.
///
/// Matches clap's usage-error exit code so a caller cannot distinguish a
/// `--settings`/`--threads` diagnosis from clap's own usage errors by exit
/// status alone. Used by both the inspection path and the run path.
const SETTINGS_INPUT_EXIT_CODE: i32 = 2;

// ---------------------------------------------------------------------------
// Environment capture
// ---------------------------------------------------------------------------

/// Capture the process environment for settings resolution.
///
/// Entry points call this once and hand the result to
/// [`resolve_process_settings`]; the resolver itself never reads
/// `std::env`, which keeps resolution deterministic and testable.
///
/// Entries that are not valid UTF-8 are skipped rather than panicking
/// (`std::env::vars` would panic): the resolver's inputs are all UTF-8
/// grammars, so a non-UTF-8 entry is unrepresentable as input, and a CLI
/// must not die over an unrelated malformed variable.
///
/// # Examples
///
/// ```
/// use empiroar::cli::settings::capture_process_env;
///
/// let env = capture_process_env();
/// // Unknown keys are captured but simply never consulted by the resolver.
/// assert_eq!(env.get("EMPIROAR_DEFINITELY_NOT_SET_9F1C"), None);
/// ```
pub fn capture_process_env() -> EnvMap {
    EnvMap::from_iter(std::env::vars_os().filter_map(|(key, value)| {
        let key = key.into_string().ok()?;
        let value = value.into_string().ok()?;
        Some((key, value))
    }))
}

// ---------------------------------------------------------------------------
// Shared entry-point resolver
// ---------------------------------------------------------------------------

/// The inputs one entry point supplies to [`resolve_process_settings`].
///
/// `settings_selector` is the explicit `--settings` value as supplied (an
/// empty string is a named error, never "no selection"); selection between
/// it and `EMPIROAR_SETTINGS_FILE` happens inside the resolver, per the
/// pinned selection table. `threads` is the explicit `--threads`/Python
/// input; `quiet` is the initialization profile for this run only.
#[derive(Debug, Clone, Copy)]
pub struct ProcessSettingsRequest<'a> {
    /// The captured environment to resolve against (see
    /// [`capture_process_env`]).
    pub env: &'a EnvMap,
    /// The explicit settings-file selector, if the caller received one.
    pub settings_selector: Option<&'a str>,
    /// The explicit thread-count override, if the caller received one.
    pub threads: Option<usize>,
    /// The explicit `--log`/typed-`log` file destination, if the caller
    /// received one — the explicit tier of `logging.file`, layered into the
    /// resolution so the snapshot reports it with `explicit` provenance.
    pub log_file: Option<&'a Path>,
    /// The initialization profile: quiet runs default to `WARNING` instead
    /// of `INFO`.
    pub quiet: bool,
}

/// Select, load, and resolve the process settings snapshot.
///
/// Composition of the pure settings crate's three stages: selection
/// (`--settings` > `EMPIROAR_SETTINGS_FILE` > no file; no working-directory
/// discovery), loading of the explicitly selected document (a missing or
/// invalid file is a named error), and layered resolution
/// (`explicit > env > YAML > default`). The returned snapshot carries every
/// effective value and its source; nothing process-global is initialized
/// or written.
///
/// # Arguments
///
/// * `request` — the captured env, the explicit selector and thread count,
///   and the quiet profile. Nothing else is read.
///
/// # Errors
///
/// Returns a [`SettingsError`] naming the offending input for an empty
/// selector, a missing/unreadable/malformed selected document, an unknown
/// YAML key, invalid typed environment values, and invalid
/// explicit values (a zero or overflowing thread count) — all before any
/// resource would be created.
///
/// # Examples
///
/// ```
/// use empiroar::cli::settings::{capture_process_env, ProcessSettingsRequest};
///
/// let env = capture_process_env();
/// let snapshot = empiroar::cli::settings::resolve_process_settings(
///     ProcessSettingsRequest {
///         env: &env,
///         settings_selector: None,
///         threads: Some(4),
///         log_file: None,
///         quiet: false,
///     },
/// )
/// .unwrap();
/// // The explicit override wins over every other tier.
/// assert_eq!(snapshot.runtime.threads.value, 4);
/// ```
pub fn resolve_process_settings(
    request: ProcessSettingsRequest<'_>,
) -> Result<ResolvedSettings, SettingsError> {
    let mut explicit = ExplicitSettings::new();
    if let Some(threads) = request.threads {
        // The resolver validates positivity; the entry point only narrows the
        // integer width, keeping the "named error, never a silent cap" rule.
        let threads = u32::try_from(threads).map_err(|_| SettingsError::InvalidExplicitValue {
            field: "runtime.threads",
            expected: "a positive integer",
            found: threads.to_string(),
        })?;
        explicit = explicit.with_threads(threads);
    }
    if let Some(log_file) = request.log_file {
        explicit = explicit.with_log_file(log_file);
    }
    resolve_process_settings_with_explicit(
        request.env,
        request.settings_selector,
        explicit,
        request.quiet,
    )
}

/// Resolve a snapshot from a full typed explicit override set.
///
/// The task-7 shape of the shared entry-point resolver: unlike
/// [`resolve_process_settings`], which takes the single `--threads`-shaped
/// explicit input the CLI funnels have, this accepts a complete
/// [`ExplicitSettings`] (the Python `configure`/`inspect` surface) while
/// keeping selection, loading, and layered resolution identical. Used by the
/// PyO3 settings view so Python resolves through the Rust resolver only —
/// there is no second implementation of the layering to drift.
///
/// The select → load → resolve composition itself lives in the settings
/// crate ([`empiroar_settings::resolve_selected_settings`]) so the
/// process-selection owner's capture and per-run re-resolution run the same
/// stages as the entry funnels; this function is the facade's typed front
/// door over it.
///
/// # Arguments
///
/// * `env` — the captured environment to resolve against (entry points
///   capture it once; see [`capture_process_env`]).
/// * `settings_selector` — the explicitly selected settings file, if any (an
///   empty string is a named error, never "no selection").
/// * `explicit` — typed caller overrides; counts are validated positive here
///   so a bad value is a named error before any resource exists.
/// * `quiet` — the initialization profile for this resolution only.
///
/// # Errors
///
/// Returns a [`SettingsError`] naming the offending input for an empty
/// selector, a missing/unreadable/malformed selected document, an unknown
/// YAML key, invalid typed environment values, and invalid
/// explicit values — all before any resource would be created.
///
/// # Examples
///
/// ```
/// use empiroar::cli::settings::capture_process_env;
/// use empiroar_settings::{EnvMap, ExplicitSettings, LogLevel};
///
/// let env = EnvMap::default();
/// let snapshot = empiroar::cli::settings::resolve_process_settings_with_explicit(
///     &env,
///     None,
///     ExplicitSettings::new().with_log_level(LogLevel::Debug),
///     false,
/// )
/// .unwrap();
/// assert_eq!(snapshot.logging.level.source.to_string(), "explicit");
/// ```
pub fn resolve_process_settings_with_explicit(
    env: &EnvMap,
    settings_selector: Option<&str>,
    explicit: ExplicitSettings,
    quiet: bool,
) -> Result<ResolvedSettings, SettingsError> {
    empiroar_settings::resolve_selected_settings(env, settings_selector, explicit, quiet)
}

// ---------------------------------------------------------------------------
// Parsed-CLI composition (full clap parse happens first)
// ---------------------------------------------------------------------------

/// Resolve the snapshot for one already-parsed [`Cli`] (normal profile).
///
/// The root `--settings` selector and `--threads` value are read from the
/// parsed `Cli` — the parse-first order is what makes them
/// available without any pre-parser — and the process environment is
/// captured once here. Kept private because it is the shared body of the
/// two funnel steps below; callers with different shapes use
/// [`resolve_process_settings`] directly.
///
/// # Arguments
///
/// * `cli` — the fully parsed root command. Only the `settings`, `threads`
///   root fields are consulted; the subcommand is not validated or used.
///
/// # Errors
///
/// Returns a [`SettingsError`] for a non-UTF-8 `--settings` value (clap
/// accepts non-UTF-8 `PathBuf` values, the resolver's grammar is UTF-8) and
/// every error of [`resolve_process_settings`]: empty selector, missing or
/// invalid selected file, invalid typed environment values, and non-positive
/// explicit thread counts.
fn resolve_for_cli(cli: &Cli) -> Result<ResolvedSettings, SettingsError> {
    // clap stores the selector as a `PathBuf`, so it may not be UTF-8; the
    // resolver's selector grammar is `&str`. A non-UTF-8 selector is a named
    // input error (the same contract the task-4 scan carried), never a
    // silent fall-through to the environment selector.
    let settings_selector = match cli.settings.as_deref() {
        Some(path) => Some(selector_str(path)?),
        None => None,
    };
    let env = capture_process_env();
    resolve_process_settings(ProcessSettingsRequest {
        env: &env,
        settings_selector,
        threads: cli.threads,
        // `--log` is the explicit tier of `logging.file` and `--quiet`
        // selects the quiet profile; both are process-scoped inputs of this
        // resolution, so the snapshot (and the inspection render) carries
        // them with `explicit` provenance instead of the engine re-reading
        // flags after resolution.
        log_file: cli.log.as_deref().map(Path::new),
        quiet: cli.quiet,
    })
}

/// Convert the parsed `--settings` value into the resolver's `&str` selector.
fn selector_str(path: &Path) -> Result<&str, SettingsError> {
    path.to_str()
        .ok_or_else(|| SettingsError::InvalidExplicitValue {
            field: "--settings",
            expected: "a valid UTF-8 file path",
            found: "<not valid UTF-8>".to_owned(),
        })
}

/// Run the `--show-effective-settings` inspection for a parsed CLI.
///
/// The caller must have completed the full clap parse and must
/// call this **before** initializing any process resource; the function
/// itself resolves the snapshot side-effect-free. On success the snapshot
/// prints to stdout as stable JSON (see [`render_snapshot_json`]); a named input error prints to
/// stderr with the `empiroar:` prefix.
///
/// Returns the process exit code: `0` on success and
/// [`SETTINGS_INPUT_EXIT_CODE`] for every named input error, so inspection
/// failures are indistinguishable by exit status from clap usage errors.
///
/// # Arguments
///
/// * `cli` — the parsed root command; only the `settings`/`threads` root
///   fields and the inspection flag are consulted.
pub fn inspect_effective_settings(cli: &Cli) -> i32 {
    match resolve_for_cli(cli) {
        Ok(snapshot) => {
            println!("{}", render_snapshot_json(&snapshot));
            0
        }
        Err(error) => {
            eprintln!("empiroar: {error}");
            SETTINGS_INPUT_EXIT_CODE
        }
    }
}

/// Resolve the snapshot for a parsed CLI and install typed logging.
///
/// This is the shared run-funnel step — parse first, then
/// resolve, then initialize — used by the `empiroar` binary, the SDK
/// `run_from_argv`, and the OTEL-enabled `main` alike, so the order cannot
/// drift between them:
///
/// 1. resolve the snapshot from the parsed root flags and captured
///    environment;
/// 2. apply the snapshot with
///    [`init_logging_with`](empiroar_runtime::logging::init_logging_with).
///
/// Every failure below has **already been printed** to stderr (named, with
/// the `empiroar:` prefix) when `Err` is returned; the caller exits with the
/// carried code and must not initialize anything else — the run's work
/// never starts:
///
/// - A settings resolution error (empty selector, missing/invalid selected
///   file, invalid typed environment values, non-positive
///   explicit thread counts) returns
///   [`SETTINGS_INPUT_EXIT_CODE`].
/// - A typed logging initialization failure returns the same code: the
///   resolved snapshot could not be applied — an unopenable log file or a later request conflicting
///   with the configuration already applied to the process. Analysis must
///   not proceed without the logger the settings requested. The CLI funnels
///   stop with exit code 2; embedded Python surfaces that as `run_cli`'s
///   return value, never a `process::exit`, so the interpreter host is
///   never terminated by a bad log path.
///
/// The no-argument adapters
/// ([`init_logging`](empiroar_runtime::logging::init_logging)/
/// [`init_quiet_logging`](empiroar_runtime::logging::init_quiet_logging))
/// keep their print-and-continue behavior: they are the compatibility
/// surface for embedded hosts and existing callers that resolve lazily.
///
/// # Arguments
///
/// * `cli` — the parsed root command; only the `settings`/`threads` root
///   fields are consulted.
///
/// # Errors
///
/// `Err(SETTINGS_INPUT_EXIT_CODE)` with the named error already printed for
/// every settings resolution failure and every typed logging initialization
/// failure; nothing was initialized in either case.
pub fn resolve_and_init_logging(cli: &Cli) -> Result<ResolvedSettings, i32> {
    let snapshot = match resolve_for_cli(cli) {
        Ok(snapshot) => snapshot,
        Err(error) => {
            eprintln!("empiroar: {error}");
            return Err(SETTINGS_INPUT_EXIT_CODE);
        }
    };
    // A typed init failure is itself a named error that stops the run
    // before work: the snapshot resolved, but the process could not be given
    // the logging it requests, and proceeding without it would silently
    // discard the user's configuration.
    if let Err(error) = empiroar_runtime::logging::init_logging_with(&snapshot) {
        eprintln!("empiroar: logging initialization failed: {error}");
        return Err(SETTINGS_INPUT_EXIT_CODE);
    }
    Ok(snapshot)
}

/// Render the snapshot as stable, machine-readable JSON.
///
/// Every field appears with its effective value and a `source` string in the
/// settings crate's provenance grammar (`explicit`, `env(NAME)`,
/// `yaml(path, key)`, `default`, `derived`), including the two shapes a
/// plain value dump would hide: `blas.threads` of `"auto"` and an unset
/// `logging.file` (`null` with a source). Key order is serde_json's sorted-map
/// order and is part of the stable contract.
///
/// The PyO3 typed view renders its `to_dict` from this same
/// function so the Python snapshot and the `--show-effective-settings`
/// output cannot drift apart.
pub fn render_snapshot_json(snapshot: &ResolvedSettings) -> String {
    let runtime = &snapshot.runtime;
    let blas = &snapshot.blas.threads;
    let logging = &snapshot.logging;
    let snapshot = json!({
        "quiet": snapshot.quiet,
        "runtime": {
            "threads": {
                "value": runtime.threads.value,
                "source": runtime.threads.source.to_string(),
            },
            "storage_workers": {
                "value": runtime.storage_workers.value,
                "source": runtime.storage_workers.source.to_string(),
            },
        },
        "blas": {
            "threads": {
                // `auto` is a policy keyword, a count is the count: the JSON
                // mirrors the typed enum instead of flattening either side.
                "value": match blas.value {
                    BlasThreads::Auto => json!("auto"),
                    BlasThreads::Count(count) => json!(count),
                },
                "source": blas.source.to_string(),
            },
        },
        "logging": {
            "level": {
                "value": logging.level.value.as_str(),
                "source": logging.level.source.to_string(),
            },
            "format": {
                "value": logging.format.value.as_str(),
                "source": logging.format.source.to_string(),
            },
            "target": {
                "value": logging.target.value.as_str(),
                "source": logging.target.source.to_string(),
            },
            "file": {
                "value": logging.file.value,
                "source": logging.file.source.to_string(),
            },
        },
    });
    serde_json::to_string_pretty(&snapshot).expect("snapshot JSON is always serializable")
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    /// Remove every environment input the resolver consults, including
    /// applicable BLAS backend inputs.
    ///
    /// Tests that reach the real environment (anything going through
    /// [`capture_process_env`]) scrub first so a developer's ambient
    /// `EMPIROAR_THREADS` or `EMPIROAR_LOG_LEVEL` cannot flip an assertion — the same
    /// determinism discipline the Python subprocess tests apply to their
    /// child environments. The removals are idempotent and no test sets
    /// these keys, so parallel tests scrubbing concurrently stay safe.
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

    /// Parse tokens into a root [`Cli`] exactly like the funnels do.
    fn parse_cli(tokens: &[&str]) -> Cli {
        Cli::try_parse_from(std::iter::once("empiroar").chain(tokens.iter().copied()))
            .expect("tokens parse")
    }

    // -----------------------------------------------------------------
    // Parsed-CLI composition
    // -----------------------------------------------------------------

    #[test]
    fn resolve_for_cli_reads_the_parsed_root_flags_and_layers_them() {
        scrub_resolver_env();
        let temp = tempfile::tempdir().expect("tempdir");
        let file = write_document(
            &temp.path().join("settings.yaml"),
            "version: 1\nruntime:\n  threads: 3\nlogging:\n  level: DEBUG\n",
        );

        let cli = parse_cli(&["--settings", &file, "--threads", "7"]);
        let snapshot = resolve_for_cli(&cli).expect("resolution succeeds");
        // The parsed --threads wins over the YAML tier; the parsed --settings
        // selected the document the YAML tier is read from.
        assert_eq!(snapshot.runtime.threads.value, 7);
        assert_eq!(snapshot.runtime.threads.source.to_string(), "explicit");
        assert_eq!(snapshot.logging.level.value.as_str(), "DEBUG");
        assert_eq!(
            snapshot.logging.level.source.to_string(),
            format!("yaml({file}, logging.level)")
        );
    }

    #[test]
    fn an_empty_parsed_selector_is_rejected_by_clap_by_name() {
        scrub_resolver_env();
        // clap's PathBuf value parser rejects the empty string, so an empty
        // `--settings ""` is a clap usage error naming the flag — the same
        // "never a silent no-file" contract the task-4 scan enforced. (An
        // empty EMPIROAR_SETTINGS_FILE still reaches the resolver, which
        // names that input instead; see resolve_names_an_empty_explicit_selector
        // and the empty-env-selector tests in empiroar-settings.)
        let error = Cli::try_parse_from(["empiroar", "--settings", ""])
            .expect_err("clap rejects an empty PathBuf value");
        assert_eq!(error.kind(), clap::error::ErrorKind::InvalidValue);
        let rendered = error.to_string();
        assert!(
            rendered.contains("--settings"),
            "clap names the flag: {rendered}"
        );
    }

    #[test]
    fn resolve_for_cli_names_a_missing_selected_file() {
        scrub_resolver_env();
        let cli = parse_cli(&["--settings", "/nonexistent/empiroar-settings-missing.yaml"]);
        let error = resolve_for_cli(&cli).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("/nonexistent/empiroar-settings-missing.yaml"));
        assert!(message.contains("does not exist"));
    }

    #[cfg(unix)]
    #[test]
    fn resolve_for_cli_names_a_non_utf8_parsed_selector() {
        use std::os::unix::ffi::OsStringExt;
        scrub_resolver_env();
        // clap stores the selector as a PathBuf, so it accepts non-UTF-8
        // values; the resolver's grammar is UTF-8 and must fail by name
        // rather than silently fall through to the environment selector.
        let cli = Cli::try_parse_from([
            std::ffi::OsString::from("empiroar"),
            std::ffi::OsString::from("--settings"),
            std::ffi::OsString::from_vec(vec![0xff, 0xfe]),
        ])
        .expect("clap accepts a non-UTF-8 PathBuf value");
        let error = resolve_for_cli(&cli).unwrap_err();
        assert!(
            error.to_string().contains("UTF-8"),
            "error names the encoding: {error}"
        );
    }

    #[test]
    fn inspection_reports_resolution_errors_with_the_usage_exit_code() {
        scrub_resolver_env();
        let cli = parse_cli(&[
            "--settings",
            "/nonexistent/empiroar-settings-missing.yaml",
            "--show-effective-settings",
        ]);
        assert_eq!(inspect_effective_settings(&cli), SETTINGS_INPUT_EXIT_CODE);
    }

    #[test]
    fn resolve_and_init_logging_reports_input_errors_with_the_usage_exit_code() {
        scrub_resolver_env();
        let cli = parse_cli(&["--settings", "/nonexistent/empiroar-settings-missing.yaml"]);
        // The error has already been printed; only the exit code is needed.
        assert_eq!(
            resolve_and_init_logging(&cli).err(),
            Some(SETTINGS_INPUT_EXIT_CODE)
        );
    }
    // -----------------------------------------------------------------
    // Resolution composition
    // -----------------------------------------------------------------

    fn env_map(pairs: &[(&str, &str)]) -> EnvMap {
        pairs.iter().copied().collect()
    }

    fn write_document(path: &std::path::Path, body: &str) -> String {
        std::fs::write(path, body).expect("write settings document");
        path.to_str().expect("temp path is UTF-8").to_owned()
    }

    #[test]
    fn resolve_composes_selection_loading_and_layered_resolution() {
        let temp = tempfile::tempdir().expect("tempdir");
        let file = write_document(
            &temp.path().join("settings.yaml"),
            "version: 1\nruntime:\n  threads: 3\nlogging:\n  level: DEBUG\n",
        );

        // The environment selector chooses the file; env threads beat YAML
        // threads; the YAML logging level still applies.
        let env = env_map(&[("EMPIROAR_SETTINGS_FILE", &file), ("EMPIROAR_THREADS", "9")]);
        let snapshot = resolve_process_settings(ProcessSettingsRequest {
            env: &env,
            settings_selector: None,
            threads: None,
            log_file: None,
            quiet: false,
        })
        .expect("resolution succeeds");
        assert_eq!(snapshot.runtime.threads.value, 9);
        assert_eq!(snapshot.runtime.storage_workers.value, 9);
        assert_eq!(snapshot.logging.level.value.as_str(), "DEBUG");

        // The explicit selector wins over the environment selector, and the
        // explicit thread count wins over every other tier.
        let other = write_document(
            &temp.path().join("other.yaml"),
            "version: 1\nruntime:\n  threads: 5\nlogging:\n  target: stdout\n",
        );
        let snapshot = resolve_process_settings(ProcessSettingsRequest {
            env: &env,
            settings_selector: Some(&other),
            threads: Some(4),
            log_file: None,
            quiet: false,
        })
        .expect("resolution succeeds");
        assert_eq!(snapshot.runtime.threads.value, 4);
        assert_eq!(snapshot.runtime.threads.source.to_string(), "explicit");
        assert_eq!(snapshot.runtime.storage_workers.value, 4);
        // Proves `other.yaml` was the selected document, not the env-selected one.
        assert_eq!(snapshot.logging.target.value.as_str(), "stdout");
        assert_eq!(
            snapshot.logging.target.source.to_string(),
            format!("yaml({other}, logging.target)")
        );
    }

    #[test]
    fn resolve_names_an_empty_explicit_selector() {
        let env = EnvMap::default();
        let error = resolve_process_settings(ProcessSettingsRequest {
            env: &env,
            settings_selector: Some("  "),
            threads: None,
            log_file: None,
            quiet: false,
        })
        .unwrap_err();
        assert!(
            error.to_string().contains("--settings"),
            "error names the selector: {error}"
        );
    }

    #[test]
    fn resolve_names_a_missing_selected_file() {
        let env = EnvMap::default();
        let error = resolve_process_settings(ProcessSettingsRequest {
            env: &env,
            settings_selector: Some("/nonexistent/empiroar-settings-missing.yaml"),
            threads: None,
            log_file: None,
            quiet: false,
        })
        .unwrap_err();
        let message = error.to_string();
        assert!(message.contains("/nonexistent/empiroar-settings-missing.yaml"));
        assert!(message.contains("does not exist"));
    }

    #[test]
    fn resolve_names_an_overflowing_explicit_thread_count() {
        let env = EnvMap::default();
        let error = resolve_process_settings(ProcessSettingsRequest {
            env: &env,
            settings_selector: None,
            threads: Some(usize::MAX),
            log_file: None,
            quiet: false,
        })
        .unwrap_err();
        assert!(
            error.to_string().contains("runtime.threads"),
            "error names the field: {error}"
        );
    }

    // -----------------------------------------------------------------
    // Snapshot rendering
    // -----------------------------------------------------------------

    #[test]
    fn render_covers_every_field_value_and_source_including_auto_and_unset() {
        let env = env_map(&[("EMPIROAR_THREADS", "4"), ("EMPIROAR_BLAS_THREADS", "3")]);
        let snapshot = resolve_process_settings(ProcessSettingsRequest {
            env: &env,
            settings_selector: None,
            threads: None,
            log_file: None,
            quiet: false,
        })
        .expect("resolution succeeds");
        let rendered = serde_json::from_str::<serde_json::Value>(&render_snapshot_json(&snapshot))
            .expect("rendered snapshot is valid JSON");

        assert_eq!(rendered["quiet"], json!(false));
        assert_eq!(rendered["runtime"]["threads"]["value"], json!(4));
        assert_eq!(
            rendered["runtime"]["threads"]["source"],
            json!("env(EMPIROAR_THREADS)")
        );
        assert_eq!(rendered["runtime"]["storage_workers"]["value"], json!(4));
        assert_eq!(
            rendered["runtime"]["storage_workers"]["source"],
            json!("derived")
        );
        // A count stays a number; `auto` (below) stays a keyword string.
        assert_eq!(rendered["blas"]["threads"]["value"], json!(3));
        assert_eq!(
            rendered["blas"]["threads"]["source"],
            json!("env(EMPIROAR_BLAS_THREADS)")
        );
        assert_eq!(rendered["logging"]["level"]["value"], json!("INFO"));
        assert_eq!(rendered["logging"]["level"]["source"], json!("default"));
        assert_eq!(rendered["logging"]["format"]["value"], json!("plain"));
        assert_eq!(rendered["logging"]["target"]["value"], json!("stderr"));
        // Unset is a value with a source, not an omitted key.
        assert_eq!(rendered["logging"]["file"]["value"], json!(null));
        assert_eq!(rendered["logging"]["file"]["source"], json!("default"));
        // The auto policy renders as its keyword, not a guessed number.
        let auto_env = env_map(&[]);
        let snapshot = resolve_process_settings(ProcessSettingsRequest {
            env: &auto_env,
            settings_selector: None,
            threads: None,
            log_file: None,
            quiet: false,
        })
        .expect("resolution succeeds");
        let rendered = serde_json::from_str::<serde_json::Value>(&render_snapshot_json(&snapshot))
            .expect("rendered snapshot is valid JSON");
        assert_eq!(rendered["blas"]["threads"]["value"], json!("auto"));
    }

    #[test]
    fn inspection_rejects_notset_as_a_process_level() {
        let env = env_map(&[("EMPIROAR_LOG_LEVEL", "NOTSET")]);
        let error = resolve_process_settings(ProcessSettingsRequest {
            env: &env,
            settings_selector: None,
            threads: None,
            log_file: None,
            quiet: false,
        })
        .expect_err("NOTSET is not a process level")
        .to_string();
        assert!(
            error.contains("EMPIROAR_LOG_LEVEL") && error.contains("NOTSET"),
            "{error}"
        );
    }

    #[test]
    fn render_is_stable_across_calls() {
        let env = env_map(&[("EMPIROAR_LOG_LEVEL", "debug")]);
        let snapshot = resolve_process_settings(ProcessSettingsRequest {
            env: &env,
            settings_selector: None,
            threads: Some(2),
            log_file: None,
            quiet: true,
        })
        .expect("resolution succeeds");
        assert_eq!(
            render_snapshot_json(&snapshot),
            render_snapshot_json(&snapshot),
            "same snapshot must render byte-identically"
        );
        let rendered = serde_json::from_str::<serde_json::Value>(&render_snapshot_json(&snapshot))
            .expect("rendered snapshot is valid JSON");
        // The quiet profile is echoed because it shaped the default policy.
        assert_eq!(rendered["quiet"], json!(true));
        assert_eq!(rendered["logging"]["level"]["value"], json!("DEBUG"));
    }

    // -----------------------------------------------------------------
    // Inspection funnel (parsed-CLI shape)
    // -----------------------------------------------------------------

    #[test]
    fn inspection_prints_a_snapshot_for_flags_only_invocations() {
        scrub_resolver_env();
        let cli = parse_cli(&["--show-effective-settings"]);
        // Success is observable as the exit code alone here; the JSON shape
        // is asserted end-to-end by the Python subprocess tests.
        assert_eq!(inspect_effective_settings(&cli), 0);
    }

    #[test]
    fn inspection_tolerates_flags_around_a_complete_subcommand() {
        scrub_resolver_env();
        // Both placements of the root globals around a *complete* subcommand
        // line parse; the inspection then resolves from the parsed fields.
        let before = parse_cli(&["--show-effective-settings", "--threads", "2", "help"]);
        assert_eq!(inspect_effective_settings(&before), 0);

        let after = parse_cli(&["help", "--show-effective-settings", "--threads", "2"]);
        assert_eq!(inspect_effective_settings(&after), 0);
    }
}
