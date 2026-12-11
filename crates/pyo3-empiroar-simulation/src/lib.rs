//! PyO3 extension for the `empiroar-simulation` prototype.
//!
//! Four entry points, one per operation, each taking the operation's config as a
//! JSON document and returning its result as one. The module is private
//! (`empiroar.simulation._simulation`); `empiroar.simulation` is the supported
//! import path.
//!
//! # Why JSON across the boundary rather than `#[pyclass]` configs
//!
//! The prototype's cross-language contract is already defined exactly once, by the
//! `#[serde(default, deny_unknown_fields)]` derives on its config structs and the
//! `Serialize` derives on its results. Mirroring those ~40 fields as `#[pyclass]`
//! attributes would create a *second* definition of the same contract, in the one
//! place where drift is invisible: a field this crate forgot to forward would
//! compile, run, and silently produce a dataset configured differently from what
//! the caller asked for. Passing the document straight through means a key the
//! Python package renames is rejected by name and line, and a field added in Rust
//! reaches Python the moment its dataclass names it.
//!
//! This is also the stance the stable bindings take for their own
//! cross-language payloads: engine run summaries reach Python as frozen
//! value classes converted once from the engines' own structs, never
//! re-declared field by field.
//!
//! # Why a second extension module rather than functions on `_empiroar`
//!
//! `tskit` vendors its C sources and runs `bindgen`, which needs `libclang` on the
//! build host. Adding these four functions to the stable extension would put that
//! into every `empiroar` wheel, container image and release binary, for a code path
//! only a simulated cohort reaches. A separate cdylib keeps the cost inside
//! `pip install empiroar[simulation]`.
//!
//! # What this crate does own
//!
//! Three things, and deliberately nothing else: the GIL is released for the
//! duration of every run, a config that fails to deserialise is reported
//! separately from a run that failed, and no logger is installed. The last is not
//! an oversight — the process installs one logger, and `empiroar.core`'s
//! extension installs it, so a second `set_logger` from this module would race
//! with it for a prototype's benefit.
//!
//! Each call also resolves the process settings' selected
//! `runtime.storage_workers` policy and **accepts** it at the checked
//! storage owner — the composition-root duty the stable extension's
//! `preflight_process_settings` performs for its entry points. The
//! resolution runs against the environment captured at *this* call (the
//! module deliberately does not consult the stable extension's recorded
//! process selection, because the two cdylibs hold separately linked
//! copies of the Rust statics — the boundary the native tests document).
//! Acceptance is a side-effect-free record, so even a local-only run
//! constructs no Tokio runtime; remote storage creations consume the
//! accepted policy. A config document that names its own `storage_workers`
//! enters the resolution as the standard explicit tier of the same
//! layering — validated, sourced, and never silently ignored.

use pyo3::create_exception;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use serde::de::DeserializeOwned;
use serde::Serialize;

use empiroar_experimental::simulation::pipeline::cohort::{
    simulate_cohort_to_roar as run_simulate_cohort, SimulateCohortConfig,
};
use empiroar_experimental::simulation::pipeline::missingness::{
    add_missingness as run_add_missingness, AddMissingnessConfig,
};
use empiroar_experimental::simulation::pipeline::reference::{
    reference_from_tree as run_reference_from_tree, ReferenceFromTreeConfig,
};
use empiroar_experimental::simulation::pipeline::trees_to_roar::{
    trees_to_roar as run_trees_to_roar, TreesToRoarConfig,
};
use empiroar_experimental::simulation::Result as SimulationResult;

create_exception!(_simulation, ConfigError, PyRuntimeError);
create_exception!(_simulation, RunError, PyRuntimeError);
create_exception!(_simulation, ResultEncodingError, PyRuntimeError);

/// The selected `runtime.storage_workers` policy for this process, resolved
/// against a captured environment.
///
/// This extension is the simulation prototype's composition root — the one
/// place a caller enters the pipeline — so it resolves the process settings
/// the way every other entry point does, through the same public stages of
/// the pure `empiroar-settings` crate: selection, loading, and layered
/// resolution. Nothing process-global is installed or written by the
/// resolution itself (no logger, no Rayon pool, no storage runtime).
///
/// `explicit_override` is the caller-supplied `storage_workers` from the
/// config document — the field `reference_from_tree` has always carried. It
/// enters the resolution as the **explicit tier** of the same `explicit >
/// env > YAML > derived` layering every other empiroar input uses (the same
/// treatment the stable extension's `configure` gives its `storage_workers`
/// argument), so an old payload keeps working, a positive count is validated
/// before any work, and the policy it produces carries the `explicit`
/// source. `None` and the legacy value `0` run under the process's selected
/// budget.
///
/// The entry point narrows the integer width with a named error (the
/// stable extension's `explicit_count` rule); positivity is owned by the
/// resolver, exactly as it is for `--threads` and `configure`.
///
/// A resolution failure (an invalid `EMPIROAR_STORAGE_WORKERS` value, a
/// malformed settings file, an invalid override) is a `RunError`, not a
/// `ConfigError`: the config document's *shape* is not the problem — the
/// value or the environment is, and the error names it.
fn resolve_storage_budget(
    env: &empiroar_settings::EnvMap,
    explicit_override: Option<usize>,
) -> Result<empiroar_storage::StorageWorkers, empiroar_settings::SettingsError> {
    let selected_path =
        empiroar_settings::select_settings_file(env.get("EMPIROAR_SETTINGS_FILE"), env)?;
    let document = empiroar_settings::load_selected_document(selected_path.as_deref())?;
    // A document is present exactly when a path was selected, so pairing
    // them is total — the same invariant the facade's resolver states.
    let selected = document
        .as_ref()
        .zip(selected_path.as_deref())
        .map(|(doc, path)| empiroar_settings::SelectedDocument::from_file(path, doc));
    let mut explicit = empiroar_settings::ExplicitSettings::new();
    if let Some(count) = explicit_override.filter(|count| *count > 0) {
        // The entry point narrows the integer width with a named error
        // ("named error, never a silent cap" — the stable extension's
        // `explicit_count` rule). Zero is excluded above because legacy
        // simulation payloads used it to mean "use the selected default".
        let workers = u32::try_from(count).map_err(|_| {
            empiroar_settings::SettingsError::InvalidExplicitValue {
                field: "runtime.storage_workers",
                expected: "a positive integer",
                found: count.to_string(),
            }
        })?;
        explicit = explicit.with_storage_workers(workers);
    }
    let snapshot = empiroar_settings::resolve_settings(empiroar_settings::ResolveInputs {
        env,
        selected,
        explicit,
        quiet: false,
    })?;
    Ok(empiroar_storage::StorageWorkers::from_settings(
        &snapshot.runtime.storage_workers,
    ))
}

/// Why a composition-root acceptance failed: the settings could not be
/// resolved, or the resolved policy conflicted with one already accepted.
///
/// Both surface as the same `RunError` at the Python boundary (a run that
/// could not start), but the distinction is kept here so the error names
/// its own cause verbatim — the offending input for a resolution failure,
/// both counts and both sources for a conflict.
#[derive(Debug)]
enum AcceptStorageError {
    Resolve(empiroar_settings::SettingsError),
    Accept(empiroar_storage::StorageRuntimeError),
}

impl std::fmt::Display for AcceptStorageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Resolve(error) => write!(f, "{error}"),
            Self::Accept(error) => write!(f, "{error}"),
        }
    }
}

/// Resolve the run's storage policy against `env` and **accept** it at the
/// checked storage owner — this extension's composition-root duty.
///
/// Acceptance is a side-effect-free record (the typed count plus its
/// settings source): it constructs no Tokio runtime, thread, client, or
/// remote I/O, so even a local-only run performs no storage setup at its
/// root. The lazy runtime is built from the accepted policy by the first
/// remote acquisition inside the run. An equal effective count from any
/// tier is idempotent (first provenance retained); a differing count is
/// the typed conflict naming both counts and both sources, raised before
/// any work starts.
///
/// Tested directly against constructed environments (the resolution tests
/// never touch the process-global owner); the Python entry points wrap it
/// with a captured environment and map both failure kinds to `RunError`.
fn accept_storage_budget(
    env: &empiroar_settings::EnvMap,
    explicit_override: Option<usize>,
) -> Result<(), AcceptStorageError> {
    let policy =
        resolve_storage_budget(env, explicit_override).map_err(AcceptStorageError::Resolve)?;
    empiroar_storage::configure_storage_policy(&policy).map_err(AcceptStorageError::Accept)
}

/// [`accept_storage_budget`] against the captured process environment,
/// reporting a resolution or acceptance failure as the run error that
/// names the offending input or conflict.
fn accept_storage_policy_or_run_error(explicit_override: Option<usize>) -> PyResult<()> {
    // The environment is captured at this call, per call, rather than
    // frozen at a configure time the stable extension owns (and that this
    // cdylib could not observe anyway — the statics are separately linked
    // copies).
    let env = empiroar_settings::EnvMap::from_iter(
        std::env::vars_os()
            .filter_map(|(key, value)| Some((key.into_string().ok()?, value.into_string().ok()?))),
    );
    accept_storage_budget(&env, explicit_override).map_err(|error| {
        RunError::new_err(format!(
            "the process settings could not be resolved or the storage policy could not be \
             accepted for this simulation run: {error}"
        ))
    })
}

/// Deserialise one operation's config document, reporting a shape failure as
/// the extension's version-skew error rather than a run failure.
fn deserialize_config<C: DeserializeOwned>(config_json: &str) -> PyResult<C> {
    serde_json::from_str(config_json).map_err(|error| {
        ConfigError::new_err(format!(
            "the configuration was rejected by the simulation extension: {error}"
        ))
    })
}

/// Run an already-deserialised config without the GIL and serialise the
/// result.
///
/// The failures are distinct exception types because a caller reacts
/// differently to each: `RunError` means the operation itself could not
/// finish — including a process-settings resolution or acceptance failure,
/// which names the offending input or conflict — and `ResultEncodingError`
/// means a result that ran cannot be described — which would be a bug in the
/// result struct, not in the call. (`ConfigError` is raised by
/// [`deserialize_config`], before this helper is reached.)
///
/// The operation runs with remote storage sized by the policy
/// [`accept_storage_policy_or_run_error`] accepted before the call — the
/// same way the CLI's and the stable extension's entry points are sized —
/// with a config-level `storage_workers` overriding it as the explicit
/// tier at the same root.
fn run_operation<C, R>(
    py: Python<'_>,
    config: C,
    operation: fn(&C) -> SimulationResult<R>,
) -> PyResult<String>
where
    C: Sync,
    R: Serialize + Send,
{
    // Detached for the whole run: these operations are minutes to hours at cohort
    // scale and drive a rayon pool internally, so holding the GIL would stall every
    // other thread in the interpreter for the duration.
    let result = py
        .detach(|| operation(&config))
        .map_err(|error| RunError::new_err(error.to_string()))?;
    serde_json::to_string(&result).map_err(|error| {
        ResultEncodingError::new_err(format!(
            "the run finished but its result did not encode: {error}"
        ))
    })
}

#[pyfunction]
fn reference_from_tree(py: Python<'_>, config_json: &str) -> PyResult<String> {
    // Deserialise first so a shape failure is a `ConfigError` before
    // anything else; the config's own `storage_workers` then enters the
    // root resolution as the explicit tier, and the resolved policy is
    // accepted before the run starts.
    let config = deserialize_config::<ReferenceFromTreeConfig>(config_json)?;
    accept_storage_policy_or_run_error(config.storage_workers)?;
    run_operation(py, config, run_reference_from_tree)
}

#[pyfunction]
fn trees_to_roar(py: Python<'_>, config_json: &str) -> PyResult<String> {
    // This config has never carried a storage-workers field, so it runs
    // under the selected budget unconditionally.
    let config = deserialize_config::<TreesToRoarConfig>(config_json)?;
    accept_storage_policy_or_run_error(None)?;
    run_operation(py, config, run_trees_to_roar)
}

#[pyfunction]
fn add_missingness(py: Python<'_>, config_json: &str) -> PyResult<String> {
    let config = deserialize_config::<AddMissingnessConfig>(config_json)?;
    accept_storage_policy_or_run_error(None)?;
    run_operation(py, config, run_add_missingness)
}

#[pyfunction]
fn simulate_cohort_to_roar(py: Python<'_>, config_json: &str) -> PyResult<String> {
    // The orchestrator config has never carried a storage-workers field,
    // so it runs under the selected budget unconditionally.
    let config = deserialize_config::<SimulateCohortConfig>(config_json)?;
    accept_storage_policy_or_run_error(None)?;
    run_operation(py, config, run_simulate_cohort)
}

#[pymodule]
fn _simulation(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ConfigError", m.py().get_type::<ConfigError>())?;
    m.add("RunError", m.py().get_type::<RunError>())?;
    m.add(
        "ResultEncodingError",
        m.py().get_type::<ResultEncodingError>(),
    )?;
    m.add_function(wrap_pyfunction!(reference_from_tree, m)?)?;
    m.add_function(wrap_pyfunction!(trees_to_roar, m)?)?;
    m.add_function(wrap_pyfunction!(add_missingness, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_cohort_to_roar, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    //! The composition root's budget resolution, against constructed
    //! environments (the resolver itself never reads `std::env`, and neither
    //! does the layer under test — only the thin wrapper captures it).
    //!
    //! These pins are the regression tests for the analysis-input contract:
    //! a config that names `storage_workers` must be honored as the explicit
    //! tier (never silently ignored, never a mid-run surprise), and a config
    //! that does not must run under the selected budget.

    use super::*;
    use empiroar_settings::{EnvMap, Source};
    use empiroar_storage::{StorageWorkers, StorageWorkersSource};

    fn env(pairs: &[(&str, &str)]) -> EnvMap {
        pairs.iter().map(|(k, v)| (*k, *v)).collect()
    }

    fn storage_env(count: &str) -> EnvMap {
        env(&[("EMPIROAR_STORAGE_WORKERS", count)])
    }

    /// The budget a run would receive, asserted by count and source.
    fn assert_budget(
        resolved: &StorageWorkers,
        workers: u32,
        source: &StorageWorkersSource,
        site: &str,
    ) {
        assert_eq!(resolved.workers, workers, "{site} count");
        assert_eq!(&resolved.source, source, "{site} source");
    }

    #[test]
    fn without_an_override_the_selected_tier_resolves_as_before() {
        // With no override the selected tier resolves exactly as before.
        let resolved = resolve_storage_budget(&storage_env("5"), None).expect("env tier resolves");
        assert_budget(
            &resolved,
            5,
            &StorageWorkersSource::Settings(Source::Env {
                name: "EMPIROAR_STORAGE_WORKERS",
            }),
            "absent override over env tier",
        );
    }

    #[test]
    fn without_an_override_the_derived_tier_resolves_as_before() {
        let resolved = resolve_storage_budget(&env(&[("EMPIROAR_THREADS", "4")]), None)
            .expect("derived tier resolves");
        assert_budget(
            &resolved,
            4,
            &StorageWorkersSource::Settings(Source::Derived),
            "absent override derives from threads",
        );
    }

    /// The mismatched case: a caller-supplied override wins over the
    /// environment tier, with its own source — before any work, never a
    /// silent ignore and never a mid-run surprise.
    #[test]
    fn an_explicit_override_wins_over_the_env_tier() {
        let resolved =
            resolve_storage_budget(&storage_env("5"), Some(4)).expect("explicit tier resolves");
        assert_budget(
            &resolved,
            4,
            &StorageWorkersSource::Settings(Source::Explicit),
            "override over a differing env tier",
        );
    }

    /// The equal case: even when the override matches the environment's
    /// count, the resolved budget carries the `explicit` source — the run
    /// records that the caller's override is what it ran under.
    #[test]
    fn an_explicit_override_equal_to_the_env_tier_carries_the_explicit_source() {
        let resolved =
            resolve_storage_budget(&storage_env("5"), Some(5)).expect("explicit tier resolves");
        assert_budget(
            &resolved,
            5,
            &StorageWorkersSource::Settings(Source::Explicit),
            "override equal to the env tier",
        );
    }

    /// Legacy payloads used zero to request the selected/default budget.
    /// Preserve that wire meaning rather than promoting zero into the
    /// explicit tier, where the resolver would reject it.
    #[test]
    fn a_zero_override_preserves_the_legacy_selected_budget_semantics() {
        let resolved = resolve_storage_budget(&storage_env("5"), Some(0))
            .expect("zero means no explicit override");
        assert_budget(
            &resolved,
            5,
            &StorageWorkersSource::Settings(Source::Env {
                name: "EMPIROAR_STORAGE_WORKERS",
            }),
            "legacy zero defers to the selected budget",
        );
    }

    /// An override that does not fit the resolver's count width is refused
    /// by name at the entry point — the stable extension's `explicit_count`
    /// rule, "named error, never a silent cap".
    #[test]
    fn an_overflowing_override_is_refused_by_name() {
        let overflowing = u32::MAX as usize + 1;
        let err = resolve_storage_budget(&EnvMap::default(), Some(overflowing))
            .expect_err("an overflowing count must be refused");
        assert!(
            err.to_string().contains("runtime.storage_workers"),
            "the error names the field: {err}"
        );
    }

    /// The override also wins over a selected settings file — the full
    /// layering, not just the environment tier.
    #[test]
    fn an_explicit_override_wins_over_a_settings_file() {
        let file = tempfile::tempdir().expect("tempdir");
        let path = file.path().join("settings.yaml");
        std::fs::write(&path, "version: 1\nruntime:\n  storage_workers: 3\n")
            .expect("write settings document");
        let env = env(&[(
            "EMPIROAR_SETTINGS_FILE",
            path.to_str().expect("temp path is UTF-8"),
        )]);

        // Without the override the file's tier resolves.
        let resolved = resolve_storage_budget(&env, None).expect("yaml tier resolves");
        assert_eq!(resolved.workers, 3, "yaml tier count");

        // With it, the explicit tier wins.
        let resolved = resolve_storage_budget(&env, Some(4)).expect("explicit resolves");
        assert_budget(
            &resolved,
            4,
            &StorageWorkersSource::Settings(Source::Explicit),
            "override over a settings file",
        );
    }

    /// The composition-root acceptance lifecycle, in one serialized test
    /// because every step touches the process-global storage-policy owner
    /// this binary shares (the resolution tests above never touch it):
    ///
    /// - acceptance is **lazy** — the record is `AcceptedOnly`, no runtime
    ///   constructed;
    /// - an **equal** acceptance from a different tier is idempotent and
    ///   retains the first record's provenance;
    /// - a **differing** acceptance is refused by name with both counts
    ///   and both source labels, and the first record survives it.
    #[test]
    fn the_root_acceptance_is_lazy_idempotent_and_conflict_checked() {
        use empiroar_storage::storage_runtime_state;
        use empiroar_storage::StorageRuntimeState;

        // The env-tier policy this binary's root accepts first, with its
        // exact count and provenance.
        let selected = || {
            StorageWorkers::from_settings(&empiroar_settings::Sourced::new(
                5,
                Source::Env {
                    name: "EMPIROAR_STORAGE_WORKERS",
                },
            ))
        };

        // Accept the env-tier policy for this binary.
        accept_storage_budget(&storage_env("5"), None)
            .expect("the root accepts the selected policy");
        assert_eq!(
            storage_runtime_state(),
            StorageRuntimeState::AcceptedOnly(selected()),
            "acceptance alone must not construct the runtime"
        );

        // An override equal to the selected count: idempotent, and the
        // first record keeps its own (env) provenance.
        accept_storage_budget(&storage_env("5"), Some(5)).expect("an equal override is idempotent");
        assert_eq!(
            empiroar_storage::accepted_storage_policy(),
            Some(selected()),
            "the idempotent request left the first record's provenance in place"
        );

        // A differing override: the typed conflict, naming both counts and
        // both source labels, before any work.
        let conflict = accept_storage_budget(&storage_env("5"), Some(7))
            .expect_err("a differing override must conflict at the root");
        let message = conflict.to_string();
        assert!(
            message.contains("storage runtime conflict"),
            "the differing acceptance surfaces the typed conflict: {message}"
        );
        assert!(
            message.contains("7 worker(s) from explicit"),
            "the conflict names the requested count and its explicit source: {message}"
        );
        assert!(
            message.contains("5 worker(s) from env(EMPIROAR_STORAGE_WORKERS)"),
            "the conflict names the accepted count and its settings label: {message}"
        );
        assert_eq!(
            storage_runtime_state(),
            StorageRuntimeState::AcceptedOnly(selected()),
            "the refused request left the first accepted record in place"
        );
    }
}
