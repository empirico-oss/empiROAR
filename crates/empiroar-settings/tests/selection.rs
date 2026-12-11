//! The process-selection owner: recording, retrieval, the frozen
//! environment, per-resolve selected-file reload, replacement immutability,
//! and per-run override re-resolution.
//!
//! This binary is its own integration-test process because the recorded
//! selection is process-global: the lifecycle test asserts the fresh-process
//! state (`None`) before anything is recorded, and no other test in this
//! file touches the record. The remaining tests are pure (they exercise
//! `capture`, the shared composition, and override layering without ever
//! calling the record/getter pair).
//!
//! Resource purity is structural rather than asserted: `empiroar-settings`
//! links no logger, Rayon, Tokio, or BLAS owner, so recording and retrieving
//! the selection *cannot* initialize one. What is asserted behaviorally is
//! the rest of the purity contract — the getter performs no I/O (a deleted
//! selected file changes nothing it returns) and no resolution reads the
//! process environment (the frozen map supplies every env tier).

use empiroar_settings::{
    configure_process_selection, configured_process_settings, resolve_selected_settings, EnvMap,
    ExplicitSettings, LogLevel, ProcessSelection, SettingsError, Source,
};

/// Write a settings document and return its UTF-8 path.
fn write_document(path: &std::path::Path, body: &str) -> String {
    std::fs::write(path, body).expect("write settings document");
    path.to_str().expect("temp path is UTF-8").to_owned()
}

/// One captured environment from pairs, the shape entry points hand in.
fn env_map(pairs: &[(&str, &str)]) -> EnvMap {
    pairs.iter().copied().collect()
}

// ---------------------------------------------------------------------------
// The owner lifecycle (the only test touching the process-global record)
// ---------------------------------------------------------------------------

/// The full record/retrieve/replace lifecycle, in one test because every
/// step observes the same process-global selection: fresh-process `None`,
/// validate-before-publish, frozen environment, per-resolve reload, the
/// getter's no-I/O contract, and replacement leaving the earlier selection
/// and its snapshot intact.
#[test]
fn the_owner_lifecycle_from_fresh_process_to_replacement() {
    // A fresh process has no recorded selection: every consumer falls back to
    // its own lazy capture until one is configured.
    assert!(
        configured_process_settings().is_none(),
        "a fresh process has no recorded selection"
    );

    // Configure validates before publish: a request whose selected file is
    // missing fails at capture, and nothing is recorded.
    let bad = ProcessSelection::capture(
        EnvMap::default(),
        Some("/nonexistent/empiroar-settings-missing.yaml".to_owned()),
        ExplicitSettings::new(),
        false,
    )
    .expect_err("a missing selected file fails at capture");
    assert!(
        matches!(bad, SettingsError::SelectedFileMissing { .. }),
        "the failure names the missing file: {bad:?}"
    );
    assert!(
        configured_process_settings().is_none(),
        "a failed capture records nothing"
    );

    // Record the first selection: a frozen environment, a selected file, and
    // a typed explicit override set.
    let temp = tempfile::tempdir().expect("tempdir");
    let file = write_document(
        &temp.path().join("settings.yaml"),
        "version: 1\nlogging:\n  level: DEBUG\n",
    );
    let recorded = ProcessSelection::capture(
        env_map(&[("EMPIROAR_THREADS", "4")]),
        Some(file.clone()),
        ExplicitSettings::new().with_storage_workers(2),
        false,
    )
    .expect("capture resolves and validates the request");
    let first_snapshot = recorded.snapshot().clone();
    // The configure-time resolution layered every tier: the env threads, the
    // explicit storage workers, the selected document's shared level.
    assert_eq!(first_snapshot.runtime.threads.value, 4);
    assert_eq!(first_snapshot.runtime.storage_workers.value, 2);
    assert_eq!(first_snapshot.logging.level.value.as_str(), "DEBUG");
    configure_process_selection(recorded);

    // The getter returns already-recorded data: the frozen inputs and the
    // configure-time snapshot, without resolving anything of its own.
    let first = configured_process_settings().expect("the recorded selection is retrievable");
    assert_eq!(first.env().get("EMPIROAR_THREADS"), Some("4"));
    assert_eq!(first.settings_selector(), Some(file.as_str()));
    assert_eq!(first.explicit().log_level(), None);
    assert_eq!(first.snapshot(), &first_snapshot);

    // The frozen environment beats the process environment on every later
    // resolution: changing the process env after the record cannot leak into
    // a resolution through the recorded selection.
    std::env::set_var("EMPIROAR_THREADS", "9");
    let rerun = first
        .resolve_with_overrides(ExplicitSettings::new(), false)
        .expect("re-resolve through the recorded selection");
    assert_eq!(
        rerun.runtime.threads.value, 4,
        "the frozen env map supplies the tier, never the process env"
    );
    assert_eq!(
        rerun.runtime.threads.source,
        Source::Env {
            name: "EMPIROAR_THREADS"
        }
    );
    // The selected file was unchanged, so the re-resolution reproduces the
    // configure-time snapshot exactly.
    assert_eq!(rerun, first_snapshot);
    std::env::remove_var("EMPIROAR_THREADS");
    // Resolution records nothing: the getter still hands out the same
    // selection.
    let unchanged = configured_process_settings().expect("resolution does not change the record");
    assert!(std::ptr::eq(
        std::sync::Arc::as_ptr(&unchanged),
        std::sync::Arc::as_ptr(&first)
    ));

    // The selected file is RELOADED on every later resolution: rewriting it
    // changes the next resolution while the recorded snapshot stays frozen.
    write_document(
        std::path::Path::new(&file),
        "version: 1\nlogging:\n  level: ERROR\n",
    );
    let reloaded = first
        .resolve_with_overrides(ExplicitSettings::new(), false)
        .expect("re-resolve reloads the selected file");
    assert_eq!(reloaded.logging.level.value.as_str(), "ERROR");
    assert_eq!(
        first_snapshot.logging.level.value.as_str(),
        "DEBUG",
        "the recorded snapshot is immutable while the file changes"
    );

    // The getter performs no I/O: with the selected file deleted it still
    // returns the recorded data, while the next resolution — which must
    // reload — fails by name.
    std::fs::remove_file(&file).expect("remove the selected file");
    let still = configured_process_settings().expect("the getter does not read the selected file");
    assert!(std::sync::Arc::ptr_eq(&still, &first));
    let error = first
        .resolve_with_overrides(ExplicitSettings::new(), false)
        .expect_err("the reload fails on the missing file");
    assert!(
        matches!(error, SettingsError::SelectedFileMissing { .. }),
        "the failure names the missing file: {error:?}"
    );

    // Replacement affects future resolutions only. The replacement selects no
    // file, so resolving through it never reads one.
    let second = ProcessSelection::capture(
        EnvMap::default(),
        None,
        ExplicitSettings::new().with_threads(7),
        false,
    )
    .expect("capture the replacement");
    configure_process_selection(second);
    let current = configured_process_settings().expect("the replacement is retrievable");
    assert_eq!(current.snapshot().runtime.threads.value, 7);
    // The earlier Arc is intact: its inputs, its snapshot, and its own
    // selector never mutated — a run holding it keeps resolving against the
    // world as it was recorded.
    assert_eq!(first.env().get("EMPIROAR_THREADS"), Some("4"));
    assert_eq!(first.snapshot().runtime.threads.value, 4);
    assert_eq!(first.snapshot().logging.level.value.as_str(), "DEBUG");
    assert!(
        matches!(
            first.resolve_with_overrides(ExplicitSettings::new(), false),
            Err(SettingsError::SelectedFileMissing { .. })
        ),
        "the earlier selection still carries its own (now missing) selector"
    );
    // The current selection resolves against its own inputs, not the earlier
    // one's frozen environment.
    let now = current
        .resolve_with_overrides(ExplicitSettings::new(), false)
        .expect("the replacement resolves");
    assert_eq!(now.runtime.threads.value, 7);
}

// ---------------------------------------------------------------------------
// Pure capture/override semantics (never touch the process-global record)
// ---------------------------------------------------------------------------

/// `capture` and `resolve_with_overrides` each apply the quiet profile of
/// their own resolution: the recorded snapshot is quiet-shaped when captured
/// quietly, and a later non-quiet re-resolution is non-quiet-shaped.
#[test]
fn capture_and_re_resolution_apply_their_own_quiet_profile() {
    let quiet_selection =
        ProcessSelection::capture(EnvMap::default(), None, ExplicitSettings::new(), true)
            .expect("capture quietly");
    assert!(quiet_selection.snapshot().quiet);
    assert_eq!(
        quiet_selection.snapshot().logging.level.value,
        LogLevel::Warn,
        "the quiet profile defaults the shared root level to warning"
    );

    let normal = quiet_selection
        .resolve_with_overrides(ExplicitSettings::new(), false)
        .expect("re-resolve with the normal profile");
    assert!(!normal.quiet);
    assert_eq!(
        normal.logging.level.value,
        LogLevel::Info,
        "the per-run profile shapes the per-run resolution"
    );
}

/// Per-run overrides layer onto the recorded explicit set field by field,
/// and the resolver recomputes derived fields from the overridden values —
/// no field of a previously resolved snapshot is patched in place.
#[test]
fn run_overrides_layer_over_recorded_explicits_and_recompute_derived_fields() {
    // Recorded explicit threads derive the recorded storage workers.
    let selection = ProcessSelection::capture(
        EnvMap::default(),
        None,
        ExplicitSettings::new().with_threads(4),
        false,
    )
    .expect("capture");
    assert_eq!(selection.snapshot().runtime.storage_workers.value, 4);
    assert_eq!(
        selection.snapshot().runtime.storage_workers.source,
        Source::Derived
    );

    // A run-level threads override wins over the recorded explicit count and
    // recomputes the derived storage workers from the new value.
    let rerun = selection
        .resolve_with_overrides(ExplicitSettings::new().with_threads(8), false)
        .expect("re-resolve with the override");
    assert_eq!(rerun.runtime.threads.value, 8);
    assert_eq!(rerun.runtime.threads.source, Source::Explicit);
    assert_eq!(
        rerun.runtime.storage_workers.value, 8,
        "threads derives storage workers — never a stale field patch of the earlier snapshot"
    );
    assert_eq!(rerun.runtime.storage_workers.source, Source::Derived);

    // Recorded explicit fields the run does not override survive.
    let with_level = ProcessSelection::capture(
        EnvMap::default(),
        None,
        ExplicitSettings::new().with_log_level(LogLevel::Debug),
        false,
    )
    .expect("capture");
    let keep = with_level
        .resolve_with_overrides(ExplicitSettings::new().with_threads(3), false)
        .expect("re-resolve with a threads-only override");
    assert_eq!(keep.runtime.threads.value, 3);
    assert_eq!(
        keep.logging.level.value.as_str(),
        "DEBUG",
        "the recorded explicit level survives a threads-only run override"
    );

    // A run override for the same field replaces the recorded value.
    let replaced = with_level
        .resolve_with_overrides(
            ExplicitSettings::new().with_log_level(LogLevel::Error),
            false,
        )
        .expect("re-resolve with the same field overridden");
    assert_eq!(replaced.logging.level.value.as_str(), "ERROR");
}

/// The shared composition `resolve_selected_settings` selects, loads, and
/// resolves in one call: the explicit selector beats the environment
/// selector, and every tier layers exactly as the pure resolver defines.
#[test]
fn the_shared_composition_selects_loads_and_resolves() {
    let temp = tempfile::tempdir().expect("tempdir");
    let file = write_document(
        &temp.path().join("settings.yaml"),
        "version: 1\nruntime:\n  storage_workers: 5\nlogging:\n  level: DEBUG\n",
    );
    let other = write_document(
        &temp.path().join("other.yaml"),
        "version: 1\nlogging:\n  target: stdout\n",
    );

    // The environment selector chooses the file; env threads beat YAML
    // threads; the YAML logging level still applies.
    let env = env_map(&[("EMPIROAR_SETTINGS_FILE", &file), ("EMPIROAR_THREADS", "9")]);
    let snapshot =
        resolve_selected_settings(&env, None, ExplicitSettings::new(), false).expect("resolve");
    assert_eq!(snapshot.runtime.threads.value, 9);
    assert_eq!(snapshot.runtime.storage_workers.value, 5);
    assert_eq!(snapshot.logging.level.value.as_str(), "DEBUG");

    // The explicit selector beats the environment selector, and the explicit
    // thread count beats every other tier.
    let snapshot = resolve_selected_settings(
        &env,
        Some(other.as_str()),
        ExplicitSettings::new().with_threads(4),
        false,
    )
    .expect("resolve");
    assert_eq!(snapshot.runtime.threads.value, 4);
    assert_eq!(snapshot.runtime.threads.source, Source::Explicit);
    // Proves `other.yaml` was the selected document, not the env-selected one.
    assert_eq!(snapshot.logging.target.value.as_str(), "stdout");
    assert_eq!(
        snapshot.logging.target.source,
        Source::Yaml {
            path: Some(other.clone().into()),
            key: "logging.target",
        }
    );

    // A missing selected file is a named error, exactly as at capture.
    let error = resolve_selected_settings(
        &env,
        Some("/nonexistent/empiroar-settings-missing.yaml"),
        ExplicitSettings::new(),
        false,
    )
    .expect_err("a missing selected file fails");
    assert!(
        matches!(error, SettingsError::SelectedFileMissing { .. }),
        "the failure names the missing file: {error:?}"
    );
}
