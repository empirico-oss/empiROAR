//! Pure settings precedence, provenance, validation, and compatibility boundaries.

use std::path::{Path, PathBuf};

use empiroar_settings::{
    parse_document, resolve_settings, select_settings_file, BlasThreads, EnvMap, ExplicitSettings,
    LogFormat, LogLevel, LogTarget, ResolveInputs, ResolvedSettings, SelectedDocument,
    SettingsError, Source, Sourced,
};

fn env(pairs: &[(&str, &str)]) -> EnvMap {
    pairs.iter().copied().collect()
}

fn resolve(
    env: &EnvMap,
    yaml: Option<(&str, Option<&Path>)>,
    explicit: ExplicitSettings,
    quiet: bool,
) -> Result<ResolvedSettings, SettingsError> {
    let document = yaml.map(|(text, _)| parse_document(text).unwrap());
    let selected = document
        .as_ref()
        .zip(yaml)
        .map(|(document, (_, path))| match path {
            Some(path) => SelectedDocument::from_file(path, document),
            None => SelectedDocument::new(document),
        });
    resolve_settings(ResolveInputs {
        env,
        selected,
        explicit,
        quiet,
    })
}

fn resolve_env(env: &EnvMap) -> ResolvedSettings {
    resolve(env, None, ExplicitSettings::new(), false).unwrap()
}

fn env_source(name: &'static str) -> Source {
    Source::Env { name }
}

fn yaml_source(path: Option<&Path>, key: &'static str) -> Source {
    Source::Yaml {
        path: path.map(Path::to_path_buf),
        key,
    }
}

const FULL_DOCUMENT: &str = "\
version: 1
runtime:
  threads: 2
  storage_workers: 7
blas:
  threads: 1
logging:
  level: trace
  format: json
  target: stdout
  file: /tmp/from-yaml.log
";

#[test]
fn removed_logging_environment_variables_do_not_override_canonical_or_defaults() {
    let legacy = [
        ("EMPIROAR_RUST_LOG", "error"),
        ("RUST_LOG", "info,empiroar_ld=debug"),
        ("LOG_FORMAT", "JSON"),
        ("LOG_TARGET", "STDOUT"),
    ];
    let without_legacy = [
        ("EMPIROAR_LOG_LEVEL", "DEBUG"),
        ("EMPIROAR_LOG_FORMAT", "plain"),
        ("EMPIROAR_LOG_TARGET", "stderr"),
    ];
    for pairs in [&[][..], &without_legacy[..]] {
        let canonical = env(pairs);
        let with_legacy = pairs.iter().chain(&legacy).copied().collect();
        assert_eq!(resolve_env(&with_legacy), resolve_env(&canonical));
    }
    for name in ["EMPIROAR_RUST_LOG", "RUST_LOG", "LOG_FORMAT", "LOG_TARGET"] {
        for raw in ["", " ", "malformed[", "DEBUG", "info,module=trace"] {
            for pairs in [&[][..], &without_legacy[..]] {
                let with_legacy = pairs.iter().copied().chain([(name, raw)]).collect();
                assert_eq!(resolve_env(&with_legacy), resolve_env(&env(pairs)));
                for quiet in [false, true] {
                    assert_eq!(
                        resolve(
                            &with_legacy,
                            Some((FULL_DOCUMENT, None)),
                            ExplicitSettings::new(),
                            quiet
                        )
                        .unwrap(),
                        resolve(
                            &env(pairs),
                            Some((FULL_DOCUMENT, None)),
                            ExplicitSettings::new(),
                            quiet
                        )
                        .unwrap(),
                    );
                }
            }
        }
    }
}

#[test]
fn no_file_no_env_no_explicit_resolves_every_documented_default() {
    let snap = resolve_env(&EnvMap::default());
    assert_eq!(
        snap.runtime.threads,
        Sourced::new(num_cpus::get() as u32, Source::Default)
    );
    assert_eq!(
        snap.runtime.storage_workers,
        Sourced::new(snap.runtime.threads.value, Source::Derived)
    );
    assert_eq!(
        snap.blas.threads,
        Sourced::new(BlasThreads::Auto, Source::Default)
    );
    assert_eq!(
        snap.logging.level,
        Sourced::new(LogLevel::Info, Source::Default)
    );
    assert_eq!(
        snap.logging.format,
        Sourced::new(LogFormat::Plain, Source::Default)
    );
    assert_eq!(
        snap.logging.target,
        Sourced::new(LogTarget::Stderr, Source::Default)
    );
    assert_eq!(snap.logging.file, Sourced::new(None, Source::Default));
    assert!(!snap.quiet);
}

#[test]
fn quiet_defaults_only_unsupplied_levels() {
    let snap = resolve(&EnvMap::default(), None, ExplicitSettings::new(), true).unwrap();
    assert_eq!(
        snap.logging.level,
        Sourced::new(LogLevel::Warn, Source::Default)
    );
    assert!(snap.quiet);
    for (pairs, yaml, explicit, expected, source) in [
        (
            vec![("EMPIROAR_LOG_LEVEL", "DEBUG")],
            None,
            ExplicitSettings::new(),
            LogLevel::Debug,
            env_source("EMPIROAR_LOG_LEVEL"),
        ),
        (
            vec![],
            Some((FULL_DOCUMENT, None)),
            ExplicitSettings::new(),
            LogLevel::Trace,
            yaml_source(None, "logging.level"),
        ),
        (
            vec![],
            None,
            ExplicitSettings::new().with_log_level(LogLevel::Off),
            LogLevel::Off,
            Source::Explicit,
        ),
    ] {
        let snap = resolve(&env(&pairs), yaml, explicit, true).unwrap();
        assert_eq!(snap.logging.level, Sourced::new(expected, source));
    }
}

#[test]
fn explicit_beats_env_beats_yaml_beats_default_for_every_field() {
    let path = Path::new("/selected/settings.yaml");
    let env = env(&[
        ("EMPIROAR_THREADS", "4"),
        ("EMPIROAR_STORAGE_WORKERS", "9"),
        ("EMPIROAR_BLAS_THREADS", "2"),
        ("EMPIROAR_LOG_LEVEL", "DEBUG"),
        ("EMPIROAR_LOG_FORMAT", "plain"),
        ("EMPIROAR_LOG_TARGET", "stderr"),
        ("EMPIROAR_LOG_FILE", "/tmp/from-env.log"),
    ]);
    let explicit = ExplicitSettings::new()
        .with_threads(8)
        .with_storage_workers(16)
        .with_blas_threads(BlasThreads::Count(3))
        .with_log_level(LogLevel::Critical)
        .with_log_format(LogFormat::Json)
        .with_log_target(LogTarget::Stdout)
        .with_log_file("/tmp/from-explicit.log");
    let snap = resolve(&env, Some((FULL_DOCUMENT, Some(path))), explicit, false).unwrap();
    assert_eq!(snap.runtime.threads, Sourced::new(8, Source::Explicit));
    assert_eq!(
        snap.runtime.storage_workers,
        Sourced::new(16, Source::Explicit)
    );
    assert_eq!(
        snap.blas.threads,
        Sourced::new(BlasThreads::Count(3), Source::Explicit)
    );
    assert_eq!(
        snap.logging.level,
        Sourced::new(LogLevel::Critical, Source::Explicit)
    );
    assert_eq!(
        snap.logging.format,
        Sourced::new(LogFormat::Json, Source::Explicit)
    );
    assert_eq!(
        snap.logging.target,
        Sourced::new(LogTarget::Stdout, Source::Explicit)
    );
    assert_eq!(
        snap.logging.file,
        Sourced::new(Some("/tmp/from-explicit.log".into()), Source::Explicit)
    );

    for selected in [None, Some((FULL_DOCUMENT, Some(path)))] {
        let snap = resolve(&env, selected, ExplicitSettings::new(), false).unwrap();
        assert_eq!(
            snap.runtime.threads,
            Sourced::new(4, env_source("EMPIROAR_THREADS"))
        );
        assert_eq!(
            snap.runtime.storage_workers,
            Sourced::new(9, env_source("EMPIROAR_STORAGE_WORKERS"))
        );
        assert_eq!(
            snap.blas.threads,
            Sourced::new(BlasThreads::Count(2), env_source("EMPIROAR_BLAS_THREADS"))
        );
        assert_eq!(
            snap.logging.level,
            Sourced::new(LogLevel::Debug, env_source("EMPIROAR_LOG_LEVEL"))
        );
        assert_eq!(
            snap.logging.format,
            Sourced::new(LogFormat::Plain, env_source("EMPIROAR_LOG_FORMAT"))
        );
        assert_eq!(
            snap.logging.target,
            Sourced::new(LogTarget::Stderr, env_source("EMPIROAR_LOG_TARGET"))
        );
        assert_eq!(
            snap.logging.file,
            Sourced::new(
                Some("/tmp/from-env.log".into()),
                env_source("EMPIROAR_LOG_FILE")
            )
        );
    }

    for path in [None, Some(path)] {
        let snap = resolve(
            &EnvMap::default(),
            Some((FULL_DOCUMENT, path)),
            ExplicitSettings::new(),
            false,
        )
        .unwrap();
        assert_eq!(
            snap.runtime.threads,
            Sourced::new(2, yaml_source(path, "runtime.threads"))
        );
        assert_eq!(
            snap.runtime.storage_workers,
            Sourced::new(7, yaml_source(path, "runtime.storage_workers"))
        );
        assert_eq!(
            snap.blas.threads,
            Sourced::new(BlasThreads::Count(1), yaml_source(path, "blas.threads"))
        );
        assert_eq!(
            snap.logging.level,
            Sourced::new(LogLevel::Trace, yaml_source(path, "logging.level"))
        );
        assert_eq!(
            snap.logging.format,
            Sourced::new(LogFormat::Json, yaml_source(path, "logging.format"))
        );
        assert_eq!(
            snap.logging.target,
            Sourced::new(LogTarget::Stdout, yaml_source(path, "logging.target"))
        );
        assert_eq!(
            snap.logging.file,
            Sourced::new(
                Some("/tmp/from-yaml.log".into()),
                yaml_source(path, "logging.file")
            )
        );
    }
}

#[test]
fn storage_workers_derives_from_effective_threads_whenever_unsupplied() {
    for count in [1, 4, 64] {
        let snap = resolve_env(&env(&[("EMPIROAR_THREADS", &count.to_string())]));
        assert_eq!(
            snap.runtime.storage_workers,
            Sourced::new(count, Source::Derived)
        );
        let snap = resolve(
            &EnvMap::default(),
            None,
            ExplicitSettings::new().with_threads(count),
            false,
        )
        .unwrap();
        assert_eq!(
            snap.runtime.storage_workers,
            Sourced::new(count, Source::Derived)
        );
    }
    let snap = resolve(
        &EnvMap::default(),
        Some(("version: 1\nruntime:\n  threads: 6\n", None)),
        ExplicitSettings::new(),
        false,
    )
    .unwrap();
    assert_eq!(
        snap.runtime.storage_workers,
        Sourced::new(6, Source::Derived)
    );
}

#[test]
fn invalid_canonical_values_are_named_errors_and_explicit_overrides_win() {
    for (name, invalids) in [
        (
            "EMPIROAR_THREADS",
            vec!["0", "-2", "2.5", "abc", "", " ", "18446744073709551616"],
        ),
        ("EMPIROAR_STORAGE_WORKERS", vec!["0", "abc", ""]),
        (
            "EMPIROAR_BLAS_THREADS",
            vec!["AUTO", "Auto", "0", "abc", ""],
        ),
        (
            "EMPIROAR_LOG_LEVEL",
            vec![
                "NOTSET",
                "module=debug",
                "info,module=trace",
                "loud",
                "",
                " ",
            ],
        ),
        (
            "EMPIROAR_LOG_FORMAT",
            vec!["JSON", "Plain", "junk", "", " "],
        ),
        (
            "EMPIROAR_LOG_TARGET",
            vec!["STDOUT", "Stderr", "junk", "", " "],
        ),
    ] {
        for raw in invalids {
            let env = env(&[(name, raw)]);
            let err = resolve(
                &env,
                Some((FULL_DOCUMENT, None)),
                ExplicitSettings::new(),
                false,
            )
            .unwrap_err();
            assert!(err.to_string().contains(name), "{err}");
            if raw.trim().is_empty() {
                assert!(
                    matches!(err, SettingsError::EmptyEnvValue { name: actual } if actual == name)
                );
            } else {
                assert!(
                    matches!(err, SettingsError::InvalidEnvValue { name: actual, .. } if actual == name)
                );
            }
            let explicit = ExplicitSettings::new()
                .with_threads(1)
                .with_storage_workers(1)
                .with_blas_threads(BlasThreads::Auto)
                .with_log_level(LogLevel::Off)
                .with_log_format(LogFormat::Plain)
                .with_log_target(LogTarget::Stderr);
            assert!(resolve(&env, None, explicit, false).is_ok());
        }
    }
}

#[test]
fn env_levels_use_the_shared_vocabulary_and_backend_projections() {
    for (raw, expected) in [
        (" oFf ", LogLevel::Off),
        ("ERROR", LogLevel::Error),
        ("warning", LogLevel::Warn),
        ("WARN", LogLevel::Warn),
        ("info", LogLevel::Info),
        ("DeBuG", LogLevel::Debug),
        ("TRACE", LogLevel::Trace),
        ("fatal", LogLevel::Critical),
        ("CRITICAL", LogLevel::Critical),
    ] {
        let snap = resolve_env(&env(&[("EMPIROAR_LOG_LEVEL", raw)]));
        assert_eq!(
            snap.logging.level,
            Sourced::new(expected, env_source("EMPIROAR_LOG_LEVEL"))
        );
    }
}

#[test]
fn canonical_inputs_trim_whitespace_without_relaxing_format_or_target_case() {
    let snap = resolve_env(&env(&[
        ("EMPIROAR_THREADS", " 4 "),
        ("EMPIROAR_STORAGE_WORKERS", " 3 "),
        ("EMPIROAR_BLAS_THREADS", " auto "),
        ("EMPIROAR_LOG_FORMAT", " json "),
        ("EMPIROAR_LOG_TARGET", " stdout "),
    ]));
    assert_eq!(snap.runtime.threads.value, 4);
    assert_eq!(snap.runtime.storage_workers.value, 3);
    assert_eq!(snap.blas.threads.value, BlasThreads::Auto);
    assert_eq!(snap.logging.format.value, LogFormat::Json);
    assert_eq!(snap.logging.target.value, LogTarget::Stdout);
}

#[test]
fn log_file_resolves_explicit_env_yaml_then_unset_default() {
    for blank in ["", " ", "\t"] {
        let snap = resolve(
            &env(&[("EMPIROAR_LOG_FILE", blank)]),
            Some((FULL_DOCUMENT, None)),
            ExplicitSettings::new(),
            false,
        )
        .unwrap();
        assert_eq!(
            snap.logging.file,
            Sourced::new(
                Some("/tmp/from-yaml.log".into()),
                yaml_source(None, "logging.file")
            )
        );
        assert_eq!(
            resolve_env(&env(&[("EMPIROAR_LOG_FILE", blank)]))
                .logging
                .file,
            Sourced::new(None, Source::Default)
        );
    }
    let snap = resolve_env(&env(&[("EMPIROAR_LOG_FILE", " /tmp/from-env.log ")]));
    assert_eq!(snap.logging.file.value, Some("/tmp/from-env.log".into()));
    for raw in ["", "   "] {
        let err = resolve(
            &EnvMap::default(),
            None,
            ExplicitSettings::new().with_log_file(raw),
            false,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            SettingsError::InvalidExplicitValue {
                field: "logging.file",
                ..
            }
        ));
    }
}

#[test]
fn zero_explicit_counts_are_named_errors() {
    for (explicit, expected) in [
        (ExplicitSettings::new().with_threads(0), "runtime.threads"),
        (
            ExplicitSettings::new().with_storage_workers(0),
            "runtime.storage_workers",
        ),
        (
            ExplicitSettings::new().with_blas_threads(BlasThreads::Count(0)),
            "blas.threads",
        ),
    ] {
        let err = resolve(&EnvMap::default(), None, explicit, false).unwrap_err();
        assert!(
            matches!(err, SettingsError::InvalidExplicitValue { field, .. } if field == expected)
        );
    }
}

#[cfg(any(
    target_os = "macos",
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "aarch64")
))]
#[test]
fn applicable_backend_thread_inputs_are_conflict_checked_against_resolved_counts() {
    #[cfg(target_os = "macos")]
    let (applicable, ignored) = ("VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS");
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let (applicable, ignored) = ("MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS");
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    let (applicable, ignored) = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS");

    for (pairs, yaml, explicit) in [
        (
            vec![("EMPIROAR_BLAS_THREADS", "4"), (applicable, "2")],
            None,
            ExplicitSettings::new(),
        ),
        (
            vec![(applicable, "2")],
            Some(("version: 1\nblas:\n  threads: 4\n", None)),
            ExplicitSettings::new(),
        ),
        (
            vec![(applicable, "2")],
            None,
            ExplicitSettings::new().with_blas_threads(BlasThreads::Count(4)),
        ),
    ] {
        let err = resolve(&env(&pairs), yaml, explicit, false).unwrap_err();
        assert!(err.to_string().contains(applicable));
        assert!(err.to_string().contains("blas.threads"));
        assert!(matches!(
            err,
            SettingsError::BlasBackendThreadConflict {
                canonical_value: 4,
                backend_value: 2,
                ..
            }
        ));
    }
    for raw in ["4", "", "abc", "0", "-2"] {
        let snap = resolve_env(&env(&[("EMPIROAR_BLAS_THREADS", "4"), (applicable, raw)]));
        assert_eq!(snap.blas.threads.value, BlasThreads::Count(4));
    }
    for pairs in [
        vec![("EMPIROAR_BLAS_THREADS", "auto"), (applicable, "2")],
        vec![(applicable, "2")],
    ] {
        assert_eq!(
            resolve_env(&env(&pairs)).blas.threads.value,
            BlasThreads::Auto
        );
    }
    assert_eq!(
        resolve_env(&env(&[("EMPIROAR_BLAS_THREADS", "2"), (ignored, "999")]))
            .blas
            .threads
            .value,
        BlasThreads::Count(2)
    );
}

#[test]
fn source_display_labels_are_stable_for_snapshot_rendering() {
    for (source, expected) in [
        (Source::Explicit, "explicit"),
        (env_source("EMPIROAR_THREADS"), "env(EMPIROAR_THREADS)"),
        (
            yaml_source(
                Some(Path::new("/selected/settings.yaml")),
                "runtime.threads",
            ),
            "yaml(/selected/settings.yaml, runtime.threads)",
        ),
        (
            yaml_source(None, "runtime.threads"),
            "yaml(runtime.threads)",
        ),
        (Source::Default, "default"),
        (Source::Derived, "derived"),
    ] {
        assert_eq!(source.to_string(), expected);
    }
}

#[test]
fn settings_file_selection_follows_the_pinned_table() {
    let env = env(&[("EMPIROAR_SETTINGS_FILE", "/env.yaml")]);
    assert_eq!(
        select_settings_file(Some("/explicit.yaml"), &env).unwrap(),
        Some(PathBuf::from("/explicit.yaml"))
    );
    assert_eq!(
        select_settings_file(None, &env).unwrap(),
        Some(PathBuf::from("/env.yaml"))
    );
    assert_eq!(
        select_settings_file(None, &EnvMap::default()).unwrap(),
        None
    );
    for blank in ["", " "] {
        assert!(matches!(
            select_settings_file(Some(blank), &env),
            Err(SettingsError::EmptySettingsSelector {
                selector: "--settings"
            })
        ));
        let env = [(String::from("EMPIROAR_SETTINGS_FILE"), blank)]
            .into_iter()
            .collect();
        assert!(matches!(
            select_settings_file(None, &env),
            Err(SettingsError::EmptySettingsSelector {
                selector: "EMPIROAR_SETTINGS_FILE"
            })
        ));
        assert!(select_settings_file(Some("/explicit.yaml"), &env).is_ok());
    }
    assert_eq!(
        select_settings_file(Some(" /explicit.yaml "), &EnvMap::default()).unwrap(),
        Some("/explicit.yaml".into())
    );
}
