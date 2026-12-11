//! Unified process-level vocabulary and field-local import query contract.

use empiroar_settings::{
    load_selected_log_level, parse_document, resolve_log_level, EnvMap, ExplicitSettings, LogLevel,
    SettingsError, Source, Sourced,
};

#[test]
fn root_levels_normalize_and_map_to_each_logging_backend() {
    for (raw, level, normalized, rust, python) in [
        ("off", LogLevel::Off, "OFF", "off", "OFF"),
        ("error", LogLevel::Error, "ERROR", "error", "ERROR"),
        ("warn", LogLevel::Warn, "WARNING", "warn", "WARNING"),
        ("WARNING", LogLevel::Warn, "WARNING", "warn", "WARNING"),
        ("info", LogLevel::Info, "INFO", "info", "INFO"),
        ("debug", LogLevel::Debug, "DEBUG", "debug", "DEBUG"),
        ("trace", LogLevel::Trace, "TRACE", "trace", "DEBUG"),
        (
            "critical",
            LogLevel::Critical,
            "CRITICAL",
            "error",
            "CRITICAL",
        ),
        ("FATAL", LogLevel::Critical, "CRITICAL", "error", "CRITICAL"),
    ] {
        for spelling in [
            raw.to_owned(),
            format!(" \t{} \n", raw.to_ascii_lowercase()),
        ] {
            assert_eq!(LogLevel::parse(&spelling), Some(level));
            let doc =
                parse_document(&format!("version: 1\nlogging:\n  level: {spelling:?}\n")).unwrap();
            assert_eq!(doc.logging().unwrap().level(), Some(level));
        }
        assert_eq!(level.as_str(), normalized);
        assert_eq!(level.as_rust_str(), rust);
        assert_eq!(level.as_python_str(), python);
    }
    for invalid in [
        "",
        " ",
        "NOTSET",
        "notset",
        "info,module=debug",
        "module=debug",
        "3",
        "İNFO",
    ] {
        assert_eq!(LogLevel::parse(invalid), None, "{invalid}");
    }
}

#[test]
fn obsolete_document_keys_are_unknown_with_the_current_expected_keys() {
    for key in ["rust_level", "python_level"] {
        let err = parse_document(&format!("version: 1\nlogging:\n  {key}: INFO\n")).unwrap_err();
        assert!(matches!(err, SettingsError::UnknownKey {
            scope: "logging", key: ref actual, expected, ..
        } if actual == key && expected == ["level", "format", "target", "file"]));
    }
}

#[test]
fn narrow_level_query_preserves_precedence_and_quiet_defaults() {
    let env: EnvMap = [("EMPIROAR_LOG_LEVEL", "trace"), ("EMPIROAR_THREADS", "bad")]
        .into_iter()
        .collect();
    let selected = Some((
        LogLevel::Error,
        Source::Yaml {
            path: None,
            key: "logging.level",
        },
    ));
    assert_eq!(
        resolve_log_level(&env, Some(LogLevel::Off), selected.clone(), true).unwrap(),
        Sourced::new(LogLevel::Off, Source::Explicit)
    );
    assert_eq!(
        resolve_log_level(&env, None, selected.clone(), true).unwrap(),
        Sourced::new(
            LogLevel::Trace,
            Source::Env {
                name: "EMPIROAR_LOG_LEVEL"
            }
        )
    );
    assert_eq!(
        resolve_log_level(&EnvMap::default(), None, selected, true).unwrap(),
        Sourced::new(
            LogLevel::Error,
            Source::Yaml {
                path: None,
                key: "logging.level"
            }
        )
    );
    for (quiet, expected) in [(false, LogLevel::Info), (true, LogLevel::Warn)] {
        assert_eq!(
            resolve_log_level(&EnvMap::default(), None, None, quiet).unwrap(),
            Sourced::new(expected, Source::Default)
        );
    }
    assert_eq!(ExplicitSettings::new().log_level(), None);
    assert_eq!(
        ExplicitSettings::new()
            .with_log_level(LogLevel::Critical)
            .log_level(),
        Some(LogLevel::Critical)
    );
    for invalid in ["", " ", "NOTSET", "module=debug"] {
        let env = [("EMPIROAR_LOG_LEVEL", invalid)].into_iter().collect();
        assert!(resolve_log_level(&env, None, None, false).is_err());
        assert_eq!(
            resolve_log_level(&env, Some(LogLevel::Info), None, false)
                .unwrap()
                .source,
            Source::Explicit
        );
    }
}

#[test]
fn narrow_loader_defers_unrelated_validation_and_missing_paths() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.yaml");
    assert_eq!(load_selected_log_level(None).unwrap(), None);
    assert_eq!(load_selected_log_level(Some(&path)).unwrap(), None);
    assert!(matches!(
        load_selected_log_level(Some(dir.path())),
        Err(SettingsError::SelectedFileUnreadable { .. })
    ));
    std::fs::write(&path, "version: 1\nruntime: invalid\nlogging:\n  level: TRACE\n  format: INVALID\n  python_level: NOTSET\n").unwrap();
    assert_eq!(
        load_selected_log_level(Some(&path)).unwrap(),
        Some(LogLevel::Trace)
    );
    for body in [
        "version: 1\nlogging:\n  level: NOTSET\n",
        "version: 1\nlogging:\n  level: null\n",
        "version: 1\nlogging:\n  level: 4\n",
        "version: 1\nlogging: null\n",
        "version: 1\nlogging: invalid\n",
        "version: 2\nlogging:\n  level: INFO\n",
        "logging:\n  level: INFO\n",
        "[",
        "[]",
    ] {
        std::fs::write(&path, body).unwrap();
        assert!(load_selected_log_level(Some(&path)).is_err(), "{body}");
    }
    std::fs::write(&path, "version: 1\nlogging:\n  python_level: DEBUG\n").unwrap();
    assert_eq!(load_selected_log_level(Some(&path)).unwrap(), None);
}
