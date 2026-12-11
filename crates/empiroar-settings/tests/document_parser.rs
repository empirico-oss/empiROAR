//! Characterization tests for the strict versioned settings document parser.
//!
//! These tests pin the contract (`crates/empiroar-settings/README.md`)
//! at the parser boundary: required integer `version: 1`, strict unknown-key
//! rejection at the root and inside every section, explicit-`null` rejection
//! for every field, and strict typed validation of every value. File loading is
//! covered separately in `tests/loader.rs`; these tests exercise the pure
//! string parser so no filesystem state can leak between cases.

use empiroar_settings::{
    parse_document, BlasThreads, LogFormat, LogLevel, LogTarget, SettingsDocument, SettingsError,
    CURRENT_SETTINGS_VERSION,
};

/// A complete document; level names normalize across case while format and
/// target retain their exact lowercase spellings.
const FULL_DOCUMENT: &str = "\
version: 1
runtime:
  threads: 8
  storage_workers: 8
blas:
  threads: 1
logging:
  level: info
  format: json
  target: stderr
";

fn parse(yaml: &str) -> SettingsDocument {
    parse_document(yaml).expect("document should parse")
}

#[test]
fn valid_document_with_all_sections_parses_every_field() {
    let doc = parse(FULL_DOCUMENT);
    assert_eq!(doc.version(), CURRENT_SETTINGS_VERSION);
    assert_eq!(doc.version(), 1);

    let runtime = doc.runtime().expect("runtime section");
    assert_eq!(runtime.threads(), Some(8));
    assert_eq!(runtime.storage_workers(), Some(8));

    let blas = doc.blas().expect("blas section");
    assert_eq!(blas.threads(), Some(BlasThreads::Count(1)));

    let logging = doc.logging().expect("logging section");
    assert_eq!(logging.level(), Some(LogLevel::Info));
    assert_eq!(logging.format(), Some(LogFormat::Json));
    assert_eq!(logging.target(), Some(LogTarget::Stderr));
    assert_eq!(logging.file(), None);
}

#[test]
fn version_one_document_without_sections_loads_with_all_sections_absent() {
    let doc = parse("version: 1\n");
    assert_eq!(doc.version(), 1);
    assert!(doc.runtime().is_none());
    assert!(doc.blas().is_none());
    assert!(doc.logging().is_none());
}

#[test]
fn sections_may_be_empty_mappings() {
    let doc = parse("version: 1\nruntime: {}\nblas: {}\nlogging: {}\n");
    assert!(doc.runtime().is_some());
    let runtime = doc.runtime().expect("runtime section");
    assert_eq!(runtime.threads(), None);
    assert_eq!(runtime.storage_workers(), None);
    assert_eq!(doc.blas().expect("blas section").threads(), None);
    assert!(doc.logging().expect("logging section").file().is_none());
}

#[test]
fn every_field_can_be_set_individually() {
    let doc = parse("version: 1\nlogging:\n  file: logs/empiroar.log\n");
    assert_eq!(
        doc.logging()
            .expect("logging section")
            .file()
            .map(|p| p.as_os_str()),
        Some(std::ffi::OsStr::new("logs/empiroar.log"))
    );

    let doc = parse("version: 1\nblas:\n  threads: auto\n");
    assert_eq!(
        doc.blas().expect("blas section").threads(),
        Some(BlasThreads::Auto)
    );
}

// ---------------------------------------------------------------------------
// Version gate
// ---------------------------------------------------------------------------

#[test]
fn missing_version_is_a_named_error() {
    let err = parse_document("runtime:\n  threads: 8\n").unwrap_err();
    assert!(matches!(err, SettingsError::MissingVersion { path: None }));
    assert!(err.to_string().contains("version"));
}

#[test]
fn empty_mapping_has_no_version() {
    let err = parse_document("{}\n").unwrap_err();
    assert!(matches!(err, SettingsError::MissingVersion { path: None }));
}

#[test]
fn newer_version_is_unsupported_and_names_found_and_supported_with_remedy() {
    let err = parse_document("version: 2\n").unwrap_err();
    assert!(matches!(
        &err,
        SettingsError::UnsupportedVersion {
            path: None,
            found: 2,
            supported: 1
        }
    ));
    let message = err.to_string();
    assert!(
        message.contains('2'),
        "message names the found version: {message}"
    );
    assert!(
        message.contains('1'),
        "message names the supported version: {message}"
    );
    assert!(
        message.to_lowercase().contains("upgrade"),
        "message carries the upgrade remedy: {message}"
    );
}

#[test]
fn zero_and_negative_versions_are_named_errors() {
    for yaml in ["version: 0\n", "version: -1\n"] {
        let err = parse_document(yaml).unwrap_err();
        assert!(
            matches!(err, SettingsError::InvalidVersion { .. }),
            "{yaml} should be an invalid version, got {err:?}"
        );
        assert!(err.to_string().contains("version"));
    }
}

#[test]
fn non_integer_versions_are_named_errors() {
    for (yaml, needle) in [
        ("version: \"1\"\n", "\"1\""),
        ("version: 1.5\n", "1.5"),
        ("version: null\n", "null"),
        ("version: true\n", "true"),
    ] {
        let err = parse_document(yaml).unwrap_err();
        assert!(
            matches!(err, SettingsError::InvalidVersion { .. }),
            "{yaml} should be an invalid version, got {err:?}"
        );
        let message = err.to_string();
        assert!(
            message.contains(needle),
            "message names the found value {needle}: {message}"
        );
    }
}

// ---------------------------------------------------------------------------
// Document root shape
// ---------------------------------------------------------------------------

#[test]
fn non_mapping_document_roots_are_named_errors() {
    for yaml in ["", "~\n", "just a scalar\n", "- one\n- two\n"] {
        let err = parse_document(yaml).unwrap_err();
        assert!(
            matches!(err, SettingsError::DocumentNotMapping { .. }),
            "{yaml:?} should not be accepted as a document, got {err:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Unknown keys: root, nested, and unsupported sections
// ---------------------------------------------------------------------------

#[test]
fn unknown_root_key_is_a_named_error_listing_expected_sections() {
    let err = parse_document("version: 1\nmystery: 1\n").unwrap_err();
    match &err {
        SettingsError::UnknownKey {
            path: None,
            key,
            expected,
            ..
        } => {
            assert_eq!(key, "mystery");
            assert!(expected.contains(&"version"));
            assert!(expected.contains(&"runtime"));
            assert!(expected.contains(&"blas"));
            assert!(expected.contains(&"logging"));
        }
        other => panic!("expected UnknownKey, got {other:?}"),
    }
    assert!(err.to_string().contains("mystery"));
}

#[test]
fn tools_packages_and_datasets_sections_are_rejected_by_name() {
    for key in ["tools", "packages", "datasets"] {
        let yaml = format!("version: 1\n{key}:\n  anything: else\n");
        let err = parse_document(&yaml).unwrap_err();
        match &err {
            SettingsError::UnknownKey { key: found, .. } => assert_eq!(found, key),
            other => panic!("{key} should be rejected as an unknown root key, got {other:?}"),
        }
        let message = err.to_string();
        assert!(
            message.contains(key),
            "message names the rejected key {key}: {message}"
        );
    }
}

#[test]
fn unknown_nested_keys_name_the_section_and_key() {
    for (section, body) in [
        ("runtime", "threads: 4\n"),
        ("blas", "threads: 1\n"),
        ("logging", "level: info\n"),
    ] {
        let yaml = format!("version: 1\n{section}:\n  mystery_key: 1\n{body}");
        let err = parse_document(&yaml).unwrap_err();
        match &err {
            SettingsError::UnknownKey { key, expected, .. } => {
                assert_eq!(key, "mystery_key");
                assert!(!expected.contains(&"mystery_key"));
            }
            other => panic!("expected UnknownKey in {section}, got {other:?}"),
        }
        let message = err.to_string();
        assert!(
            message.contains(section),
            "message names the section {section}: {message}"
        );
        assert!(
            message.contains("mystery_key"),
            "message names the key: {message}"
        );
    }
}

#[test]
fn non_string_keys_are_reported_as_unknown_keys() {
    let err = parse_document("version: 1\n1: x\n").unwrap_err();
    assert!(matches!(err, SettingsError::UnknownKey { .. }));
}

#[test]
fn non_mapping_sections_are_named_errors() {
    for (section, yaml) in [
        ("runtime", "version: 1\nruntime: flat\n"),
        ("blas", "version: 1\nblas: 4\n"),
        ("logging", "version: 1\nlogging: [a, b]\n"),
    ] {
        let err = parse_document(yaml).unwrap_err();
        match &err {
            SettingsError::SectionNotMapping { section: found, .. } => {
                assert_eq!(*found, section);
            }
            other => panic!("expected SectionNotMapping for {section}, got {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Explicit `null` is never "unset"
// ---------------------------------------------------------------------------

#[test]
fn null_for_any_runtime_and_blas_field_is_a_named_error() {
    for (yaml, key) in [
        ("version: 1\nruntime:\n  threads: null\n", "threads"),
        (
            "version: 1\nruntime:\n  storage_workers: null\n",
            "storage_workers",
        ),
        ("version: 1\nblas:\n  threads: null\n", "threads"),
    ] {
        let err = parse_document(yaml).unwrap_err();
        match &err {
            SettingsError::NullValue { key: found, .. } => assert_eq!(*found, key),
            other => panic!("expected NullValue for {key}, got {other:?}"),
        }
        // The contract calls out `logging.file` explicitly: null is an error
        // even though the field is optional.
        assert!(err.to_string().contains(key));
    }
}

#[test]
fn null_for_any_logging_field_is_a_named_error() {
    for key in ["level", "format", "target", "file"] {
        let yaml = format!("version: 1\nlogging:\n  {key}: null\n");
        let err = parse_document(&yaml).unwrap_err();
        match &err {
            SettingsError::NullValue { key: found, .. } => assert_eq!(*found, key),
            other => panic!("expected NullValue for {key}, got {other:?}"),
        }
        // The contract calls out `logging.file` explicitly: null is an error
        // even though the field is optional.
        assert!(err.to_string().contains(key));
    }
}

#[test]
fn null_section_is_a_named_error_not_silent_absence() {
    for section in ["runtime", "blas", "logging"] {
        let yaml = format!("version: 1\n{section}: null\n");
        let err = parse_document(&yaml).unwrap_err();
        assert!(
            matches!(&err, SettingsError::NullValue { key, .. } if *key == section),
            "{section}: null should be a NullValue error, got {err:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Strict typed value validation
// ---------------------------------------------------------------------------

#[test]
fn runtime_counts_must_be_positive_integers() {
    for yaml in [
        "version: 1\nruntime:\n  threads: 0\n",
        "version: 1\nruntime:\n  threads: -2\n",
        "version: 1\nruntime:\n  threads: 2.5\n",
        "version: 1\nruntime:\n  threads: \"8\"\n",
        "version: 1\nruntime:\n  threads: true\n",
        "version: 1\nruntime:\n  storage_workers: 0\n",
        "version: 1\nruntime:\n  storage_workers: eight\n",
    ] {
        let err = parse_document(yaml).unwrap_err();
        assert!(
            matches!(
                err,
                SettingsError::InvalidValue { key: "threads", .. }
                    | SettingsError::InvalidValue {
                        key: "storage_workers",
                        ..
                    }
            ),
            "{yaml} should be an InvalidValue error, got {err:?}"
        );
    }
}

#[test]
fn blas_threads_accepts_auto_or_a_positive_integer_only() {
    let doc = parse("version: 1\nblas:\n  threads: 4\n");
    assert_eq!(
        doc.blas().expect("blas section").threads(),
        Some(BlasThreads::Count(4))
    );

    for yaml in [
        "version: 1\nblas:\n  threads: 0\n",
        "version: 1\nblas:\n  threads: auto park\n",
        "version: 1\nblas:\n  threads: 1.5\n",
        "version: 1\nblas:\n  threads: \"4\"\n",
    ] {
        let err = parse_document(yaml).unwrap_err();
        assert!(
            matches!(err, SettingsError::InvalidValue { key: "threads", .. }),
            "{yaml} should be an InvalidValue error, got {err:?}"
        );
        let message = err.to_string();
        assert!(
            message.contains("auto"),
            "expected-value message mentions `auto`: {message}"
        );
    }
}

#[test]
fn log_level_accepts_root_levels_and_rejects_filter_syntax() {
    for level in [
        "OFF", "ERROR", "WARNING", "INFO", "DEBUG", "TRACE", "CRITICAL",
    ] {
        let doc = parse(&format!("version: 1\nlogging:\n  level: {level}\n"));
        let logging = doc.logging().expect("logging section");
        // Round-trip the name through the parser for every variant.
        assert_eq!(logging.level().map(|l| l.as_str()), Some(level));
    }

    for yaml in [
        "version: 1\nlogging:\n  level: NOTSET\n",
        "version: 1\nlogging:\n  level: loud\n",
        "version: 1\nlogging:\n  level: 3\n",
        "version: 1\nlogging:\n  level: warn,module\n",
        "version: 1\nlogging:\n  level: module=debug\n",
    ] {
        let err = parse_document(yaml).unwrap_err();
        assert!(
            matches!(err, SettingsError::InvalidValue { key: "level", .. }),
            "{yaml} should be an InvalidValue error, got {err:?}"
        );
        let message = err.to_string();
        assert!(
            message.contains("WARNING"),
            "expected-value message lists the accepted levels: {message}"
        );
    }
}

#[test]
fn format_and_target_accept_exact_lowercase_values_only() {
    for (yaml, expected) in [
        ("version: 1\nlogging:\n  format: plain\n", LogFormat::Plain),
        ("version: 1\nlogging:\n  format: json\n", LogFormat::Json),
    ] {
        let doc = parse(yaml);
        assert_eq!(
            doc.logging().expect("logging section").format(),
            Some(expected)
        );
    }
    for (yaml, expected) in [
        (
            "version: 1\nlogging:\n  target: stderr\n",
            LogTarget::Stderr,
        ),
        (
            "version: 1\nlogging:\n  target: stdout\n",
            LogTarget::Stdout,
        ),
    ] {
        let doc = parse(yaml);
        assert_eq!(
            doc.logging().expect("logging section").target(),
            Some(expected)
        );
    }

    for yaml in [
        "version: 1\nlogging:\n  format: JSON\n",
        "version: 1\nlogging:\n  format: syslog\n",
        "version: 1\nlogging:\n  target: STDOUT\n",
        "version: 1\nlogging:\n  target: file\n",
    ] {
        let err = parse_document(yaml).unwrap_err();
        assert!(
            matches!(err, SettingsError::InvalidValue { key, .. } if key == "format" || key == "target"),
            "{yaml} should be an InvalidValue error, got {err:?}"
        );
    }
}

#[test]
fn logging_file_accepts_non_empty_strings_only() {
    let doc = parse("version: 1\nlogging:\n  file: /var/log/empiroar.log\n");
    assert_eq!(
        doc.logging()
            .expect("logging section")
            .file()
            .map(|p| p.to_string_lossy().into_owned()),
        Some("/var/log/empiroar.log".to_string())
    );

    for yaml in [
        "version: 1\nlogging:\n  file: \"\"\n",
        "version: 1\nlogging:\n  file: \"   \"\n",
        "version: 1\nlogging:\n  file: 42\n",
    ] {
        let err = parse_document(yaml).unwrap_err();
        assert!(
            matches!(err, SettingsError::InvalidValue { key: "file", .. }),
            "{yaml} should be an InvalidValue error, got {err:?}"
        );
    }
}

#[test]
fn malformed_yaml_is_a_named_error() {
    let err = parse_document("version: [1, 2\n").unwrap_err();
    assert!(matches!(
        err,
        SettingsError::MalformedYaml { path: None, .. }
    ));
    assert!(!err.to_string().is_empty());
}

#[test]
fn duplicate_keys_are_rejected_by_the_yaml_parser() {
    // serde_yaml_ng rejects duplicate mapping entries, so a document cannot
    // silently last-win a repeated field. The failure surfaces as a
    // malformed-document error naming the duplicated key — pinned here so a
    // parser upgrade cannot quietly turn duplicates into silent overrides.
    let err = parse_document("version: 1\nruntime:\n  threads: 2\n  threads: 3\n").unwrap_err();
    match &err {
        SettingsError::MalformedYaml { message, .. } => {
            assert!(
                message.contains("duplicate"),
                "message names the duplicate entry: {message}"
            );
        }
        other => panic!("duplicate keys should not parse, got {other:?}"),
    }
}

#[test]
fn tagged_and_float_one_versions_are_not_integers() {
    for yaml in ["version: !Custom 1\n", "version: 1.0\n"] {
        let err = parse_document(yaml).unwrap_err();
        assert!(
            matches!(err, SettingsError::InvalidVersion { .. }),
            "{yaml} should be an invalid version, got {err:?}"
        );
    }
}
