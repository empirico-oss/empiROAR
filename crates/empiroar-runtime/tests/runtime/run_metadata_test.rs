//! Unit tests for `run_metadata` free functions and serde contracts.
//!
//! The `detect_*` / `gather_machine_info` helpers read system state and are
//! covered by the metadata-schema integration tests; here we pin the
//! deterministic surface: run-id format, RFC3339 formatting, and the serde
//! round-trip / default behaviour of the two metadata structs (notably the
//! `total_ram_gb` `#[serde(default)]` field).

use empiroar_runtime::run_metadata::{now_rfc3339, MachineInfo, ResourceProfileSummary, RunId};

#[test]
fn generate_run_id_is_a_unique_v4_uuid() {
    let a = RunId::generate().to_string();
    let b = RunId::generate().to_string();
    assert_ne!(a, b, "successive run ids must differ");

    let parsed = uuid::Uuid::parse_str(&a).expect("run id must be a valid UUID");
    assert_eq!(
        parsed.get_version(),
        Some(uuid::Version::Random),
        "run id must be a v4 (random) UUID"
    );
}

#[test]
fn now_rfc3339_parses_as_rfc3339() {
    let ts = now_rfc3339();
    assert!(
        chrono::DateTime::parse_from_rfc3339(&ts).is_ok(),
        "timestamp {ts:?} must be valid RFC3339"
    );
}

#[test]
fn resource_profile_summary_round_trips() {
    let summary = ResourceProfileSummary {
        mem_resident_min_gib: 1.0,
        mem_resident_max_gib: 2.0,
        mem_resident_mean_gib: 1.5,
        cpu_min_pct: 10.0,
        cpu_max_pct: 30.0,
        cpu_mean_pct: 20.0,
    };
    let json = serde_json::to_string(&summary).unwrap();
    let parsed: ResourceProfileSummary = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.mem_resident_min_gib, 1.0);
    assert_eq!(parsed.mem_resident_max_gib, 2.0);
    assert_eq!(parsed.mem_resident_mean_gib, 1.5);
    assert_eq!(parsed.cpu_min_pct, 10.0);
    assert_eq!(parsed.cpu_max_pct, 30.0);
    assert_eq!(parsed.cpu_mean_pct, 20.0);
}

#[test]
fn machine_info_round_trips_with_some_ram() {
    let info = MachineInfo {
        os: "linux".to_string(),
        arch: "x86_64".to_string(),
        num_cpus: 8,
        cpu_info: "Test CPU".to_string(),
        blas_backend: "Intel MKL (static)".to_string(),
        total_ram_gb: Some(64.0),
    };
    let json = serde_json::to_string(&info).unwrap();
    assert!(json.contains(r#""total_ram_gb":64.0"#));
    let parsed: MachineInfo = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.total_ram_gb, Some(64.0));
    assert_eq!(parsed.num_cpus, 8);
    assert_eq!(parsed.os, "linux");
}

#[test]
fn machine_info_none_ram_serializes_as_null() {
    // No skip_serializing_if on total_ram_gb, so None is written as null.
    let info = MachineInfo {
        os: "linux".to_string(),
        arch: "aarch64".to_string(),
        num_cpus: 4,
        cpu_info: "Test CPU".to_string(),
        blas_backend: "Accelerate".to_string(),
        total_ram_gb: None,
    };
    let json = serde_json::to_string(&info).unwrap();
    assert!(
        json.contains(r#""total_ram_gb":null"#),
        "None must serialize as null, got: {json}"
    );
}

#[test]
fn machine_info_missing_ram_field_defaults_to_none() {
    // total_ram_gb carries #[serde(default)]: omitting it must deserialize to
    // None rather than error.
    let json = r#"{"os":"linux","arch":"x86_64","num_cpus":8,"cpu_info":"x","blas_backend":"y"}"#;
    let parsed: MachineInfo = serde_json::from_str(json).unwrap();
    assert_eq!(parsed.total_ram_gb, None);
    assert_eq!(parsed.num_cpus, 8);
}
