//! Precedence tests for [`VariantQcCliPolicy::resolve`] and `is_empty`.
//!
//! `resolve` layers effective variant-QC config with precedence:
//! per-sample-set CLI override > JSONL `variant_qc` > global CLI defaults >
//! unset. It is built on `SampleSetVariantQcConfig::with_defaults` (existing
//! `Some` wins). These tests pin each layer alone and the full precedence order.

use std::collections::HashMap;

use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_variant_ops::variant_qc_cli_policy::VariantQcCliPolicy;

fn cfg(min_maf: Option<f64>, min_mac: Option<u32>) -> SampleSetVariantQcConfig {
    SampleSetVariantQcConfig {
        min_maf,
        min_mac,
        ..Default::default()
    }
}

#[test]
fn is_empty_true_when_no_defaults_and_no_overrides() {
    let policy = VariantQcCliPolicy::default();
    assert!(policy.is_empty());
}

#[test]
fn is_empty_false_when_global_default_set() {
    let policy = VariantQcCliPolicy {
        global_defaults: cfg(Some(0.01), None),
        sample_set_overrides: HashMap::new(),
    };
    assert!(!policy.is_empty());
}

#[test]
fn is_empty_false_when_override_set() {
    let mut overrides = HashMap::new();
    overrides.insert("ssA".to_string(), cfg(Some(0.05), None));
    let policy = VariantQcCliPolicy {
        global_defaults: SampleSetVariantQcConfig::default(),
        sample_set_overrides: overrides,
    };
    assert!(!policy.is_empty());
}

#[test]
fn resolve_unset_returns_empty_config() {
    let policy = VariantQcCliPolicy::default();
    let effective = policy.resolve("ssA", None);
    assert!(effective.is_empty());
}

#[test]
fn resolve_falls_through_to_global_defaults() {
    let policy = VariantQcCliPolicy {
        global_defaults: cfg(Some(0.01), Some(3)),
        sample_set_overrides: HashMap::new(),
    };
    let effective = policy.resolve("ssA", None);
    assert_eq!(effective.min_maf, Some(0.01));
    assert_eq!(effective.min_mac, Some(3));
}

#[test]
fn resolve_jsonl_beats_global_defaults() {
    let policy = VariantQcCliPolicy {
        global_defaults: cfg(Some(0.01), Some(3)),
        sample_set_overrides: HashMap::new(),
    };
    // JSONL sets min_maf; global still fills the unset min_mac.
    let jsonl = cfg(Some(0.02), None);
    let effective = policy.resolve("ssA", Some(&jsonl));
    assert_eq!(
        effective.min_maf,
        Some(0.02),
        "JSONL min_maf wins over global"
    );
    assert_eq!(effective.min_mac, Some(3), "global fills the unset min_mac");
}

#[test]
fn resolve_cli_override_beats_jsonl_and_global() {
    let mut overrides = HashMap::new();
    overrides.insert("ssA".to_string(), cfg(Some(0.10), None));
    let policy = VariantQcCliPolicy {
        global_defaults: cfg(Some(0.01), Some(3)),
        sample_set_overrides: overrides,
    };
    let jsonl = cfg(Some(0.02), Some(9));
    let effective = policy.resolve("ssA", Some(&jsonl));
    // CLI override min_maf wins over both JSONL and global.
    assert_eq!(effective.min_maf, Some(0.10));
    // min_mac unset in override -> JSONL's value wins over global.
    assert_eq!(effective.min_mac, Some(9));
}

#[test]
fn resolve_override_scoped_to_named_sample_set() {
    let mut overrides = HashMap::new();
    overrides.insert("ssA".to_string(), cfg(Some(0.10), None));
    let policy = VariantQcCliPolicy {
        global_defaults: cfg(Some(0.01), None),
        sample_set_overrides: overrides,
    };
    // ssB has no override -> falls through to global only.
    let effective = policy.resolve("ssB", None);
    assert_eq!(effective.min_maf, Some(0.01));
}
