//! Resolved-parameter report for `variant-filter`.
//!
//! Variant-filter writes no sidecar. Provenance is the occurrence set captured
//! at the CLI or Python boundary. A value that equals a documented default is
//! still explicit when that name is in the set. An empty set, the contract for
//! a Rust-constructed [`VariantFilterConfig`], records every entry as default.
//!
//! Report names are the clap field ids. Annotation fields are absent.
//! `num_threads` is included; its occurrence name is `threads`, which the
//! occurrence extractor excludes, so the boundary sets
//! [`VariantFilterInvocation::threads_explicit`] beside the set.
//!
//! `variant_ids` and `sample_provenance` are internal. `sample` injects them
//! when it reuses this write path; they are not clap fields and are not
//! reported here. The sample command builds its own report.

use std::collections::BTreeSet;

use empiroar_identity::variant_utils::RegionalInterval;
use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use serde_json::{json, Value};

use crate::variant_filter::VariantFilterConfig;

/// Clap field ids that are not independent report entries.
///
/// `run_id` and `description` are annotations. `threads` is recorded as
/// `num_threads`.
pub const VARIANT_FILTER_REPORT_ALLOWLIST: &[&str] = &["run_id", "description", "threads"];

/// A resolved variant-filter config plus the boundary occurrence set.
#[derive(Debug, Clone)]
pub struct VariantFilterInvocation {
    pub config: VariantFilterConfig,
    /// Canonical field names the operator passed. Not compared to defaults.
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    /// `--threads` / the Python `threads` keyword. The extractor excludes it.
    pub threads_explicit: bool,
}

impl VariantFilterInvocation {
    /// Rust-constructed config: every report entry is default.
    pub fn from_config(config: VariantFilterConfig) -> Self {
        Self {
            config,
            explicit: BTreeSet::new(),
            source: ParameterSource::Cli,
            threads_explicit: false,
        }
    }

    pub fn parameter_report(&self) -> Result<ParameterReport, ParameterReportError> {
        parameter_report(
            &self.config,
            &self.explicit,
            self.source,
            self.threads_explicit,
        )
    }
}

/// Build the report. Membership in `explicit` decides origin.
pub fn parameter_report(
    config: &VariantFilterConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
) -> Result<ParameterReport, ParameterReportError> {
    let mut builder = ParameterReportBuilder::new();
    let p = ParameterKind::Parameter;
    builder = push_input(builder, "input", Some(&config.input_path), explicit, source)?;
    builder = push_input(
        builder,
        "output",
        Some(&config.output_path),
        explicit,
        source,
    )?;
    builder = push_opt_input(
        builder,
        "include_samples",
        &config.include_samples_file,
        explicit,
        source,
    )?;
    builder = push_opt_input(
        builder,
        "exclude_samples",
        &config.exclude_samples_file,
        explicit,
        source,
    )?;
    builder = push_opt_input(
        builder,
        "variant_list",
        &config.variant_list_file,
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "region",
        p,
        regions_value(&config.regions),
        explicit.contains("region"),
        source,
    )?;
    builder = push_opt_param(builder, "min_mac", config.min_mac, explicit, source)?;
    builder = push_opt_param(builder, "max_mac", config.max_mac, explicit, source)?;
    builder = push_opt_param(builder, "min_maf", config.min_maf, explicit, source)?;
    builder = push_opt_param(builder, "max_maf", config.max_maf, explicit, source)?;
    builder = push_opt_param(
        builder,
        "max_missing",
        config.max_missingness,
        explicit,
        source,
    )?;
    builder = push_opt_param(builder, "min_hwe", config.min_hwe_pvalue, explicit, source)?;
    builder = push_opt_input(
        builder,
        "qc_samples",
        &config.qc_samples_file,
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "rows_per_batch",
        p,
        json!(config.rows_per_batch),
        explicit.contains("rows_per_batch"),
        source,
    )?;
    builder = push(
        builder,
        "batches_per_file",
        p,
        json!(config.batches_per_file),
        explicit.contains("batches_per_file"),
        source,
    )?;
    builder = push(
        builder,
        "genotype_compression",
        p,
        json!(config.genotype_compression.to_string()),
        explicit.contains("genotype_compression"),
        source,
    )?;
    builder = push(
        builder,
        "write_mode",
        p,
        json!(config.write_mode.to_string()),
        explicit.contains("write_mode"),
        source,
    )?;
    builder = push(
        builder,
        "resource_profile",
        p,
        json!(config.resource_profile_enabled),
        explicit.contains("resource_profile"),
        source,
    )?;
    builder = push(
        builder,
        "resource_profile_interval",
        p,
        json!(config.resource_profile_interval_seconds),
        explicit.contains("resource_profile_interval"),
        source,
    )?;
    builder = push_opt_input(
        builder,
        "resource_profile_output_timeseries",
        &config.resource_profile_output_timeseries,
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "num_threads",
        p,
        json!(config.num_threads),
        threads_explicit,
        source,
    )?;
    let report = builder.build()?;
    let mut active = vec![
        "input",
        "output",
        "include_samples",
        "exclude_samples",
        "variant_list",
        "region",
        "min_mac",
        "max_mac",
        "min_maf",
        "max_maf",
        "max_missing",
        "min_hwe",
        "qc_samples",
        "rows_per_batch",
        "batches_per_file",
        "genotype_compression",
        "write_mode",
        "resource_profile",
        "num_threads",
    ];
    if config.resource_profile_enabled {
        active.extend_from_slice(&[
            "resource_profile_interval",
            "resource_profile_output_timeseries",
        ]);
    }
    report.with_active_mode("roar variant-filter", active)
}

/// The parsed intervals as `chr:start-end`, so a file source is recorded by
/// what it selected. `null` when no interval is set.
pub(crate) fn regions_value(regions: &[RegionalInterval]) -> Value {
    if regions.is_empty() {
        Value::Null
    } else {
        json!(regions.iter().map(ToString::to_string).collect::<Vec<_>>())
    }
}

fn push_input(
    builder: ParameterReportBuilder,
    name: &str,
    value: Option<&str>,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    push(
        builder,
        name,
        ParameterKind::Input,
        match value {
            Some(value) if !value.is_empty() => json!(value),
            _ => Value::Null,
        },
        explicit.contains(name),
        source,
    )
}

fn push_opt_input(
    builder: ParameterReportBuilder,
    name: &str,
    value: &Option<String>,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    push_input(
        builder,
        name,
        value.as_deref().filter(|value| !value.is_empty()),
        explicit,
        source,
    )
}

fn push_opt_param<T: serde::Serialize>(
    builder: ParameterReportBuilder,
    name: &str,
    value: Option<T>,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    push(
        builder,
        name,
        ParameterKind::Parameter,
        match value {
            Some(value) => json!(value),
            None => Value::Null,
        },
        explicit.contains(name),
        source,
    )
}

fn push(
    builder: ParameterReportBuilder,
    name: &str,
    kind: ParameterKind,
    value: Value,
    occurred: bool,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    if occurred {
        builder.explicit(name, kind, value, source)
    } else {
        builder.defaulted(name, kind, value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_runtime::parameter_report::{ParameterKind, ParameterOrigin, ParameterSource};

    fn config() -> VariantFilterConfig {
        VariantFilterConfig {
            input_path: "in.roar".to_string(),
            output_path: "out.roar".to_string(),
            num_threads: 1,
            rows_per_batch: 1000,
            ..VariantFilterConfig::default()
        }
    }

    fn entry<'a>(
        report: &'a ParameterReport,
        name: &str,
    ) -> &'a empiroar_runtime::parameter_report::ParameterEntry {
        report
            .entries()
            .iter()
            .find(|entry| entry.name() == name)
            .unwrap_or_else(|| panic!("missing {name}"))
    }

    #[test]
    fn empty_occurrence_set_is_default() {
        let report = VariantFilterInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        for item in report.entries() {
            assert_eq!(
                item.origin(),
                ParameterOrigin::Default,
                "{} must be default without an occurrence",
                item.name()
            );
        }
        assert_eq!(entry(&report, "include_samples").value(), &Value::Null);
        assert!(report
            .entries()
            .iter()
            .all(|item| item.name() != "description"));
        assert!(report
            .entries()
            .iter()
            .all(|item| item.name() != "variant_ids"));
    }

    #[test]
    fn rows_per_batch_at_the_default_value_stays_explicit() {
        let mut invocation = VariantFilterInvocation::from_config(config());
        invocation.explicit.insert("rows_per_batch".to_string());
        invocation.source = ParameterSource::Cli;
        let report = invocation.parameter_report().expect("report");
        let rows = entry(&report, "rows_per_batch");
        assert_eq!(rows.origin(), ParameterOrigin::Explicit);
        assert_eq!(rows.source(), Some(ParameterSource::Cli));
        assert_eq!(rows.value(), &json!(1000));
        assert_eq!(
            entry(&report, "batches_per_file").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn absent_optional_passed_empty_stays_explicit_null() {
        let mut invocation = VariantFilterInvocation::from_config(config());
        invocation.explicit.insert("variant_list".to_string());
        let report = invocation.parameter_report().expect("report");
        let list = entry(&report, "variant_list");
        assert_eq!(list.origin(), ParameterOrigin::Explicit);
        assert_eq!(list.value(), &Value::Null);
        assert_eq!(list.kind(), ParameterKind::Input);
    }

    #[test]
    fn region_records_the_parsed_intervals() {
        let mut invocation = VariantFilterInvocation::from_config(VariantFilterConfig {
            regions: vec![RegionalInterval {
                chromosome: "chr1".to_string(),
                start_pos: 100,
                end_pos: 200,
            }],
            ..config()
        });
        assert_eq!(
            entry(&invocation.parameter_report().unwrap(), "region").origin(),
            ParameterOrigin::Default
        );
        invocation.explicit.insert("region".to_string());
        let report = invocation.parameter_report().expect("report");
        let region = entry(&report, "region");
        assert_eq!(region.origin(), ParameterOrigin::Explicit);
        assert_eq!(region.kind(), ParameterKind::Parameter);
        assert_eq!(region.value(), &json!(["chr1:100-200"]));
        assert_eq!(
            entry(
                &VariantFilterInvocation::from_config(config())
                    .parameter_report()
                    .unwrap(),
                "region"
            )
            .value(),
            &Value::Null
        );
    }

    #[test]
    fn banner_names_variant_filter_and_carries_no_run_id() {
        let report = VariantFilterInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        let banner = report.format_banner("variant-filter", None);
        assert!(banner.starts_with("variant-filter parameters:"));
        assert!(banner.contains("variant-filter inputs:"));
        assert!(!banner.contains("run_id="));
        assert!(banner.contains("rows_per_batch: 1000 [default]"));
    }

    #[test]
    fn active_banner_puts_explicit_filters_first_and_drops_profile_knobs() {
        let mut invocation = VariantFilterInvocation::from_config(config());
        invocation.explicit.insert("min_mac".to_string());
        invocation
            .explicit
            .insert("resource_profile_interval".to_string());
        invocation.source = ParameterSource::Cli;
        let report = invocation.parameter_report().expect("report");
        assert_eq!(report.mode(), Some("roar variant-filter"));
        let banner = report.format_active_banner("variant-filter", None);
        let options = banner.find("Options in effect:").expect("options");
        let min_mac = banner.find("min_mac:").expect("min_mac");
        let defaults = banner.find("Active defaults:").expect("defaults");
        assert!(options < min_mac && min_mac < defaults, "{banner}");
        assert!(!banner.contains("resource_profile_interval"), "{banner}");
        let inactive: Vec<&str> = report
            .inactive_explicit_entries()
            .iter()
            .map(|entry| entry.name())
            .collect();
        assert_eq!(inactive, vec!["resource_profile_interval"]);
    }

    #[test]
    fn threads_explicit_is_independent_of_the_occurrence_set() {
        let mut invocation = VariantFilterInvocation::from_config(config());
        invocation.threads_explicit = true;
        let report = invocation.parameter_report().expect("report");
        assert_eq!(
            entry(&report, "num_threads").origin(),
            ParameterOrigin::Explicit
        );
    }

    /// Entries hidden from the active banner, i.e. the flags that warn as inert when set.
    fn inert(report: &ParameterReport) -> Vec<&str> {
        let mut names: Vec<&str> = report
            .entries()
            .iter()
            .map(|entry| entry.name())
            .filter(|name| !report.is_active(name))
            .collect();
        names.sort_unstable();
        names
    }

    #[test]
    fn mode_matrix_hides_profile_knobs_only_without_profiling() {
        for (enabled, expected) in [
            (
                false,
                vec![
                    "resource_profile_interval",
                    "resource_profile_output_timeseries",
                ],
            ),
            (true, vec![]),
        ] {
            let mut config = config();
            config.resource_profile_enabled = enabled;
            let report = VariantFilterInvocation::from_config(config)
                .parameter_report()
                .expect("report");
            assert_eq!(report.mode(), Some("roar variant-filter"));
            assert_eq!(inert(&report), expected, "resource_profile={enabled}");
        }
    }
}
