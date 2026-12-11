//! Resolved-parameter report for `sample`.
//!
//! Sample writes no sidecar. Provenance is the occurrence set captured at the
//! CLI or Python boundary. A value that equals a documented default is still
//! explicit when that name is in the set. An empty set records every entry as
//! default.
//!
//! Report names are the clap field ids. `count` and `fraction` are both
//! recorded. The omitted one is JSON null. Its origin is default when the
//! flag was absent and explicit when the caller passed a value that resolved
//! to absent. Neither is derived from the other.
//!
//! `sample` reuses the variant-filter write path. That inner call must not
//! log; this report is the one the command returns.

use std::collections::BTreeSet;

use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use serde_json::{json, Value};

use crate::SampleConfig;

/// Clap field ids that are not independent report entries.
///
/// `run_id` and `description` are annotations. `threads` is recorded as
/// `num_threads`.
pub const SAMPLE_REPORT_ALLOWLIST: &[&str] = &["run_id", "description", "threads"];

/// A resolved sample config plus the boundary occurrence set.
#[derive(Debug, Clone)]
pub struct SampleInvocation {
    pub config: SampleConfig,
    /// Canonical field names the operator passed. Not compared to defaults.
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    /// `--threads` / the Python `threads` keyword. The extractor excludes it.
    pub threads_explicit: bool,
}

impl SampleInvocation {
    /// Rust-constructed config: every report entry is default.
    pub fn from_config(config: SampleConfig) -> Self {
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
    config: &SampleConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
) -> Result<ParameterReport, ParameterReportError> {
    let mut builder = ParameterReportBuilder::new();
    let p = ParameterKind::Parameter;
    builder = push(
        builder,
        "input",
        ParameterKind::Input,
        json!(config.input_path),
        explicit.contains("input"),
        source,
    )?;
    builder = push(
        builder,
        "output",
        ParameterKind::Input,
        json!(config.output_path),
        explicit.contains("output"),
        source,
    )?;
    builder = push_opt_param(builder, "count", config.count, explicit, source)?;
    builder = push_opt_param(builder, "fraction", config.fraction, explicit, source)?;
    builder = push(
        builder,
        "seed",
        p,
        json!(config.seed),
        explicit.contains("seed"),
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
    builder = push(
        builder,
        "resource_profile_output_timeseries",
        ParameterKind::Input,
        match &config.resource_profile_output_timeseries {
            Some(value) => json!(value),
            None => Value::Null,
        },
        explicit.contains("resource_profile_output_timeseries"),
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
    let mode = if config.count.is_some() {
        "roar variant-sample (count)"
    } else if config.fraction.is_some() {
        "roar variant-sample (fraction)"
    } else {
        "roar variant-sample"
    };
    let mut active = vec![
        "input",
        "output",
        "count",
        "fraction",
        "seed",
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
    report.with_active_mode(mode, active)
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
    use empiroar_runtime::parameter_report::ParameterOrigin;
    use empiroar_storage::WriteMode;

    fn config() -> SampleConfig {
        SampleConfig {
            input_path: "in.roar".to_string(),
            output_path: "out.roar".to_string(),
            count: Some(10),
            fraction: None,
            seed: 0,
            num_threads: 1,
            description: crate::DEFAULT_DESCRIPTION.to_string(),
            rows_per_batch: 1000,
            batches_per_file: 10,
            genotype_compression:
                empiroar_genotype_io::genotype_parquet_write::GenotypeColumnCompression::default(),
            write_mode: WriteMode::ErrorIfExists,
            resource_profile_enabled: false,
            resource_profile_interval_seconds: 10.0,
            resource_profile_output_timeseries: None,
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
        let report = SampleInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        for item in report.entries() {
            assert_eq!(item.origin(), ParameterOrigin::Default, "{}", item.name());
        }
        assert_eq!(entry(&report, "fraction").value(), &Value::Null);
        assert_eq!(entry(&report, "count").value(), &json!(10));
    }

    #[test]
    fn seed_at_the_default_value_stays_explicit() {
        let mut invocation = SampleInvocation::from_config(config());
        invocation.explicit.insert("seed".to_string());
        invocation.source = ParameterSource::Cli;
        let report = invocation.parameter_report().expect("report");
        let seed = entry(&report, "seed");
        assert_eq!(seed.origin(), ParameterOrigin::Explicit);
        assert_eq!(seed.source(), Some(ParameterSource::Cli));
        assert_eq!(seed.value(), &json!(0));
        assert_eq!(entry(&report, "count").origin(), ParameterOrigin::Default);
    }

    #[test]
    fn banner_names_sample_and_carries_no_run_id() {
        let report = SampleInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        let banner = report.format_banner("sample", None);
        assert!(banner.starts_with("sample parameters:"));
        assert!(!banner.contains("run_id="));
        assert!(banner.contains("seed: 0 [default]"));
    }

    #[test]
    fn mode_follows_count_or_fraction() {
        let report = SampleInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        assert_eq!(report.mode(), Some("roar variant-sample (count)"));

        let mut fraction = config();
        fraction.count = None;
        fraction.fraction = Some(0.5);
        let report = SampleInvocation::from_config(fraction)
            .parameter_report()
            .expect("report");
        assert_eq!(report.mode(), Some("roar variant-sample (fraction)"));
    }

    #[test]
    fn profile_interval_without_profiling_is_inactive() {
        let mut invocation = SampleInvocation::from_config(config());
        invocation
            .explicit
            .insert("resource_profile_interval".to_string());
        let report = invocation.parameter_report().expect("report");
        let inactive: Vec<&str> = report
            .inactive_explicit_entries()
            .iter()
            .map(|entry| entry.name())
            .collect();
        assert_eq!(inactive, vec!["resource_profile_interval"]);
        let banner = report.format_active_banner("sample", None);
        assert!(!banner.contains("resource_profile_interval"), "{banner}");

        let mut profiled = config();
        profiled.resource_profile_enabled = true;
        let mut invocation = SampleInvocation::from_config(profiled);
        invocation
            .explicit
            .insert("resource_profile_interval".to_string());
        let report = invocation.parameter_report().expect("report");
        assert!(report.is_active("resource_profile_interval"));
        assert!(report.inactive_explicit_entries().is_empty());
    }

    #[test]
    fn threads_explicit_is_independent_of_the_occurrence_set() {
        let mut invocation = SampleInvocation::from_config(config());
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
    fn mode_matrix_pins_the_inert_entries() {
        let profile = vec![
            "resource_profile_interval",
            "resource_profile_output_timeseries",
        ];
        for (count, fraction, label) in [
            (Some(10), None, "roar variant-sample (count)"),
            (None, Some(0.5), "roar variant-sample (fraction)"),
        ] {
            for enabled in [false, true] {
                let mut config = config();
                config.count = count;
                config.fraction = fraction;
                config.resource_profile_enabled = enabled;
                let report = SampleInvocation::from_config(config)
                    .parameter_report()
                    .expect("report");
                assert_eq!(report.mode(), Some(label));
                let expected = if enabled { vec![] } else { profile.clone() };
                assert_eq!(
                    inert(&report),
                    expected,
                    "{label} resource_profile={enabled}"
                );
            }
        }
    }
}
