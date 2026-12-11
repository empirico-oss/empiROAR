//! Resolved-parameter report for an IVW meta invocation.
//!
//! Replay (`empiroar meta`) and inline (`gwas --meta-output-dir`) share one
//! builder. Names are the meta sidecar keys where those exist, and the
//! operator flags otherwise. `cohorts` on a replay is the requested filter;
//! the sidecar later records the resolved cohort list, which can differ, so
//! the alignment test does not compare that one field. `num_threads` is
//! included. Its occurrence name is `threads`, which the extractor excludes.

use std::collections::BTreeSet;

use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use serde_json::{json, Value};

/// What a meta session was asked to do, before inputs are opened.
#[derive(Debug, Clone)]
pub struct MetaReportConfig {
    pub gwas_output: String,
    pub output: String,
    /// Requested cohort filter. `None` means every partition.
    pub cohorts: Option<Vec<String>>,
    pub meta_method: String,
    pub min_cohorts: usize,
    pub min_cohort_mcc: u32,
    pub min_mcc: u32,
    pub min_mac: u32,
    /// Canonical comma-joined regression types that may enter the pool.
    pub regression_types: String,
    pub require_all_cohorts: bool,
    pub allow_missing_headline_columns: bool,
    pub compaction_workers: usize,
    pub target_chromosomes: Vec<String>,
    pub phenotypes: Vec<String>,
    pub working_dir: String,
    pub write_mode: String,
    pub resource_profile: bool,
    pub resource_profile_interval: f64,
    pub resource_profile_output_timeseries: Option<String>,
    pub num_threads: usize,
    /// `(chrom, phenotype)` groups resident at once. Derived from `num_threads`.
    pub replay_groups_in_flight: usize,
    /// Unresolved variants one group may hold before it spills. Derived.
    pub replay_unresolved_cap: usize,
    /// Process-wide in-flight object GETs on the replay path. Derived.
    pub replay_inflight_gets: usize,
    /// Staging writer threads the replay path starts. Derived.
    pub replay_writer_pool: usize,
}

/// Boundary provenance for a meta invocation.
#[derive(Debug, Clone)]
pub struct MetaInvocation {
    pub config: MetaReportConfig,
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    pub threads_explicit: bool,
}

impl MetaInvocation {
    pub fn from_config(config: MetaReportConfig) -> Self {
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

pub fn parameter_report(
    config: &MetaReportConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
) -> Result<ParameterReport, ParameterReportError> {
    parameter_report_with_names(config, explicit, source, threads_explicit, false)
}

pub(crate) fn parameter_report_with_names(
    config: &MetaReportConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
    inline: bool,
) -> Result<ParameterReport, ParameterReportError> {
    let mut builder = ParameterReportBuilder::new();
    let input = ParameterKind::Input;
    let p = ParameterKind::Parameter;
    builder = push(
        builder,
        "gwas_output",
        input,
        json!(config.gwas_output),
        explicit.contains("gwas_output"),
        source,
    )?;
    builder = push(
        builder,
        "output",
        input,
        json!(config.output),
        explicit.contains("output") || explicit.contains("meta_output_dir"),
        source,
    )?;
    builder = push(
        builder,
        "cohorts",
        p,
        json!(config.cohorts),
        explicit.contains("cohorts"),
        source,
    )?;
    builder = push(
        builder,
        "aggregator",
        p,
        json!(config.meta_method),
        explicit.contains("meta_method"),
        source,
    )?;
    builder = push(
        builder,
        "min_cohorts",
        p,
        json!(config.min_cohorts),
        explicit.contains("min_cohorts") || explicit.contains("meta_min_cohorts"),
        source,
    )?;
    builder = push(
        builder,
        "min_cohort_mcc",
        p,
        json!(config.min_cohort_mcc),
        explicit.contains("min_cohort_mcc") || explicit.contains("meta_min_cohort_mcc"),
        source,
    )?;
    // Replay names the flag `min_mcc`; inline names it `meta_min_mcc`.
    // An explicit occurrence selects the spelling this invocation owns.
    // A defaulted run records the replay names. The other command's long
    // name is not an alias. The same split applies to MAC.
    let (mcc_clap, mac_clap) =
        if inline || explicit.contains("meta_min_mcc") || explicit.contains("meta_min_mac") {
            ("meta_min_mcc", "meta_min_mac")
        } else {
            ("min_mcc", "min_mac")
        };
    builder = push(
        builder,
        mcc_clap,
        p,
        json!(config.min_mcc),
        explicit.contains(mcc_clap),
        source,
    )?;
    builder = push(
        builder,
        mac_clap,
        p,
        json!(config.min_mac),
        explicit.contains(mac_clap),
        source,
    )?;
    let types_clap = if inline || explicit.contains("meta_regression_types") {
        "meta_regression_types"
    } else {
        "regression_types"
    };
    builder = push(
        builder,
        types_clap,
        p,
        json!(config.regression_types),
        explicit.contains(types_clap),
        source,
    )?;
    builder = push(
        builder,
        "require_all_cohorts",
        p,
        json!(config.require_all_cohorts),
        explicit.contains("require_all_cohorts") || explicit.contains("meta_require_all_cohorts"),
        source,
    )?;
    builder = push(
        builder,
        "allow_missing_headline_columns",
        p,
        json!(config.allow_missing_headline_columns),
        explicit.contains("allow_missing_headline_columns"),
        source,
    )?;
    builder = push(
        builder,
        "compaction_workers",
        p,
        json!(config.compaction_workers),
        explicit.contains("compaction_workers") || explicit.contains("meta_compaction_workers"),
        source,
    )?;
    builder = push(
        builder,
        "target_chromosomes",
        p,
        json!(config.target_chromosomes),
        explicit.contains("target_chromosomes"),
        source,
    )?;
    // One report name. Either flag, or both, makes it explicit.
    builder = push(
        builder,
        "phenotypes",
        p,
        json!(config.phenotypes),
        explicit.contains("phenotypes") || explicit.contains("phenotype_list"),
        source,
    )?;
    builder = push(
        builder,
        "working_dir",
        p,
        json!(config.working_dir),
        explicit.contains("working_dir"),
        source,
    )?;
    builder = push(
        builder,
        "write_mode",
        p,
        json!(config.write_mode),
        explicit.contains("write_mode"),
        source,
    )?;
    builder = push(
        builder,
        "resource_profile",
        p,
        json!(config.resource_profile),
        explicit.contains("resource_profile"),
        source,
    )?;
    builder = push(
        builder,
        "resource_profile_interval",
        p,
        json!(config.resource_profile_interval),
        explicit.contains("resource_profile_interval"),
        source,
    )?;
    builder = push(
        builder,
        "resource_profile_output_timeseries",
        p,
        json!(config.resource_profile_output_timeseries),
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
    // Derived from the thread budget. Not clap flags, so they are always
    // defaulted. Inline records the same derivation; it does not use the values.
    builder = push(
        builder,
        "replay_groups_in_flight",
        p,
        json!(config.replay_groups_in_flight),
        false,
        source,
    )?;
    builder = push(
        builder,
        "replay_unresolved_cap",
        p,
        json!(config.replay_unresolved_cap),
        false,
        source,
    )?;
    builder = push(
        builder,
        "replay_inflight_gets",
        p,
        json!(config.replay_inflight_gets),
        false,
        source,
    )?;
    builder = push(
        builder,
        "replay_writer_pool",
        p,
        json!(config.replay_writer_pool),
        false,
        source,
    )?;
    builder.build()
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

/// Clap ids on `MetaArgs` that are not independent report entries.
///
/// `meta_method` is `aggregator`. `phenotype_list` shares `phenotypes`.
/// `threads` is `num_threads`.
pub const REPORT_ALLOWLIST: &[&str] = &[
    "run_id",
    "description",
    "tags",
    "threads",
    "log",
    "no_log",
    "quiet",
    "meta_method",
    "phenotype_list",
];

/// Report names that are not `MetaArgs` clap ids.
///
/// Inline records the GWAS long names; replay records `min_mcc` and `min_mac`.
pub const DOCUMENTED_NON_CLAP: &[&str] = &[
    "aggregator",
    "num_threads",
    "replay_groups_in_flight",
    "replay_unresolved_cap",
    "replay_inflight_gets",
    "replay_writer_pool",
    // Inline records these; replay records `min_mcc` and `min_mac`.
    // Neither command registers the other's long name.
    "meta_min_mcc",
    "meta_min_mac",
    "meta_regression_types",
];

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_runtime::parameter_report::{ParameterKind, ParameterOrigin};

    fn config() -> MetaReportConfig {
        MetaReportConfig {
            gwas_output: "/gwas".to_string(),
            output: "/meta".to_string(),
            cohorts: None,
            meta_method: "IVW_FE".to_string(),
            min_cohorts: 2,
            min_cohort_mcc: 5,
            min_mcc: 0,
            min_mac: 100,
            regression_types: crate::meta::RegressionAllowlist::DEFAULT.as_csv(),
            require_all_cohorts: false,
            allow_missing_headline_columns: false,
            compaction_workers: 2,
            target_chromosomes: Vec::new(),
            phenotypes: Vec::new(),
            working_dir: "/tmp/empiroar/meta".to_string(),
            write_mode: "error-if-exists".to_string(),
            resource_profile: false,
            resource_profile_interval: 10.0,
            resource_profile_output_timeseries: None,
            num_threads: 1,
            replay_groups_in_flight: 1,
            replay_unresolved_cap: 250_000,
            replay_inflight_gets: 16,
            replay_writer_pool: 1,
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
    fn empty_occurrence_set_is_default_or_derived() {
        let report = MetaInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        for entry in report.entries() {
            assert_ne!(
                entry.origin(),
                ParameterOrigin::Explicit,
                "{} must not be explicit",
                entry.name()
            );
        }
        assert!(report
            .entries()
            .iter()
            .all(|entry| entry.name() != "meta_min_mcc"));
        assert_eq!(
            entry(&report, "regression_types").value(),
            &json!(crate::meta::RegressionAllowlist::DEFAULT.as_csv())
        );
    }

    #[test]
    fn min_cohorts_at_the_default_value_stays_explicit() {
        let mut explicit = BTreeSet::new();
        explicit.insert("min_cohorts".to_string());
        let report =
            parameter_report(&config(), &explicit, ParameterSource::Cli, false).expect("report");
        let min = entry(&report, "min_cohorts");
        assert_eq!(min.origin(), ParameterOrigin::Explicit);
        assert_eq!(min.source(), Some(ParameterSource::Cli));
        assert_eq!(min.value(), &json!(2));
        assert_eq!(
            entry(&report, "aggregator").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn inline_records_the_gwas_long_names() {
        let mut config = config();
        config.min_cohorts = 3;
        config.require_all_cohorts = true;
        let report = parameter_report_with_names(
            &config,
            &BTreeSet::new(),
            ParameterSource::Cli,
            false,
            true,
        )
        .expect("report");
        assert_eq!(
            entry(&report, "meta_min_mcc").origin(),
            ParameterOrigin::Default
        );
        assert_eq!(
            entry(&report, "meta_regression_types").value(),
            &json!(crate::meta::RegressionAllowlist::DEFAULT.as_csv())
        );
        assert!(report
            .entries()
            .iter()
            .all(|entry| entry.name() != "min_mcc" && entry.name() != "regression_types"));
        assert_eq!(entry(&report, "aggregator").value(), &json!("IVW_FE"));
        assert_eq!(entry(&report, "min_cohorts").value(), &json!(3));
        assert_eq!(entry(&report, "require_all_cohorts").value(), &json!(true));
        assert_eq!(entry(&report, "gwas_output").kind(), ParameterKind::Input);
        assert_eq!(entry(&report, "output").kind(), ParameterKind::Input);
    }

    #[test]
    fn threads_explicit_is_independent_of_the_occurrence_set() {
        let report = parameter_report(&config(), &BTreeSet::new(), ParameterSource::Cli, true)
            .expect("report");
        assert_eq!(
            entry(&report, "num_threads").origin(),
            ParameterOrigin::Explicit
        );
    }
}
