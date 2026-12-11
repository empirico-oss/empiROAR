//! Resolved-parameter report for one `gwas-conditional-loci` invocation.
//!
//! The loci sidecar records its own parameter object, not the nested GWAS
//! object. The base GWAS report is still included: the command accepts every
//! GWAS flag, and those flags change the conditioning rounds. Loci fields
//! use the sidecar names. `return_results_in_memory` is absent. The loci
//! runner is the only `log` caller.

use std::collections::BTreeSet;

use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use serde_json::{json, Value};

use crate::conditional_loci::metadata::conditional_loci_parameters;
use crate::conditional_loci::runner::ConditionalLociConfig;
use crate::parameter_report::parameter_report;

/// Boundary provenance for a conditional-loci invocation.
#[derive(Debug, Clone)]
pub struct ConditionalLociInvocation {
    pub config: ConditionalLociConfig,
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    pub threads_explicit: bool,
    /// Raw `--variant-list`. `None` when no list was supplied.
    pub variant_list_source: Option<String>,
}

impl ConditionalLociInvocation {
    pub fn from_config(config: ConditionalLociConfig) -> Self {
        Self {
            config,
            explicit: BTreeSet::new(),
            source: ParameterSource::Cli,
            threads_explicit: false,
            variant_list_source: None,
        }
    }

    pub fn parameter_report(&self) -> Result<ParameterReport, ParameterReportError> {
        parameter_report_for(
            &self.config,
            &self.explicit,
            self.source,
            self.threads_explicit,
            false,
            self.variant_list_source.as_deref(),
        )
    }
}

pub fn parameter_report_for(
    config: &ConditionalLociConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
    output_schema_allow_partial: bool,
    variant_list_source: Option<&str>,
) -> Result<ParameterReport, ParameterReportError> {
    let base = parameter_report(
        &config.base,
        explicit,
        source,
        threads_explicit,
        output_schema_allow_partial,
        variant_list_source,
        None,
    )?;
    let mut builder = ParameterReportBuilder::new();
    for entry in base.entries() {
        builder = push_existing(builder, entry)?;
    }
    builder = push_loci(builder, config, explicit, source)?;
    builder.build()
}

fn push_existing(
    builder: ParameterReportBuilder,
    entry: &empiroar_runtime::parameter_report::ParameterEntry,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    use empiroar_runtime::parameter_report::ParameterOrigin;
    match entry.origin() {
        ParameterOrigin::Explicit => builder.explicit(
            entry.name(),
            entry.kind(),
            entry.value().clone(),
            entry.source().expect("explicit entry has a source"),
        ),
        ParameterOrigin::Default => {
            builder.defaulted(entry.name(), entry.kind(), entry.value().clone())
        }
        ParameterOrigin::Derived => builder.derived(
            entry.name(),
            entry.kind(),
            entry.value().clone(),
            entry.derived_from().iter().cloned(),
        ),
    }
}

fn push_loci(
    mut builder: ParameterReportBuilder,
    config: &ConditionalLociConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let p = ParameterKind::Parameter;
    let parameters = conditional_loci_parameters(config);
    // Resolved from the sample-set inputs and the requested phenotype list.
    // Derive only from parents that occurred. An omitted parent is the engine
    // default, not a derivation from a flag the operator did not pass.
    let sample_set_parents: Vec<&str> = ["sample_set", "sample_set_config"]
        .into_iter()
        .filter(|name| explicit.contains(*name))
        .collect();
    builder = if sample_set_parents.is_empty() {
        builder.defaulted("sample_set_id", p, json!(parameters.sample_set_id))?
    } else {
        builder.derived(
            "sample_set_id",
            p,
            json!(parameters.sample_set_id),
            sample_set_parents,
        )?
    };
    // `--phenotypes` folds into the `phenotype_list` entry already on this
    // report. Either flag having occurred makes the id derived from that entry.
    builder = if explicit.contains("phenotype_list") || explicit.contains("phenotypes") {
        builder.derived(
            "phenotype_id",
            p,
            json!(parameters.phenotype_id),
            ["phenotype_list"],
        )?
    } else {
        builder.defaulted("phenotype_id", p, json!(parameters.phenotype_id))?
    };
    // Sidecar parameter, not a second input. The GWAS report already records
    // `output_path` for the conditioning rounds.
    builder = push(
        builder,
        "gwas_output",
        p,
        json!(parameters.gwas_output),
        explicit.contains("gwas_output"),
        source,
    )?;
    // Sidecar name for the discovery chromosome filter. The GWAS report keeps
    // `chromosomes` for the conditioning rounds. Either flag makes this explicit.
    builder = push(
        builder,
        "target_chromosomes",
        p,
        json!(parameters.target_chromosomes),
        explicit.contains("target_chromosomes") || explicit.contains("chromosomes"),
        source,
    )?;
    builder = push(
        builder,
        "strategy",
        p,
        json!(parameters.strategy),
        explicit.contains("locus_strategy"),
        source,
    )?;
    builder = push(
        builder,
        "buffer_bp",
        p,
        json!(parameters.buffer_bp),
        explicit.contains("buffer_bp"),
        source,
    )?;
    builder = push(
        builder,
        "extend_gap_bp",
        p,
        json!(parameters.extend_gap_bp),
        explicit.contains("extend_gap_bp"),
        source,
    )?;
    builder = push(
        builder,
        "max_locus_span_bp",
        p,
        json!(parameters.max_locus_span_bp),
        explicit.contains("max_locus_span_bp"),
        source,
    )?;
    builder = push(
        builder,
        "locus_p_threshold",
        p,
        json!(parameters.locus_p_threshold),
        explicit.contains("locus_p_threshold"),
        source,
    )?;
    builder = push(
        builder,
        "p_stop_threshold",
        p,
        json!(parameters.p_stop_threshold),
        explicit.contains("p_stop_threshold"),
        source,
    )?;
    builder = push(
        builder,
        "max_rounds",
        p,
        json!(parameters.max_rounds),
        explicit.contains("max_rounds"),
        source,
    )?;
    builder = push(
        builder,
        "label_ld",
        p,
        json!(parameters.label_ld),
        explicit.contains("label_ld"),
        source,
    )?;
    builder = push(
        builder,
        "region_label",
        p,
        json!(parameters.region_label),
        explicit.contains("region_label"),
        source,
    )?;
    Ok(builder)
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

/// Clap ids that are not independent report entries.
///
/// `locus_strategy` is recorded as `strategy`. `output` is the GWAS
/// `output_path`. The flattened GWAS allowlist also applies.
pub const REPORT_ALLOWLIST: &[&str] = &[
    "run_id",
    "description",
    "tags",
    "threads",
    "log",
    "no_log",
    "quiet",
    "low_mem",
    "results_buffer_size",
    "async_io",
    "loco_offsets",
    "loco",
    "deprecated_min_n_alt_alleles_filter",
    "deprecated_max_n_alt_alleles_filter",
    "deprecated_min_cell_count",
    "memory_budget",
    "locus_strategy",
];

/// Report names that are not clap ids.
///
/// `target_chromosomes` is the sidecar name for the discovery filter. The
/// GWAS report also keeps `chromosomes`. `sample_set_id` and `phenotype_id`
/// are resolved ids: derived from the sample-set or phenotype flags that
/// occurred, and default when those flags were omitted.
pub const DOCUMENTED_NON_CLAP: &[&str] = &[
    "sample_set_id",
    "phenotype_id",
    "strategy",
    "target_chromosomes",
    "partition_columns",
    // Copied from the GWAS report. Every new sidecar records `lrt`.
    "firth_se",
    "genetic_data_path",
    "phenotype_data_path",
    "covariate_data_path",
    "num_threads",
    "min_cell_count_threshold",
    "covariate_list",
    "consistent_test_type_mcc_threshold",
    "consistent_test_type_mac_threshold",
    "spa_enabled",
    "output_columns",
    "min_case_count_overrides",
    "min_control_count_overrides",
    "phenotype_list",
    "output_path",
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conditional_loci::discovery::LocusStrategy;
    use empiroar_runtime::parameter_report::{ParameterKind, ParameterOrigin};

    fn config() -> ConditionalLociConfig {
        ConditionalLociConfig {
            base: crate::test_support::minimal_gwas_config("/out"),
            gwas_output: "/gwas".to_string(),
            sample_set_id: "eur".to_string(),
            phenotype_id: "bmi".to_string(),
            target_chromosomes: Vec::new(),
            strategy: LocusStrategy::FixedMerge,
            buffer_bp: 500_000,
            extend_gap_bp: 500_000,
            max_locus_span_bp: 10_000_000,
            locus_p_threshold: 5e-8,
            p_stop_threshold: 5e-8,
            max_rounds: 10,
            label_ld: false,
            region_label: None,
            output_dir: "/out".to_string(),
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
        let report = ConditionalLociInvocation::from_config(config())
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
        assert_eq!(
            entry(&report, "sample_set_id").origin(),
            ParameterOrigin::Default
        );
        assert!(entry(&report, "sample_set_id").derived_from().is_empty());
        assert_eq!(
            entry(&report, "phenotype_id").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn phenotype_id_is_derived_only_when_the_list_occurred() {
        let mut explicit = BTreeSet::new();
        explicit.insert("phenotypes".to_string());
        let report = parameter_report_for(
            &config(),
            &explicit,
            ParameterSource::Cli,
            false,
            false,
            None,
        )
        .expect("report");
        let phenotype = entry(&report, "phenotype_id");
        assert_eq!(phenotype.origin(), ParameterOrigin::Derived);
        assert_eq!(phenotype.derived_from(), &["phenotype_list".to_string()]);
        assert_eq!(
            entry(&report, "phenotype_list").origin(),
            ParameterOrigin::Explicit
        );
        assert_eq!(
            entry(&report, "sample_set_id").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn sample_set_id_names_only_the_flag_that_occurred() {
        let mut explicit = BTreeSet::new();
        explicit.insert("sample_set".to_string());
        let report = parameter_report_for(
            &config(),
            &explicit,
            ParameterSource::Cli,
            false,
            false,
            None,
        )
        .expect("report");
        let sample_set = entry(&report, "sample_set_id");
        assert_eq!(sample_set.origin(), ParameterOrigin::Derived);
        assert_eq!(sample_set.derived_from(), &["sample_set".to_string()]);
    }

    #[test]
    fn in_memory_switch_is_absent() {
        let report = ConditionalLociInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        assert!(report
            .entries()
            .iter()
            .all(|entry| entry.name() != "return_results_in_memory"));
    }

    #[test]
    fn buffer_bp_at_the_default_value_stays_explicit() {
        let mut explicit = BTreeSet::new();
        explicit.insert("buffer_bp".to_string());
        let report = parameter_report_for(
            &config(),
            &explicit,
            ParameterSource::Cli,
            false,
            false,
            None,
        )
        .expect("report");
        let buffer = entry(&report, "buffer_bp");
        assert_eq!(buffer.origin(), ParameterOrigin::Explicit);
        assert_eq!(buffer.source(), Some(ParameterSource::Cli));
        assert_eq!(buffer.value(), &json!(500_000));
        assert_eq!(
            entry(&report, "max_rounds").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn parameter_values_match_the_sidecar_parameters_object() {
        let config = config();
        let report = ConditionalLociInvocation::from_config(config.clone())
            .parameter_report()
            .expect("report");
        let parameters =
            serde_json::to_value(conditional_loci_parameters(&config)).expect("parameters");
        for (name, value) in parameters.as_object().expect("object") {
            let entry = entry(&report, name);
            assert_eq!(entry.kind(), ParameterKind::Parameter, "{name}");
            assert_eq!(entry.value(), value, "{name}");
        }
        assert_eq!(entry(&report, "output_path").kind(), ParameterKind::Input);
    }
}
