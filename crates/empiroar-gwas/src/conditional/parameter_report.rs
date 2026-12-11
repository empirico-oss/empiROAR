//! Resolved-parameter report for one `gwas-conditional` invocation.
//!
//! One report, not two. The base is the public GWAS report. Conditional
//! fields are appended. Stepwise-built `GwasConfig` fields
//! (`regional_analyses`, `conditioning_covariates`) are derived from the
//! conditional parameter that produced them. `return_results_in_memory` is
//! an internal switch and is absent. The runner is the only `log` caller;
//! an in-memory round does not log.

use std::collections::BTreeSet;

use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use serde_json::{json, Value};

use crate::conditional::run_metadata::gwas_conditional_payload;
use crate::conditional::runner::{ConditionalGwasConfig, ConditionalRegionSpec};
use crate::parameter_report::parameter_report;

/// Boundary provenance for a conditional invocation.
///
/// A constructed [`ConditionalGwasConfig`] that never saw a boundary uses
/// [`ConditionalInvocation::from_config`]: an empty set, source `Cli`, and
/// `threads_explicit = false`. Every entry is then `default` or `derived`.
#[derive(Debug, Clone)]
pub struct ConditionalInvocation {
    pub config: ConditionalGwasConfig,
    /// Canonical field names the operator passed, including flattened GWAS ids.
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    /// `--threads` / the Python `threads` keyword. The extractor excludes
    /// `threads`, so this is recorded beside the set.
    pub threads_explicit: bool,
    /// Raw `--variant-list`. `None` when no list was supplied. The nested
    /// report must not serialize ids.
    pub variant_list_source: Option<String>,
}

impl ConditionalInvocation {
    pub fn from_config(config: ConditionalGwasConfig) -> Self {
        Self {
            config,
            explicit: BTreeSet::new(),
            source: ParameterSource::Cli,
            threads_explicit: false,
            variant_list_source: None,
        }
    }

    pub fn parameter_report(&self) -> Result<ParameterReport, Box<dyn std::error::Error>> {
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

/// Build the one conditional report: the GWAS report, then the conditional
/// fields. `explicit` membership decides origin. A copied threshold or an
/// applied constant is `default` when the flag is absent.
pub fn parameter_report_for(
    config: &ConditionalGwasConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
    output_schema_allow_partial: bool,
    variant_list_source: Option<&str>,
) -> Result<ParameterReport, Box<dyn std::error::Error>> {
    let intervals = resolved_intervals(config)?;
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
    builder = push_conditional(builder, config, explicit, source, intervals)?;
    Ok(builder.build()?)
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

fn push_conditional(
    mut builder: ParameterReportBuilder,
    config: &ConditionalGwasConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    intervals: Value,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let p = ParameterKind::Parameter;
    let payload = gwas_conditional_payload(config, None);
    // Sidecar label. `--phenotypes` folds into the `phenotype_list` entry on
    // the base report, so that entry is the parent. Either flag having
    // occurred makes the label derived; neither means the "phenotype" fallback
    // is the engine default.
    builder = if explicit.contains("phenotype_list") || explicit.contains("phenotypes") {
        builder.derived(
            "phenotype",
            p,
            json!(payload.parameters.phenotype),
            ["phenotype_list"],
        )?
    } else {
        builder.defaulted("phenotype", p, json!(payload.parameters.phenotype))?
    };
    builder = push(
        builder,
        "p_stop_threshold",
        p,
        json!(config.p_stop_threshold),
        explicit.contains("p_stop_threshold"),
        source,
    )?;
    builder = push(
        builder,
        "max_rounds",
        p,
        json!(config.max_rounds),
        explicit.contains("max_rounds"),
        source,
    )?;
    builder = push(
        builder,
        "emit_per_round",
        p,
        json!(config.emit_per_round),
        explicit.contains("emit_per_round"),
        source,
    )?;
    builder = push(
        builder,
        "emit_per_round_parquet",
        p,
        json!(config.emit_per_round_parquet),
        explicit.contains("emit_per_round_parquet"),
        source,
    )?;
    builder = push(
        builder,
        "label_ld",
        p,
        json!(config.label_ld),
        explicit.contains("label_ld"),
        source,
    )?;
    builder = push(
        builder,
        "region_label",
        p,
        json!(config.region_label),
        explicit.contains("region_label"),
        source,
    )?;
    builder = push(
        builder,
        "variants_of_interest",
        p,
        json!(config.variants_of_interest),
        explicit.contains("variants_of_interest"),
        source,
    )?;
    builder = push(
        builder,
        "regions",
        p,
        json!(payload.parameters.regions),
        explicit.contains("region") || explicit.contains("anchor_variant"),
        source,
    )?;
    // Sidecar folds these into `regions`. The assignment also names them as
    // their own entries. Python's keyword is the plural `anchor_variants`.
    let anchors: Vec<String> = config
        .regions
        .iter()
        .filter_map(|spec| match spec {
            ConditionalRegionSpec::AnchorWindow { anchor_variant, .. } => {
                Some(anchor_variant.clone())
            }
            ConditionalRegionSpec::Interval(_) => None,
        })
        .collect();
    // Flank applies only to an anchor window. An interval-only spec never
    // uses one, and the sidecar records `flank_bp: null` for that region.
    // Keep the built-in 250000 only when an anchor window carries it.
    let flank = config.regions.iter().find_map(|spec| match spec {
        ConditionalRegionSpec::AnchorWindow { flank_bp, .. } => Some(*flank_bp),
        ConditionalRegionSpec::Interval(_) => None,
    });
    builder = push(
        builder,
        "anchor_variants",
        p,
        json!(anchors),
        explicit.contains("anchor_variant") || explicit.contains("anchor_variants"),
        source,
    )?;
    builder = push(
        builder,
        "flank_bp",
        p,
        match flank {
            Some(flank_bp) => json!(flank_bp),
            None => Value::Null,
        },
        explicit.contains("flank_bp"),
        source,
    )?;
    // The interval the round loop writes onto the per-round `GwasConfig`.
    // An anchor window resolves to the same clamped interval the runner uses.
    builder = builder.derived("regional_analyses", p, intervals, ["regions"])?;
    // Empty at session start. Each round fills it from the selected lead.
    builder = builder.derived(
        "conditioning_covariates",
        p,
        json!(Vec::<String>::new()),
        ["regions"],
    )?;
    Ok(builder)
}

fn resolved_intervals(config: &ConditionalGwasConfig) -> Result<Value, Box<dyn std::error::Error>> {
    let mut intervals = Vec::with_capacity(config.regions.len());
    for spec in &config.regions {
        let (interval, _) = spec.resolve()?;
        intervals.push(json!({
            "chromosome": interval.chromosome,
            "start_pos": interval.start_pos,
            "end_pos": interval.end_pos,
        }));
    }
    Ok(Value::Array(intervals))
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
/// The flattened GWAS allowlist also applies.
/// `anchor_variant` is recorded as `anchor_variants`. The interval the runner
/// writes is `regional_analyses`.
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
];

/// Report names that are not clap ids. `phenotype` is the sidecar label.
/// `anchor_variants` is the plural of the `--anchor-variant` flag. The two
/// stepwise fields are derived from `regions`. `spa_enabled` is derived from
/// `--binary-correction` and the trait type.
pub const DOCUMENTED_NON_CLAP: &[&str] = &[
    "phenotype",
    "spa_enabled",
    "regional_analyses",
    "conditioning_covariates",
    "partition_columns",
    "anchor_variants",
    // Copied from the GWAS report. Every new sidecar records `lrt`.
    "firth_se",
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conditional::runner::ConditionalRegionSpec;
    use empiroar_identity::variant_utils::RegionalInterval;
    use empiroar_runtime::parameter_report::{ParameterKind, ParameterOrigin};

    fn config() -> ConditionalGwasConfig {
        ConditionalGwasConfig {
            base: crate::test_support::minimal_gwas_config("/out"),
            regions: vec![ConditionalRegionSpec::Interval(RegionalInterval {
                chromosome: "chr1".to_string(),
                start_pos: 100,
                end_pos: 200,
            })],
            p_stop_threshold: 5e-8,
            max_rounds: 10,
            emit_per_round: false,
            emit_per_round_parquet: false,
            label_ld: false,
            output_dir: "/out".to_string(),
            region_label: None,
            variants_of_interest: Vec::new(),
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
        let report = ConditionalInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        for entry in report.entries() {
            assert_ne!(
                entry.origin(),
                ParameterOrigin::Explicit,
                "{} must not be explicit without an occurrence",
                entry.name()
            );
        }
        assert_eq!(
            entry(&report, "phenotype").origin(),
            ParameterOrigin::Default
        );
        assert_eq!(entry(&report, "phenotype").value(), &json!("phenotype"));
        let flank = entry(&report, "flank_bp");
        assert_eq!(flank.origin(), ParameterOrigin::Default);
        assert_eq!(flank.value(), &Value::Null);
    }

    #[test]
    fn anchor_window_resolves_to_the_interval_the_runner_writes() {
        let mut built = config();
        built.regions = vec![ConditionalRegionSpec::AnchorWindow {
            anchor_variant: "chr11:64591780:T:C".to_string(),
            flank_bp: 250_000,
        }];
        let report = ConditionalInvocation::from_config(built)
            .parameter_report()
            .expect("report");
        assert_eq!(
            entry(&report, "regional_analyses").value(),
            &json!([{
                "chromosome": "chr11",
                "start_pos": 64_341_780,
                "end_pos": 64_841_780
            }])
        );
        let flank = entry(&report, "flank_bp");
        assert_eq!(flank.origin(), ParameterOrigin::Default);
        assert_eq!(flank.value(), &json!(250_000));
    }

    #[test]
    fn phenotypes_flag_derives_the_label_from_that_flag() {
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
        let phenotype = entry(&report, "phenotype");
        assert_eq!(phenotype.origin(), ParameterOrigin::Derived);
        assert_eq!(phenotype.derived_from(), &["phenotype_list".to_string()]);
        assert_eq!(
            entry(&report, "phenotype_list").origin(),
            ParameterOrigin::Explicit
        );
    }

    #[test]
    fn phenotype_list_flag_is_the_named_parent() {
        let mut explicit = BTreeSet::new();
        explicit.insert("phenotype_list".to_string());
        let report = parameter_report_for(
            &config(),
            &explicit,
            ParameterSource::Cli,
            false,
            false,
            None,
        )
        .expect("report");
        assert_eq!(
            entry(&report, "phenotype").derived_from(),
            &["phenotype_list".to_string()]
        );
        assert_eq!(
            entry(&report, "regional_analyses").derived_from(),
            &["regions".to_string()]
        );
        assert_eq!(
            entry(&report, "conditioning_covariates").origin(),
            ParameterOrigin::Derived
        );
        assert!(report
            .entries()
            .iter()
            .all(|entry| entry.name() != "return_results_in_memory"));
        assert_eq!(
            report
                .entries()
                .iter()
                .filter(|entry| entry.name() == "p_stop_threshold")
                .count(),
            1
        );
    }

    #[test]
    fn p_stop_threshold_at_the_default_value_stays_explicit() {
        let mut explicit = BTreeSet::new();
        explicit.insert("p_stop_threshold".to_string());
        let report = parameter_report_for(
            &config(),
            &explicit,
            ParameterSource::Cli,
            false,
            false,
            None,
        )
        .expect("report");
        let stop = entry(&report, "p_stop_threshold");
        assert_eq!(stop.origin(), ParameterOrigin::Explicit);
        assert_eq!(stop.source(), Some(ParameterSource::Cli));
        assert_eq!(stop.value(), &json!(5e-8));
        assert_eq!(
            entry(&report, "max_rounds").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn parameter_values_match_the_sidecar_parameters_object() {
        let config = config();
        let report = ConditionalInvocation::from_config(config.clone())
            .parameter_report()
            .expect("report");
        let payload =
            serde_json::to_value(gwas_conditional_payload(&config, None)).expect("payload");
        let parameters = payload["parameters"].as_object().expect("parameters");
        for (name, value) in parameters {
            let entry = entry(&report, name);
            assert_eq!(entry.kind(), ParameterKind::Parameter, "{name}");
            assert_eq!(entry.value(), value, "{name}");
        }
        let inputs = payload["inputs"].as_object().expect("inputs");
        for (name, value) in inputs {
            assert_eq!(entry(&report, name).value(), value, "{name}");
            assert_eq!(entry(&report, name).kind(), ParameterKind::Input, "{name}");
        }
    }
}
