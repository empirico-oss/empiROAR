//! Resolved-parameter report for `variant-qc`.
//!
//! Provenance is the occurrence set captured at the CLI or Python boundary.
//! A value that equals a documented default is still explicit when that name
//! is in the set. An empty set, the contract for a Rust-constructed
//! [`VariantQcConfig`], records every entry as default, including
//! `include_sample_ids`. That entry is derived only when `missing_sample_ids`
//! or `ref_sample_ids` occurred.
//!
//! Report names are the `analysis_specific.parameters` and
//! `analysis_specific.inputs` keys, plus operator flags that do not land in
//! those objects. Annotation fields are absent. `num_threads` is included;
//! its occurrence name is `threads`, which the occurrence extractor excludes,
//! so the boundary sets `threads_explicit` beside the set.

use std::collections::BTreeSet;

use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterOrigin, ParameterReport, ParameterReportBuilder, ParameterReportError,
    ParameterSource,
};
use serde_json::{json, Value};

use crate::run::{SampleSetConfig, VariantQcConfig};
use crate::run_metadata::variant_qc_payload;

/// Clap field ids that are not independent report entries.
///
/// Process flags and annotations are excluded. `threads` is recorded as
/// `num_threads` through `threads_explicit`.
pub const VARIANT_QC_REPORT_ALLOWLIST: &[&str] = &[
    "run_id",
    "description",
    "tags",
    "threads",
    "log",
    "no_log",
    "quiet",
];

/// A resolved variant-qc config plus the boundary occurrence set.
#[derive(Debug, Clone)]
pub struct VariantQcInvocation {
    pub config: VariantQcConfig,
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    /// `--threads` / the Python `threads` keyword. The extractor excludes it.
    pub threads_explicit: bool,
}

impl VariantQcInvocation {
    /// Rust-constructed config: every report entry is default.
    pub fn from_config(config: VariantQcConfig) -> Self {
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
    config: &VariantQcConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
) -> Result<ParameterReport, ParameterReportError> {
    let mut builder = ParameterReportBuilder::new();
    builder = push_inputs(builder, config, explicit, source)?;
    builder = push_parameters(builder, config, explicit, source, threads_explicit)?;
    let report = builder.build()?;
    let mut active = vec![
        "genetic_data_path",
        "output_path",
        "variant_list_file",
        "regions",
        "chromosomes",
        "num_threads",
        "hwe_enabled",
        "batch_size",
        "include_missing_sample_ids",
        "include_ref_sample_ids",
        "include_sample_ids",
        "write_mode",
        "all_samples",
        "sample_set_config",
    ];
    if show_resolved_sample_sets(&report, &config.sample_sets) {
        active.push("sample_sets");
    }
    if explicit.contains("sample_set") {
        active.push("sample_set");
    }
    report.with_active_mode("variant-qc", active)
}

pub(super) fn show_resolved_sample_sets(
    report: &ParameterReport,
    sets: &[SampleSetConfig],
) -> bool {
    // `all_samples: true` already describes the default cohort.
    let implicit_cohort = matches!(sets, [set] if set.all_samples
        && set.name == "all_samples"
        && set.sample_file.is_none()
        && set.sample_indices.is_none());
    !implicit_cohort
        || report.entries().iter().any(|entry| {
            entry.name() == "sample_sets" && entry.origin() == ParameterOrigin::Explicit
        })
}

fn push_inputs(
    mut builder: ParameterReportBuilder,
    config: &VariantQcConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let payload = variant_qc_payload(config, None);
    let input = ParameterKind::Input;
    builder = push(
        builder,
        "genetic_data_path",
        input,
        json!(payload.inputs.genetic_data_path),
        explicit.contains("genetic_data"),
        source,
    )?;
    builder = push(
        builder,
        "output_path",
        input,
        json!(payload.inputs.output_path),
        explicit.contains("output"),
        source,
    )?;
    builder = push(
        builder,
        "variant_list_file",
        input,
        json!(payload.inputs.variant_list_file),
        explicit.contains("variant_list"),
        source,
    )?;
    builder = push(
        builder,
        "regions",
        input,
        crate::variant_filter_report::regions_value(&config.regions),
        explicit.contains("region"),
        source,
    )?;
    builder = push(
        builder,
        "chromosomes",
        input,
        if config.chromosomes.is_empty() {
            Value::Null
        } else {
            json!(config.chromosomes)
        },
        explicit.contains("chromosomes"),
        source,
    )?;
    Ok(builder)
}

fn push_parameters(
    mut builder: ParameterReportBuilder,
    config: &VariantQcConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let parameters = variant_qc_payload(config, None).parameters;
    let p = ParameterKind::Parameter;
    builder = push(
        builder,
        "num_threads",
        p,
        json!(parameters.num_threads),
        threads_explicit,
        source,
    )?;
    builder = push(
        builder,
        "hwe_enabled",
        p,
        json!(parameters.hwe_enabled),
        explicit.contains("hwe"),
        source,
    )?;
    builder = push(
        builder,
        "batch_size",
        p,
        json!(parameters.batch_size),
        explicit.contains("batch_size"),
        source,
    )?;
    // OR of the three id flags. Passing `--sample-ids` is explicit even when
    // a narrower flag would have set the same boolean.
    builder = push(
        builder,
        "include_missing_sample_ids",
        p,
        json!(parameters.include_missing_sample_ids),
        explicit.contains("missing_sample_ids"),
        source,
    )?;
    builder = push(
        builder,
        "include_ref_sample_ids",
        p,
        json!(parameters.include_ref_sample_ids),
        explicit.contains("ref_sample_ids"),
        source,
    )?;
    // OR of the three id flags. Passing `--sample-ids` is explicit even when
    // a narrower flag would have set the same boolean. Otherwise the value is
    // derived from the narrower flags the operator passed.
    if explicit.contains("sample_ids") {
        builder = builder.explicit(
            "include_sample_ids",
            p,
            json!(parameters.include_sample_ids),
            source,
        )?;
    } else if explicit.contains("missing_sample_ids") || explicit.contains("ref_sample_ids") {
        let mut parents = Vec::new();
        if explicit.contains("missing_sample_ids") {
            parents.push("include_missing_sample_ids");
        }
        if explicit.contains("ref_sample_ids") {
            parents.push("include_ref_sample_ids");
        }
        builder = builder.derived(
            "include_sample_ids",
            p,
            json!(parameters.include_sample_ids),
            parents,
        )?;
    } else {
        builder = builder.defaulted(
            "include_sample_ids",
            p,
            json!(parameters.include_sample_ids),
        )?;
    }
    builder = push(
        builder,
        "write_mode",
        p,
        json!(parameters.write_mode),
        explicit.contains("write_mode"),
        source,
    )?;
    builder = push(
        builder,
        "sample_sets",
        p,
        json!(parameters.sample_sets),
        explicit.contains("sample_set")
            || explicit.contains("sample_set_config")
            || explicit.contains("all_samples"),
        source,
    )?;
    // Operator flags that decide `sample_sets` but are not themselves sidecar keys.
    builder = push(
        builder,
        "all_samples",
        p,
        json!(config.sample_sets.iter().any(|set| set.all_samples)),
        explicit.contains("all_samples"),
        source,
    )?;
    builder = push(
        builder,
        "sample_set_config",
        p,
        Value::Null,
        explicit.contains("sample_set_config"),
        source,
    )?;
    builder = push(
        builder,
        "sample_set",
        p,
        json!(named_sample_sets(config)),
        explicit.contains("sample_set"),
        source,
    )?;
    Ok(builder)
}

/// Every set the operator named, in config order. `all_samples` is reported by
/// its own flag; any other id (including ones spelled `sample_set_<N>`, which
/// are ordinary names now that nothing mints positional ids) is a named set and
/// carries its source file here.
fn named_sample_sets(config: &VariantQcConfig) -> Vec<Value> {
    config
        .sample_sets
        .iter()
        .filter(|set| !set.all_samples)
        .map(|set| {
            json!({
                "name": set.name,
                "sample_file": set.sample_file,
            })
        })
        .collect()
}

/// Sidecar `analysis_specific` for the same config the report was built from.
pub fn variant_qc_sidecar_json(config: &VariantQcConfig) -> Value {
    serde_json::to_value(variant_qc_payload(config, None)).expect("variant-qc sidecar")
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
    use empiroar_runtime::run_metadata::RunAnnotations;

    fn config() -> VariantQcConfig {
        VariantQcConfig {
            genetic_data_path: "g.roar".to_string(),
            output_path: "/out".to_string(),
            num_threads: 1,
            hwe_enabled: false,
            batch_size: 10_000,
            sample_sets: vec![SampleSetConfig {
                name: "all_samples".to_string(),
                sample_file: None,
                sample_indices: None,
                all_samples: true,
            }],
            include_sample_ids: false,
            include_missing_sample_ids: false,
            include_ref_sample_ids: false,
            variant_list_file: None,
            regions: Vec::new(),
            chromosomes: Vec::new(),
            write_mode: empiroar_storage::WriteMode::ErrorIfExists,
            annotations: RunAnnotations::default(),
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
        let config = config();
        let report = VariantQcInvocation::from_config(config.clone())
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
            entry(&report, "include_sample_ids").origin(),
            ParameterOrigin::Default
        );
        let payload = variant_qc_payload(&config, None);
        let parameters = serde_json::to_value(payload.parameters).unwrap();
        for (name, value) in parameters.as_object().unwrap() {
            assert_eq!(
                entry(&report, name).kind(),
                ParameterKind::Parameter,
                "{name}"
            );
            assert_eq!(entry(&report, name).value(), value, "{name}");
        }
        let inputs = serde_json::to_value(payload.inputs).unwrap();
        for name in [
            "genetic_data_path",
            "output_path",
            "variant_list_file",
            "regions",
            "chromosomes",
        ] {
            let expected = inputs.get(name).cloned().unwrap_or(Value::Null);
            assert_eq!(entry(&report, name).value(), &expected, "{name}");
            assert_eq!(entry(&report, name).kind(), ParameterKind::Input);
        }
        assert_eq!(entry(&report, "chromosomes").value(), &Value::Null);
        assert_eq!(entry(&report, "variant_list_file").value(), &Value::Null);
        assert_eq!(entry(&report, "regions").value(), &Value::Null);
    }

    #[test]
    fn region_occurrence_records_the_sidecar_intervals() {
        let mut config = config();
        config.regions = vec![empiroar_identity::variant_utils::RegionalInterval {
            chromosome: "chr2".to_string(),
            start_pos: 10,
            end_pos: 20,
        }];
        let mut explicit = BTreeSet::new();
        explicit.insert("region".to_string());
        let report =
            parameter_report(&config, &explicit, ParameterSource::Cli, false).expect("report");
        let regions = entry(&report, "regions");
        assert_eq!(regions.origin(), ParameterOrigin::Explicit);
        assert_eq!(regions.value(), &json!(["chr2:10-20"]));
        let inputs = serde_json::to_value(variant_qc_payload(&config, None).inputs).unwrap();
        assert_eq!(regions.value(), &inputs["regions"]);
    }

    #[test]
    fn hwe_at_its_default_value_is_explicit() {
        let config = config();
        let mut explicit = BTreeSet::new();
        explicit.insert("hwe".to_string());
        let report =
            parameter_report(&config, &explicit, ParameterSource::Cli, false).expect("report");
        let hwe = entry(&report, "hwe_enabled");
        assert_eq!(hwe.origin(), ParameterOrigin::Explicit);
        assert_eq!(hwe.source(), Some(ParameterSource::Cli));
        assert_eq!(hwe.value(), &json!(false));
        assert_eq!(
            entry(&report, "batch_size").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn missing_sample_ids_derives_include_sample_ids() {
        let mut config = config();
        config.include_missing_sample_ids = true;
        config.include_sample_ids = true;
        let mut explicit = BTreeSet::new();
        explicit.insert("missing_sample_ids".to_string());
        let report =
            parameter_report(&config, &explicit, ParameterSource::Cli, false).expect("report");
        let derived = entry(&report, "include_sample_ids");
        assert_eq!(derived.origin(), ParameterOrigin::Derived);
        assert_eq!(
            derived.derived_from(),
            &["include_missing_sample_ids".to_string()]
        );
        assert_eq!(derived.value(), &json!(true));
        assert_eq!(
            entry(&report, "include_missing_sample_ids").origin(),
            ParameterOrigin::Explicit
        );
    }

    /// A config whose sets carry the ids `sample_set_1`/`sample_set_2`, which is
    /// what an operator migrating off the retired positional flag now names.
    fn config_with_canonical_named_sets() -> VariantQcConfig {
        let mut config = config();
        config.sample_sets = ["sample_set_1", "sample_set_2"]
            .into_iter()
            .map(|name| SampleSetConfig {
                name: name.to_string(),
                sample_file: Some(format!("/data/{name}.txt")),
                sample_indices: None,
                all_samples: false,
            })
            .collect();
        config
    }

    #[test]
    fn sample_set_entry_reports_canonically_prefixed_ids_with_their_source_files() {
        let config = config_with_canonical_named_sets();
        let mut explicit = BTreeSet::new();
        explicit.insert("sample_set".to_string());
        let report =
            parameter_report(&config, &explicit, ParameterSource::Cli, false).expect("report");
        let sample_set = entry(&report, "sample_set");
        assert_eq!(sample_set.origin(), ParameterOrigin::Explicit);
        assert_eq!(
            sample_set.value(),
            &json!([
                {"name": "sample_set_1", "sample_file": "/data/sample_set_1.txt"},
                {"name": "sample_set_2", "sample_file": "/data/sample_set_2.txt"},
            ])
        );
    }

    #[test]
    fn sample_set_entry_excludes_all_samples_and_keeps_every_named_set() {
        let mut config = config_with_canonical_named_sets();
        config.sample_sets.insert(
            0,
            SampleSetConfig {
                name: "all_samples".to_string(),
                sample_file: None,
                sample_indices: None,
                all_samples: true,
            },
        );
        let report = parameter_report(&config, &BTreeSet::new(), ParameterSource::Cli, false)
            .expect("report");
        let names: Vec<&str> = entry(&report, "sample_set")
            .value()
            .as_array()
            .expect("sample_set array")
            .iter()
            .map(|set| set["name"].as_str().expect("name"))
            .collect();
        assert_eq!(names, ["sample_set_1", "sample_set_2"]);
    }

    /// The nested per-set `sample_file` is the canonical source record; the
    /// top-level `sample_file` operator entry belonged to the retired flag.
    #[test]
    fn new_reports_carry_no_top_level_sample_file_entry_or_occurrence() {
        let config = config_with_canonical_named_sets();
        let mut explicit = BTreeSet::new();
        explicit.insert("sample_set".to_string());
        let report =
            parameter_report(&config, &explicit, ParameterSource::Cli, false).expect("report");
        assert!(
            report
                .entries()
                .iter()
                .all(|entry| entry.name() != "sample_file"),
            "no legacy top-level sample_file entry"
        );
        // An occurrence named `sample_file` (as a stale boundary might still
        // pass) must not make the canonical `sample_sets` entry explicit.
        let mut stale = BTreeSet::new();
        stale.insert("sample_file".to_string());
        let report =
            parameter_report(&config, &stale, ParameterSource::Cli, false).expect("report");
        assert_eq!(
            entry(&report, "sample_sets").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn threads_explicit_is_independent_of_the_occurrence_set() {
        let report = parameter_report(&config(), &BTreeSet::new(), ParameterSource::Python, true)
            .expect("report");
        let threads = entry(&report, "num_threads");
        assert_eq!(threads.origin(), ParameterOrigin::Explicit);
        assert_eq!(threads.source(), Some(ParameterSource::Python));
        assert_eq!(threads.value(), &json!(1));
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
    fn variant_qc_shows_the_raw_sample_set_flag_only_when_passed() {
        for (explicit, expected) in [
            (BTreeSet::new(), vec!["sample_set", "sample_sets"]),
            (
                BTreeSet::from(["all_samples".to_string()]),
                vec!["sample_set"],
            ),
            (BTreeSet::from(["sample_set".to_string()]), vec![]),
        ] {
            let report = parameter_report(&config(), &explicit, ParameterSource::Cli, false)
                .expect("report");
            assert_eq!(report.mode(), Some("variant-qc"));
            assert_eq!(inert(&report), expected, "{explicit:?}");
            assert!(report.inactive_explicit_entries().is_empty());
            let banner = report.format_active_banner("variant-qc", None);
            if explicit.is_empty() {
                assert!(banner.contains("all_samples: true [default]"), "{banner}");
                assert!(!banner.contains("sample_sets:"), "{banner}");
                assert_eq!(
                    entry(&report, "sample_sets").value()[0]["name"],
                    "all_samples"
                );
            }
        }
    }

    #[test]
    fn sample_qc_keeps_the_default_banner_compact_and_shows_named_sets() {
        let mut config = crate::run::SampleQcConfig {
            genetic_data_path: "g.roar".to_string(),
            output_path: "/out".to_string(),
            num_threads: 1,
            batch_size: 10_000,
            sample_sets: config().sample_sets,
            variant_list_file: None,
            chromosomes: Vec::new(),
            memory_mib: None,
            write_mode: empiroar_storage::WriteMode::ErrorIfExists,
            annotations: RunAnnotations::default(),
        };
        let report = crate::sample_qc_report::sample_qc_parameter_report(
            &config,
            &BTreeSet::new(),
            ParameterSource::Cli,
            false,
        )
        .expect("report");
        assert_eq!(report.mode(), Some("sample-qc"));
        assert_eq!(inert(&report), ["sample_sets"]);
        let banner = report.format_active_banner("sample-qc", None);
        assert!(banner.contains("all_samples: true [default]"), "{banner}");
        assert!(!banner.contains("sample_sets:"), "{banner}");
        assert_eq!(
            entry(&report, "sample_sets").value()[0]["name"],
            "all_samples"
        );

        config.sample_sets[0].name = "cohort".to_string();
        let report = crate::sample_qc_report::sample_qc_parameter_report(
            &config,
            &BTreeSet::new(),
            ParameterSource::Cli,
            false,
        )
        .expect("report");
        assert!(report.is_active("sample_sets"));
        assert!(report
            .format_active_banner("sample-qc", None)
            .contains("\"cohort\""));
    }
}
