//! Variant-QC, covariate-preflight, and sample-set input metadata.
//!
//! Threshold provenance, filter counters, and the builders that turn an
//! intersection result into [`SampleSetInput`] rows. Serde field names and
//! order match the sidecar schema.

use serde::{Deserialize, Serialize};

use empiroar_repos::sample_intersection::PhenotypeSampleCounts;

/// Resolved variant-QC thresholds and allowlist provenance for a sample set.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VariantQcThresholdsMetadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_mac: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_mac: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_maf: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_maf: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none", alias = "max_missingness")]
    pub max_missing: Option<f64>,
    #[serde(alias = "variant_list_filter_present")]
    pub variant_list_present: bool,
    #[serde(
        skip_serializing_if = "Option::is_none",
        alias = "variant_list_filter_source"
    )]
    pub variant_list_source: Option<String>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        alias = "variant_list_filter_variant_count"
    )]
    pub variant_list_variant_count: Option<u64>,
}

/// Persisted variant-QC counters for one sample set.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VariantQcFilterStatsMetadata {
    pub total_input: u64,
    pub passed: u64,
    pub rejected_by_min_mac: u64,
    pub rejected_by_max_mac: u64,
    pub rejected_by_min_maf: u64,
    pub rejected_by_max_maf: u64,
    #[serde(alias = "rejected_by_max_missingness")]
    pub rejected_by_max_missing: u64,
}

impl VariantQcFilterStatsMetadata {
    pub fn from_stats(stats: &crate::variant_qc_filter::VariantQcFilterStats) -> Self {
        Self {
            total_input: stats.total_input,
            passed: stats.passed,
            rejected_by_min_mac: stats.rejected_by_min_mac,
            rejected_by_max_mac: stats.rejected_by_max_mac,
            rejected_by_min_maf: stats.rejected_by_min_maf,
            rejected_by_max_maf: stats.rejected_by_max_maf,
            rejected_by_max_missing: stats.rejected_by_max_missingness,
        }
    }
}

/// Variant filtering/QC metadata for one sample set.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampleSetVariantQcMetadata {
    pub sample_set_id: String,
    pub configured_thresholds: VariantQcThresholdsMetadata,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stats: Option<VariantQcFilterStatsMetadata>,
}

impl SampleSetVariantQcMetadata {
    pub fn from_resolved_thresholds(
        sample_set_id: String,
        thresholds: &empiroar_identity::sample_set_config::SampleSetVariantQcConfig,
        variant_list_filter_source: Option<String>,
        variant_list_filter_variant_count: Option<u64>,
    ) -> Self {
        Self {
            sample_set_id,
            configured_thresholds: VariantQcThresholdsMetadata {
                min_mac: thresholds.min_mac,
                max_mac: thresholds.max_mac,
                min_maf: thresholds.min_maf,
                max_maf: thresholds.max_maf,
                max_missing: thresholds.max_missingness,
                variant_list_present: thresholds.variant_list_filter.is_some(),
                variant_list_source: variant_list_filter_source,
                variant_list_variant_count: variant_list_filter_variant_count,
            },
            stats: None,
        }
    }
}

/// Run-level summary of variant-selection and variant-QC filtering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VariantFilteringMetadata {
    /// True if any sample set had active variant-QC thresholds/allowlist.
    pub variant_qc_active: bool,
    /// Count of variants entering analysis after global selection guards
    /// (target variants/chromosomes/intervals), before per-sample-set QC.
    pub variants_considered_count: u64,
    /// Whether global target variants were explicitly provided.
    pub global_target_variants_present: bool,
    /// Number of globally targeted variants when explicitly provided.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub global_target_variants_count: Option<u64>,
    /// Per-sample-set resolved thresholds and counters.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sample_set_qc: Vec<SampleSetVariantQcMetadata>,
    /// Per-sample-set counters for rows dropped by row-level
    /// effective MAC bounds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub row_effective_mac_filter: Vec<RowEffectiveMacFilterStatsMetadata>,
}

/// Run-level summary of the covariate-preflight phase (present only when
/// `--covariate-preflight-auto-remediate` is on).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CovariatePreflightMetadata {
    /// Echoes the flag the run was launched with.
    pub auto_remediate: bool,
    /// One entry per `(sample_set, phenotype)` the preflight acted on (remediated
    /// or skipped), sorted by `(sample_set_id, phenotype_id)`. Empty when every
    /// pair was healthy.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remediations: Vec<CovariatePreflightRemediation>,
}

impl CovariatePreflightMetadata {
    /// Build the metadata block from the preflight outcomes the run collected.
    ///
    /// Returns `None` when the phase was off (so the block is omitted from the
    /// metadata entirely), and `Some` — with an empty `remediations` list if
    /// nothing was skipped — when it ran. `remediations` is expected already
    /// sorted by `(sample_set_id, phenotype_id)`; this preserves that order.
    ///
    /// Pure mapping, factored out of `run()` so the field wiring (which is
    /// otherwise only exercised end-to-end) is unit-testable in isolation.
    pub fn from_remediations(
        enabled: bool,
        remediations: Vec<crate::covariate_preflight::PreflightRemediationView>,
    ) -> Option<Self> {
        if !enabled {
            return None;
        }
        let remediations = remediations
            .into_iter()
            .map(|view| CovariatePreflightRemediation {
                sample_set_id: view.sample_set_id,
                phenotype_id: view.phenotype_id,
                outcome: view.outcome.serde_name().to_string(),
                failure_kind: view.kind.serde_name().to_string(),
                dropped_covariates: view.dropped_covariates,
            })
            .collect();
        Some(Self {
            auto_remediate: true,
            remediations,
        })
    }
}

/// One covariate-preflight outcome for a `(sample_set, phenotype)` pair.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CovariatePreflightRemediation {
    pub sample_set_id: String,
    pub phenotype_id: String,
    /// What the preflight did: `"remediated"` (columns dropped, reduced design
    /// fit), `"unrescuable"` (a remediable pathology dropping could not resolve),
    /// or `"skipped_detect_only"` (a pathology with no column-drop remedy).
    pub outcome: String,
    /// The classified pathology, e.g. `"perfect_separation"`, `"rank_deficient"`,
    /// `"low_contrast"`.
    pub failure_kind: String,
    /// Covariates dropped to remediate, by design-matrix column name. Non-empty
    /// only for `"remediated"` outcomes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dropped_covariates: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RowEffectiveMacFilterStatsMetadata {
    pub sample_set_id: String,
    pub dropped_below_min: u64,
    pub dropped_above_max: u64,
    pub total_dropped: u64,
}

/// Finalize variant filtering metadata by merging per-sample-set filter stats
/// into resolved threshold/provenance rows and appending any stat-only sample
/// sets that were observed at runtime.
pub fn finalize_variant_filtering_metadata(
    mut sample_set_qc: Vec<SampleSetVariantQcMetadata>,
    mut stats_by_sample_set: std::collections::HashMap<
        String,
        crate::variant_qc_filter::VariantQcFilterStats,
    >,
    variants_considered_count: u64,
    global_target_variants_count: Option<u64>,
) -> VariantFilteringMetadata {
    for entry in &mut sample_set_qc {
        if let Some(stats) = stats_by_sample_set.remove(&entry.sample_set_id) {
            entry.stats = Some(VariantQcFilterStatsMetadata::from_stats(&stats));
        }
    }

    for (sample_set_id, stats) in stats_by_sample_set {
        sample_set_qc.push(SampleSetVariantQcMetadata {
            sample_set_id,
            configured_thresholds: VariantQcThresholdsMetadata {
                min_mac: None,
                max_mac: None,
                min_maf: None,
                max_maf: None,
                max_missing: None,
                variant_list_present: false,
                variant_list_source: None,
                variant_list_variant_count: None,
            },
            stats: Some(VariantQcFilterStatsMetadata::from_stats(&stats)),
        });
    }

    sample_set_qc.sort_by(|a, b| a.sample_set_id.cmp(&b.sample_set_id));

    VariantFilteringMetadata {
        variant_qc_active: !sample_set_qc.is_empty(),
        variants_considered_count,
        global_target_variants_present: global_target_variants_count.is_some(),
        global_target_variants_count,
        sample_set_qc,
        row_effective_mac_filter: Vec::new(),
    }
}

/// Input data for building sample set metadata
#[derive(Debug, Clone)]
pub struct SampleSetInput {
    /// Sample set identifier
    pub sample_set_id: String,
    /// Number of samples in this set (after intersection with genotype master)
    pub sample_count: usize,
    /// Path to sample set source file (FAM or sample list)
    pub sample_set_source_path: Option<String>,
    /// Resolved LOCO root path for this sample set
    pub loco_root_resolved_path: Option<String>,
    /// Output partition root for this sample set
    pub output_partition_root: String,
    /// Raw count of samples in the FAM/sample file (before intersection with genotype)
    pub file_sample_count: Option<usize>,
    /// Samples from this set that survived the global three-way intersection
    pub intersected_sample_count: usize,
    /// Per-phenotype non-null/case/control counts within this ancestry's intersected samples
    pub phenotype_sample_counts: Vec<PhenotypeSampleCounts>,
    /// Covariate completeness facts for this sample set. `None` when the run
    /// used intercept-only (no covariate file).
    pub covariate_missingness: Option<empiroar_repos::covariate_repo::CovariateMissingnessMetadata>,
}

/// Per-sample-set config data provided by the caller.
///
/// This carries everything that cannot be derived from the intersection result
/// alone (file paths, resolved LOCO roots, output roots).  Pass a slice of these
/// to [`build_multi_ancestry_inputs`] along with the corresponding [`SampleSet`]
/// and [`SampleIntersectionResult`] to produce fully populated [`SampleSetInput`]s.
#[derive(Debug, Clone)]
pub struct SampleSetInputSpec {
    /// Path to the FAM / sample-ID source file.
    pub source_path: String,
    /// Resolved LOCO root for this sample set (already resolved via `LocoRootConfig`).
    pub loco_root_resolved_path: Option<String>,
    /// Root directory for output partitions.
    pub output_partition_root: String,
    /// Raw sample count in the source file (before intersection with genotype).
    pub file_sample_count: Option<usize>,
}

/// Build [`SampleSetInput`]s for multi-ancestry mode.
///
/// Pairs each `(SampleSet, SampleSetInputSpec)` with intersection counts from the
/// global [`SampleIntersectionResult`].
pub fn build_multi_ancestry_inputs(
    sample_sets: &[empiroar_identity::sample_utils::SampleSet],
    specs: &[SampleSetInputSpec],
    intersection: &empiroar_repos::sample_intersection::SampleIntersectionResult,
) -> Vec<SampleSetInput> {
    sample_sets
        .iter()
        .zip(specs.iter())
        .map(|(ss, spec)| {
            let (intersected, pheno_counts) = intersection.compute_sample_set_counts(&ss.samples);
            SampleSetInput {
                sample_set_id: ss.sample_set_id.clone(),
                sample_count: ss.sample_count() as usize,
                sample_set_source_path: Some(spec.source_path.clone()),
                loco_root_resolved_path: spec.loco_root_resolved_path.clone(),
                output_partition_root: spec.output_partition_root.clone(),
                file_sample_count: spec.file_sample_count,
                intersected_sample_count: intersected,
                phenotype_sample_counts: pheno_counts,
                covariate_missingness: None,
            }
        })
        .collect()
}

/// Build a single default [`SampleSetInput`] (no multi-ancestry partitioning).
pub fn build_default_input(
    total_sample_count: usize,
    output_path: &str,
    loco_root_resolved_path: Option<String>,
    intersection: &empiroar_repos::sample_intersection::SampleIntersectionResult,
) -> SampleSetInput {
    let (intersected, pheno_counts) = intersection.compute_default_counts();
    SampleSetInput {
        sample_set_id: "all_samples".to_string(),
        sample_count: total_sample_count,
        sample_set_source_path: None,
        loco_root_resolved_path,
        output_partition_root: output_path.to_string(),
        file_sample_count: None,
        intersected_sample_count: intersected,
        phenotype_sample_counts: pheno_counts,
        covariate_missingness: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_qc_sidecar_reads_the_old_keys_and_writes_the_new_ones() {
        let raw = serde_json::json!({
            "min_mac": 5,
            "max_missingness": 0.05,
            "variant_list_filter_present": true,
            "variant_list_filter_source": "file",
            "variant_list_filter_variant_count": 12
        });
        let parsed: VariantQcThresholdsMetadata = serde_json::from_value(raw).unwrap();
        assert_eq!(parsed.max_missing, Some(0.05));
        assert!(parsed.variant_list_present);
        assert_eq!(parsed.variant_list_source.as_deref(), Some("file"));
        assert_eq!(parsed.variant_list_variant_count, Some(12));

        let written = serde_json::to_value(&parsed).unwrap();
        assert_eq!(written["max_missing"], 0.05);
        assert!(written.get("max_missingness").is_none());
        assert_eq!(written["variant_list_present"], true);
        assert!(written.get("variant_list_filter_present").is_none());

        let stats: VariantQcFilterStatsMetadata = serde_json::from_value(serde_json::json!({
            "total_input": 4,
            "passed": 3,
            "rejected_by_min_mac": 0,
            "rejected_by_max_mac": 0,
            "rejected_by_min_maf": 0,
            "rejected_by_max_maf": 0,
            "rejected_by_max_missingness": 1
        }))
        .unwrap();
        assert_eq!(stats.rejected_by_max_missing, 1);
        let stats_written = serde_json::to_value(&stats).unwrap();
        assert_eq!(stats_written["rejected_by_max_missing"], 1);
        assert!(stats_written.get("rejected_by_max_missingness").is_none());
    }
    use croaring::Bitmap;
    use empiroar_identity::sample_utils::SampleSet;
    use empiroar_repos::sample_intersection::{
        PhenotypeNonNullInfo, SampleIntersectionBuilder, SampleIntersectionResult,
    };

    fn view(
        ss: &str,
        ph: &str,
        kind: crate::covariate_preflight::PreflightFailureKind,
        outcome: crate::covariate_preflight::RemediationOutcome,
        dropped: &[&str],
    ) -> crate::covariate_preflight::PreflightRemediationView {
        crate::covariate_preflight::PreflightRemediationView {
            sample_set_id: ss.to_string(),
            phenotype_id: ph.to_string(),
            kind,
            outcome,
            dropped_covariates: dropped.iter().map(|s| s.to_string()).collect(),
        }
    }

    #[test]
    fn from_remediations_returns_none_when_disabled() {
        // Even with outcomes present, a disabled phase must omit the block
        // entirely. Falsifiable: a flipped gate would return Some here.
        use crate::covariate_preflight::{PreflightFailureKind, RemediationOutcome};
        let out = CovariatePreflightMetadata::from_remediations(
            false,
            vec![view(
                "pop1",
                "phe",
                PreflightFailureKind::PerfectSeparation,
                RemediationOutcome::Unrescuable,
                &[],
            )],
        );
        assert!(
            out.is_none(),
            "disabled phase must produce no metadata block"
        );
    }

    #[test]
    fn from_remediations_enabled_with_no_skips_is_some_but_empty() {
        let out = CovariatePreflightMetadata::from_remediations(true, Vec::new())
            .expect("enabled phase must produce a block even with no skips");
        assert!(out.auto_remediate);
        assert!(out.remediations.is_empty());
    }

    #[test]
    fn from_remediations_maps_fields_without_transposition() {
        use crate::covariate_preflight::{PreflightFailureKind, RemediationOutcome};
        // Deliberately distinct, non-symmetric ids so a sample_set/phenotype
        // swap in the mapping would flip these assertions (falsifiable).
        let out = CovariatePreflightMetadata::from_remediations(
            true,
            vec![
                view(
                    "ss_alpha",
                    "ph_beta",
                    PreflightFailureKind::RankDeficient,
                    RemediationOutcome::Remediated,
                    &["age_sq"],
                ),
                view(
                    "ss_gamma",
                    "ph_delta",
                    PreflightFailureKind::PerfectSeparation,
                    RemediationOutcome::Unrescuable,
                    &[],
                ),
            ],
        )
        .expect("enabled");

        assert!(out.auto_remediate);
        assert_eq!(out.remediations.len(), 2);

        // Field identity: sample_set vs phenotype not transposed; outcome and
        // dropped names carried through.
        let first = &out.remediations[0];
        assert_eq!(first.sample_set_id, "ss_alpha");
        assert_eq!(first.phenotype_id, "ph_beta");
        assert_eq!(first.failure_kind, "rank_deficient");
        assert_eq!(first.outcome, "remediated");
        assert_eq!(first.dropped_covariates, vec!["age_sq".to_string()]);

        // Per-kind mapping + input order preserved.
        let second = &out.remediations[1];
        assert_eq!(second.sample_set_id, "ss_gamma");
        assert_eq!(second.phenotype_id, "ph_delta");
        assert_eq!(second.failure_kind, "perfect_separation");
        assert_eq!(second.outcome, "unrescuable");
        assert!(second.dropped_covariates.is_empty());
    }

    #[test]
    fn covariate_preflight_metadata_serializes_and_round_trips() {
        let meta = CovariatePreflightMetadata {
            auto_remediate: true,
            remediations: vec![CovariatePreflightRemediation {
                sample_set_id: "pop1".to_string(),
                phenotype_id: "phe_A".to_string(),
                outcome: "skipped_detect_only".to_string(),
                failure_kind: "perfect_separation".to_string(),
                dropped_covariates: Vec::new(),
            }],
        };
        let v = serde_json::to_value(&meta).unwrap();
        assert_eq!(v["auto_remediate"], serde_json::json!(true));
        assert_eq!(
            v["remediations"][0]["outcome"],
            serde_json::json!("skipped_detect_only")
        );
        assert_eq!(
            v["remediations"][0]["failure_kind"],
            serde_json::json!("perfect_separation")
        );
        // An empty dropped_covariates list is omitted from the JSON entirely.
        assert!(
            v["remediations"][0].get("dropped_covariates").is_none(),
            "empty dropped_covariates must be omitted"
        );
        // Round-trips back to an equal value.
        let back: CovariatePreflightMetadata = serde_json::from_value(v).unwrap();
        assert_eq!(back.remediations.len(), 1);
        assert_eq!(back.remediations[0].failure_kind, "perfect_separation");
    }

    #[test]
    fn covariate_preflight_metadata_omits_empty_remediations() {
        let meta = CovariatePreflightMetadata {
            auto_remediate: true,
            remediations: Vec::new(),
        };
        let v = serde_json::to_value(&meta).unwrap();
        assert_eq!(v["auto_remediate"], serde_json::json!(true));
        assert!(
            v.get("remediations").is_none(),
            "empty remediations[] must be omitted from JSON"
        );
    }

    /// Helper: build a simple intersection result with one binary phenotype.
    fn make_intersection(
        genotype_count: usize,
        missing: &[u32],
        cases: &[u32],
    ) -> SampleIntersectionResult {
        let mut builder = SampleIntersectionBuilder::new(genotype_count);
        let mut m = Bitmap::new();
        for &i in missing {
            m.add(i);
        }
        let mut c = Bitmap::new();
        for &i in cases {
            c.add(i);
        }
        builder.add_phenotype(PhenotypeNonNullInfo::from_binary(
            "bt1",
            genotype_count,
            &m,
            &c,
        ));
        builder.build()
    }

    #[test]
    fn build_default_input_uses_intersection_counts() {
        let intersection = make_intersection(100, &[10, 20], &[1, 2, 3]);
        let input = build_default_input(100, "/output", None, &intersection);

        assert_eq!(input.sample_set_id, "all_samples");
        assert_eq!(input.sample_count, 100);
        assert_eq!(input.output_partition_root, "/output");
        assert!(input.sample_set_source_path.is_none());
        assert!(input.file_sample_count.is_none());
        // 100 genotype, 98 non-null -> intersection = 98 (no covariate filter)
        assert_eq!(input.intersected_sample_count, 98);
        assert_eq!(input.phenotype_sample_counts.len(), 1);
        assert_eq!(input.phenotype_sample_counts[0].non_null_count, 98);
        assert!(input.phenotype_sample_counts[0].non_null_count <= input.intersected_sample_count);
    }

    #[test]
    fn build_multi_ancestry_inputs_per_set_intersection() {
        let intersection = make_intersection(100, &[10, 20], &[1, 2, 3]);

        // Two sample sets: set_a has samples 0..50, set_b has 50..100
        let ss_a = SampleSet::new(Bitmap::from_range(0..50), "set_a".to_string());
        let ss_b = SampleSet::new(Bitmap::from_range(50..100), "set_b".to_string());

        let specs = vec![
            SampleSetInputSpec {
                source_path: "/data/a.fam".to_string(),
                loco_root_resolved_path: Some("/loco/a".to_string()),
                output_partition_root: "/out/a".to_string(),
                file_sample_count: Some(60),
            },
            SampleSetInputSpec {
                source_path: "/data/b.fam".to_string(),
                loco_root_resolved_path: None,
                output_partition_root: "/out/b".to_string(),
                file_sample_count: Some(55),
            },
        ];

        let inputs = build_multi_ancestry_inputs(&[ss_a, ss_b], &specs, &intersection);
        assert_eq!(inputs.len(), 2);

        // set_a: samples 0..50, missing index 10 and 20 are in this range
        let a = &inputs[0];
        assert_eq!(a.sample_set_id, "set_a");
        assert_eq!(a.sample_count, 50);
        assert_eq!(a.sample_set_source_path.as_deref(), Some("/data/a.fam"));
        assert_eq!(a.loco_root_resolved_path.as_deref(), Some("/loco/a"));
        assert_eq!(a.file_sample_count, Some(60));
        // Both missing indices 10,20 fall in set_a (0..50)
        assert_eq!(a.intersected_sample_count, 48);
        assert_eq!(a.phenotype_sample_counts[0].non_null_count, 48);

        // set_b: samples 50..100, no missing in this range
        let b = &inputs[1];
        assert_eq!(b.sample_set_id, "set_b");
        assert_eq!(b.intersected_sample_count, 50);
        assert_eq!(b.phenotype_sample_counts[0].non_null_count, 50);
        assert!(b.loco_root_resolved_path.is_none());
    }

    #[test]
    fn build_multi_ancestry_invariant_pheno_le_intersected() {
        let intersection = make_intersection(200, &[5, 15, 25, 100, 150], &[0, 1, 2]);

        let ss = SampleSet::new(Bitmap::from_range(0..100), "pop".to_string());
        let spec = SampleSetInputSpec {
            source_path: "/f.fam".to_string(),
            loco_root_resolved_path: None,
            output_partition_root: "/out".to_string(),
            file_sample_count: None,
        };

        let inputs = build_multi_ancestry_inputs(&[ss], &[spec], &intersection);
        let input = &inputs[0];

        for pc in &input.phenotype_sample_counts {
            assert!(
                pc.non_null_count <= input.intersected_sample_count,
                "non_null_count {} exceeded intersected_sample_count {}",
                pc.non_null_count,
                input.intersected_sample_count,
            );
        }
    }
}
