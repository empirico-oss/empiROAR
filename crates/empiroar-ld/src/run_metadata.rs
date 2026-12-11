//! Run-metadata payloads for `ld`, `ld-prune`, and `ld-clump`.
//!
//! Engines keep writing result files and returning their summaries. The CLI
//! runs each command inside a [`empiroar_runtime::run_metadata::RunSession`]
//! keyed by one of the [`RunKind`]s below, which writes one
//! `{output}/metadata/{prefix}__{run_id}.jsonl` per run, so concurrent
//! sample-set or clump-unit writers never share a metadata file.

use crate::ld_prune::R2BoundSkip;
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_runtime::run_metadata::RunKind;
use serde::{Deserialize, Serialize};

use crate::ld_clump::{ClumpMode, ClumpOutputLayout, ClumpUnitSummary};
use crate::ld_prune::{DenseFastPath, PackMode, PruneMode, SampleSetSummary};
use crate::parquet_ld::{LdMetrics, LdReportSummary};

pub const LD_RUN: RunKind = RunKind::new("ld", "ld_run");
pub const LD_PRUNE_RUN: RunKind = RunKind::new("ld-prune", "ld_prune_run");
pub const LD_CLUMP_RUN: RunKind = RunKind::new("ld-clump", "ld_clump_run");

/// Paths and knobs recorded under `analysis_specific` for a window LD report.
#[derive(Debug, Clone, Serialize)]
pub struct LdReportInputs {
    pub genetic_data_path: String,
    pub output_path: String,
    pub partitioned: bool,
}

/// Variant QC thresholds applied to the LD report. Per-variant decisions stay
/// in the engine; this records only the knobs the operator set.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LdVariantQcParameters {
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
    /// `--variant-list` path for prune. Absent when no list was applied.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variant_list_path: Option<String>,
}

impl From<&SampleSetVariantQcConfig> for LdVariantQcParameters {
    fn from(qc: &SampleSetVariantQcConfig) -> Self {
        Self {
            min_mac: qc.min_mac,
            max_mac: qc.max_mac,
            min_maf: qc.min_maf,
            max_maf: qc.max_maf,
            max_missing: qc.max_missingness,
            variant_list_path: qc.variant_list_filter.clone(),
        }
    }
}

/// One sample-list file used as an LD reference, without the id vector.
///
/// `count` is the number of ids the run loaded from `path`. It is absent on a
/// failed run, which records the path from its arguments only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LdSampleSubsetProvenance {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub count: Option<usize>,
}

impl LdSampleSubsetProvenance {
    pub fn path_only(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            count: None,
        }
    }

    pub fn loaded(path: impl Into<String>, count: usize) -> Self {
        Self {
            path: path.into(),
            count: Some(count),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LdReportParameters {
    pub window_kb: u32,
    pub window_variants: usize,
    pub window_r2: Option<f64>,
    /// True when `--all-by-all` collapsed the r² gate to 0.0. A real
    /// `--r2 0.0` leaves this false so the two are distinguishable.
    pub all_by_all: bool,
    pub window_dprime: Option<f64>,
    pub window_dprime_minor: Option<f64>,
    pub window_dprime_signed: Option<f64>,
    pub metrics: LdMetrics,
    pub dense_fast_path: DenseFastPath,
    pub pack_mode: PackMode,
    pub r2_bound_skip: R2BoundSkip,
    pub inter_chrom: bool,
    pub partition_shard_rows: u64,
    pub write_mode: String,
    pub num_threads: usize,
    pub variant_qc: LdVariantQcParameters,
    /// `--include-samples` path and id count. Absent when the run used every
    /// sample in the Roar. The id list itself is not recorded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_subset: Option<LdSampleSubsetProvenance>,
    /// Parsed `--target-chromosomes` allowlist. Empty means no chromosome filter.
    pub target_chromosomes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LdReportAnalysisMetadata {
    pub inputs: LdReportInputs,
    pub parameters: LdReportParameters,
    /// Sharded chromosomes left unread because `append-skip-existing` found
    /// parquet already there. `0` when the mode did not skip.
    #[serde(default)]
    pub skipped_partitions: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<LdReportSummary>,
}

/// Paths and knobs recorded under `analysis_specific` for LD pruning.
#[derive(Debug, Clone, Serialize)]
pub struct LdPruneInputs {
    pub genetic_data_path: String,
    pub output_dir: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LdPruneParameters {
    pub r2_threshold: f64,
    pub window_kb: u32,
    pub window_variants: usize,
    pub prune_mode: PruneMode,
    pub dense_fast_path: DenseFastPath,
    pub pack_mode: PackMode,
    pub r2_bound_skip: R2BoundSkip,
    pub num_threads: usize,
    pub write_mode: String,
    pub variant_qc: LdVariantQcParameters,
    /// `--include-samples` path and id count. Absent for `--sample-set*` and
    /// for the implicit all-samples set. The id list itself is not recorded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_subset: Option<LdSampleSubsetProvenance>,
    /// Paths from `--sample-set-config` / `--sample-set NAME=PATH`. Absent
    /// when neither was set.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sample_set_files: Vec<LdSampleSubsetProvenance>,
    /// Parsed `--target-chromosomes` allowlist. Empty means no chromosome filter.
    pub target_chromosomes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LdPruneAnalysisMetadata {
    pub inputs: LdPruneInputs,
    pub parameters: LdPruneParameters,
    pub sample_sets: Vec<SampleSetSummary>,
    /// Chromosome partitions left untouched because `append-skip-existing`
    /// found one of the three prune files. `0` when the mode did not skip.
    #[serde(default)]
    pub skipped_partitions: usize,
}

/// Paths and knobs recorded under `analysis_specific` for LD clumping.
#[derive(Debug, Clone, Serialize)]
pub struct LdClumpInputs {
    pub genetic_data_path: String,
    pub output_dir: String,
    pub pvalue_source: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LdClumpParameters {
    pub clump_p1: f64,
    pub clump_p2: f64,
    pub clump_r2: f64,
    pub clump_kb: u32,
    pub clump_mode: ClumpMode,
    pub output_layout: ClumpOutputLayout,
    pub r2_bound_skip: R2BoundSkip,
    pub write_mode: String,
    /// `--include-samples` path and id count. Absent when the run used every
    /// sample, or when sample sets were configured by path only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_subset: Option<LdSampleSubsetProvenance>,
    /// Paths from `--sample-set-config` / `--sample-set NAME=PATH`, without
    /// id lists. `count` is set once the run has loaded that file.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sample_set_files: Vec<LdSampleSubsetProvenance>,
    /// Parsed `--target-chromosomes` allowlist. Empty means no chromosome filter.
    pub target_chromosomes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LdClumpAnalysisMetadata {
    pub inputs: LdClumpInputs,
    pub parameters: LdClumpParameters,
    pub units: Vec<ClumpUnitSummary>,
    /// Units left untouched because `append-skip-existing` found an existing
    /// clump parquet. `0` when the mode did not skip. A skipped unit stays in
    /// `units` with an empty `parquet_path`, so this count is what stops a
    /// new run id from reporting that unit as written.
    #[serde(default)]
    pub skipped_units: usize,
}

/// Parent directory of a single-file output, or the directory itself when
/// the report is partitioned. Remote URIs keep their scheme.
pub fn ld_report_output_root(output: &str, partitioned: bool) -> String {
    if partitioned {
        return output.trim_end_matches('/').to_string();
    }
    empiroar_storage::parent_dir(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_root_is_parent_of_a_file_and_the_dir_when_partitioned() {
        assert_eq!(ld_report_output_root("/data/pairs.parquet", false), "/data");
        assert_eq!(
            ld_report_output_root("s3://bucket/cohort/pairs.parquet", false),
            "s3://bucket/cohort"
        );
        assert_eq!(
            ld_report_output_root("gs://bucket/ld-out/", true),
            "gs://bucket/ld-out"
        );
        assert_eq!(ld_report_output_root("pairs.parquet", false), ".");
    }

    #[test]
    fn run_kinds_keep_the_published_analysis_types_and_file_names() {
        assert_eq!(LD_RUN.analysis_type(), "ld");
        assert_eq!(LD_RUN.file_name("r"), "ld_run__r.jsonl");
        assert_eq!(LD_PRUNE_RUN.analysis_type(), "ld-prune");
        assert_eq!(LD_PRUNE_RUN.file_name("r"), "ld_prune_run__r.jsonl");
        assert_eq!(LD_CLUMP_RUN.analysis_type(), "ld-clump");
        assert_eq!(LD_CLUMP_RUN.file_name("r"), "ld_clump_run__r.jsonl");
    }

    #[test]
    fn typed_modes_serialize_as_their_snake_case_names() {
        let prune = serde_json::to_value(LdPruneParameters {
            r2_threshold: 0.1,
            window_kb: 1000,
            window_variants: 100,
            prune_mode: PruneMode::Greedy,
            dense_fast_path: DenseFastPath::Off,
            pack_mode: PackMode::Gated,
            r2_bound_skip: R2BoundSkip::Exact,
            num_threads: 1,
            variant_qc: LdVariantQcParameters::from(&SampleSetVariantQcConfig::default()),
            sample_subset: Some(LdSampleSubsetProvenance::path_only("s.txt")),
            sample_set_files: Vec::new(),
            target_chromosomes: Vec::new(),
            write_mode: "error-if-exists".to_string(),
        })
        .unwrap();
        assert_eq!(prune["prune_mode"], "greedy");
        assert_eq!(prune["write_mode"], "error-if-exists");
        assert_eq!(prune["dense_fast_path"], "off");
        assert_eq!(prune["pack_mode"], "gated");
        assert_eq!(prune["sample_subset"], serde_json::json!({"path": "s.txt"}));

        let clump = serde_json::to_value(LdClumpParameters {
            clump_p1: 1e-4,
            clump_p2: 1e-2,
            clump_r2: 0.5,
            clump_kb: 250,
            clump_mode: ClumpMode::Parallel,
            output_layout: ClumpOutputLayout::Hive,
            r2_bound_skip: R2BoundSkip::Exact,
            sample_subset: None,
            sample_set_files: Vec::new(),
            target_chromosomes: Vec::new(),
            write_mode: "error-if-exists".to_string(),
        })
        .unwrap();
        assert_eq!(clump["clump_mode"], "parallel");
        assert_eq!(clump["write_mode"], "error-if-exists");
        assert_eq!(clump["output_layout"], "hive");
    }

    #[test]
    fn all_by_all_is_recorded_separately_from_a_zero_r2_gate() {
        let all_by_all = serde_json::to_value(LdReportParameters {
            window_kb: 1000,
            window_variants: 100,
            window_r2: Some(0.0),
            all_by_all: true,
            window_dprime: None,
            window_dprime_minor: None,
            window_dprime_signed: None,
            metrics: LdMetrics::R2Dprime,
            dense_fast_path: DenseFastPath::Auto,
            pack_mode: PackMode::All,
            r2_bound_skip: R2BoundSkip::Exact,
            inter_chrom: false,
            partition_shard_rows: 0,
            num_threads: 1,
            variant_qc: LdVariantQcParameters::from(&SampleSetVariantQcConfig {
                min_maf: Some(0.01),
                ..SampleSetVariantQcConfig::default()
            }),
            sample_subset: Some(LdSampleSubsetProvenance::loaded("samples.txt", 3)),
            target_chromosomes: vec!["21".into()],
            write_mode: "error-if-exists".to_string(),
        })
        .unwrap();
        assert_eq!(all_by_all["window_r2"], 0.0);
        assert_eq!(all_by_all["all_by_all"], true);
        assert_eq!(all_by_all["metrics"], "r2_dprime");
        assert_eq!(all_by_all["sample_subset"]["path"], "samples.txt");
        assert_eq!(all_by_all["sample_subset"]["count"], 3);
        assert!(all_by_all.get("sample_ids").is_none());
        assert_eq!(all_by_all["variant_qc"]["min_maf"], 0.01);
        assert!(all_by_all["variant_qc"].get("min_mac").is_none());

        let old_key: LdVariantQcParameters = serde_json::from_value(serde_json::json!({
            "max_missingness": 0.05
        }))
        .unwrap();
        assert_eq!(old_key.max_missing, Some(0.05));
        let rewritten = serde_json::to_value(&old_key).unwrap();
        assert_eq!(rewritten["max_missing"], 0.05);
        assert!(rewritten.get("max_missingness").is_none());

        let real_zero = serde_json::to_value(LdReportParameters {
            all_by_all: false,
            sample_subset: None,
            ..serde_json::from_value(all_by_all).unwrap()
        });
        let real_zero = real_zero.unwrap();
        assert_eq!(real_zero["window_r2"], 0.0);
        assert_eq!(real_zero["all_by_all"], false);
        assert!(real_zero.get("sample_subset").is_none());
    }
}
