//! Resolved-parameter reports for `ld`, `ld-prune`, and `ld-clump`.
//!
//! Provenance is the occurrence set captured at the CLI or Python boundary.
//! A value that equals a documented default is still explicit when that name
//! is in the set. An empty set, the contract for a Rust-constructed args
//! value, records every entry as default, including computed flags.
//! Derivation requires a parent flag to have occurred.
//!
//! Report names are the `analysis_specific.parameters` and
//! `analysis_specific.inputs` keys, plus the operator flags that do not land
//! in those objects. Annotation fields are absent. `num_threads` is included
//! for the tools whose sidecar records it; its occurrence name is `threads`,
//! which the occurrence extractor excludes, so the boundary sets
//! `threads_explicit` beside the set. `ld-clump` has no sidecar thread field;
//! a passed `--threads` is still recorded under that name.

use crate::ld_prune::R2BoundSkip;
use std::collections::BTreeSet;

use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use serde_json::{json, Value};

use crate::ld_clump::{ClumpMode, ClumpOutputLayout};
use crate::ld_prune::{DenseFastPath, PackMode, PruneMode};
use crate::parquet_ld::LdMetrics;
use crate::run_metadata::{
    LdClumpInputs, LdClumpParameters, LdPruneInputs, LdPruneParameters, LdReportInputs,
    LdReportParameters, LdSampleSubsetProvenance, LdVariantQcParameters,
};

/// Clap ids from the generated argv manifest for `LdArgs`. Flattened
/// annotation ids are included; [`REPORT_ALLOWLIST`] drops them.
#[cfg(test)]
const LD_CLAP_IDS: &[&str] = &[
    "genetic_data",
    "output",
    "window_kb",
    "window_variants",
    "window_r2",
    "all_by_all",
    "metrics",
    "window_dprime",
    "window_dprime_minor",
    "window_dprime_signed",
    "r2_bound_skip",
    "dense_fast_path",
    "ld_pack_mode",
    "decode_width",
    "prefetch_depth",
    "wave_blocks",
    "min_mac",
    "max_mac",
    "min_maf",
    "max_maf",
    "max_missing",
    "include_samples",
    "target_chromosomes",
    "index_variant",
    "index_variant_list",
    "index_region",
    "variant_set",
    "variant_set_list",
    "extended_metrics",
    "partition_shard_rows",
    "inter_chrom",
    "icld_mem_budget_mib",
    "report_progress",
    "progress_interval_secs",
    "write_mode",
    "run_id",
    "description",
    "tags",
];

/// Clap ids from the generated argv manifest for `LdPruneArgs`.
#[cfg(test)]
const LD_PRUNE_CLAP_IDS: &[&str] = &[
    "genetic_data",
    "output",
    "r2",
    "window_kb",
    "window_variants",
    "prune_mode",
    "prune_batch_size",
    "prune_prefetch_depth",
    "prune_decode_width",
    "prune_tile_blocks",
    "prune_tile_halo_blocks",
    "prune_wave_blocks",
    "debug_decisions",
    "dense_fast_path",
    "ld_pack_mode",
    "r2_bound_skip",
    "min_mac",
    "max_mac",
    "min_maf",
    "max_maf",
    "max_missing",
    "sample_set_config",
    "sample_set",
    "include_samples",
    "variant_list",
    "target_chromosomes",
    "write_mode",
    "run_id",
    "description",
    "tags",
    "resource_profile",
    "resource_profile_interval",
    "resource_profile_output_timeseries",
];

/// Clap ids from the generated argv manifest for `LdClumpArgs`.
#[cfg(test)]
const LD_CLUMP_CLAP_IDS: &[&str] = &[
    "genetic_data",
    "gwas_results",
    "assoc",
    "parquet_results",
    "parquet_variant_id_field",
    "parquet_ref_field",
    "parquet_alt_field",
    "parquet_p_field",
    "parquet_chrom_field",
    "parquet_pos_field",
    "parquet_effect_size_field",
    "parquet_phenotype_field",
    "parquet_sample_set_field",
    "clump_id_field",
    "clump_p_field",
    "clump_chrom_field",
    "clump_pos_field",
    "assoc_sample_set",
    "assoc_phenotype",
    "output",
    "clump_p1",
    "clump_p2",
    "clump_r2",
    "clump_kb",
    "clump_mode",
    "r2_bound_skip",
    "phenotype",
    "phenotype_list",
    "output_layout",
    "write_mode",
    "sample_set_config",
    "sample_set",
    "include_samples",
    "target_chromosomes",
    "run_id",
    "description",
    "tags",
];

/// Clap field ids that are not independent report entries.
///
/// Process flags and annotations are excluded. `threads` is excluded because
/// the extractor never records it; the report uses `num_threads` and
/// `threads_explicit` instead.
pub const REPORT_ALLOWLIST: &[&str] = &[
    "run_id",
    "description",
    "tags",
    "threads",
    "log",
    "no_log",
    "quiet",
];

/// Sidecar and clap names that are the same field under two spellings, or a
/// value computed from a named parent. A report name outside the clap ids,
/// this list, and [`REPORT_ALLOWLIST`] fails the drift test.
pub const DOCUMENTED_RENAMES: &[&str] = &[
    "genetic_data_path",
    "output_path",
    "output_dir",
    "pvalue_source",
    "partitioned",
    "r2_threshold",
    "pack_mode",
    "variant_list_path",
    "max_missing",
    "num_threads",
    "sample_subset",
    "sample_set_files",
    "window_r2",
];

/// Boundary provenance shared by the three LD reports.
#[derive(Debug, Clone)]
pub struct LdProvenance {
    /// Canonical field names the operator passed. Not compared to defaults.
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    /// `--threads` / the Python `threads` keyword. The occurrence extractor
    /// excludes `threads`, so this is recorded beside the set.
    pub threads_explicit: bool,
    pub num_threads: usize,
}

impl LdProvenance {
    pub fn from_boundary(
        explicit: BTreeSet<String>,
        source: ParameterSource,
        threads_explicit: bool,
        num_threads: usize,
    ) -> Self {
        Self {
            explicit,
            source,
            threads_explicit,
            num_threads,
        }
    }

    /// Rust-constructed args: every report entry is default.
    pub fn unspecified(num_threads: usize) -> Self {
        Self {
            explicit: BTreeSet::new(),
            source: ParameterSource::Cli,
            threads_explicit: false,
            num_threads,
        }
    }

    fn occurred(&self, name: &str) -> bool {
        self.explicit.contains(name)
    }
}

/// Resolved `ld` knobs the report and the sidecar parameters object share.
///
/// Built before any input is opened, so a failed run records the same values
/// the success path would have recorded. `window_r2` is the gate the engine
/// uses: `--all-by-all` collapses it to `0.0`.
#[derive(Debug, Clone)]
pub struct LdReportResolved {
    pub genetic_data_path: String,
    pub output_path: String,
    pub partitioned: bool,
    pub window_kb: u32,
    pub window_variants: usize,
    pub window_r2: Option<f64>,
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
    pub variant_qc: SampleSetVariantQcConfig,
    pub include_samples: Option<String>,
    pub target_chromosomes: Vec<String>,
    pub decode_width: usize,
    pub prefetch_depth: usize,
    pub wave_blocks: usize,
    pub index_variant: Vec<String>,
    pub index_variant_list: Option<String>,
    pub index_region: Option<String>,
    pub variant_set: Vec<String>,
    pub variant_set_list: Option<String>,
    pub extended_metrics: bool,
    pub icld_mem_budget_mib: Option<usize>,
    pub report_progress: bool,
    pub progress_interval_secs: u64,
}

impl LdReportResolved {
    pub fn parameters(
        &self,
        num_threads: usize,
        sample_subset: Option<LdSampleSubsetProvenance>,
    ) -> LdReportParameters {
        LdReportParameters {
            window_kb: self.window_kb,
            window_variants: self.window_variants,
            window_r2: self.window_r2,
            all_by_all: self.all_by_all,
            window_dprime: self.window_dprime,
            window_dprime_minor: self.window_dprime_minor,
            window_dprime_signed: self.window_dprime_signed,
            metrics: self.metrics,
            dense_fast_path: self.dense_fast_path,
            pack_mode: self.pack_mode,
            r2_bound_skip: self.r2_bound_skip,
            inter_chrom: self.inter_chrom,
            partition_shard_rows: self.partition_shard_rows,
            write_mode: self.write_mode.clone(),
            num_threads,
            variant_qc: LdVariantQcParameters::from(&self.variant_qc),
            sample_subset,
            target_chromosomes: self.target_chromosomes.clone(),
        }
    }

    pub fn inputs(&self) -> LdReportInputs {
        LdReportInputs {
            genetic_data_path: self.genetic_data_path.clone(),
            output_path: self.output_path.clone(),
            partitioned: self.partitioned,
        }
    }

    pub fn parameter_report(
        &self,
        provenance: &LdProvenance,
        sample_subset: Option<&LdSampleSubsetProvenance>,
    ) -> Result<ParameterReport, ParameterReportError> {
        let mut builder = ParameterReportBuilder::new();
        builder = push_inputs(builder, provenance, &self.inputs())?;
        let parameters = self.parameters(provenance.num_threads, sample_subset.cloned());
        builder = push_parameter_object(builder, provenance, &parameters)?;
        // Collapsed from the flag. A caller who also passed `--r2` is
        // rejected before this runs, so the parent is only `all_by_all`.
        if self.all_by_all {
            builder = builder.derived(
                "window_r2",
                ParameterKind::Parameter,
                json!(self.window_r2),
                ["all_by_all"],
            )?;
        }
        let p = ParameterKind::Parameter;
        builder = push(
            builder,
            "decode_width",
            p,
            json!(self.decode_width),
            provenance.occurred("decode_width"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "prefetch_depth",
            p,
            json!(self.prefetch_depth),
            provenance.occurred("prefetch_depth"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "wave_blocks",
            p,
            json!(self.wave_blocks),
            provenance.occurred("wave_blocks"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "index_variant",
            p,
            json!(self.index_variant),
            provenance.occurred("index_variant"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "index_variant_list",
            p,
            json!(self.index_variant_list),
            provenance.occurred("index_variant_list"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "index_region",
            p,
            json!(self.index_region),
            provenance.occurred("index_region"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "variant_set",
            p,
            json!(self.variant_set),
            provenance.occurred("variant_set"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "variant_set_list",
            p,
            json!(self.variant_set_list),
            provenance.occurred("variant_set_list"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "extended_metrics",
            p,
            json!(self.extended_metrics),
            provenance.occurred("extended_metrics"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "icld_mem_budget_mib",
            p,
            json!(self.icld_mem_budget_mib),
            provenance.occurred("icld_mem_budget_mib"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "report_progress",
            p,
            json!(self.report_progress),
            provenance.occurred("report_progress"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "progress_interval_secs",
            p,
            json!(self.progress_interval_secs),
            provenance.occurred("progress_interval_secs"),
            provenance.source,
        )?;
        let report = builder.build()?;
        let mode = if self.inter_chrom {
            "inter-chromosomal ld"
        } else if !self.variant_set.is_empty() || self.variant_set_list.is_some() {
            "window ld (variant-set)"
        } else if !self.index_variant.is_empty()
            || self.index_variant_list.is_some()
            || self.index_region.is_some()
        {
            "window ld (index-variant)"
        } else if self.all_by_all {
            "window ld (all-by-all)"
        } else {
            "window ld"
        };
        let mut active = vec![
            "genetic_data_path",
            "output_path",
            "partitioned",
            "partition_shard_rows",
            "metrics",
            "dense_fast_path",
            "pack_mode",
            "r2_bound_skip",
            "write_mode",
            "num_threads",
            "min_mac",
            "max_mac",
            "min_maf",
            "max_maf",
            "max_missing",
            "sample_subset",
            "target_chromosomes",
            "decode_width",
            "prefetch_depth",
            "wave_blocks",
            "index_variant",
            "index_variant_list",
            "variant_set",
            "variant_set_list",
            "extended_metrics",
            "inter_chrom",
            "window_r2",
            "all_by_all",
            "window_dprime",
            "window_dprime_minor",
            "window_dprime_signed",
            "report_progress",
        ];
        if self.report_progress {
            active.push("progress_interval_secs");
        }
        if self.inter_chrom {
            active.push("icld_mem_budget_mib");
        } else {
            active.extend_from_slice(&["window_kb", "window_variants", "index_region"]);
        }
        report.with_active_mode(mode, active)
    }
}

/// Resolved `ld-prune` knobs shared by the report and the sidecar object.
#[derive(Debug, Clone)]
pub struct LdPruneResolved {
    pub genetic_data_path: String,
    pub output_dir: String,
    pub r2_threshold: f64,
    pub window_kb: u32,
    pub window_variants: usize,
    pub prune_mode: PruneMode,
    pub prune_batch_size: usize,
    pub prune_prefetch_depth: usize,
    pub prune_decode_width: usize,
    pub prune_tile_blocks: usize,
    pub prune_tile_halo_blocks: usize,
    pub prune_wave_blocks: usize,
    pub debug_decisions: Option<String>,
    pub dense_fast_path: DenseFastPath,
    pub pack_mode: PackMode,
    pub r2_bound_skip: R2BoundSkip,
    pub write_mode: String,
    pub variant_qc: SampleSetVariantQcConfig,
    pub variant_list: Option<String>,
    pub include_samples: Option<String>,
    pub sample_set_config: Option<String>,
    pub sample_set: Vec<String>,
    pub target_chromosomes: Vec<String>,
    pub resource_profile: bool,
    pub resource_profile_interval: f64,
    pub resource_profile_output_timeseries: Option<String>,
}

impl LdPruneResolved {
    pub fn sample_set_files(&self) -> Vec<LdSampleSubsetProvenance> {
        let mut files = Vec::new();
        if let Some(path) = self.sample_set_config.clone() {
            files.push(LdSampleSubsetProvenance::path_only(path));
        }
        for spec in &self.sample_set {
            if let Some((_, path)) = spec.split_once('=') {
                let path = path.trim();
                if !path.is_empty() {
                    files.push(LdSampleSubsetProvenance::path_only(path));
                }
            }
        }
        files
    }

    pub fn parameters(
        &self,
        num_threads: usize,
        sample_subset: Option<LdSampleSubsetProvenance>,
    ) -> LdPruneParameters {
        let mut variant_qc = LdVariantQcParameters::from(&self.variant_qc);
        variant_qc.variant_list_path = self.variant_list.clone();
        LdPruneParameters {
            r2_threshold: self.r2_threshold,
            window_kb: self.window_kb,
            window_variants: self.window_variants,
            prune_mode: self.prune_mode,
            dense_fast_path: self.dense_fast_path,
            pack_mode: self.pack_mode,
            r2_bound_skip: self.r2_bound_skip,
            num_threads,
            write_mode: self.write_mode.clone(),
            variant_qc,
            sample_subset,
            sample_set_files: self.sample_set_files(),
            target_chromosomes: self.target_chromosomes.clone(),
        }
    }

    pub fn inputs(&self) -> LdPruneInputs {
        LdPruneInputs {
            genetic_data_path: self.genetic_data_path.clone(),
            output_dir: self.output_dir.clone(),
        }
    }

    pub fn parameter_report(
        &self,
        provenance: &LdProvenance,
        sample_subset: Option<&LdSampleSubsetProvenance>,
    ) -> Result<ParameterReport, ParameterReportError> {
        let mut builder = ParameterReportBuilder::new();
        builder = push_inputs(builder, provenance, &self.inputs())?;
        builder = push_parameter_object(
            builder,
            provenance,
            &self.parameters(provenance.num_threads, sample_subset.cloned()),
        )?;
        let p = ParameterKind::Parameter;
        builder = push(
            builder,
            "prune_batch_size",
            p,
            json!(self.prune_batch_size),
            provenance.occurred("prune_batch_size"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "prune_prefetch_depth",
            p,
            json!(self.prune_prefetch_depth),
            provenance.occurred("prune_prefetch_depth"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "prune_decode_width",
            p,
            json!(self.prune_decode_width),
            provenance.occurred("prune_decode_width"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "prune_tile_blocks",
            p,
            json!(self.prune_tile_blocks),
            provenance.occurred("prune_tile_blocks"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "prune_tile_halo_blocks",
            p,
            json!(self.prune_tile_halo_blocks),
            provenance.occurred("prune_tile_halo_blocks"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "prune_wave_blocks",
            p,
            json!(self.prune_wave_blocks),
            provenance.occurred("prune_wave_blocks"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "debug_decisions",
            p,
            json!(self.debug_decisions),
            provenance.occurred("debug_decisions"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "resource_profile",
            p,
            json!(self.resource_profile),
            provenance.occurred("resource_profile"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "resource_profile_interval",
            p,
            json!(self.resource_profile_interval),
            provenance.occurred("resource_profile_interval"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "resource_profile_output_timeseries",
            p,
            json!(self.resource_profile_output_timeseries),
            provenance.occurred("resource_profile_output_timeseries"),
            provenance.source,
        )?;
        builder = push_sample_set_flags(
            builder,
            self.sample_set_config.as_deref(),
            &self.sample_set,
            provenance,
        )?;
        let report = builder.build()?;
        let mode = match self.prune_mode {
            PruneMode::Parallel => "ld-prune (parallel)",
            PruneMode::Greedy => "ld-prune (greedy)",
            PruneMode::ApproxMis => "ld-prune (approx-mis)",
            PruneMode::ParallelTiling => "ld-prune (parallel-tiling)",
        };
        let mut active = vec![
            "genetic_data_path",
            "output_dir",
            "r2_threshold",
            "window_kb",
            "window_variants",
            "prune_mode",
            "dense_fast_path",
            "pack_mode",
            "r2_bound_skip",
            "num_threads",
            "write_mode",
            "min_mac",
            "max_mac",
            "min_maf",
            "max_maf",
            "max_missing",
            "variant_list_path",
            "sample_subset",
            "sample_set_files",
            "target_chromosomes",
            "prune_batch_size",
            "prune_prefetch_depth",
            "prune_decode_width",
            "debug_decisions",
            "resource_profile",
            "sample_set_config",
            "sample_set",
        ];
        if self.prune_mode == PruneMode::ParallelTiling {
            active.extend_from_slice(&[
                "prune_tile_blocks",
                "prune_tile_halo_blocks",
                "prune_wave_blocks",
            ]);
        }
        if self.resource_profile {
            active.extend_from_slice(&[
                "resource_profile_interval",
                "resource_profile_output_timeseries",
            ]);
        }
        report.with_active_mode(mode, active)
    }
}

/// Resolved `ld-clump` knobs shared by the report and the sidecar object.
///
/// `num_threads` is not a sidecar field. It is recorded only when the
/// boundary saw `--threads` or the Python `threads` keyword.
#[derive(Debug, Clone)]
pub struct LdClumpResolved {
    pub genetic_data_path: String,
    pub output_dir: String,
    pub gwas_results: Option<String>,
    pub assoc: Option<String>,
    pub parquet_results: Option<String>,
    pub parquet_variant_id_field: Option<String>,
    pub parquet_ref_field: Option<String>,
    pub parquet_alt_field: Option<String>,
    pub parquet_p_field: Option<String>,
    pub parquet_chrom_field: Option<String>,
    pub parquet_pos_field: Option<String>,
    pub parquet_effect_size_field: Option<String>,
    pub parquet_phenotype_field: Option<String>,
    pub parquet_sample_set_field: Option<String>,
    pub clump_id_field: String,
    pub clump_p_field: String,
    pub clump_chrom_field: Option<String>,
    pub clump_pos_field: Option<String>,
    pub assoc_sample_set: String,
    pub assoc_phenotype: String,
    pub clump_p1: f64,
    pub clump_p2: f64,
    pub clump_r2: f64,
    pub clump_kb: u32,
    pub clump_mode: ClumpMode,
    pub output_layout: ClumpOutputLayout,
    pub r2_bound_skip: R2BoundSkip,
    pub phenotype: Option<String>,
    pub phenotype_list: Option<String>,
    pub write_mode: String,
    pub include_samples: Option<String>,
    pub sample_set_config: Option<String>,
    pub sample_set: Vec<String>,
    pub target_chromosomes: Vec<String>,
}

impl LdClumpResolved {
    pub fn pvalue_source(&self) -> String {
        if let Some(path) = &self.gwas_results {
            format!("gwas:{path}")
        } else if let Some(path) = &self.assoc {
            format!("assoc:{path}")
        } else if let Some(path) = &self.parquet_results {
            format!("parquet:{path}")
        } else {
            "unknown".to_string()
        }
    }

    pub fn sample_set_files(&self) -> Vec<LdSampleSubsetProvenance> {
        let mut files = Vec::new();
        if let Some(path) = self.sample_set_config.clone() {
            files.push(LdSampleSubsetProvenance::path_only(path));
        }
        for spec in &self.sample_set {
            if let Some((_, path)) = spec.split_once('=') {
                let path = path.trim();
                if !path.is_empty() {
                    files.push(LdSampleSubsetProvenance::path_only(path));
                }
            }
        }
        files
    }

    pub fn parameters(&self, sample_subset: Option<LdSampleSubsetProvenance>) -> LdClumpParameters {
        LdClumpParameters {
            clump_p1: self.clump_p1,
            clump_p2: self.clump_p2,
            clump_r2: self.clump_r2,
            clump_kb: self.clump_kb,
            clump_mode: self.clump_mode,
            output_layout: self.output_layout,
            r2_bound_skip: self.r2_bound_skip,
            write_mode: self.write_mode.clone(),
            sample_subset,
            sample_set_files: self.sample_set_files(),
            target_chromosomes: self.target_chromosomes.clone(),
        }
    }

    pub fn inputs(&self) -> LdClumpInputs {
        LdClumpInputs {
            genetic_data_path: self.genetic_data_path.clone(),
            output_dir: self.output_dir.clone(),
            pvalue_source: self.pvalue_source(),
        }
    }

    pub fn parameter_report(
        &self,
        provenance: &LdProvenance,
        sample_subset: Option<&LdSampleSubsetProvenance>,
    ) -> Result<ParameterReport, ParameterReportError> {
        let mut builder = ParameterReportBuilder::new();
        let inputs = self.inputs();
        builder = push_renamed_input(
            builder,
            "genetic_data_path",
            &inputs.genetic_data_path,
            &["genetic_data"],
            provenance,
        )?;
        builder = push_renamed_input(
            builder,
            "output_dir",
            &inputs.output_dir,
            &["output"],
            provenance,
        )?;
        // The label is computed from whichever source flag the caller passed.
        let source_flags = ["gwas_results", "assoc", "parquet_results"];
        let source_parents: Vec<&str> = source_flags
            .iter()
            .copied()
            .filter(|name| provenance.occurred(name))
            .collect();
        if source_parents.is_empty() {
            builder = builder.defaulted(
                "pvalue_source",
                ParameterKind::Input,
                json!(inputs.pvalue_source),
            )?;
        } else {
            builder = builder.derived(
                "pvalue_source",
                ParameterKind::Input,
                json!(inputs.pvalue_source),
                source_parents,
            )?;
        }
        builder = push_parameter_object(
            builder,
            provenance,
            &self.parameters(sample_subset.cloned()),
        )?;
        let p = ParameterKind::Parameter;
        builder = push_optional(
            builder,
            "gwas_results",
            self.gwas_results.as_deref(),
            provenance,
        )?;
        builder = push_optional(builder, "assoc", self.assoc.as_deref(), provenance)?;
        builder = push_optional(
            builder,
            "parquet_results",
            self.parquet_results.as_deref(),
            provenance,
        )?;
        builder = push_optional(
            builder,
            "parquet_variant_id_field",
            self.parquet_variant_id_field.as_deref(),
            provenance,
        )?;
        builder = push_optional(
            builder,
            "parquet_ref_field",
            self.parquet_ref_field.as_deref(),
            provenance,
        )?;
        builder = push_optional(
            builder,
            "parquet_alt_field",
            self.parquet_alt_field.as_deref(),
            provenance,
        )?;
        builder = push_optional(
            builder,
            "parquet_p_field",
            self.parquet_p_field.as_deref(),
            provenance,
        )?;
        builder = push_optional(
            builder,
            "parquet_chrom_field",
            self.parquet_chrom_field.as_deref(),
            provenance,
        )?;
        builder = push_optional(
            builder,
            "parquet_pos_field",
            self.parquet_pos_field.as_deref(),
            provenance,
        )?;
        builder = push_optional(
            builder,
            "parquet_effect_size_field",
            self.parquet_effect_size_field.as_deref(),
            provenance,
        )?;
        builder = push_optional(
            builder,
            "parquet_phenotype_field",
            self.parquet_phenotype_field.as_deref(),
            provenance,
        )?;
        builder = push_optional(
            builder,
            "parquet_sample_set_field",
            self.parquet_sample_set_field.as_deref(),
            provenance,
        )?;
        builder = push(
            builder,
            "clump_id_field",
            p,
            json!(self.clump_id_field),
            provenance.occurred("clump_id_field"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "clump_p_field",
            p,
            json!(self.clump_p_field),
            provenance.occurred("clump_p_field"),
            provenance.source,
        )?;
        builder = push_optional(
            builder,
            "clump_chrom_field",
            self.clump_chrom_field.as_deref(),
            provenance,
        )?;
        builder = push_optional(
            builder,
            "clump_pos_field",
            self.clump_pos_field.as_deref(),
            provenance,
        )?;
        builder = push(
            builder,
            "assoc_sample_set",
            p,
            json!(self.assoc_sample_set),
            provenance.occurred("assoc_sample_set"),
            provenance.source,
        )?;
        builder = push(
            builder,
            "assoc_phenotype",
            p,
            json!(self.assoc_phenotype),
            provenance.occurred("assoc_phenotype"),
            provenance.source,
        )?;
        builder = push_optional(builder, "phenotype", self.phenotype.as_deref(), provenance)?;
        builder = push_optional(
            builder,
            "phenotype_list",
            self.phenotype_list.as_deref(),
            provenance,
        )?;
        if provenance.threads_explicit {
            builder = builder.explicit(
                "num_threads",
                p,
                json!(provenance.num_threads),
                provenance.source,
            )?;
        }
        builder = push_sample_set_flags(
            builder,
            self.sample_set_config.as_deref(),
            &self.sample_set,
            provenance,
        )?;
        let report = builder.build()?;
        let mode = if self.gwas_results.is_some() {
            "ld-clump (gwas-results)"
        } else if self.assoc.is_some() {
            "ld-clump (assoc)"
        } else if self.parquet_results.is_some() {
            "ld-clump (parquet-results)"
        } else {
            "ld-clump"
        };
        let mut active = vec![
            "genetic_data_path",
            "output_dir",
            "pvalue_source",
            "clump_p1",
            "clump_p2",
            "clump_r2",
            "clump_kb",
            "clump_mode",
            "output_layout",
            "r2_bound_skip",
            "write_mode",
            "sample_subset",
            "sample_set_files",
            "target_chromosomes",
            "phenotype",
            "phenotype_list",
            "sample_set_config",
            "sample_set",
        ];
        if provenance.threads_explicit {
            active.push("num_threads");
        }
        if self.gwas_results.is_some() {
            active.push("gwas_results");
        } else if self.assoc.is_some() {
            active.extend_from_slice(&[
                "assoc",
                "clump_id_field",
                "clump_p_field",
                "clump_chrom_field",
                "clump_pos_field",
                "assoc_sample_set",
                "assoc_phenotype",
            ]);
        } else if self.parquet_results.is_some() {
            active.extend_from_slice(&[
                "parquet_results",
                "parquet_variant_id_field",
                "parquet_ref_field",
                "parquet_alt_field",
                "parquet_p_field",
                "parquet_chrom_field",
                "parquet_pos_field",
                "parquet_effect_size_field",
                "parquet_phenotype_field",
                "parquet_sample_set_field",
                "assoc_sample_set",
                "assoc_phenotype",
            ]);
        }
        report.with_active_mode(mode, active)
    }
}

fn push_inputs<I: serde::Serialize>(
    mut builder: ParameterReportBuilder,
    provenance: &LdProvenance,
    inputs: &I,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let value = serde_json::to_value(inputs).expect("inputs serialize");
    let object = value.as_object().expect("inputs object");
    for (name, value) in object {
        let parents = input_parents(name);
        builder = push_renamed(
            builder,
            name,
            ParameterKind::Input,
            value.clone(),
            parents,
            provenance,
        )?;
    }
    Ok(builder)
}

fn push_parameter_object<P: serde::Serialize>(
    mut builder: ParameterReportBuilder,
    provenance: &LdProvenance,
    parameters: &P,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let value = serde_json::to_value(parameters).expect("parameters serialize");
    let object = value.as_object().expect("parameters object");
    for (name, value) in object {
        if name == "window_r2" && parameters_all_by_all(object) {
            continue;
        }
        let parents = parameter_parents(name);
        if name == "variant_qc" {
            builder = push_variant_qc(builder, value, provenance)?;
            continue;
        }
        builder = push_renamed(
            builder,
            name,
            ParameterKind::Parameter,
            value.clone(),
            parents,
            provenance,
        )?;
    }
    // `skip_serializing_if` drops an absent sample subset and an empty
    // sample-set file list. The report still records them so an omitted flag
    // and an explicit empty pass differ, and the clap fields have a target.
    if !object.contains_key("sample_subset") {
        builder = push_renamed(
            builder,
            "sample_subset",
            ParameterKind::Parameter,
            Value::Null,
            parameter_parents("sample_subset"),
            provenance,
        )?;
    }
    if !object.contains_key("sample_set_files") {
        builder = push_renamed(
            builder,
            "sample_set_files",
            ParameterKind::Parameter,
            json!([]),
            parameter_parents("sample_set_files"),
            provenance,
        )?;
    }
    Ok(builder)
}

/// The raw sample-set flags, as report entries.
///
/// `sample_set_files` is derived from them, and a derived entry must name
/// parents that are themselves in the report.
fn push_sample_set_flags(
    builder: ParameterReportBuilder,
    sample_set_config: Option<&str>,
    sample_set: &[String],
    provenance: &LdProvenance,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let builder = push_optional(builder, "sample_set_config", sample_set_config, provenance)?;
    push(
        builder,
        "sample_set",
        ParameterKind::Parameter,
        json!(sample_set),
        provenance.occurred("sample_set"),
        provenance.source,
    )
}

fn parameters_all_by_all(object: &serde_json::Map<String, Value>) -> bool {
    object.get("all_by_all").and_then(Value::as_bool) == Some(true)
}

fn push_variant_qc(
    mut builder: ParameterReportBuilder,
    value: &Value,
    provenance: &LdProvenance,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let object = value.as_object().cloned().unwrap_or_default();
    for (name, parents) in [
        ("min_mac", &["min_mac"][..]),
        ("max_mac", &["max_mac"][..]),
        ("min_maf", &["min_maf"][..]),
        ("max_maf", &["max_maf"][..]),
        ("max_missing", &["max_missing"][..]),
        ("variant_list_path", &["variant_list"][..]),
    ] {
        let field = object.get(name).cloned().unwrap_or(Value::Null);
        builder = push_renamed(
            builder,
            name,
            ParameterKind::Parameter,
            field,
            parents,
            provenance,
        )?;
    }
    Ok(builder)
}

pub fn input_parents(name: &str) -> &'static [&'static str] {
    match name {
        "genetic_data_path" => &["genetic_data"],
        "output_path" | "output_dir" => &["output"],
        "partitioned" => &["partition_shard_rows"],
        _ => &[],
    }
}

pub fn parameter_parents(name: &str) -> &'static [&'static str] {
    match name {
        "r2_threshold" | "window_r2" | "clump_r2" => &["r2"],
        "pack_mode" => &["ld_pack_mode"],
        "sample_subset" => &["include_samples"],
        "sample_set_files" => &["sample_set_config", "sample_set"],
        "num_threads" => &["threads"],
        "min_mac" => &["min_mac"],
        "max_mac" => &["max_mac"],
        "min_maf" => &["min_maf"],
        "max_maf" => &["max_maf"],
        "max_missing" => &["max_missing"],
        "variant_list_path" => &["variant_list"],
        _ => &[],
    }
}

fn push_renamed_input(
    builder: ParameterReportBuilder,
    name: &str,
    value: &str,
    parents: &[&str],
    provenance: &LdProvenance,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    push_renamed(
        builder,
        name,
        ParameterKind::Input,
        json!(value),
        parents,
        provenance,
    )
}

fn push_renamed(
    builder: ParameterReportBuilder,
    name: &str,
    kind: ParameterKind,
    value: Value,
    parents: &[&str],
    provenance: &LdProvenance,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    if name == "num_threads" {
        return if provenance.threads_explicit {
            builder.explicit(name, kind, value, provenance.source)
        } else {
            builder.defaulted(name, kind, value)
        };
    }
    let occurred: Vec<&str> = parents
        .iter()
        .copied()
        .filter(|parent| provenance.occurred(parent))
        .collect();
    if parents.is_empty() {
        return push(
            builder,
            name,
            kind,
            value,
            provenance.occurred(name),
            provenance.source,
        );
    }
    if occurred.is_empty() {
        return builder.defaulted(name, kind, value);
    }
    // A true rename stores the same operator value under the sidecar name
    // (`r2` -> `r2_threshold`). A computed
    // flag is derived even when it has one parent (`partitioned` from
    // `partition_shard_rows`).
    if name == "partitioned" {
        builder.derived(name, kind, value, occurred)
    } else if parents.len() == 1 {
        builder.explicit(name, kind, value, provenance.source)
    } else {
        builder.derived(name, kind, value, occurred)
    }
}

fn push_optional(
    builder: ParameterReportBuilder,
    name: &str,
    value: Option<&str>,
    provenance: &LdProvenance,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let json_value = match value {
        Some(value) if !value.is_empty() => json!(value),
        _ => Value::Null,
    };
    let occurred = provenance.occurred(name);
    // An omitted optional is null/default. A caller who passed the flag,
    // including an empty value that resolves to absent, is explicit.
    push(
        builder,
        name,
        ParameterKind::Parameter,
        json_value,
        occurred,
        provenance.source,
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

    fn report_entry<'a>(
        report: &'a ParameterReport,
        name: &str,
    ) -> &'a empiroar_runtime::parameter_report::ParameterEntry {
        report
            .entries()
            .iter()
            .find(|entry| entry.name() == name)
            .unwrap_or_else(|| panic!("missing {name}"))
    }

    fn ld_resolved() -> LdReportResolved {
        LdReportResolved {
            genetic_data_path: "g.roar".into(),
            output_path: "pairs.parquet".into(),
            partitioned: false,
            window_kb: 1000,
            window_variants: 1000,
            window_r2: Some(0.2),
            all_by_all: false,
            window_dprime: None,
            window_dprime_minor: None,
            window_dprime_signed: None,
            metrics: LdMetrics::R2,
            dense_fast_path: DenseFastPath::Auto,
            pack_mode: PackMode::All,
            r2_bound_skip: R2BoundSkip::Exact,
            inter_chrom: false,
            partition_shard_rows: 0,
            write_mode: "error-if-exists".into(),
            variant_qc: SampleSetVariantQcConfig::default(),
            include_samples: None,
            target_chromosomes: Vec::new(),
            decode_width: 0,
            prefetch_depth: 0,
            wave_blocks: 0,
            index_variant: Vec::new(),
            index_variant_list: None,
            index_region: None,
            variant_set: Vec::new(),
            variant_set_list: None,
            extended_metrics: false,
            icld_mem_budget_mib: None,
            report_progress: false,
            progress_interval_secs: 10,
        }
    }

    fn prune_resolved() -> LdPruneResolved {
        LdPruneResolved {
            genetic_data_path: "g.roar".into(),
            output_dir: "out".into(),
            r2_threshold: 0.1,
            window_kb: 10_000,
            window_variants: 1024,
            prune_mode: PruneMode::Parallel,
            prune_batch_size: 0,
            prune_prefetch_depth: 0,
            prune_decode_width: 0,
            prune_tile_blocks: 0,
            prune_tile_halo_blocks: 0,
            prune_wave_blocks: 0,
            debug_decisions: None,
            dense_fast_path: DenseFastPath::Auto,
            pack_mode: PackMode::All,
            r2_bound_skip: R2BoundSkip::Exact,
            write_mode: "error-if-exists".into(),
            variant_qc: SampleSetVariantQcConfig::default(),
            variant_list: None,
            include_samples: None,
            sample_set_config: None,
            sample_set: Vec::new(),
            target_chromosomes: Vec::new(),
            resource_profile: false,
            resource_profile_interval: 10.0,
            resource_profile_output_timeseries: None,
        }
    }

    #[test]
    fn sample_set_flags_are_report_entries_so_sample_set_files_can_derive_from_them() {
        let mut explicit = BTreeSet::new();
        explicit.insert("sample_set".to_string());
        explicit.insert("sample_set_config".to_string());
        let provenance = LdProvenance::from_boundary(explicit, ParameterSource::Cli, false, 1);

        let mut prune = prune_resolved();
        prune.sample_set = vec!["afr=afr.txt".into(), "eur=eur.txt".into()];
        prune.sample_set_config = Some("sets.jsonl".into());
        let mut clump = clump_resolved();
        clump.sample_set = prune.sample_set.clone();
        clump.sample_set_config = prune.sample_set_config.clone();

        for report in [
            prune
                .parameter_report(&provenance, None)
                .expect("ld-prune with --sample-set builds a report"),
            clump
                .parameter_report(&provenance, None)
                .expect("ld-clump with --sample-set builds a report"),
        ] {
            let files = report_entry(&report, "sample_set_files");
            assert_eq!(files.origin(), ParameterOrigin::Derived);
            assert_eq!(
                files.derived_from(),
                &["sample_set_config".to_string(), "sample_set".to_string()]
            );
            let flags = report_entry(&report, "sample_set");
            assert_eq!(flags.origin(), ParameterOrigin::Explicit);
            assert_eq!(flags.value(), &json!(["afr=afr.txt", "eur=eur.txt"]));
            assert_eq!(
                report_entry(&report, "sample_set_config").value(),
                &json!("sets.jsonl")
            );
        }
    }

    fn clump_resolved() -> LdClumpResolved {
        LdClumpResolved {
            genetic_data_path: "g.roar".into(),
            output_dir: "out".into(),
            gwas_results: Some("gwas.parquet".into()),
            assoc: None,
            parquet_results: None,
            parquet_variant_id_field: None,
            parquet_ref_field: None,
            parquet_alt_field: None,
            parquet_p_field: None,
            parquet_chrom_field: None,
            parquet_pos_field: None,
            parquet_effect_size_field: None,
            parquet_phenotype_field: None,
            parquet_sample_set_field: None,
            clump_id_field: "SNP".into(),
            clump_p_field: "P".into(),
            clump_chrom_field: None,
            clump_pos_field: None,
            assoc_sample_set: "all_samples".into(),
            assoc_phenotype: "phenotype".into(),
            clump_p1: 1e-4,
            clump_p2: 1e-2,
            clump_r2: 0.5,
            clump_kb: 250,
            clump_mode: ClumpMode::Greedy,
            output_layout: ClumpOutputLayout::Flat,
            r2_bound_skip: R2BoundSkip::Exact,
            phenotype: None,
            phenotype_list: None,
            write_mode: "error-if-exists".into(),
            include_samples: None,
            sample_set_config: None,
            sample_set: Vec::new(),
            target_chromosomes: Vec::new(),
        }
    }

    fn assert_default(report: &ParameterReport) {
        for entry in report.entries() {
            assert_ne!(
                entry.origin(),
                ParameterOrigin::Explicit,
                "{} must not be explicit without an occurrence",
                entry.name()
            );
        }
    }

    #[test]
    fn empty_occurrence_set_is_default_or_derived() {
        let provenance = LdProvenance::unspecified(1);
        let ld = ld_resolved()
            .parameter_report(&provenance, None)
            .expect("ld report");
        let prune = prune_resolved()
            .parameter_report(&provenance, None)
            .expect("prune report");
        let clump = clump_resolved()
            .parameter_report(&provenance, None)
            .expect("clump report");
        assert_default(&ld);
        assert_default(&prune);
        assert_default(&clump);
        let computed = report_entry(&ld, "partitioned");
        assert_eq!(computed.origin(), ParameterOrigin::Default);
        assert!(computed.derived_from().is_empty());
        let skip = report_entry(&ld, "r2_bound_skip");
        assert_eq!(skip.origin(), ParameterOrigin::Default);
        assert_eq!(skip.value(), &json!("exact"));
        assert_eq!(
            report_entry(&ld, "window_r2").origin(),
            ParameterOrigin::Default
        );
        assert!(clump
            .entries()
            .iter()
            .all(|entry| entry.name() != "num_threads"));
    }

    #[test]
    fn flag_at_its_default_value_stays_explicit() {
        let mut explicit = BTreeSet::new();
        explicit.insert("window_kb".to_string());
        let provenance = LdProvenance::from_boundary(explicit, ParameterSource::Cli, false, 1);
        let report = ld_resolved()
            .parameter_report(&provenance, None)
            .expect("report");
        let window = report_entry(&report, "window_kb");
        assert_eq!(window.origin(), ParameterOrigin::Explicit);
        assert_eq!(window.source(), Some(ParameterSource::Cli));
        assert_eq!(window.value(), &json!(1000));
        assert_eq!(
            report_entry(&report, "window_variants").origin(),
            ParameterOrigin::Default
        );
    }

    fn provenance_with(flags: &[&str]) -> LdProvenance {
        let explicit = flags.iter().map(|flag| flag.to_string()).collect();
        LdProvenance::from_boundary(explicit, ParameterSource::Cli, false, 1)
    }

    fn assert_skip_mode_explicit(report: &ParameterReport, mode: &str) {
        let skip = report_entry(report, "r2_bound_skip");
        assert_eq!(skip.origin(), ParameterOrigin::Explicit);
        assert_eq!(skip.source(), Some(ParameterSource::Cli));
        assert_eq!(skip.value(), &json!(mode));
        assert!(skip.derived_from().is_empty());
    }

    /// The old disable flag named a parent with no report entry,
    /// so every command failed graph validation at startup. The mode flag is
    /// now a plain parameter under its own name.
    #[test]
    fn r2_bound_skip_is_explicit_for_every_ld_command() {
        let provenance = provenance_with(&["r2_bound_skip"]);
        for mode in [R2BoundSkip::Off, R2BoundSkip::Fast] {
            let mut ld = ld_resolved();
            ld.r2_bound_skip = mode;
            let report = ld.parameter_report(&provenance, None).expect("ld report");
            assert_skip_mode_explicit(&report, mode.as_str());

            let mut prune = prune_resolved();
            prune.r2_bound_skip = mode;
            let report = prune
                .parameter_report(&provenance, None)
                .expect("prune report");
            assert_skip_mode_explicit(&report, mode.as_str());

            let mut clump = clump_resolved();
            clump.r2_bound_skip = mode;
            let report = clump
                .parameter_report(&provenance, None)
                .expect("clump report");
            assert_skip_mode_explicit(&report, mode.as_str());
        }
    }

    /// The parameter records the operator's request; the run summary records
    /// the mode the scan applied (`off` once `D'` is emitted).
    #[test]
    fn r2_bound_skip_records_the_requested_mode_alongside_metrics() {
        let mut ld = ld_resolved();
        ld.metrics = LdMetrics::R2Dprime;
        ld.r2_bound_skip = R2BoundSkip::Fast;
        let report = ld
            .parameter_report(&provenance_with(&["r2_bound_skip", "metrics"]), None)
            .expect("ld report");
        assert_skip_mode_explicit(&report, "fast");
        assert_eq!(
            report_entry(&report, "metrics").origin(),
            ParameterOrigin::Explicit
        );
    }

    #[test]
    fn partition_shard_rows_derives_partitioned() {
        let mut resolved = ld_resolved();
        resolved.partition_shard_rows = 1000;
        resolved.partitioned = true;
        let mut explicit = BTreeSet::new();
        explicit.insert("partition_shard_rows".to_string());
        let provenance = LdProvenance::from_boundary(explicit, ParameterSource::Cli, false, 1);
        let report = resolved
            .parameter_report(&provenance, None)
            .expect("report");
        let partitioned = report_entry(&report, "partitioned");
        assert_eq!(partitioned.origin(), ParameterOrigin::Derived);
        assert_eq!(partitioned.value(), &json!(true));
        assert_eq!(
            partitioned.derived_from(),
            &["partition_shard_rows".to_string()]
        );
    }

    #[test]
    fn all_by_all_derives_window_r2_from_the_flag() {
        let mut resolved = ld_resolved();
        resolved.all_by_all = true;
        resolved.window_r2 = Some(0.0);
        let mut explicit = BTreeSet::new();
        explicit.insert("all_by_all".to_string());
        let provenance = LdProvenance::from_boundary(explicit, ParameterSource::Cli, false, 1);
        let report = resolved
            .parameter_report(&provenance, None)
            .expect("report");
        let gate = report_entry(&report, "window_r2");
        assert_eq!(gate.origin(), ParameterOrigin::Derived);
        assert_eq!(gate.derived_from(), &["all_by_all".to_string()]);
        assert_eq!(gate.value(), &json!(0.0));
        assert_eq!(
            report_entry(&report, "all_by_all").origin(),
            ParameterOrigin::Explicit
        );
    }

    #[test]
    fn omitted_optional_input_is_null_default_and_an_empty_pass_is_explicit() {
        let provenance = LdProvenance::unspecified(1);
        let report = ld_resolved()
            .parameter_report(&provenance, None)
            .expect("report");
        let include = report_entry(&report, "sample_subset");
        assert_eq!(include.origin(), ParameterOrigin::Default);
        assert_eq!(include.value(), &Value::Null);

        let mut explicit = BTreeSet::new();
        explicit.insert("include_samples".to_string());
        let provenance = LdProvenance::from_boundary(explicit, ParameterSource::Cli, false, 1);
        let report = ld_resolved()
            .parameter_report(&provenance, None)
            .expect("report");
        let include = report_entry(&report, "sample_subset");
        assert_eq!(include.origin(), ParameterOrigin::Explicit);
        assert_eq!(include.value(), &Value::Null);
        assert_eq!(include.source(), Some(ParameterSource::Cli));
    }

    #[test]
    fn threads_explicit_is_independent_of_the_occurrence_set() {
        let provenance =
            LdProvenance::from_boundary(BTreeSet::new(), ParameterSource::Cli, true, 4);
        let report = ld_resolved()
            .parameter_report(&provenance, None)
            .expect("report");
        let threads = report_entry(&report, "num_threads");
        assert_eq!(threads.origin(), ParameterOrigin::Explicit);
        assert_eq!(threads.source(), Some(ParameterSource::Cli));
        assert_eq!(threads.value(), &json!(4));
    }

    #[test]
    fn parameter_values_match_the_sidecar_objects() {
        let provenance = LdProvenance::unspecified(2);
        let resolved = ld_resolved();
        let report = resolved
            .parameter_report(&provenance, None)
            .expect("report");
        let parameters = serde_json::to_value(resolved.parameters(2, None)).expect("parameters");
        assert_sidecar_match(
            &report,
            &parameters,
            &serde_json::to_value(resolved.inputs()).unwrap(),
        );

        let prune = prune_resolved();
        let report = prune.parameter_report(&provenance, None).expect("report");
        assert_sidecar_match(
            &report,
            &serde_json::to_value(prune.parameters(2, None)).unwrap(),
            &serde_json::to_value(prune.inputs()).unwrap(),
        );

        let clump = clump_resolved();
        let report = clump.parameter_report(&provenance, None).expect("report");
        assert_sidecar_match(
            &report,
            &serde_json::to_value(clump.parameters(None)).unwrap(),
            &serde_json::to_value(clump.inputs()).unwrap(),
        );
    }

    fn assert_sidecar_match(report: &ParameterReport, parameters: &Value, inputs: &Value) {
        for (name, value) in parameters.as_object().expect("parameters") {
            if name == "variant_qc" {
                for (field, field_value) in value.as_object().expect("qc") {
                    assert_eq!(report_entry(report, field).value(), field_value, "{field}");
                }
                let present: BTreeSet<&str> = value
                    .as_object()
                    .unwrap()
                    .keys()
                    .map(String::as_str)
                    .collect();
                for field in [
                    "min_mac",
                    "max_mac",
                    "min_maf",
                    "max_maf",
                    "max_missing",
                    "variant_list_path",
                ] {
                    if !present.contains(field) {
                        assert_eq!(report_entry(report, field).value(), &Value::Null, "{field}");
                    }
                }
                continue;
            }
            assert_eq!(
                report_entry(report, name).kind(),
                ParameterKind::Parameter,
                "{name}"
            );
            if name == "sample_subset" && value.is_null() {
                continue;
            }
            assert_eq!(report_entry(report, name).value(), value, "{name}");
        }
        for (name, value) in inputs.as_object().expect("inputs") {
            assert_eq!(
                report_entry(report, name).kind(),
                ParameterKind::Input,
                "{name}"
            );
            assert_eq!(report_entry(report, name).value(), value, "{name}");
        }
    }

    /// Every clap field on the three LD args structs has a report entry,
    /// except the allowlist. A report name that is not a clap field and not
    /// a documented rename fails. The ids are the generated argv manifest
    /// (`LdArgs`, `LdPruneArgs`, `LdClumpArgs`), copied here so this crate
    /// does not depend on the facade. `num_threads` is in the `ld` and
    /// `ld-prune` sidecar objects. `ld-clump` has no sidecar thread field, so
    /// an empty occurrence set omits it; a passed `--threads` still records
    /// it, and that absence is allowlisted in the test.
    #[test]
    fn report_names_cover_clap_fields_and_sidecar_keys() {
        let provenance = LdProvenance::unspecified(2);
        let ld = ld_resolved()
            .parameter_report(&provenance, None)
            .expect("ld");
        let prune = prune_resolved()
            .parameter_report(&provenance, None)
            .expect("prune");
        let clump = clump_resolved()
            .parameter_report(&provenance, None)
            .expect("clump");
        assert_clap_coverage("ld", LD_CLAP_IDS, &ld);
        assert_clap_coverage("ld-prune", LD_PRUNE_CLAP_IDS, &prune);
        assert_clap_coverage("ld-clump", LD_CLUMP_CLAP_IDS, &clump);
        assert_report_names_are_known(LD_CLAP_IDS, &ld);
        assert_report_names_are_known(LD_PRUNE_CLAP_IDS, &prune);
        assert_report_names_are_known(LD_CLUMP_CLAP_IDS, &clump);
        assert!(ld
            .entries()
            .iter()
            .any(|entry| entry.name() == "num_threads"));
        assert!(prune
            .entries()
            .iter()
            .any(|entry| entry.name() == "num_threads"));
        assert!(clump
            .entries()
            .iter()
            .all(|entry| entry.name() != "num_threads"));
    }

    fn assert_clap_coverage(tool: &str, ids: &[&str], report: &ParameterReport) {
        let names: std::collections::BTreeSet<&str> =
            report.entries().iter().map(|entry| entry.name()).collect();
        let allow: std::collections::BTreeSet<&str> = REPORT_ALLOWLIST.iter().copied().collect();
        for id in ids {
            if allow.contains(id) || names.contains(id) {
                continue;
            }
            let renamed = names.iter().copied().any(|name| {
                parameter_parents(name).contains(id) || input_parents(name).contains(id)
            });
            assert!(
                renamed,
                "{tool} clap field {id} has no report entry; names={names:?}"
            );
        }
    }

    fn assert_report_names_are_known(ids: &[&str], report: &ParameterReport) {
        let clap: std::collections::BTreeSet<&str> = ids.iter().copied().collect();
        let renames: std::collections::BTreeSet<&str> =
            DOCUMENTED_RENAMES.iter().copied().collect();
        for entry in report.entries() {
            let name = entry.name();
            assert!(
                clap.contains(name) || renames.contains(name),
                "report name {name} is not a clap field or a documented rename"
            );
        }
    }

    #[test]
    fn pvalue_source_is_derived_from_the_source_flag() {
        let mut explicit = BTreeSet::new();
        explicit.insert("gwas_results".to_string());
        let provenance = LdProvenance::from_boundary(explicit, ParameterSource::Python, false, 1);
        let report = clump_resolved()
            .parameter_report(&provenance, None)
            .expect("report");
        let source = report_entry(&report, "pvalue_source");
        assert_eq!(source.origin(), ParameterOrigin::Derived);
        assert_eq!(source.derived_from(), &["gwas_results".to_string()]);
        assert_eq!(source.value(), &json!("gwas:gwas.parquet"));
    }

    fn inactive_names(report: &ParameterReport) -> Vec<&str> {
        report
            .inactive_explicit_entries()
            .iter()
            .map(|entry| entry.name())
            .collect()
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
    fn ld_mode_matrix_pins_the_inert_entries() {
        let provenance = LdProvenance::unspecified(1);
        // `sample_set_files` and `variant_list_path` are shared report entries
        // window LD never reads, so they are inert in every mode.
        let unused = ["sample_set_files", "variant_list_path"];
        let sorted = |names: &[&'static str]| {
            let mut names: Vec<&str> = names.iter().chain(unused.iter()).copied().collect();
            names.sort_unstable();
            names
        };
        let window = sorted(&["icld_mem_budget_mib", "progress_interval_secs"]);
        let mut index = ld_resolved();
        index.index_variant = vec!["chr1:100:A:G".into()];
        let mut set = ld_resolved();
        set.variant_set = vec!["chr1:100:A:G".into()];
        let mut all = ld_resolved();
        all.all_by_all = true;
        let mut inter = ld_resolved();
        inter.inter_chrom = true;
        let mut inter_progress = inter.clone();
        inter_progress.report_progress = true;
        for (resolved, label, expected) in [
            (ld_resolved(), "window ld", window.clone()),
            (index, "window ld (index-variant)", window.clone()),
            (set, "window ld (variant-set)", window.clone()),
            (all, "window ld (all-by-all)", window),
            (
                inter,
                "inter-chromosomal ld",
                sorted(&[
                    "index_region",
                    "progress_interval_secs",
                    "window_kb",
                    "window_variants",
                ]),
            ),
            (
                inter_progress,
                "inter-chromosomal ld",
                sorted(&["index_region", "window_kb", "window_variants"]),
            ),
        ] {
            let report = resolved
                .parameter_report(&provenance, None)
                .expect("report");
            assert_eq!(report.mode(), Some(label));
            assert_eq!(inert(&report), expected, "{label}");
        }
    }

    #[test]
    fn ld_prune_mode_matrix_pins_the_inert_entries() {
        let provenance = LdProvenance::unspecified(1);
        let tiles = [
            "prune_tile_blocks",
            "prune_tile_halo_blocks",
            "prune_wave_blocks",
        ];
        let profile = [
            "resource_profile_interval",
            "resource_profile_output_timeseries",
        ];
        for mode in [
            PruneMode::Parallel,
            PruneMode::Greedy,
            PruneMode::ApproxMis,
            PruneMode::ParallelTiling,
        ] {
            for resource_profile in [false, true] {
                let mut resolved = prune_resolved();
                resolved.prune_mode = mode;
                resolved.resource_profile = resource_profile;
                let report = resolved
                    .parameter_report(&provenance, None)
                    .expect("report");
                let mut expected: Vec<&str> = Vec::new();
                if mode != PruneMode::ParallelTiling {
                    expected.extend(tiles);
                }
                if !resource_profile {
                    expected.extend(profile);
                }
                expected.sort_unstable();
                assert_eq!(
                    inert(&report),
                    expected,
                    "mode={mode:?} resource_profile={resource_profile}"
                );
            }
        }
    }

    #[test]
    fn ld_clump_mode_matrix_pins_the_inert_entries() {
        let provenance = LdProvenance::unspecified(1);
        let text = [
            "clump_chrom_field",
            "clump_id_field",
            "clump_p_field",
            "clump_pos_field",
        ];
        let parquet = [
            "parquet_alt_field",
            "parquet_chrom_field",
            "parquet_effect_size_field",
            "parquet_p_field",
            "parquet_phenotype_field",
            "parquet_pos_field",
            "parquet_ref_field",
            "parquet_sample_set_field",
            "parquet_variant_id_field",
        ];
        let source_scope = ["assoc_phenotype", "assoc_sample_set"];

        let gwas = clump_resolved();
        let mut assoc = clump_resolved();
        assoc.gwas_results = None;
        assoc.assoc = Some("assoc.txt".into());
        let mut parquet_results = clump_resolved();
        parquet_results.gwas_results = None;
        parquet_results.parquet_results = Some("results.parquet".into());

        let sorted = |groups: &[&[&'static str]]| {
            let mut names: Vec<&str> = groups.iter().flat_map(|g| g.iter().copied()).collect();
            names.sort_unstable();
            names
        };
        let gwas_inert = sorted(&[
            &["assoc", "parquet_results"],
            &text,
            &parquet,
            &source_scope,
        ]);
        let assoc_inert = sorted(&[&["gwas_results", "parquet_results"], &parquet]);
        let parquet_inert = sorted(&[&["assoc", "gwas_results"], &text]);

        for (resolved, label, expected) in [
            (gwas, "ld-clump (gwas-results)", gwas_inert),
            (assoc, "ld-clump (assoc)", assoc_inert),
            (parquet_results, "ld-clump (parquet-results)", parquet_inert),
        ] {
            let report = resolved
                .parameter_report(&provenance, None)
                .expect("report");
            assert_eq!(report.mode(), Some(label));
            assert_eq!(inert(&report), expected, "{label}");
        }
    }

    #[test]
    fn window_ld_mode_keeps_window_knobs_and_hides_the_icld_budget() {
        let provenance = provenance_with(&["window_kb", "icld_mem_budget_mib"]);
        let report = ld_resolved()
            .parameter_report(&provenance, None)
            .expect("report");
        assert_eq!(report.mode(), Some("window ld"));
        assert!(report.is_active("window_kb"));
        assert!(!report.is_active("icld_mem_budget_mib"));
        assert!(!report.is_active("progress_interval_secs"));
        assert_eq!(inactive_names(&report), vec!["icld_mem_budget_mib"]);
    }

    #[test]
    fn inter_chrom_mode_flags_an_explicit_window_as_inactive() {
        let mut ld = ld_resolved();
        ld.inter_chrom = true;
        ld.report_progress = true;
        let provenance = provenance_with(&["inter_chrom", "window_kb"]);
        let report = ld.parameter_report(&provenance, None).expect("report");
        assert_eq!(report.mode(), Some("inter-chromosomal ld"));
        assert!(report.is_active("icld_mem_budget_mib"));
        assert!(report.is_active("progress_interval_secs"));
        assert!(!report.is_active("window_variants"));
        assert_eq!(inactive_names(&report), vec!["window_kb"]);
    }

    #[test]
    fn window_ld_mode_label_follows_the_variant_selection() {
        let provenance = LdProvenance::unspecified(1);
        let mut index = ld_resolved();
        index.index_variant = vec!["chr1:100:A:G".into()];
        let mut set = ld_resolved();
        set.variant_set = vec!["chr1:100:A:G".into()];
        let mut all = ld_resolved();
        all.all_by_all = true;
        for (resolved, expected) in [
            (index, "window ld (index-variant)"),
            (set, "window ld (variant-set)"),
            (all, "window ld (all-by-all)"),
        ] {
            let report = resolved
                .parameter_report(&provenance, None)
                .expect("report");
            assert_eq!(report.mode(), Some(expected));
        }
    }

    #[test]
    fn prune_tile_flags_are_active_only_for_parallel_tiling() {
        let provenance = provenance_with(&["prune_tile_blocks"]);
        let report = prune_resolved()
            .parameter_report(&provenance, None)
            .expect("report");
        assert_eq!(report.mode(), Some("ld-prune (parallel)"));
        assert_eq!(inactive_names(&report), vec!["prune_tile_blocks"]);

        let mut tiling = prune_resolved();
        tiling.prune_mode = PruneMode::ParallelTiling;
        tiling.resource_profile = true;
        let report = tiling.parameter_report(&provenance, None).expect("report");
        assert_eq!(report.mode(), Some("ld-prune (parallel-tiling)"));
        for name in [
            "prune_tile_blocks",
            "prune_tile_halo_blocks",
            "prune_wave_blocks",
            "resource_profile_interval",
        ] {
            assert!(report.is_active(name), "{name}");
        }
        assert!(inactive_names(&report).is_empty());
    }

    #[test]
    fn clump_activates_only_the_fields_of_its_pvalue_source() {
        let provenance = provenance_with(&["gwas_results", "clump_p_field"]);
        let report = clump_resolved()
            .parameter_report(&provenance, None)
            .expect("report");
        assert_eq!(report.mode(), Some("ld-clump (gwas-results)"));
        assert!(report.is_active("gwas_results"));
        assert!(!report.is_active("assoc_sample_set"));
        assert!(!report.is_active("num_threads"));
        assert_eq!(inactive_names(&report), vec!["clump_p_field"]);

        let mut assoc = clump_resolved();
        assoc.gwas_results = None;
        assoc.assoc = Some("assoc.txt".into());
        let provenance = LdProvenance::from_boundary(
            ["assoc".to_string(), "clump_p_field".to_string()].into(),
            ParameterSource::Cli,
            true,
            4,
        );
        let report = assoc.parameter_report(&provenance, None).expect("report");
        assert_eq!(report.mode(), Some("ld-clump (assoc)"));
        for name in ["assoc", "clump_p_field", "assoc_sample_set", "num_threads"] {
            assert!(report.is_active(name), "{name}");
        }
        assert!(!report.is_active("parquet_p_field"));
        assert!(inactive_names(&report).is_empty());
    }
}
