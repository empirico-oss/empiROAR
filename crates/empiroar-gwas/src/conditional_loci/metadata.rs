//! Run-level metadata payload for the stepwise-conditional loci mode.
//!
//! One JSONL envelope lands at
//! `{run_root}/metadata/conditional_loci_run__{run_id}.jsonl`, where `run_root`
//! is the resolved artifact directory under the output path. A failed run
//! records the parameters with an empty locus catalog; a successful one adds
//! the catalog and the dataset roots.

use serde::{Deserialize, Serialize};

use empiroar_runtime::run_metadata::RunKind;

use crate::conditional_loci::runner::ConditionalLociConfig;

pub const CONDITIONAL_LOCI_RUN: RunKind =
    RunKind::new("gwas_conditional_loci", "conditional_loci_run");

/// One discovered locus and the outcome of conditioning within it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocusMetadata {
    pub locus_id: String,
    pub chrom: String,
    pub start: u32,
    pub end: u32,
    pub lead_variant: String,
    pub lead_p_value: f64,
    /// Number of genome-wide significant variants absorbed into the locus.
    pub n_significant: usize,
    /// Conditioned round count for this locus. On `stop_reason = p_stop_threshold`
    /// the per-round dataset also has `condition_num == n_rounds_run`. See
    /// [`crate::conditional`].
    pub n_rounds_run: usize,
    /// Lead variants selected across rounds, in selection order. These are the
    /// independent signals resolved within the locus.
    pub selected_leads: Vec<String>,
    /// Why the stepwise loop stopped for this locus: `p_stop_threshold` (best
    /// remaining eligible signal failed to clear the threshold), `max_rounds`
    /// (exhausted the round budget), `no_results`, or `no_eligible_lead`. See
    /// [`crate::conditional::StopReason`].
    pub stop_reason: String,
    /// Lowest eligible p-value remaining in the final (stopping) round. Present
    /// only when `stop_reason` is `p_stop_threshold`, where it is the best
    /// remaining eligible signal that did not clear the stop threshold; `null`
    /// when the loop stopped by exhausting `max_rounds` (residual signal below
    /// threshold may remain but was not probed) or found no eligible signal.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub residual_min_p_value: Option<f64>,
    /// Wall-clock seconds spent conditioning this locus.
    pub processing_seconds: f64,
    /// Span (bp) of the fixed `+/- buffer_bp` floor window of the seed lead,
    /// before any adaptive growth or overlap merge.
    pub floor_span_bp: u32,
    /// Span (bp) of the seed window after adaptive growth but before overlap
    /// merge. Equals `floor_span_bp` for the fixed-merge strategy.
    pub grown_span_bp: u32,
    /// Adaptive boundary-extension steps taken to grow this locus's seed window
    /// (0 for fixed-merge and for adaptive windows that never grew).
    pub adaptive_extension_steps: usize,
    /// Number of pre-merge windows collapsed into this locus by the overlap
    /// pass (1 = no merge).
    pub merged_window_count: usize,
}

/// Parameters that shaped a conditional-loci run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConditionalLociParameters {
    pub sample_set_id: String,
    pub phenotype_id: String,
    pub gwas_output: String,
    pub target_chromosomes: Vec<String>,
    pub strategy: String,
    pub buffer_bp: u32,
    pub extend_gap_bp: u32,
    pub max_locus_span_bp: u32,
    pub locus_p_threshold: f64,
    pub p_stop_threshold: f64,
    pub max_rounds: usize,
    pub label_ld: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region_label: Option<String>,
}

/// Analysis-specific payload embedded in the run metadata envelope.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConditionalLociMetadata {
    pub parameters: ConditionalLociParameters,
    /// Full locus catalog.
    pub loci: Vec<LocusMetadata>,
    /// Total conditioning rounds across all loci.
    pub total_rounds: usize,
    /// Hive-partitioned per-round parquet dataset root (relative or absolute),
    /// if written.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub per_round_parquet_path: Option<String>,
    /// Hive-partitioned summary parquet dataset root, if written.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary_parquet_path: Option<String>,
}

pub fn conditional_loci_parameters_json(config: &ConditionalLociConfig) -> serde_json::Value {
    serde_json::to_value(conditional_loci_parameters(config)).expect("loci parameters")
}

pub(crate) fn conditional_loci_parameters(
    config: &ConditionalLociConfig,
) -> ConditionalLociParameters {
    ConditionalLociParameters {
        sample_set_id: config.sample_set_id.clone(),
        phenotype_id: config.phenotype_id.clone(),
        gwas_output: config.gwas_output.clone(),
        target_chromosomes: config.target_chromosomes.clone(),
        strategy: config.strategy.label().to_string(),
        buffer_bp: config.buffer_bp,
        extend_gap_bp: config.extend_gap_bp,
        max_locus_span_bp: config.max_locus_span_bp,
        locus_p_threshold: config.locus_p_threshold,
        p_stop_threshold: config.p_stop_threshold,
        max_rounds: config.max_rounds,
        label_ld: config.label_ld,
        region_label: config.region_label.clone(),
    }
}

pub(crate) fn conditional_loci_payload(
    config: &ConditionalLociConfig,
    loci: Vec<LocusMetadata>,
    per_round_parquet_path: Option<String>,
    summary_parquet_path: Option<String>,
) -> ConditionalLociMetadata {
    ConditionalLociMetadata {
        parameters: conditional_loci_parameters(config),
        total_rounds: loci.iter().map(|l| l.n_rounds_run).sum(),
        loci,
        per_round_parquet_path,
        summary_parquet_path,
    }
}
