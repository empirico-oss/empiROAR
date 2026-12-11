//! Stepwise conditional analysis for GWAS.
//!
//! Within a genomic region, iteratively run GWAS, select the lead variant
//! (best p-value, ties broken by strongest absolute Z score), and add that
//! lead's per-sample dosage as a covariate for the next round. Rounds continue
//! until the lead p-value exceeds a stop threshold or a maximum number of
//! rounds is reached. Conditioning is cumulative: round `k` conditions jointly
//! on the leads selected in rounds `0..k`.
//!
//! Outputs:
//! - A run envelope at `{output}/metadata/gwas_conditional_run__{run_id}.jsonl`,
//!   distinct from the GWAS sidecar and from `gwas-conditional-loci`.
//! - A per-region summary of the independent leads across rounds (TSV + parquet).
//! - Optionally, the full region GWAS statistics for every round, labeled with
//!   the round index and index variant, and optionally the LD `R2` of every
//!   region variant to that round's index. This full sweep can be emitted as
//!   per-round TSV files and/or a single Parquet dataset partitioned by
//!   `condition_num`.
//!
//! ## Conditioned vs emitted rounds
//!
//! `p_stop_threshold` gates **conditioning**, not **reporting**. When the best
//! remaining eligible signal fails the threshold, that round is still written
//! (per-round rows and summary rows for tracked variants) so residual and
//! variant-of-interest statistics remain visible. Its peak is **not** added to
//! the covariate set and does not increment [`RegionRoundData::rounds_run`].
//!
//! Column contract for every per-round and summary row:
//! - [`ConditionalSummaryRow::is_lead`] / [`PerRoundRow::is_lead`]: this variant
//!   was selected **and conditioned on**. Independent signals are exactly
//!   [`RegionRoundData::selected_leads`] (one `is_lead` row each). Filter
//!   `is_lead` to list them.
//! - `index_variant`: this round's peak (best remaining eligible variant),
//!   including the unconditioned residual of a threshold-stop round. Find that
//!   residual with `variant_id == index_variant`, not `is_lead`.
//! - `rounds_run` / `n_rounds_run`: count of **conditioned** rounds. A
//!   `p_stop_threshold` stop emits one extra `condition_num` equal to
//!   `rounds_run`.

mod parameter_report;
mod run_metadata;

pub use parameter_report::{
    parameter_report_for as conditional_parameter_report, ConditionalInvocation,
    DOCUMENTED_NON_CLAP as CONDITIONAL_DOCUMENTED_NON_CLAP,
    REPORT_ALLOWLIST as CONDITIONAL_REPORT_ALLOWLIST,
};

mod covariate;
mod dosage;
mod layout;
mod lead_select;
/// Live object-store round trips, shared by the loci write-mode preflight and
/// inline meta tests.
#[cfg(test)]
pub(crate) mod live_s3;
mod per_round_parquet;
mod runner;
mod spool_writer;
mod summary;

/// Parquet write options shared by every conditional-GWAS output file: the
/// per-round sweep, its hive-partitioned variant, and the loci summary.
///
/// Each of those had its own `WriterProperties::builder()` pinned to
/// `Compression::ZSTD(ZstdLevel::default())` — level **1**, not the level 3 the
/// tuned GWAS, meta, WGR, and genotype-shard writers all independently settled
/// on — with no per-column encodings at all.
///
/// The dictionary allowlist is measured, not guessed. parquet-rs treats a
/// per-column encoding as the *dictionary fallback* rather than an override: with
/// dictionary encoding enabled the dictionary encoder wins and the configured
/// encoding is only reached on overflow. So leaving dictionary on for every
/// column (the [`DictionaryPolicy::AllColumns`] default) would have kept the
/// high-cardinality float columns dictionary-encoded and the derived
/// `BYTE_STREAM_SPLIT` would never have applied. On a synthetic 3-round,
/// 5,000-variant region sweep: 262,044 bytes before, 229,335 with
/// `AllColumns` (1.14x), 187,896 with the allowlist below (1.39x).
///
/// The listed columns are the categorical / identity ones that genuinely repeat
/// — a run has one `sample_set_id`, one `phenotype_name`, one `chrom` per
/// region, one `index_variant` per round, a handful of `regression_type` values,
/// and one `locus_id` per locus. `variant_id` and `rsid` are deliberately absent:
/// they are near-unique per row, so a dictionary only adds an indirection.
///
/// The list is a union over the schemas of all three writers. A name absent from
/// a given schema is inert: parquet-rs looks column properties up in a
/// `HashMap<ColumnPath, ColumnProperties>` and every lookup falls back to the
/// default, so an entry for a non-existent column is simply never consulted.
pub(crate) fn conditional_write_options() -> empiroar_parquet::ParquetWriteOptions {
    empiroar_parquet::ParquetWriteOptions::default().with_dictionary(
        empiroar_parquet::DictionaryPolicy::OnlyColumns(
            [
                "sample_set_id",
                "locus_id",
                "chrom",
                "phenotype_name",
                "index_variant",
                "regression_type",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect(),
        ),
    )
}

pub use covariate::{ConditioningCovariate, ConditioningCovariateRepository};
pub use dosage::{conditioning_covariate_for_variant, conditioning_covariates_from_variant_ids};
pub use layout::{ConditionalOutputLayout, RegionNaming};
pub use per_round_parquet::{PartitionedPerRoundWriter, PerRoundParquetWriter, PerRoundRow};
pub use run_metadata::{gwas_conditional_analysis_json, GWAS_CONDITIONAL_RUN};
pub use runner::{
    admit_gwas_conditional_write_mode, run_gwas_conditional, run_gwas_conditional_with_provenance,
    run_region_core, ConditionalGwasConfig, ConditionalProvenance, ConditionalRegionSpec,
    ConditionalRunOutcome, NullPerRoundSink, PerRoundSink, RegionRoundData, RegionRoundParams,
    StopReason, TeePerRoundSink,
};
pub use summary::{
    ConditionalSummary, ConditionalSummaryRow, PartitionedSummaryWriter, SummaryParquetWriter,
};
