//!
//! This module provides a high-performance streaming implementation for
//! efficient variant processing. It streams variants in chunks and processes them
//! in parallel for maximum thread utilization and memory efficiency.

use std::collections::HashMap;
use std::error::Error;
use std::sync::Arc;

use croaring::Bitmap;
use log::info;

use crate::error_ledger::GwasErrorLedger;
use crate::results_repo::ResultsRepository;
use empiroar_core::chromosome::canonical_or_given;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_core::phenotype::PhenotypeBitmap;
use empiroar_genotype_io::container_scope::union_decode_scope;
use empiroar_genotype_io::genetic_entity_repo::{
    GenotypeRepository, IdentityColumns, ParquetGenotypeRepository,
};
use empiroar_repos::phenotype_repo::PhenotypeRepository;

use super::entities::{AssociationResult, GwasErrorRecorder};

use super::loco_offset_repo::LocoSource;
use super::variant_qc_filter::{
    SampleSetVariantQcFilter, VariantQcFilterStats, VariantQcFilterStatsAccumulator,
};
use super::vectorized_batch_processor::{
    RowEffectiveMacFilterStats, VectorizedBatchConfig, VectorizedBatchProcessor,
};
use empiroar_identity::sample_utils::SampleSet;
use empiroar_identity::variant_utils::{Allowlist, RegionalInterval};
use empiroar_repos::covariate_repo::CovariateRepository;

mod block_index;
mod block_process;
#[cfg(test)]
mod failed_fit_written_oracle;
mod observers;
mod orchestrator;
mod pass_bookkeeping;
mod phenotype_load;
mod prefetch;
mod row;
pub(crate) mod row_targets;
mod run_scan;
#[cfg(test)]
pub(crate) mod runner_tests;
pub(crate) mod select;
mod sink;

#[cfg(test)]
pub(crate) use prefetch::PlannedBlockSource;
pub(crate) use prefetch::{
    resolved_gwas_decode_threads, resolved_gwas_prefetch_depth, GWAS_DECODE_WIDTH,
};
pub(crate) use row::identity_columns_for_file_schema;
#[cfg(test)]
pub(crate) use row::preserve_original_test_fields;

/// What a successful [`StreamingGwasRunner::run`] produced. Public only
/// because `run` is: the crate's integration tests drive a runner directly.
#[derive(Debug)]
pub struct RunOutcome {
    rows: Option<Vec<AssociationResult>>,
    slices: Option<crate::metadata::SchedulingExecuted>,
}

impl RunOutcome {
    /// A run with no block to scan: no rows, no slices.
    fn unscanned() -> Self {
        Self {
            rows: None,
            slices: None,
        }
    }

    /// The scored rows: `Some` only with result capture.
    pub(crate) fn into_rows(self) -> Option<Vec<AssociationResult>> {
        self.rows
    }

    /// The slices the scan ran; `None` when it planned none.
    pub(crate) fn slices(&self) -> Option<crate::metadata::SchedulingExecuted> {
        self.slices
    }
}

/// What the most recent successful `run` on this thread scanned.
#[cfg(test)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ScanCounts {
    /// Times the run built its block plan.
    pub(crate) block_plans: u32,
    /// Phenotype slices planned, after dropping ids with no work.
    pub(crate) slices: u32,
    /// Phenotype slices that decoded a block.
    pub(crate) genotype_passes: u32,
    /// Blocks each slice decoded, in slice order.
    pub(crate) blocks_decoded_by_slice: Vec<u32>,
    /// Scored slices that another planned slice followed, each released
    /// and trimmed.
    pub(crate) released_slices: u32,
}

#[cfg(test)]
impl ScanCounts {
    pub(crate) fn blocks_decoded(&self) -> u32 {
        self.blocks_decoded_by_slice.iter().sum()
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static LAST_SCAN_COUNTS: std::cell::RefCell<ScanCounts> =
        std::cell::RefCell::new(ScanCounts::default());
}

#[cfg(test)]
pub(crate) fn last_gwas_scan_counts() -> ScanCounts {
    LAST_SCAN_COUNTS.with(|cell| cell.borrow().clone())
}

/// High-performance streaming GWAS runner that processes variants efficiently
///
/// This runner is designed for maximum thread utilization and memory efficiency by:
/// 1. Streaming variants in optimal-sized chunks (not loading all into memory)
/// 2. Processing chunks in parallel using all available CPU cores
/// 3. Using batch-optimized algorithms for sample intersections and statistics
/// 4. Minimizing memory allocations with thread-local buffers
/// 5. Supporting LOCO (Leave-One-Chromosome-Out) offsets for polygenic corrections
pub struct StreamingGwasRunner {
    // `Arc`, not `Box`: the conditional round loops open the dataset once and
    // hand the same handle to every round's runner. Every trait method is
    // `&self`, so sharing costs nothing beyond the refcount.
    pub(super) genotype_repository: Arc<dyn GenotypeRepository>,
    pub(super) phenotype_repository: Box<dyn PhenotypeRepository>,
    /// Where the run's rows go. `None` scores without storing.
    pub(super) sink: Option<sink::Sink>,
    /// Optional observers notified of per-cohort result batches plus
    /// block / chromosome / run lifecycle events. Drives the inline
    /// meta-analysis pipeline; empty by default so the standard GWAS path is
    /// unaffected.
    pub(super) block_observers: Vec<Arc<dyn crate::block_observer::BlockObserver>>,
    /// The vectorized batch processor. `None` during the runner's setup
    /// phase (after `new`, before the first phenotype slice loads); `Some` once
    /// `load_phenotype_slice` builds it from accumulated runner state.
    /// Use `Self::processor()` to access; it asserts the post-build invariant.
    pub(super) vectorized_processor: Option<VectorizedBatchProcessor>,
    /// Master sample IDs, owned by the runner so setup-phase code can read
    /// them before the processor exists. Mirrors the `Arc<Vec<String>>`
    /// later moved into the processor via the builder.
    pub(super) master_sample_ids: Arc<Vec<String>>,
    /// String interner allocated at runner construction and shared with the
    /// processor when it's eventually built. Keeps identity for triplet
    /// keys consistent across the recorder, counting repo, and processor.
    pub(super) string_interner: Arc<crate::string_interner::StringInterner>,
    /// Processor config held on the runner so it can be passed into the
    /// builder at the deferred-build point. Cloned, not Arc'd, because
    /// `VectorizedBatchConfig` is small and `Copy`-cheap.
    pub(super) processor_config: VectorizedBatchConfig,
    /// Dataset-level genotype storage contract from `metadata.json`.
    pub(super) genotype_coding: empiroar_core::genotype_orientation::DatasetGenotypeCoding,
    /// Shared id allowlist. `with_variant_ids` builds one at the `Vec<String>`
    /// boundary; the scan path stores a prepare-loaded [`Allowlist`] by Arc
    /// clone and does not copy ids.
    pub(super) variant_ids_filter: Option<Allowlist>,
    pub(super) target_chromosomes: Option<Vec<String>>,
    pub(super) regional_analyses: Vec<RegionalInterval>,
    pub(super) phenotype_ids_filter: Option<Vec<String>>,
    pub(super) chunk_size: std::num::NonZeroUsize,
    /// The run's LOCO offsets, shared with the processor it builds. The
    /// conditional round loops open it once and hand the same handle to
    /// every round's runner.
    pub(super) loco_source: Option<Arc<LocoSource>>,
    pub(super) covariate_repository: Option<Box<dyn CovariateRepository>>,
    /// Master indices the completeness scan classified as complete. `None`
    /// means every master sample with a covariate-frame row.
    pub(super) complete_covariate_mask: Option<Bitmap>,
    /// Decode-I/O counters at the start of [`Self::run`]. The end-of-run line
    /// is the delta, so a process that ran another analysis first does not
    /// attribute that work here.
    pub(super) decode_io_at_start: empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot,
    // Multi-ancestry sample sets
    pub(super) sample_sets: Vec<SampleSet>,
    /// Ancestries whose every requested binary phenotype was gated before
    /// the LOCO load. Empty when none were.
    gated_sample_sets: Vec<crate::metadata::GatedSampleSet>,
    pub(super) sample_set_index: std::collections::HashMap<String, usize>,
    // Explicit trait type from CLI (if None, auto-detect)
    pub(super) explicit_trait_type: Option<empiroar_repos::phenotype_repo::PhenotypeType>,
    /// Remaining work for `append-skip-existing`
    /// (`sample_set -> chromosome -> phenotypes without a partition`).
    ///
    /// Built upstream by the CLI handler from the partition scan and the
    /// resolved `(sample_sets, chromosomes, phenotypes)` dimensions; the runner
    /// is a pure consumer. `None` means the run scanned nothing and every
    /// triplet is work. Under `Some`, a `(sample_set, chrom)` pair the map
    /// omits has every partition written: `get_phenotypes_from_manifest`
    /// reads it as [`select::ManifestSelection::Complete`], which scores and
    /// plans nothing for the pair. The scan reads no LOCO offsets and fits no
    /// null model for a complete pair, and decodes no block of a chromosome
    /// complete for every pair of the slice.
    pub(super) work_manifest: Option<
        std::collections::HashMap<
            String,
            std::collections::HashMap<String, std::collections::HashSet<String>>,
        >,
    >,
    /// Run-shared triplet error ledger. Owned here so the runner can
    /// pre-register the planned cross product and drain at metadata-build
    /// time. Shared by `Arc<GwasErrorRecorder>` with the
    /// processor and the counting results repo.
    pub(super) error_ledger: Arc<GwasErrorLedger>,
    /// The current slice's planned `(sample set, phenotype)` pairs, by
    /// canonical chromosome, sorted by phenotype then sample set. Published
    /// in that order when the chromosome's scan finishes;
    /// replaced when a slice is planned. Canonical because the plan spells a
    /// chromosome as the dataset's file mappings do, and rows as their
    /// decoded identities do.
    pub(super) slice_partitions: HashMap<String, Vec<(Arc<str>, Arc<str>)>>,
    /// Phenotype IDs requested via the CLI filter that did not load from the
    /// input data, or loaded with no value, each with its ledger detail.
    /// Captured at precompute time (before chromosome discovery) and fanned
    /// out into `MissingPhenotypeInput` ledger entries at the start of
    /// `run()` once `(sample_set × chromosome)` is known.
    pub(super) missing_phenotype_input_ids: std::sync::Mutex<Vec<(String, &'static str)>>,
    // Per-sample-set processing timing (accumulated wall-clock seconds)
    pub(super) sample_set_timings: std::sync::Mutex<std::collections::HashMap<String, f64>>,
    /// Summed per-task elapsed (worker) nanoseconds of binary phenotype-major
    /// scoring tasks, keyed by sample set then phenotype. Snapshotted before
    /// each pass clears the processor accumulator.
    pub(super) phenotype_chunk_ns:
        std::sync::Mutex<std::collections::HashMap<String, std::collections::HashMap<String, u64>>>,
    pub(super) sample_id_column: String,
    /// Optional sample-set-scoped variant QC filter applied per block before
    /// expensive association kernels run. Inactive when no sample set has any
    /// configured threshold; the per-block hot path then short-circuits.
    pub(super) variant_qc_filter: Option<Arc<SampleSetVariantQcFilter>>,
    /// Per-sample-set rejection counters, populated only when
    /// `variant_qc_filter` is active.
    pub(super) variant_qc_filter_stats: Arc<VariantQcFilterStatsAccumulator>,
    /// Per-sample-set counters for rows dropped by the row-level
    /// Effective-MAC row filter, accumulated at runner orchestration level.
    pub(super) row_effective_mac_filter_stats:
        Arc<std::sync::Mutex<HashMap<String, RowEffectiveMacFilterStats>>>,
    /// Variants entering analysis after global selection filters
    /// (target variants/chromosomes/intervals), before per-sample-set QC.
    pub(super) variants_considered_count: u64,
    /// Identity columns the write schema needs. Alleles are projected only
    /// when the active file schema contains `effect_allele` or
    /// `other_allele`. In-memory capture has no write schema and requests
    /// alleles, matching the default catalog.
    pub(super) identity_columns: IdentityColumns,
    /// Raw `--prefetch-depth`. `0` is auto (depth 2). `1` is synchronous.
    pub(super) prefetch_depth: usize,
    /// Raw `--prefetch-read-concurrency`. `0` is a dedicated pool of 8.
    /// Unused when depth resolves to 1.
    pub(super) prefetch_read_concurrency: usize,
    /// `None` scores every loaded phenotype in one genotype pass.
    pub(super) phenotype_batch_size: Option<std::num::NonZeroUsize>,
    /// Times the block plan was built. Phenotype slices must not increment
    /// this again.
    pub(super) block_plans_built: u32,
    /// Binary pairs the case-count gate declined. `None` when the gate is
    /// off: that path allocates nothing and does not count. Each slice's
    /// count is merged in when the slice loads.
    pub(super) case_count_skip_set: Option<crate::case_count_gate::CaseCountSkipSet>,
    /// Active gate copied from `GwasConfig`. `None` is `CaseCountGate::off()`:
    /// the runner does not store an inactive gate.
    pub(super) case_count_gate: Option<empiroar_core::phenotype::CaseCountGate>,
}

impl StreamingGwasRunner {
    /// Create a new streaming GWAS runner with vectorized processing
    pub fn new(
        genotype_repository: Arc<dyn GenotypeRepository>,
        phenotype_repository: Box<dyn PhenotypeRepository>,
        master_sample_ids: Vec<String>,
        config: VectorizedBatchConfig,
        genotype_coding: impl Into<empiroar_core::genotype_orientation::DatasetGenotypeCoding>,
    ) -> Result<Self, Box<dyn Error>> {
        // BLAS threading is not configured here: every run funnel applies
        // the resolved `blas.threads` policy through the checked owner
        // (`empiroar::blas::configure_blas_policy_checked`) before this runner
        // exists, so a runner construction cannot pin the process behind the
        // policy's back. Environment pins are redundant on sequential MKL,
        // unverifiable through Accelerate's model query, and effective on OpenBLAS
        // only before its one-time initialization. Default `auto` is one
        // inner BLAS thread for every BLAS-capable operation.

        // Store batch size before moving config
        let config_batch_size = config.batch_size;

        // The ledger uses the shared run-error infrastructure
        // ([`empiroar_runtime::run_errors::ErrorLedger`]). The processor and the
        // counting repo both intern through the same
        // [`crate::string_interner::StringInterner`], so the
        // [`GwasWorkUnit`] handles either side produces are pointer-equal
        // (single source of `Arc<str>` identity). Synthesise
        // [`GwasErrorKind::NoResultsEmitted`] for any planned scope
        // that produced no rows at drain time.
        let error_ledger = Arc::new(GwasErrorLedger::new(Some(
            crate::entities::GwasErrorKind::NoResultsEmitted,
        )));
        let recorder: Arc<GwasErrorRecorder> = error_ledger.clone();

        // Defer processor construction until the first slice load builds
        // it from the runner's accumulated state via
        // `VectorizedBatchProcessorBuilder`. The runner owns master sample ids,
        // string interner, and processor config so setup-phase code can read
        // them without consulting a not-yet-built processor.
        let sample_count = master_sample_ids.len();
        let master_sample_ids = Arc::new(master_sample_ids);
        let string_interner = Arc::new(crate::string_interner::StringInterner::new());
        let processor_config = config;
        let case_count_skip_set = None;
        let case_count_gate = None;
        // Recorder is held by the runner as the error ledger Arc; the
        // builder later attaches it via `Builder::new`.
        let _ = recorder;

        let chunk_size = std::num::NonZeroUsize::new(config_batch_size)
            .ok_or("--block-size must be at least 1: a block holds at least one variant")?;
        let genotype_coding = genotype_coding.into();
        if let Some(repo) = genotype_repository
            .as_any()
            .downcast_ref::<ParquetGenotypeRepository>()
        {
            let expected = DatasetGenotypeCoding::from_dataset_metadata(
                repo.metadata.minor_allele_encoded,
                repo.metadata.reference_used,
            );
            if genotype_coding != expected {
                return Err(format!(
                    "genotype_coding does not match dataset metadata: caller supplied \
                     minor_allele_encoded={}, reference_used={} but metadata.json has \
                     minor_allele_encoded={}, reference_used={}",
                    genotype_coding.minor_allele_encoded(),
                    genotype_coding.reference_used(),
                    repo.metadata.minor_allele_encoded,
                    repo.metadata.reference_used,
                )
                .into());
            }
        }

        Ok(Self {
            genotype_repository,
            phenotype_repository,
            sink: None,
            block_observers: Vec::new(),
            vectorized_processor: None,
            master_sample_ids,
            string_interner,
            processor_config,
            genotype_coding,
            variant_ids_filter: None,
            target_chromosomes: None,
            regional_analyses: Vec::new(),
            phenotype_ids_filter: None,
            chunk_size,
            loco_source: None,
            covariate_repository: None,
            complete_covariate_mask: None,
            decode_io_at_start: empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot::default(),
            sample_sets: vec![SampleSet::all_samples(
                sample_count as u32,
                "all_samples".to_string(),
            )],
            sample_set_index: std::collections::HashMap::from([(String::from("all_samples"), 0)]),
            gated_sample_sets: Vec::new(),
            explicit_trait_type: None,
            work_manifest: None,
            error_ledger,
            slice_partitions: HashMap::new(),
            missing_phenotype_input_ids: std::sync::Mutex::new(Vec::new()),
            sample_set_timings: std::sync::Mutex::new(std::collections::HashMap::new()),
            phenotype_chunk_ns: std::sync::Mutex::new(std::collections::HashMap::new()),
            sample_id_column: "person_id".to_string(),
            variant_qc_filter: None,
            variant_qc_filter_stats: Arc::new(VariantQcFilterStatsAccumulator::new()),
            row_effective_mac_filter_stats: Arc::new(std::sync::Mutex::new(HashMap::new())),
            variants_considered_count: 0,
            identity_columns: IdentityColumns::LocusAndAlleles,
            prefetch_depth: 0,
            prefetch_read_concurrency: 0,
            phenotype_batch_size: None,
            block_plans_built: 0,
            case_count_skip_set,
            case_count_gate,
        })
    }

    /// Request alleles only when the file this run will write contains an
    /// allele column. A caller that builds a `PartitionConfig` without
    /// those columns pays the locus projection only.
    pub fn with_identity_columns_for_schema(
        mut self,
        file_schema: &arrow::datatypes::Schema,
    ) -> Self {
        self.identity_columns = identity_columns_for_file_schema(file_schema);
        self
    }

    /// Attach a sample-set-scoped variant QC filter. The filter runs per block
    /// before association kernels for each sample set; when `filter.is_active()`
    /// is false, no per-block work is performed.
    pub fn with_variant_qc_filter(mut self, filter: SampleSetVariantQcFilter) -> Self {
        if filter.is_active() {
            self.variant_qc_filter = Some(Arc::new(filter));
        } else {
            self.variant_qc_filter = None;
        }
        self
    }

    /// Snapshot of accumulated per-sample-set variant QC filter stats. Empty
    /// when no filter is configured.
    pub fn get_variant_qc_filter_stats(
        &self,
    ) -> std::collections::HashMap<String, VariantQcFilterStats> {
        self.variant_qc_filter_stats.snapshot()
    }

    /// Snapshot of per-sample-set row drops from the row-level
    /// effective-MAC row filter.
    pub fn get_row_effective_mac_filter_stats(
        &self,
    ) -> std::collections::HashMap<String, RowEffectiveMacFilterStats> {
        self.row_effective_mac_filter_stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Number of variants entering analysis after global selection filters
    /// (target variants/chromosomes/intervals), before per-sample-set QC.
    pub fn variants_considered_count(&self) -> u64 {
        self.variants_considered_count
    }

    /// Set the sample ID column name used in covariate DataFrames
    pub fn with_sample_id_column(mut self, sample_id_column: String) -> Self {
        self.sample_id_column = sample_id_column;
        self
    }

    /// Background block-decode prefetch depth. `0` is auto (depth 2).
    pub fn with_prefetch_depth(mut self, prefetch_depth: usize) -> Self {
        self.prefetch_depth = prefetch_depth;
        self
    }

    /// Dedicated decode-pool size used when prefetch depth resolves above 1.
    /// `0` is 8. Depth 1 ignores it and stays serial on the caller thread.
    pub fn with_prefetch_read_concurrency(mut self, prefetch_read_concurrency: usize) -> Self {
        self.prefetch_read_concurrency = prefetch_read_concurrency;
        self
    }

    /// Set variant IDs to filter the analysis.
    ///
    /// Builds one [`Allowlist`] from the caller-supplied vec. The scan path
    /// does not call this with a vec cloned from an allowlist it already
    /// holds; it uses [`Self::with_allowlist`]. An empty vec is
    /// [`Allowlist::empty`], which selects nothing. It is not `None`.
    pub fn with_variant_ids(mut self, variant_ids: Vec<String>) -> Self {
        self.variant_ids_filter = Some(if variant_ids.is_empty() {
            Allowlist::empty()
        } else {
            Allowlist::from_set(
                variant_ids
                    .into_iter()
                    .map(|id| Arc::<str>::from(id))
                    .collect(),
                "--variant-list",
                "variant ids",
            )
            .expect("a non-empty vec builds an allowlist")
        });
        self
    }

    /// Store a prepare-loaded allowlist. Clones the outer `Arc` only.
    pub fn with_allowlist(mut self, allowlist: Allowlist) -> Self {
        self.variant_ids_filter = Some(allowlist);
        self
    }

    /// Set target chromosomes to filter analysis
    pub fn with_target_chromosomes(
        mut self,
        chromosomes: Vec<String>,
    ) -> Result<Self, Box<dyn Error>> {
        if !chromosomes.is_empty() {
            info!("Filtering GWAS analysis to chromosomes: {:?}", chromosomes);
            self.target_chromosomes = Some(chromosomes);
        }
        Ok(self)
    }

    /// Set one or more genomic intervals for regional analyses.
    pub fn with_regional_analyses(mut self, intervals: Vec<RegionalInterval>) -> Self {
        if !intervals.is_empty() {
            info!(
                "Filtering GWAS analysis to {} genomic interval(s)",
                intervals.len()
            );
            self.regional_analyses = intervals;
        }
        self
    }

    /// Set variant filter criteria for comprehensive filtering
    pub fn with_variant_filter(
        mut self,
        filter: empiroar_identity::variant_utils::VariantFilter,
    ) -> Self {
        match filter {
            empiroar_identity::variant_utils::VariantFilter::VariantIds(ids) => {
                self = self.with_variant_ids(ids.into_iter().collect());
            }
            empiroar_identity::variant_utils::VariantFilter::PositionRange {
                chromosome,
                start_pos,
                end_pos,
            } => {
                self.regional_analyses = vec![RegionalInterval {
                    chromosome,
                    start_pos,
                    end_pos,
                }];
            }
            empiroar_identity::variant_utils::VariantFilter::Criteria(criteria) => {
                if let Some(variant_ids) = criteria.variant_ids {
                    self = self.with_variant_ids(variant_ids.into_iter().collect());
                }
                if let Some(position_ranges) = criteria.position_ranges {
                    self.regional_analyses = position_ranges
                        .into_iter()
                        .map(|r| RegionalInterval {
                            chromosome: r.chromosome,
                            start_pos: r.start_pos,
                            end_pos: r.end_pos,
                        })
                        .collect();
                }
            }
        }
        self
    }

    /// Set phenotype IDs to filter the analysis  
    pub fn with_phenotype_ids(mut self, phenotype_ids: Vec<String>) -> Self {
        self.phenotype_ids_filter = Some(phenotype_ids);
        self
    }

    /// Bound how many phenotypes stay live during one genotype pass.
    ///
    /// `None` is a single pass over every loaded phenotype.
    pub fn with_phenotype_batch_size(
        mut self,
        phenotype_batch_size: Option<std::num::NonZeroUsize>,
    ) -> Self {
        self.phenotype_batch_size = phenotype_batch_size;
        self
    }

    /// Set work manifest for skipping existing partitions.
    ///
    /// The manifest maps `sample_set_id -> chromosome -> phenotypes to process`.
    /// Computed by [`empiroar_storage::compute_skip_manifest`] in the CLI handler
    /// from the scan of existing partitions, and consumed here as the single
    /// source of truth for "which `(sample_set, chrom, phenotype)` triplets
    /// still need work".
    ///
    /// An empty manifest is a "skip everything" signal: the runner short-
    /// circuits its main loop. A pair absent from a non-empty manifest is
    /// complete and is skipped, the same as an empty phenotype list.
    /// Chromosome keys are stored canonically and every lookup canonicalizes
    /// its chromosome, so a manifest keyed `1` serves a dataset spelling `1`
    /// or `chr1`.
    pub fn with_work_manifest(
        mut self,
        manifest: std::collections::HashMap<String, std::collections::HashMap<String, Vec<String>>>,
    ) -> Self {
        let mut manifest_hashset: std::collections::HashMap<
            String,
            std::collections::HashMap<String, std::collections::HashSet<String>>,
        > = std::collections::HashMap::new();
        for (sample_set, chr_map) in manifest {
            let by_chromosome = manifest_hashset.entry(sample_set).or_default();
            for (chr, phenos) in chr_map {
                by_chromosome
                    .entry(canonical_or_given(&chr).into_owned())
                    .or_default()
                    .extend(phenos);
            }
        }

        let total_phenotypes: usize = manifest_hashset
            .values()
            .flat_map(|chr_map| chr_map.values())
            .map(|phenos| phenos.len())
            .sum();
        info!(
            "Configured work manifest: {} sample_sets, {} total phenotype tasks",
            manifest_hashset.len(),
            total_phenotypes
        );
        self.work_manifest = Some(manifest_hashset);
        self
    }

    /// Write the run's rows to `repository`. Replaces any earlier sink,
    /// including [`Self::with_result_capture`].
    pub fn with_results_repository(
        mut self,
        repository: Box<dyn ResultsRepository<AssociationResult>>,
    ) -> Self {
        self.sink = Some(sink::Sink::Repository(repository));
        self
    }

    /// Register a block observer.
    ///
    /// Observers receive per-cohort `on_results` batches alongside the
    /// configured results repository, plus block / chromosome / run lifecycle
    /// signals. Used by the inline meta-analysis pipeline; may be used by future
    /// downstream consumers without further runner changes.
    pub fn add_block_observer(&mut self, observer: Arc<dyn crate::block_observer::BlockObserver>) {
        self.block_observers.push(observer);
    }

    /// Sample-set identifiers configured on this runner, in declaration order.
    /// Used by the inline meta-analysis pipeline to build its cohort resolver.
    pub fn sample_set_ids(&self) -> Vec<&str> {
        self.sample_sets
            .iter()
            .map(|s| s.sample_set_id.as_str())
            .collect()
    }

    /// Set sample sets for multi-ancestry processing
    pub fn with_sample_sets(mut self, sample_sets: Vec<SampleSet>) -> Self {
        self.sample_set_index = sample_sets
            .iter()
            .enumerate()
            .map(|(idx, sample_set)| (sample_set.sample_set_id.clone(), idx))
            .collect();
        self.sample_sets = sample_sets;
        self
    }

    /// Return the run's rows from [`Self::run`] instead of writing them.
    /// Replaces any earlier sink with an in-memory one, so the scan stores,
    /// publishes and finalizes as it does into any repository.
    pub fn with_result_capture(mut self) -> Self {
        self.sink = Some(sink::Sink::Capture(sink::ResultCapture::default()));
        self
    }

    /// The repository the scan stores into, if the run has a sink.
    pub(super) fn results_repository(&self) -> Option<&dyn ResultsRepository<AssociationResult>> {
        self.sink.as_ref().map(sink::Sink::repository)
    }

    /// Set explicit trait type from CLI (overrides auto-detection)
    pub fn with_trait_type(
        mut self,
        trait_type: empiroar_repos::phenotype_repo::PhenotypeType,
    ) -> Self {
        self.explicit_trait_type = Some(trait_type);
        self
    }

    /// Score against `source`'s LOCO offsets.
    pub(crate) fn with_loco_source(mut self, source: Arc<LocoSource>) -> Self {
        info!("LOCO offsets set for streaming GWAS analysis");
        self.loco_source = Some(source);
        self
    }

    /// Provide a covariate repository; covariates will be aligned to master sample IDs and
    /// passed as a full design matrix X (with intercept) to the score test null fit.
    pub fn with_covariate_repository(mut self, repo: Box<dyn CovariateRepository>) -> Self {
        self.covariate_repository = Some(repo);
        self
    }

    /// Restrict the design matrix to this complete-covariate cohort (master
    /// indices). Every sample in the mask must have a finite row.
    pub fn with_complete_covariate_mask(mut self, mask: Bitmap) -> Self {
        self.complete_covariate_mask = Some(mask);
        self
    }

    /// Master indices whose roaring containers this run may deserialize.
    ///
    /// The union of the configured sample sets. This is a decode optimization.
    /// Variant QC counts the configured set, including a sample the covariate
    /// mask later drops, so the mask is not part of the scope. Kernels
    /// intersect their own ancestry and covariate masks after decode. A
    /// container outside this union is not observed by either.
    pub(super) fn gwas_decode_scope(&self) -> Bitmap {
        let bitmaps: Vec<&Bitmap> = self
            .sample_sets
            .iter()
            .map(|sample_set| &sample_set.samples)
            .collect();
        union_decode_scope(&bitmaps)
    }

    /// Detach the covariate repository, if any. Used by the stepwise
    /// conditional orchestrator to wrap the configured repository in a
    /// conditioning decorator before re-attaching it.
    pub fn take_covariate_repository(&mut self) -> Option<Box<dyn CovariateRepository>> {
        self.covariate_repository.take()
    }

    /// Borrow the run-shared triplet error ledger.
    ///
    /// CLI handlers use this to (a) hand the ledger to the counting results
    /// repo as the recorder, and (b) drain triplet error records into
    /// `GwasErrorSummary` at metadata-build time after the GWAS run
    /// completes. Drain is destructive, so call `drain_into_summary` at most once
    /// per run.
    pub fn error_ledger(&self) -> &Arc<GwasErrorLedger> {
        &self.error_ledger
    }

    /// Borrow the run-shared `StringInterner`. Returned as an `Arc` clone
    /// so collaborators (counting results repo, error ledger) can hold
    /// their own handle to the same identity table the processor uses for
    /// `Arc<str>` allocation. Available before the first slice loads
    /// because the runner owns the interner directly and only hands an
    /// `Arc` clone to the builder at the deferred-build point.
    pub fn processor_string_interner(&self) -> Arc<crate::string_interner::StringInterner> {
        Arc::clone(&self.string_interner)
    }

    /// Access the built processor. Panics if called before
    /// the first phenotype slice has loaded. Setup-phase code must
    /// instead read from the runner's own fields (`master_sample_ids`,
    /// `string_interner`, `processor_config`, `loco_source`).
    #[inline]
    pub(super) fn processor(&self) -> &VectorizedBatchProcessor {
        self.vectorized_processor
            .as_ref()
            .expect("processor not built; a phenotype slice must load first")
    }

    /// Get accumulated processing timings per sample set
    /// Returns a map from sample_set_id to total processing time in seconds
    pub fn get_sample_set_timings(&self) -> std::collections::HashMap<String, f64> {
        self.sample_set_timings.lock().unwrap().clone()
    }

    /// Summed per-task elapsed (worker) seconds of binary phenotype-major
    /// scoring tasks per sample set. The inner map is phenotype id to seconds.
    /// Quantitative phenotypes and null-model fitting are not included. A
    /// phenotype that occupied every worker reports about `num_threads` times
    /// its wall time.
    pub fn phenotype_chunk_seconds(
        &self,
    ) -> std::collections::HashMap<String, std::collections::HashMap<String, f64>> {
        self.phenotype_chunk_ns
            .lock()
            .unwrap()
            .iter()
            .map(|(sample_set_id, phenotypes)| {
                (
                    sample_set_id.clone(),
                    phenotypes
                        .iter()
                        .map(|(phenotype_id, ns)| {
                            (phenotype_id.clone(), *ns as f64 / 1_000_000_000.0)
                        })
                        .collect(),
                )
            })
            .collect()
    }

    /// Install the case-count gate. `CaseCountGate::off` is not stored.
    pub fn with_case_count_gate(mut self, gate: empiroar_core::phenotype::CaseCountGate) -> Self {
        self.case_count_gate = if gate.is_active() { Some(gate) } else { None };
        self
    }

    pub(super) fn is_case_gated(&self, sample_set_id: &str, phenotype_id: &str) -> bool {
        self.case_count_skip_set
            .as_ref()
            .is_some_and(|skip| skip.contains(sample_set_id, phenotype_id))
    }

    /// Count each loaded binary pair once, on the pre-LOCO index set, and
    /// store the skip set. An off gate returns before any count or allocation.
    ///
    /// Unknown sample-set ids are not an error: [`CaseCountGate::skips`] falls
    /// through to the global threshold. Quantitative phenotypes are not an
    /// input. Called before chromosome discovery and before the warm-up fit,
    /// and not again inside the per-ancestry fit loop.
    pub(super) fn compute_case_count_skip_set(&mut self, binary: &[PhenotypeBitmap]) {
        let Some(gate) = self.case_count_gate.as_ref() else {
            self.case_count_skip_set = None;
            return;
        };
        if !gate.is_active() {
            self.case_count_skip_set = None;
            return;
        }
        let skip = self.case_count_skip_set_for(gate, binary);
        self.merge_case_count_skip_set(skip);
    }

    /// Ancestries the pre-LOCO gate fully declined. Written onto the sidecar
    /// after the run, beside `error_summary`.
    pub(crate) fn set_gated_sample_sets(
        &mut self,
        gated_sample_sets: Vec<crate::metadata::GatedSampleSet>,
    ) {
        self.gated_sample_sets = gated_sample_sets;
    }

    pub(crate) fn gated_sample_sets(&self) -> &[crate::metadata::GatedSampleSet] {
        &self.gated_sample_sets
    }

    /// Add a later phenotype slice's gated pairs without dropping the pairs
    /// already recorded for earlier slices.
    ///
    /// Also the pre-LOCO install path: the offset load counts every requested
    /// phenotype before sample sets are attached, so a later slice's recount
    /// merges pairs the set already holds. The planning that hands a pair out
    /// warns about it and records it, once.
    pub(crate) fn merge_case_count_skip_set(
        &mut self,
        slice: crate::case_count_gate::CaseCountSkipSet,
    ) {
        self.case_count_skip_set
            .get_or_insert_with(Default::default)
            .merge(slice);
    }

    pub(super) fn case_count_skip_set_for(
        &self,
        gate: &empiroar_core::phenotype::CaseCountGate,
        binary: &[PhenotypeBitmap],
    ) -> crate::case_count_gate::CaseCountSkipSet {
        use crate::case_count_gate::{count_binary_on_eligible, gate_counted_pairs};

        let mut counts = Vec::with_capacity(self.sample_sets.len() * binary.len());
        for sample_set in &self.sample_sets {
            let eligible = self.pre_loco_eligible_samples(&sample_set.samples);
            for phenotype in binary {
                let (n_cases, n_controls) = count_binary_on_eligible(phenotype, &eligible);
                counts.push((
                    sample_set.sample_set_id.clone(),
                    phenotype.id.clone(),
                    n_cases,
                    n_controls,
                ));
            }
        }
        gate_counted_pairs(gate, counts)
    }

    /// Ancestry bitmap minus missing phenotype, then finite covariate rows.
    ///
    /// The prefix of `get_valid_samples_for_null_model` before its LOCO branch.
    /// That branch trims samples that lack offsets, so the gate must not call
    /// the full function. Without a built processor the covariate matrix is
    /// not yet installed; the ancestry bitmap is the eligible set, and the
    /// runner recounts once the design matrix exists.
    fn pre_loco_eligible_samples(&self, ancestry: &Bitmap) -> Bitmap {
        let Some(processor) = self.vectorized_processor.as_ref() else {
            return ancestry.clone();
        };
        crate::vectorized_batch_processor::null_model_eligible_samples(processor, Some(ancestry))
    }

    /// The `all_samples` warm-up is discarded when every configured sample set
    /// is named and will refit. The implicit single-set run is itself
    /// `all_samples`, so it keeps the warm-up: that fit is the one the score
    /// test reads.
    pub(super) fn skips_all_samples_warmup(&self) -> bool {
        !self.sample_sets.is_empty()
            && self
                .sample_sets
                .iter()
                .all(|sample_set| sample_set.sample_set_id != "all_samples")
    }

    /// Get statistics about the current run
    pub fn get_processor_stats(&self) -> String {
        self.processor().get_performance_stats()
    }
}
