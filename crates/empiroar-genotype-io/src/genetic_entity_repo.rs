mod allele_interner;
mod block_decode;
mod block_plan;
mod builders;
mod identity;
mod listed_read;
mod loader;
mod row_group_read;
mod sample_filter;
mod stream;

#[cfg(test)]
use crate::genotype_call_serialization::GenotypeSerializer;
use ahash::AHashSet;
pub use block_plan::{
    plan_block_segments, BlockMetadata, BlockPlanRequest, PlannedSegment, RowGroupIdFilter,
    RowGroupMetadataWithPosition, RowGroupRows, RowGroupWithOffset,
};
pub use builders::{DatasetBuilder, ExportBuilder, QueryBuilder};
use empiroar_core::cancel::{is_cancelled, Cancelled};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_identity::sample_utils::SampleIndex;
use empiroar_identity::variant_selection_plan::{PlanningStats, VariantSelectionPlan};
use empiroar_storage::s3_io_profiling::{phases as s3_phases, S3IoProfiler};
pub use identity::{
    DecodedVariantIdentity, IdentityColumns, VariantIdentityMap, ROW_PAR_THRESHOLD,
};
pub use listed_read::ListedVariantReader;
pub use loader::{CachedParquetFooter, ParquetFileLoader, ParquetReader, RowGroupBatchReader};
use log::info;
use object_store::ObjectStore;
pub use sample_filter::CachedSampleFilter;
use std::collections::HashMap;
use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;
pub use stream::VariantStreamIterator;

use block_plan::{
    clamped_regional_interval, mapping_overlaps_intervals, range_overlaps_intervals,
    range_overlaps_positions,
};
use loader::{object_store_runtime, FileFooterPlan, REMOTE_FOOTER_CONCURRENCY};

/// Type alias for a result with a dynamic error
pub type GenericResult<T> = Result<T, Box<dyn Error>>;

#[inline]
pub(super) fn check_cancelled() -> GenericResult<()> {
    check_cancelled_marker().map_err(|error| Box::new(error) as Box<dyn Error>)
}

#[inline]
fn check_cancelled_marker() -> Result<(), Cancelled> {
    if is_cancelled() {
        Err(Cancelled)
    } else {
        Ok(())
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum TestCheckpoint {
    LocalFooterStarted,
    LocalFooterCompleted,
    RemoteFooterStarted,
    RemoteFooterCompleted,
}

#[cfg(test)]
mod checkpoint_testing {
    use super::TestCheckpoint;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const CHECKPOINT_COUNT: usize = TestCheckpoint::RemoteFooterCompleted as usize + 1;
    const DISABLED: usize = usize::MAX;
    static TRIGGER: AtomicUsize = AtomicUsize::new(DISABLED);
    static TRIGGER_OCCURRENCE: AtomicUsize = AtomicUsize::new(DISABLED);
    static COUNTS: [AtomicUsize; CHECKPOINT_COUNT] =
        [const { AtomicUsize::new(0) }; CHECKPOINT_COUNT];

    pub fn configure(trigger: TestCheckpoint, occurrence: usize) {
        empiroar_core::cancel::reset_cancel();
        for count in &COUNTS {
            count.store(0, Ordering::Relaxed);
        }
        TRIGGER_OCCURRENCE.store(occurrence, Ordering::Relaxed);
        TRIGGER.store(trigger as usize, Ordering::Release);
    }

    pub fn record(checkpoint: TestCheckpoint) {
        let occurrence = COUNTS[checkpoint as usize].fetch_add(1, Ordering::Relaxed) + 1;
        if TRIGGER.load(Ordering::Acquire) == checkpoint as usize
            && TRIGGER_OCCURRENCE.load(Ordering::Relaxed) == occurrence
        {
            empiroar_core::cancel::request_cancel();
        }
    }

    pub fn count(checkpoint: TestCheckpoint) -> usize {
        COUNTS[checkpoint as usize].load(Ordering::Relaxed)
    }

    pub fn reset() {
        TRIGGER.store(DISABLED, Ordering::Release);
        TRIGGER_OCCURRENCE.store(DISABLED, Ordering::Relaxed);
        empiroar_core::cancel::reset_cancel();
    }
}

macro_rules! record_test_checkpoint {
    ($checkpoint:expr) => {
        #[cfg(test)]
        checkpoint_testing::record($checkpoint)
    };
}

/// Type alias for an iterator that yields variant IDs with potential errors
/// 'a specifies the lifetime of the iterator
pub type VariantIdIterator<'a> = Box<dyn Iterator<Item = GenericResult<String>> + 'a>;

/// Type alias for an iterator that yields genetic entities with potential errors
pub type GeneticEntityIterator<'a> =
    Box<dyn Iterator<Item = GenericResult<Vec<ETXRoaringGenotype>>> + 'a>;

/// Interface for accessing genotype data (READ operations only)
///
/// This interface follows the Single Responsibility Principle by focusing
/// exclusively on data retrieval operations. Write operations are handled
/// by a separate GenotypeWriter interface.
pub trait GenotypeRepository: Send + Sync {
    /// Get a genetic entity by variant ID
    fn get_by_variant_id(&self, variant_id: &str) -> GenericResult<Option<ETXRoaringGenotype>>;

    /// Get genetic entities by a set of variant IDs
    ///
    /// Returns an iterator over genetic entities matching the requested IDs.
    /// '_ specifies the lifetime of the iterator is tied to self.
    ///
    /// Chunking is a storage-layout detail, not part of the contract: an
    /// implementation may split the result over any number of chunks (the
    /// parquet implementation yields one per row group it had to read, so a
    /// caller's peak memory tracks a row group rather than the whole request),
    /// and may yield no chunk at all for a granule none of the requested ids
    /// landed in. Callers must therefore consume the iterator to exhaustion and
    /// treat chunk boundaries as arbitrary.
    fn get_by_variant_ids(
        &self,
        variant_ids: &[String],
    ) -> GenericResult<GeneticEntityIterator<'_>>;

    /// Get genetic entities by genomic position range
    ///
    /// Returns an iterator over genetic entities within the inclusive range
    /// `[start_pos, end_pos]`. The same chunking contract as
    /// [`GenotypeRepository::get_by_variant_ids`] applies.
    fn stream_by_position(
        &self,
        chromosome: &str,
        start_pos: u64,
        end_pos: u64,
    ) -> GenericResult<GeneticEntityIterator<'_>>;

    /// Stream all variants in batches to enable processing large datasets
    /// Each item in the iterator is a vector of entities representing a batch
    ///
    /// # Arguments
    /// * `_chunk_size` - Deprecated parameter, kept for API compatibility. Batch size is determined by
    ///   the repository's `row_groups_per_batch` configuration for optimal I/O performance.
    /// * `sample_filter` - Optional slice of sample IDs to filter samples. If provided, only these samples
    ///   will be included in the returned genotypes, preserving their original order.
    ///   The filter remaps after a full decode. It does not drop containers:
    ///   a destructive scope exists only on [`BlockPlanRequest::with_decode_scope`].
    fn stream_variants(
        &self,
        _chunk_size: usize,
        sample_filter: Option<&[String]>,
    ) -> GenericResult<GeneticEntityIterator<'_>>;

    /// Plan how to read blocks of variants from the underlying storage.
    ///
    /// Returns a plan of `BlockMetadata` entries that describe how to load
    /// variants in fixed-size blocks. For the reference parquet
    /// implementation, this reads only parquet footers (small range requests
    /// on GCS, a single seek for local files).
    ///
    /// Implementations honor `request.selection_plan()` as strictly as their
    /// storage layer permits. The reference parquet implementation prunes by
    /// chromosome, by file min/max, by row-group min/max, and pushes any
    /// `variant_id_set` into a parquet `RowFilter` so non-matching rows are
    /// skipped at decode time. Other backends may apply only coarser pruning.
    ///
    /// **Consumer contract:** callers that REQUIRE strict semantics (only
    /// the requested IDs, only the requested regions) MUST keep a
    /// post-decode safety net (e.g. `VariantSelectionPlan::matches_variant_id`
    /// or `VariantFilter::matches_variant`). The trait does not promise that
    /// every backend can express every predicate as a row-level filter.
    /// Callers that need every row inside the position window (an audit of
    /// the pruned region) pass `selection_plan.pruning_hint()`, which drops
    /// the id set. `variant-filter` passes the strict plan with
    /// `row_group_aligned` so the id set is a parquet `RowFilter`.
    fn plan_blocks(&self, request: &BlockPlanRequest<'_>) -> GenericResult<Vec<BlockMetadata>>;

    /// Rows of `blocks` that `selection.matches_variant_id` keeps, counted
    /// without decoding genotypes: the rows a decode of them keeps after that
    /// post-decode filter. `blocks` must be every [`BlockMetadata`] of the
    /// chromosomes counted, from one [`Self::plan_blocks`] call. The default
    /// is an error: the backend cannot count without decoding.
    fn count_selected_rows(
        &self,
        _blocks: &[&BlockMetadata],
        _selection: &VariantSelectionPlan,
    ) -> GenericResult<usize> {
        Err("this genotype repository cannot count selected rows without decoding".into())
    }

    /// Chromosome names recorded on the dataset, first-seen order.
    ///
    /// Empty when the backend has no file map. Output claims use this so an
    /// omitted chromosome allowlist still covers every chromosome the dataset
    /// can emit, before any genotype file is opened.
    fn dataset_chromosomes(&self) -> Vec<String> {
        Vec::new()
    }

    /// Kind of genetic entity every row in this dataset identifies.
    ///
    /// A `.roar` dataset is homogeneous (see `DatasetCodingMetadata`); position
    /// and allele consumers branch on this once per dataset rather than per row.
    /// Backends without dataset-level metadata default to `Variant`.
    fn genetic_entity_type(&self) -> empiroar_core::genetic_entity_type::GeneticEntityType {
        empiroar_core::genetic_entity_type::GeneticEntityType::Variant
    }

    /// Enable downcasting to concrete types for accessing implementation-specific metadata
    fn as_any(&self) -> &dyn std::any::Any;
}

/// Interface for exporting data from a genotype repository (WRITE operations only)
///
/// This interface is separated from GenotypeRepository following the
/// Interface Segregation Principle and focuses exclusively on operations
/// that export or transform data from an existing repository.
///
/// For creating datasets from scratch (not from an existing repository),
/// use the static methods on ParquetGenotypeRepository instead.
pub trait GenotypeWriter: Send + Sync {
    /// Export a filtered subset of the repository to a new parquet dataset
    ///
    /// This method combines loading, filtering, and writing in one streaming operation.
    /// It efficiently handles large datasets by processing data in chunks rather than
    /// loading everything into memory at once.
    ///
    /// # Arguments
    /// * `filter` - VariantFilter specifying which variants to export
    /// * `output_path` - Path where the new dataset will be created
    /// * `description` - Description for the dataset metadata
    ///
    /// # Returns
    /// * `Result<usize, Box<dyn Error>>` - Number of variants written or error
    ///
    /// # Example
    /// ```rust,no_run
    /// use empiroar_genotype_io::genetic_entity_repo::{ParquetGenotypeRepository, GenotypeWriter};
    /// use empiroar_identity::variant_utils::VariantFilter;
    ///
    /// let repo = ParquetGenotypeRepository::new("input_dataset")?;
    ///
    /// // Export chromosome 1 variants
    /// let filter = VariantFilter::PositionRange {
    ///     chromosome: "chr1".to_string(),
    ///     start_pos: 1,
    ///     end_pos: u32::MAX,
    /// };
    ///
    /// repo.export_filtered_dataset(&filter, "chr1_dataset", "Chromosome 1 variants")?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn export_filtered_dataset(
        &self,
        filter: &empiroar_identity::variant_utils::VariantFilter,
        output_path: &str,
        description: &str,
    ) -> GenericResult<usize>;

    /// Export a subset of variants by their IDs to a new parquet dataset
    ///
    /// This is a convenience method that creates a VariantFilter::VariantIds filter
    /// and calls export_filtered_dataset.
    ///
    /// # Arguments
    /// * `variant_ids` - List of variant IDs to export
    /// * `output_path` - Path where the new dataset will be created
    /// * `description` - Description for the dataset metadata
    ///
    /// # Returns
    /// * `Result<usize, Box<dyn Error>>` - Number of variants written or error
    fn export_by_variant_ids(
        &self,
        variant_ids: &[String],
        output_path: &str,
        description: &str,
    ) -> GenericResult<usize> {
        let filter = empiroar_identity::variant_utils::VariantFilter::VariantIds(
            variant_ids.iter().cloned().collect(),
        );
        self.export_filtered_dataset(&filter, output_path, description)
    }

    /// Export variants in a genomic position range to a new parquet dataset
    ///
    /// This is a convenience method that creates a VariantFilter::PositionRange filter
    /// and calls export_filtered_dataset.
    ///
    /// # Arguments
    /// * `chromosome` - Chromosome name (e.g., "chr1")
    /// * `start_pos` - Start position (inclusive)
    /// * `end_pos` - End position (inclusive)
    /// * `output_path` - Path where the new dataset will be created
    /// * `description` - Description for the dataset metadata
    ///
    /// # Returns
    /// * `Result<usize, Box<dyn Error>>` - Number of variants written or error
    fn export_by_position_range(
        &self,
        chromosome: &str,
        start_pos: u32,
        end_pos: u32,
        output_path: &str,
        description: &str,
    ) -> GenericResult<usize> {
        let filter = empiroar_identity::variant_utils::VariantFilter::PositionRange {
            chromosome: chromosome.to_string(),
            start_pos,
            end_pos,
        };
        self.export_filtered_dataset(&filter, output_path, description)
    }
}

use crate::parquet_utils::{ChromosomeFileMapping, ParquetDatasetMetadata};

/// Repository implementation that reads genotype data from Parquet files
pub struct ParquetGenotypeRepository {
    /// Base path to the dataset directory (local) or empty (GCS)
    pub(super) base_path: PathBuf,
    /// Dataset metadata
    pub metadata: ParquetDatasetMetadata,
    /// Map of chromosomes to file mappings for position-based lookups
    pub chrom_file_map: HashMap<String, Vec<ChromosomeFileMapping>>,
    /// Number of row groups to load per batch when streaming variants
    pub(super) row_groups_per_batch: usize,
    /// Master sample-id list and id-to-index lookup, shared with downstream
    /// sample-set / cached-filter constructors via `Arc::clone`.
    pub(super) sample_index: Arc<SampleIndex>,
    /// GCS object store (None for local filesystem)
    pub(super) store: Option<Arc<dyn ObjectStore>>,
    /// File loader for parquet operations
    pub(super) file_loader: ParquetFileLoader,
}

impl ParquetGenotypeRepository {
    /// Resolve a relative file path from metadata.
    /// - GCS: returns the relative path as-is (PrefixStore handles the prefix).
    /// - Local: joins with base_path to produce an absolute path.
    pub fn resolve_file_path(&self, relative_path: &str) -> String {
        if self.store.is_some() {
            relative_path.to_string()
        } else {
            self.base_path
                .join(relative_path)
                .to_str()
                .unwrap_or(relative_path)
                .to_string()
        }
    }

    /// Get a clone of the file loader for external consumers.
    pub fn file_loader(&self) -> ParquetFileLoader {
        self.file_loader.clone()
    }

    /// Build a cached sample filter for the given target sample IDs.
    ///
    /// Use this when streaming variants through a custom pipeline (e.g. variant
    /// filtering or export) that needs to remap genotype bitmap indices to a
    /// subset/reorder of the dataset's samples. Returns a thread-safe filter
    /// that can be cheaply cloned across rayon workers.
    pub fn build_sample_filter(&self, sample_ids: &[String]) -> CachedSampleFilter {
        CachedSampleFilter::new(sample_ids, &self.sample_index)
    }

    /// Create a builder for creating new datasets from genotype data
    ///
    /// # Example
    /// ```rust,no_run
    /// # use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
    /// # use empiroar_core::genetic_utils::ETXRoaringGenotype;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # let genotypes: Vec<ETXRoaringGenotype> = vec![];
    /// # let sample_ids = vec!["sample1".to_string()];
    /// let count = ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
    ///     .output_path("my_dataset")
    ///     .description("My dataset")
    ///     .rows_per_batch(1000)
    ///     .threads(4)
    ///     .build()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn build_dataset(
        genotypes: &[ETXRoaringGenotype],
        sample_ids: Vec<String>,
    ) -> DatasetBuilder<'_> {
        DatasetBuilder::new(genotypes, sample_ids)
    }

    /// Create a builder for exporting filtered data from this repository
    ///
    /// # Example
    /// ```rust,no_run
    /// # use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # let repo = ParquetGenotypeRepository::new("dataset")?;
    /// let count = repo.export()
    ///     .chromosome("chr1")
    ///     .position_range(1000000, 2000000)
    ///     .output_path("chr1_region")
    ///     .description("Chr1 1-2Mb region")
    ///     .export()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn export(&self) -> ExportBuilder<'_> {
        ExportBuilder::from_repo(self)
    }

    /// Create a builder for querying data from this repository
    ///
    /// # Example
    /// ```rust,no_run
    /// use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
    /// use empiroar_core::genetic_utils::ETXRoaringGenotype;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # let repo = ParquetGenotypeRepository::new("dataset")?;
    /// let variants: Vec<ETXRoaringGenotype> = repo.query()
    ///     .chromosome("chr1")
    ///     .position_range(1000000, 2000000)
    ///     .collect_all()?;
    ///
    /// let stream = repo.query()
    ///     .all_variants(1000)
    ///     .stream()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn query(&self) -> QueryBuilder<'_> {
        QueryBuilder::from_repo(self)
    }
}

impl GenotypeRepository for ParquetGenotypeRepository {
    fn get_by_variant_id(&self, variant_id: &str) -> GenericResult<Option<ETXRoaringGenotype>> {
        let plan = VariantSelectionPlan::new(None, Vec::new(), Some(vec![variant_id.to_string()]));
        // Row groups are visited in plan order and the search stops at the first
        // hit, so a lead variant costs the footers of the candidate files plus
        // exactly one row group's column chunks.
        for block in self.plan_row_group_blocks(&plan)? {
            let decoded = Self::process_block_from_metadata(&block)?;
            if let Some(found) = decoded
                .into_iter()
                .find(|genotype| genotype.variant_id == variant_id)
            {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    fn get_by_variant_ids(
        &self,
        variant_ids: &[String],
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        if variant_ids.is_empty() {
            return Ok(Box::new(std::iter::empty()));
        }

        // A plural plan prunes on the union of the positions its ids parse to,
        // where the singular path prunes on one. An id that `parse_variant_id`
        // cannot read (an RSID, say) contributes no position and so prunes
        // nothing, which would make it findable here only when it happens to
        // share a row group with a parseable id -- were such an id storable at
        // all. It is not: the writer skips a variant whose id yields no
        // chromosome (`parquet_utils.rs`, `new_with_filter`), so no `.roar`
        // dataset holds one and both paths agree on returning nothing for it.
        let plan = VariantSelectionPlan::new(None, Vec::new(), Some(variant_ids.to_vec()));
        let blocks = self.plan_row_group_blocks(&plan)?;
        // The plan's id set is pushed down as a parquet `RowFilter`, but
        // `plan_blocks`' consumer contract only promises pruning, not row-level
        // equality, so the allowlist is re-applied here. It costs no I/O.
        let requested: AHashSet<String> = variant_ids.iter().cloned().collect();
        Ok(Box::new(blocks.into_iter().filter_map(move |block| {
            match Self::process_block_from_metadata(&block) {
                Ok(decoded) => {
                    let matched: Vec<ETXRoaringGenotype> = decoded
                        .into_iter()
                        .filter(|genotype| requested.contains(&genotype.variant_id))
                        .collect();
                    (!matched.is_empty()).then_some(Ok(matched))
                }
                Err(error) => Some(Err(error)),
            }
        })))
    }

    fn stream_by_position(
        &self,
        chromosome: &str,
        start_pos: u64,
        end_pos: u64,
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        let Some(interval) = clamped_regional_interval(chromosome, start_pos, end_pos) else {
            return Ok(Box::new(std::iter::empty()));
        };
        let (chromosome, start, end) = (
            interval.chromosome.clone(),
            interval.start_pos,
            interval.end_pos,
        );
        // The interval alone drives chromosome, file and row-group pruning: a
        // mapping on another chromosome has no entry in the plan's interval map
        // and is dropped by `plan_blocks` Phase 1, so no separate chromosome
        // filter is needed.
        let plan = VariantSelectionPlan::new(None, vec![interval], None);
        let blocks = self.plan_row_group_blocks(&plan)?;
        Ok(Box::new(blocks.into_iter().filter_map(move |block| {
            match Self::block_genotypes_in_interval(&block, &chromosome, start, end) {
                Ok(decoded) => (!decoded.is_empty()).then_some(Ok(decoded)),
                Err(error) => Some(Err(error)),
            }
        })))
    }

    fn stream_variants(
        &self,
        _chunk_size: usize,
        sample_filter: Option<&[String]>,
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        // Pre-compute cached sample filter once. The filter remaps; it is not
        // a decode scope. A destructive scope has to be explicit, because a
        // cardinality consumer may count a dropped container as called
        // hom-ref rather than missing.
        let cached_sample_filter =
            sample_filter.map(|sample_ids| CachedSampleFilter::new(sample_ids, &self.sample_index));
        let decode_scope = None;

        // Sort files by NUMERICAL chromosome order for consistent ordering
        // One mapping per path: the open dropped repeated paths.
        let mut sorted_file_mappings: Vec<&ChromosomeFileMapping> =
            self.metadata.file_mappings.iter().collect();
        sorted_file_mappings.sort_by(|a, b| {
            empiroar_core::chromosome::compare(&a.chrom, &b.chrom).then(a.min_pos.cmp(&b.min_pos))
        });

        // Raw relative paths — the file_loader resolves against base_path internally
        let file_paths: Vec<String> = sorted_file_mappings
            .iter()
            .map(|mapping| mapping.file_path.clone())
            .collect();

        // Create efficient iterator that persists file data across row groups
        let iterator = VariantStreamIterator::new(
            self.file_loader.clone(),
            file_paths,
            self.row_groups_per_batch,
            cached_sample_filter,
            decode_scope,
        );

        Ok(Box::new(iterator))
    }

    fn plan_blocks(&self, request: &BlockPlanRequest<'_>) -> GenericResult<Vec<BlockMetadata>> {
        check_cancelled()?;
        let sample_filter = request.sample_filter();
        let block_size = request.block_size();
        let selection_plan = request.selection_plan();
        let cached_sample_filter =
            sample_filter.map(|sample_ids| CachedSampleFilter::new(sample_ids, &self.sample_index));
        // An explicit scope is the only destructive decode. A sample filter
        // remaps after a full decode: LD counts `cardinality()` against a
        // caller-supplied total that can include an id the filter dropped,
        // and that id must still arrive as missing rather than as hom-ref.
        let decode_scope = request.decode_scope().map(|samples| {
            crate::container_scope::ContainerScope::from_samples(
                samples,
                self.sample_index.len() as u32,
            )
        });
        // Build the variant-id allowlist once per analysis whenever the plan
        // carries one. Sharing it via `Arc` lets every block reuse the same
        // allocation when constructing the parquet RowFilter predicate.
        // `pruning_hint()` clears both `allowlist` and `variant_id_set` and
        // so disables this pushdown. The strict plan only builds these
        // `RowFilter` ids. Whole-row-group segments require
        // `form_blocks_from_row_groups(..., row_group_aligned: true)`; this
        // function does not read that flag.
        //
        // A shared `Allowlist` is stored by `Arc` clone of its set. The
        // `HashSet<String>` path is the remaining `new()` callers; that one
        // copy into `Arc<str>` is the boundary, not a second GWAS copy.
        let row_filter_ids: Option<RowGroupIdFilter> = selection_plan.and_then(|plan| {
            let ids = if let Some(allowlist) = plan.allowlist() {
                Arc::clone(allowlist.set())
            } else {
                let ids = plan.variant_id_set()?;
                let mut set = AHashSet::with_capacity(ids.len());
                for id in ids {
                    set.insert(Arc::<str>::from(id.as_str()));
                }
                Arc::new(set)
            };
            Some(RowGroupIdFilter {
                ids,
                offsets_count_selected: request.counts_selected_variants(),
            })
        });
        let count_selected = row_filter_ids
            .as_ref()
            .is_some_and(|filter| filter.offsets_count_selected);

        // One mapping per path: the open dropped repeated paths.
        let mut sorted_file_mappings: Vec<&ChromosomeFileMapping> =
            self.metadata.file_mappings.iter().collect();
        sorted_file_mappings.sort_by(|a, b| {
            empiroar_core::chromosome::compare(&a.chrom, &b.chrom).then(a.min_pos.cmp(&b.min_pos))
        });

        let mut row_group_metadata_with_positions = Vec::new();
        let mut row_group_footers = Vec::new();
        let interval_map = selection_plan.and_then(|plan| plan.regional_interval_map());
        let chromosome_filter = selection_plan.and_then(VariantSelectionPlan::chromosome_filter);
        let position_map =
            selection_plan.and_then(VariantSelectionPlan::variant_positions_by_chrom);
        let mut stats = PlanningStats::default();

        // Phase 1: file-level filtering (no I/O). Collect the selected mappings
        // in deterministic `(chrom, min_pos)` order so the concurrent footer
        // reads below can be reassembled into the same order.
        check_cancelled()?;
        let mut selected_mappings = Vec::new();
        for &mapping in &sorted_file_mappings {
            stats.files_considered += 1;
            if let Some(chr_filter) = chromosome_filter {
                if !chr_filter.contains(&mapping.chrom) {
                    continue;
                }
            }
            if !mapping_overlaps_intervals(mapping, interval_map) {
                continue;
            }
            if !range_overlaps_positions(
                &mapping.chrom,
                mapping.min_pos,
                mapping.max_pos,
                position_map,
            ) {
                continue;
            }
            stats.files_selected += 1;
            selected_mappings.push(mapping);
        }

        // Phase 2: read each selected file's parquet footer. Remote footers are
        // fetched concurrently on the shared object-store runtime (one blocking
        // sequential GET per file would dominate planning on wide panels
        // and was silent); local footers stay a sync file-seek loop. Results are
        // indexed by position in `selected_mappings` so Phase 3 stays in the
        // deterministic order block formation depends on.
        check_cancelled()?;
        let footers: Vec<FileFooterPlan> = if let Some(store) = self.store.as_ref() {
            let total = selected_mappings.len();
            let store =
                S3IoProfiler::global().observe(Arc::clone(store), s3_phases::PLAN_BLOCKS_FOOTER);
            let paths: Vec<String> = selected_mappings
                .iter()
                .map(|m| m.file_path.clone())
                .collect();
            let runtime = object_store_runtime()?;
            runtime.block_on(async move {
                use futures::stream::{self, StreamExt, TryStreamExt};
                use object_store::path::Path as ObjectPath;
                use parquet::arrow::async_reader::SpawnedReader;

                let completed = std::sync::atomic::AtomicUsize::new(0);
                let completed = &completed;
                let store = &store;
                let results: Vec<(usize, FileFooterPlan)> =
                    stream::iter(paths.into_iter().enumerate())
                        .map(|(idx, file_path)| async move {
                            record_test_checkpoint!(TestCheckpoint::RemoteFooterStarted);
                            let path = ObjectPath::from(file_path.as_str());
                            let reader = SpawnedReader::new(
                                crate::parquet_async::ObjectStoreParquetReader::new(
                                    Arc::clone(store),
                                    path,
                                ),
                                object_store_runtime()?.handle().clone(),
                            );
                            let builder =
                                parquet::arrow::ParquetRecordBatchStreamBuilder::new(reader)
                                    .await
                                    .map_err(|e| -> Box<dyn Error> {
                                        format!(
                                            "Failed to read parquet metadata for '{}': {}",
                                            file_path, e
                                        )
                                        .into()
                                    })?;
                            record_test_checkpoint!(TestCheckpoint::RemoteFooterCompleted);
                            let plan = FileFooterPlan::from_metadata(builder.metadata())?;
                            let done =
                                completed.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                            if done.is_multiple_of(64) || done == total {
                                info!("block planning: footered {done}/{total} panel files");
                            }
                            Ok::<_, Box<dyn Error>>((idx, plan))
                        })
                        .buffer_unordered(REMOTE_FOOTER_CONCURRENCY)
                        .try_collect()
                        .await?;

                let mut ordered: Vec<Option<FileFooterPlan>> = (0..total).map(|_| None).collect();
                for (idx, plan) in results {
                    ordered[idx] = Some(plan);
                }
                ordered
                    .into_iter()
                    .map(|plan| plan.ok_or_else(|| "remote footer result was missing".into()))
                    .collect::<GenericResult<Vec<_>>>()
            })?
        } else {
            let mut footers = Vec::with_capacity(selected_mappings.len());
            for mapping in &selected_mappings {
                record_test_checkpoint!(TestCheckpoint::LocalFooterStarted);
                let builder = self.file_loader.open_builder(&mapping.file_path)?;
                let footer = FileFooterPlan::from_metadata(builder.metadata())?;
                record_test_checkpoint!(TestCheckpoint::LocalFooterCompleted);
                footers.push(footer);
            }
            footers
        };
        check_cancelled()?;
        // Phase 3: row-group-level filtering, in the deterministic file order.
        for (mapping, footer) in selected_mappings.iter().zip(footers.iter()) {
            for row_group in &footer.row_groups {
                stats.row_groups_considered += 1;
                let (min_position, max_position) = row_group
                    .position_range
                    .unwrap_or((mapping.min_pos, mapping.max_pos));
                stats.estimated_rows_considered += row_group.rows;
                if !range_overlaps_intervals(
                    &mapping.chrom,
                    min_position,
                    max_position,
                    interval_map,
                ) {
                    continue;
                }
                if !range_overlaps_positions(
                    &mapping.chrom,
                    min_position,
                    max_position,
                    position_map,
                ) {
                    continue;
                }
                stats.row_groups_selected += 1;
                stats.estimated_rows_selected += row_group.rows;
                row_group_metadata_with_positions.push(RowGroupMetadataWithPosition {
                    file_path: mapping.file_path.clone(),
                    row_group_index: row_group.index,
                    cached_sample_filter: cached_sample_filter.clone(),
                    decode_scope: decode_scope.clone(),
                    estimated_variant_count: row_group.rows,
                    stored_row_count: row_group.rows,
                    chromosome: mapping.chrom.clone(),
                    min_position,
                    max_position,
                    store: self.store.clone(),
                    base_path: self.base_path.clone(),
                    row_filter_ids: row_filter_ids.clone(),
                    parquet_metadata: self.store.as_ref().map(|_| Arc::clone(&footer.metadata)),
                });
                if count_selected {
                    row_group_footers.push(Arc::clone(&footer.metadata));
                }
            }
        }

        info!(
            "Variant planning stats: files {}/{} selected, row_groups {}/{} selected, est_rows {}/{} selected",
            stats.files_selected,
            stats.files_considered,
            stats.row_groups_selected,
            stats.row_groups_considered,
            stats.estimated_rows_selected,
            stats.estimated_rows_considered
        );

        // Phase 4: re-count each row group in selected variants, so block
        // formation below packs survivors rather than stored rows.
        if let Some(filter) = row_filter_ids.as_ref().filter(|_| count_selected) {
            row_group_metadata_with_positions = self.retain_selected_row_counts(
                row_group_metadata_with_positions,
                &row_group_footers,
                &filter.ids,
            )?;
        }

        Self::form_blocks_from_row_groups(
            row_group_metadata_with_positions,
            &self.metadata.file_mappings,
            block_size,
            request.is_row_group_aligned(),
        )
    }

    fn count_selected_rows(
        &self,
        blocks: &[&BlockMetadata],
        selection: &VariantSelectionPlan,
    ) -> GenericResult<usize> {
        self.count_selected_block_rows(blocks, selection)
            .map(|selected| selected.rows)
    }

    fn dataset_chromosomes(&self) -> Vec<String> {
        let mut seen = std::collections::HashSet::new();
        let mut chromosomes = Vec::new();
        for mapping in &self.metadata.file_mappings {
            if mapping.chrom.is_empty() || !seen.insert(mapping.chrom.clone()) {
                continue;
            }
            chromosomes.push(mapping.chrom.clone());
        }
        chromosomes
    }

    fn genetic_entity_type(&self) -> empiroar_core::genetic_entity_type::GeneticEntityType {
        self.metadata.genetic_entity_type
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Implementation of GenotypeWriter trait for ParquetGenotypeRepository
///
/// This separates write operations from read operations following SOLID principles.
/// The implementation focuses on exporting data from the repository's existing dataset.
impl GenotypeWriter for ParquetGenotypeRepository {
    fn export_filtered_dataset(
        &self,
        filter: &empiroar_identity::variant_utils::VariantFilter,
        output_path: &str,
        description: &str,
    ) -> GenericResult<usize> {
        println!("Filtering and exporting variants...");

        let mut filtered_genotypes = Vec::new();

        // Apply different strategies based on the filter type
        match filter {
            empiroar_identity::variant_utils::VariantFilter::VariantIds(ids) => {
                // For specific variant IDs, use get_by_variant_ids
                let ids_vec: Vec<String> = ids.iter().cloned().collect();
                let iterator = self.get_by_variant_ids(&ids_vec)?;

                for result in iterator {
                    let variants = result?;
                    filtered_genotypes.extend(variants);
                }
            }
            empiroar_identity::variant_utils::VariantFilter::PositionRange {
                chromosome,
                start_pos,
                end_pos,
            } => {
                // For position ranges, use stream_by_position
                let iterator =
                    self.stream_by_position(chromosome, *start_pos as u64, *end_pos as u64)?;

                for result in iterator {
                    let variants = result?;
                    filtered_genotypes.extend(variants);
                }
            }
            empiroar_identity::variant_utils::VariantFilter::Criteria(criteria) => {
                // For criteria-based filtering, use the most efficient strategy based on available constraints
                if let Some(ref variant_ids) = criteria.variant_ids {
                    // If specific variant IDs are given, use get_by_variant_ids for efficiency
                    let ids_vec: Vec<String> = variant_ids.iter().cloned().collect();
                    let iterator = self.get_by_variant_ids(&ids_vec)?;

                    for result in iterator {
                        let variants = result?;
                        // Apply additional criteria filtering beyond variant IDs
                        let additional_filtered: Vec<_> = variants
                            .into_iter()
                            .filter(|v| criteria.matches_variant(&v.variant_id))
                            .collect();
                        filtered_genotypes.extend(additional_filtered);
                    }
                } else if let Some(ref position_ranges) = criteria.position_ranges {
                    // Use position ranges for efficient file-level filtering
                    for range in position_ranges {
                        let iterator = self.stream_by_position(
                            &range.chromosome,
                            range.start_pos as u64,
                            range.end_pos as u64,
                        )?;

                        for result in iterator {
                            let variants = result?;
                            // Apply additional criteria filtering beyond position
                            let additional_filtered: Vec<_> = variants
                                .into_iter()
                                .filter(|v| criteria.matches_variant(&v.variant_id))
                                .collect();
                            filtered_genotypes.extend(additional_filtered);
                        }
                    }
                } else {
                    // No efficient constraint available - stream all variants and filter in memory
                    println!("Warning: Criteria-based filtering without positional constraints requires scanning all variants");
                    let iterator = self.stream_variants(1000, None)?;

                    for result in iterator {
                        let variants = result?;
                        let filtered: Vec<_> = variants
                            .into_iter()
                            .filter(|v| criteria.matches_variant(&v.variant_id))
                            .collect();
                        filtered_genotypes.extend(filtered);
                    }
                }
            }
        }

        println!("Filtered to {} variants", filtered_genotypes.len());

        // Preserve the source dataset's coding contract: exported rows keep their
        // storage orientation flags, so the exported dataset stays in the same
        // tier as the source rather than being mislabeled Tier C.
        let coding = self.metadata.coding();

        // Use the static method to write the filtered genotypes using repository's sample IDs
        Self::create_dataset(
            &filtered_genotypes,
            self.metadata.sample_ids.clone(),
            output_path,
            description,
            None, // use defaults
            None,
            None,
            coding,
        )
    }
}

#[cfg(test)]
#[path = "genetic_entity_repo/tests/test_support.rs"]
mod tests;
