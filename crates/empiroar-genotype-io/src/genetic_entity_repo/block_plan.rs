//! Block-plan types and the row-group position overlap used to decide which
//! files and row groups a plan keeps.

use std::collections::HashMap;
use std::error::Error;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ahash::AHashSet;
use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_identity::variant_utils::RegionalInterval;
use empiroar_storage::s3_io_profiling::{phases as s3_phases, S3IoProfiler};
use log::info;
use object_store::ObjectStore;
use parquet::arrow::arrow_reader::ArrowReaderOptions;

use crate::parquet_utils::ChromosomeFileMapping;

use super::identity::{allowlist_keeps, count_kept_rows, id_only_projection, KeepRow};
use super::loader::{
    object_store_runtime, open_row_group_stream_builder, REMOTE_FOOTER_CONCURRENCY,
    UNSPLIT_BLOCK_VARIANTS,
};
use super::{
    check_cancelled, CachedSampleFilter, GenericResult, GenotypeRepository,
    ParquetGenotypeRepository,
};

/// Convert a `[start_pos, end_pos]` u64 query into the u32 position domain
/// [`RegionalInterval`] uses, or `None` when the query can select nothing.
///
/// Callers spell "to the end of the chromosome" as `u64::MAX`
/// (`QueryBuilder::chromosome`, and the whole-chromosome reads in the wgr
/// tests), so the upper bound saturates instead of truncating — a cast would
/// turn `u64::MAX` into `u32::MAX` by luck and `0x1_0000_0000` into `0`. A start
/// beyond the u32 domain, or a reversed range, selects nothing, which is what
/// the previous per-row `pos >= start && pos <= end` check also produced.
pub(super) fn clamped_regional_interval(
    chromosome: &str,
    start_pos: u64,
    end_pos: u64,
) -> Option<RegionalInterval> {
    if start_pos > end_pos || start_pos > u32::MAX as u64 {
        return None;
    }
    Some(RegionalInterval {
        chromosome: chromosome.to_string(),
        start_pos: start_pos as u32,
        end_pos: end_pos.min(u32::MAX as u64) as u32,
    })
}

pub(super) fn mapping_overlaps_intervals(
    mapping: &ChromosomeFileMapping,
    interval_map: Option<&HashMap<String, Vec<(u32, u32)>>>,
) -> bool {
    range_overlaps_intervals(
        &mapping.chrom,
        mapping.min_pos,
        mapping.max_pos,
        interval_map,
    )
}

pub(super) fn range_overlaps_intervals(
    chromosome: &str,
    min_pos: u32,
    max_pos: u32,
    interval_map: Option<&HashMap<String, Vec<(u32, u32)>>>,
) -> bool {
    let Some(interval_map) = interval_map else {
        return true;
    };
    interval_map.get(chromosome).is_some_and(|intervals| {
        intervals
            .iter()
            .any(|(s, e)| *s <= max_pos && *e >= min_pos)
    })
}

pub(super) fn range_overlaps_positions(
    chromosome: &str,
    min_pos: u32,
    max_pos: u32,
    positions_by_chrom: Option<&HashMap<String, Vec<u32>>>,
) -> bool {
    let Some(positions_by_chrom) = positions_by_chrom else {
        return true;
    };
    let Some(positions) = positions_by_chrom.get(chromosome) else {
        return false;
    };
    if positions.is_empty() {
        return false;
    }
    let idx = positions.partition_point(|p| *p < min_pos);
    idx < positions.len() && positions[idx] <= max_pos
}

pub(super) fn row_group_pos_range_from_metadata(
    metadata: &parquet::file::metadata::ParquetMetaData,
    row_group_idx: usize,
    pos_column_idx: Option<usize>,
) -> Option<(u32, u32)> {
    use parquet::file::statistics::Statistics;

    let pos_column_idx = pos_column_idx?;
    let stats = metadata
        .row_group(row_group_idx)
        .column(pos_column_idx)
        .statistics()?;
    match stats {
        Statistics::Int32(s) => Some((*s.min_opt()? as u32, *s.max_opt()? as u32)),
        Statistics::Int64(s) => Some((*s.min_opt()? as u32, *s.max_opt()? as u32)),
        _ => None,
    }
}

pub(super) fn find_pos_column_idx(
    metadata: &parquet::file::metadata::ParquetMetaData,
) -> Option<usize> {
    metadata
        .file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .position(|col| {
            let path = col.path().parts();
            path.len() == 1 && path[0] == "pos"
        })
}

/// Row group metadata with genomic position information for block formation.
#[derive(Clone)]
pub struct RowGroupMetadataWithPosition {
    /// Raw relative file path from dataset metadata.
    pub file_path: String,
    /// Row group index within the file (0-based).
    pub row_group_index: usize,
    /// Pre-computed sample filter for efficient processing.
    pub cached_sample_filter: Option<CachedSampleFilter>,
    /// Roaring containers the block decode may materialise. `None` decodes
    /// every container. Set by [`GenotypeRepository::plan_blocks`].
    pub decode_scope: Option<crate::container_scope::ContainerScope>,
    /// Rows this row group contributes to block formation.
    ///
    /// The parquet footer count, unless [`Self`] was rewritten by selected-variant
    /// counting. That rewrite replaces this field with the selected-row count and
    /// leaves [`Self::stored_row_count`] as the footer count.
    pub estimated_variant_count: usize,
    /// Parquet footer row count. Unchanged when selected-variant counting rewrites
    /// [`Self::estimated_variant_count`]. Rejection accounting uses this as the
    /// opened-row denominator for a segment that covers the whole row group.
    pub stored_row_count: usize,
    /// Chromosome (e.g. "chr1").
    pub chromosome: String,
    /// Minimum genomic position in this row group.
    pub min_position: u32,
    /// Maximum genomic position in this row group.
    pub max_position: u32,
    /// GCS object store (None for local filesystem).
    pub store: Option<Arc<dyn ObjectStore>>,
    /// Base path for local filesystem (empty for GCS).
    pub base_path: PathBuf,
    /// Optional variant-id allowlist pushed into a parquet `RowFilter`. When a
    /// segment decodes through it, the reader evaluates the membership
    /// predicate on the `id` column and skips deserialisation of the binary
    /// `genotypes` cell for every non-matching row. Built once per analysis
    /// from `VariantSelectionPlan::variant_id_set`; see [`RowGroupIdFilter`]
    /// for which segments it applies to.
    pub row_filter_ids: Option<RowGroupIdFilter>,
    /// Footer already parsed by [`ParquetGenotypeRepository::plan_blocks`],
    /// shared by `Arc` across every selected row group of the same file.
    ///
    /// `Some` on the remote path, where handing it to
    /// `ParquetRecordBatchStreamBuilder::new_with_metadata` is what keeps the
    /// read from re-fetching a footer the planner already paid for. `None` on
    /// the local path, whose reads are served from an open `File` and never
    /// cross the network, and in tests that construct a row group directly.
    pub parquet_metadata: Option<Arc<parquet::file::metadata::ParquetMetaData>>,
}

impl std::fmt::Debug for RowGroupMetadataWithPosition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RowGroupMetadataWithPosition")
            .field("file_path", &self.file_path)
            .field("row_group_index", &self.row_group_index)
            .field("estimated_variant_count", &self.estimated_variant_count)
            .field("stored_row_count", &self.stored_row_count)
            .field("chromosome", &self.chromosome)
            .finish()
    }
}

/// Variant-id allowlist attached to a planned row group. Only
/// [`GenotypeRepository::plan_blocks`] builds one, because the row space its
/// segments are addressed in is decided by how the plan was formed.
#[derive(Clone)]
pub struct RowGroupIdFilter {
    pub(crate) ids: Arc<AHashSet<Arc<str>>>,
    /// Segment offsets and `estimated_variant_count` index rows passing `ids`,
    /// so the pushdown applies to every segment. Otherwise they index stored
    /// rows and the pushdown applies only to a segment covering the whole row
    /// group: a partial segment's post-decode slice would be invalidated by a
    /// filter that drops rows, so that segment enforces `ids` after slicing
    /// instead (see [`RowGroupWithOffset::select_rows`]).
    pub(crate) offsets_count_selected: bool,
}

/// Tracks partial consumption of a row group across blocks.
#[derive(Debug, Clone)]
pub struct RowGroupWithOffset {
    pub metadata: RowGroupMetadataWithPosition,
    /// Starting row offset within this row group.
    pub start_offset: usize,
    /// Number of variants to consume from this row group for this block.
    pub variant_count: usize,
}

impl RowGroupWithOffset {
    /// True when this segment addresses every row the planner counted for the
    /// row group. After selected-variant counting that count is the selected
    /// rows, so this is not "the segment opened every stored row."
    pub fn covers_whole_row_group(&self) -> bool {
        self.start_offset == 0 && self.variant_count == self.metadata.estimated_variant_count
    }

    /// Stored rows this segment opened.
    ///
    /// A segment that covers the planned row group opened the parquet footer
    /// count, which stays in [`RowGroupMetadataWithPosition::stored_row_count`]
    /// after selected-variant counting rewrites `estimated_variant_count`. A
    /// sliced segment opened only `variant_count` stored rows. Position-pruned
    /// row groups are absent from the plan and are not represented here.
    pub fn opened_stored_rows(&self) -> usize {
        if self.covers_whole_row_group() {
            self.metadata.stored_row_count
        } else {
            self.variant_count
        }
    }

    /// The allowlist this segment's decode must push down, if any.
    ///
    /// Pushdown applies when the segment covers a whole row group, or when the
    /// plan counted selected rows (so the offsets already index rows passing the
    /// filter and the pushdown is valid for every segment).
    pub(super) fn decode_id_filter(&self) -> Option<&Arc<AHashSet<Arc<str>>>> {
        let filter = self.metadata.row_filter_ids.as_ref()?;
        (filter.offsets_count_selected || self.covers_whole_row_group()).then_some(&filter.ids)
    }

    /// The allowlist a partial, uncounted segment must enforce *after* slicing.
    ///
    /// Such a segment is decoded without the pushdown — its `start_offset` /
    /// `variant_count` index stored rows, which a row-dropping `RowFilter` would
    /// invalidate — so the id set is instead applied to the decoded slice. This
    /// is what makes "a plan carrying a variant-id set never yields a row outside
    /// that set" an invariant of the decoder itself, independent of whether the
    /// caller re-filters downstream. Returns `None` for a whole
    /// segment (already filtered by pushdown) and for a counted plan (offsets
    /// index selected rows, so the pushdown already fired on every segment).
    pub(super) fn post_slice_id_filter(&self) -> Option<&Arc<AHashSet<Arc<str>>>> {
        let filter = self.metadata.row_filter_ids.as_ref()?;
        (!filter.offsets_count_selected && !self.covers_whole_row_group()).then_some(&filter.ids)
    }

    /// This segment's rows, restricted to the plan's variant-id set.
    ///
    /// Slices `decoded` to the segment's stored-row window first (which keeps the
    /// `start_offset` / `variant_count` arithmetic valid), then — for a partial,
    /// uncounted segment whose decode could not push the filter down — retains
    /// only rows whose id the set admits. Every decode path routes its slice
    /// through here so none can disagree about which rows a selection permits.
    pub(super) fn select_rows<T: Clone>(
        &self,
        decoded: &[T],
        id_of: impl Fn(&T) -> &str,
    ) -> Vec<T> {
        let start = self.start_offset.min(decoded.len());
        let end = (self.start_offset + self.variant_count).min(decoded.len());
        let sliced = &decoded[start..end];
        match self.post_slice_id_filter() {
            Some(ids) => sliced
                .iter()
                .filter(|row| ids.contains(id_of(row)))
                .cloned()
                .collect(),
            None => sliced.to_vec(),
        }
    }

    /// Whether decode may legitimately yield fewer rows than `variant_count`.
    ///
    /// True whenever an uncounted filter is present: a whole segment drops
    /// non-matching rows via the pushdown, and a partial segment drops them via
    /// [`Self::select_rows`]. A counted plan indexes selected rows exactly, so it
    /// never drops.
    pub(super) fn decode_may_drop_rows(&self) -> bool {
        self.metadata
            .row_filter_ids
            .as_ref()
            .is_some_and(|filter| !filter.offsets_count_selected)
    }
}

/// One row group of a file as block planning sees it, read from its
/// footer by [`Self::from_footer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowGroupRows {
    pub(crate) index: usize,
    pub(crate) rows: usize,
    pub(crate) position_range: Option<(u32, u32)>,
}

impl RowGroupRows {
    /// Its index in the file.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Rows it contributes to blocks.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Its minimum and maximum position from the footer's `pos`
    /// statistics. Without them the row group is ordered, and pruned, by its
    /// file's range.
    pub fn position_range(&self) -> Option<(u32, u32)> {
        self.position_range
    }

    /// Every row group of a footer, in index order: its row count and its
    /// `pos` statistics range. Block planning and the GWAS block sizing
    /// both read footers through this.
    pub fn from_footer(metadata: &parquet::file::metadata::ParquetMetaData) -> Vec<Self> {
        let pos_column_idx = find_pos_column_idx(metadata);
        (0..metadata.num_row_groups())
            .map(|index| RowGroupRows {
                index,
                rows: metadata.row_group(index).num_rows().max(0) as usize,
                position_range: row_group_pos_range_from_metadata(metadata, index, pos_column_idx),
            })
            .collect()
    }
}

impl AsRef<RowGroupRows> for RowGroupRows {
    fn as_ref(&self) -> &RowGroupRows {
        self
    }
}

/// Rows `offset..offset + rows` of `row_group` of `file`, in one block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedSegment<'a, R> {
    pub(crate) file: &'a ChromosomeFileMapping,
    pub(crate) row_group: &'a R,
    pub(crate) offset: usize,
    pub(crate) rows: usize,
}

impl<'a, R> PlannedSegment<'a, R> {
    /// The file the row group is in.
    pub fn file(&self) -> &'a ChromosomeFileMapping {
        self.file
    }

    /// The row group as the caller gave it.
    pub fn row_group(&self) -> &'a R {
        self.row_group
    }

    /// The first of its rows the block reads.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// The rows the block reads from it.
    pub fn rows(&self) -> usize {
        self.rows
    }
}

/// The blocks [`GenotypeRepository::plan_blocks`] forms over the files of
/// `mappings` that `row_groups` names (by path), each with the row groups
/// to plan (any of them, in index order; a row group left out is not
/// planned): those files, one mapping per path as an opened repository's
/// metadata holds, sorted stably by `(chromosome, min_pos)`; their row
/// groups in file order, each at its own minimum position or its file's,
/// sorted stably by `(chromosome, that position)`; packed into blocks of
/// `block_size` rows that split a row group at a block boundary, a block
/// ending at each change of chromosome. With `row_group_aligned` a row
/// group is taken whole, so `block_size` is a lower bound. Each segment
/// borrows the caller's row group, so a caller reaches what it attached
/// to it. `plan_blocks` forms its blocks through this.
pub fn plan_block_segments<'a, R: AsRef<RowGroupRows>>(
    mappings: &'a [ChromosomeFileMapping],
    row_groups: &'a HashMap<&str, Vec<R>>,
    block_size: NonZeroUsize,
    row_group_aligned: bool,
) -> Vec<Vec<PlannedSegment<'a, R>>> {
    let mut files: Vec<(&ChromosomeFileMapping, &Vec<R>)> = mappings
        .iter()
        .filter_map(|mapping| {
            row_groups
                .get(mapping.file_path.as_str())
                .map(|groups| (mapping, groups))
        })
        .collect();
    files.sort_by(|(a, _), (b, _)| {
        empiroar_core::chromosome::compare(&a.chrom, &b.chrom).then(a.min_pos.cmp(&b.min_pos))
    });
    let mut planned = Vec::new();
    let mut origin = Vec::new();
    for (file, groups) in files {
        debug_assert!(
            groups
                .windows(2)
                .all(|pair| pair[0].as_ref().index < pair[1].as_ref().index),
            "row groups of '{}' are planned in index order",
            file.file_path
        );
        for group in groups {
            let rows = group.as_ref();
            planned.push(PlannedRowGroup {
                chromosome: &file.chrom,
                min_position: rows.position_range.map_or(file.min_pos, |(min, _)| min),
                rows: rows.rows,
            });
            origin.push((file, group));
        }
    }
    pack_row_groups(&planned, block_size, row_group_aligned)
        .into_iter()
        .map(|block| {
            block
                .into_iter()
                .map(|segment| {
                    let (file, row_group) = origin[segment.group];
                    PlannedSegment {
                        file,
                        row_group,
                        offset: segment.offset,
                        rows: segment.rows,
                    }
                })
                .collect()
        })
        .collect()
}

/// One row group as block formation sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlannedRowGroup<'a> {
    pub(crate) chromosome: &'a str,
    /// The order blocks take.
    pub(crate) min_position: u32,
    /// Rows it contributes to blocks.
    pub(crate) rows: usize,
}

/// Rows `offset..offset + rows` of one row group, in one block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockSegment {
    /// Index of the row group in the slice given to [`pack_row_groups`].
    pub(crate) group: usize,
    pub(crate) offset: usize,
    pub(crate) rows: usize,
}

/// `groups`, given in file order, sorted stably by `(chromosome,
/// min_position)` and packed into blocks of `block_size` rows that split a
/// row group at a block boundary, a block ending at each change of
/// chromosome. With `row_group_aligned` a row group is taken whole, so
/// `block_size` is a lower bound.
pub(crate) fn pack_row_groups(
    groups: &[PlannedRowGroup<'_>],
    block_size: NonZeroUsize,
    row_group_aligned: bool,
) -> Vec<Vec<BlockSegment>> {
    let block_size = block_size.get();
    let mut order: Vec<usize> = (0..groups.len()).collect();
    order.sort_by(|&a, &b| {
        empiroar_core::chromosome::compare(groups[a].chromosome, groups[b].chromosome)
            .then(groups[a].min_position.cmp(&groups[b].min_position))
    });
    let mut blocks = Vec::new();
    let mut block: Vec<BlockSegment> = Vec::new();
    let mut block_rows = 0;
    let mut chromosome: Option<&str> = None;
    for group in order {
        let PlannedRowGroup {
            chromosome: group_chromosome,
            rows,
            ..
        } = groups[group];
        if chromosome.is_some_and(|current| current != group_chromosome) && !block.is_empty() {
            blocks.push(std::mem::take(&mut block));
            block_rows = 0;
        }
        chromosome = Some(group_chromosome);
        let mut offset = 0;
        while offset < rows {
            let take = if row_group_aligned {
                rows - offset
            } else {
                (rows - offset).min(block_size - block_rows)
            };
            block.push(BlockSegment {
                group,
                offset,
                rows: take,
            });
            block_rows += take;
            offset += take;
            if block_rows >= block_size {
                blocks.push(std::mem::take(&mut block));
                block_rows = 0;
            }
        }
    }
    if !block.is_empty() {
        blocks.push(block);
    }
    blocks
}

/// Block plan: describes which row group segments form a fixed-size block.
#[derive(Debug, Clone)]
pub struct BlockMetadata {
    pub row_groups: Vec<RowGroupWithOffset>,
    pub block_index: usize,
    pub total_variants: usize,
    /// Cumulative global start SNP position.
    pub global_start_snp: usize,
    /// Cumulative global end SNP position (exclusive).
    pub global_end_snp: usize,
    pub chromosome: String,
}

/// Domain-level inputs for [`GenotypeRepository::plan_blocks`]. Carries no
/// storage-layer concepts; physical pruning decisions belong to the
/// implementation. Construct via `BlockPlanRequest::new(block_size)` and
/// chain optional builder methods.
///
/// `Default` is intentionally not derived: a block size of 0 would stall
/// block formation, so the constructor, which refuses it, is the only entry
/// point.
#[derive(Debug, Clone, Copy)]
pub struct BlockPlanRequest<'a> {
    sample_filter: Option<&'a [String]>,
    /// Master-space samples whose roaring containers the decode may keep.
    /// `None` means "derive from the sample filter, or decode in full."
    decode_scope: Option<&'a Bitmap>,
    block_size: NonZeroUsize,
    selection_plan: Option<&'a VariantSelectionPlan>,
    row_group_aligned: bool,
    count_selected_variants: bool,
}

impl<'a> BlockPlanRequest<'a> {
    /// Panics when `block_size` is 0: no block can be formed of no rows.
    /// Callers refuse 0 before they get here: GWAS and WGR `--block-size`
    /// and sample-qc and variant-qc `--batch-size` at the CLI (`1..`) and
    /// again when their run starts (a Python config skips the CLI); PCA,
    /// GRM, KING and projection in their config validation; every other
    /// caller passes a constant or a size clamped to at least 1.
    pub fn new(block_size: usize) -> Self {
        Self {
            sample_filter: None,
            decode_scope: None,
            block_size: NonZeroUsize::new(block_size)
                .expect("BlockPlanRequest: a block holds at least one row"),
            selection_plan: None,
            row_group_aligned: false,
            count_selected_variants: false,
        }
    }

    /// Count `block_size` in variants kept by the selection plan's variant-id
    /// set instead of in stored variants, so the blocks match those of a dataset
    /// holding only the kept variants: `total_variants` and the global SNP
    /// range are exact, and no block is empty.
    ///
    /// Costs an id-only scan of every candidate variant at plan time. No effect
    /// when the plan carries no variant-id set. Combined with
    /// [`Self::row_group_aligned`], `block_size` is a lower bound on kept
    /// variants per block.
    pub fn count_selected_variants(mut self, enabled: bool) -> Self {
        self.count_selected_variants = enabled;
        self
    }

    /// Form blocks out of *whole* row groups instead of slicing row groups at
    /// block boundaries, treating `block_size` as a lower bound rather than an
    /// exact one.
    ///
    /// This exists for one reason: an id-allowlist `RowFilter` is only pushed
    /// down for segments that cover a complete row group, because a partial
    /// segment is served by slicing `start_offset .. start_offset +
    /// variant_count` out of the decoded rows and a filter that drops rows
    /// invalidates that arithmetic. So whenever `block_size` is not a multiple of
    /// the panel's row-group size — which is the normal case — every block
    /// boundary lands mid-row-group and *both* of the row groups it touches lose
    /// their pushdown, decoding every genotype payload in them.
    ///
    /// The waste is severe for a sparse allowlist. Clumping a working set of
    /// ~0.7% of the panel with 4096-variant blocks over 1000-variant row groups
    /// leaves roughly 40% of touched row groups unfiltered, which measured as 42x
    /// more genotype payload materialised than the working set actually needed.
    ///
    /// Aligning removes the partial segments, so every row group keeps its
    /// pushdown. With `block_size == 1` each block is exactly one row group:
    /// the flush after taking the group whole ends the block. A larger
    /// `block_size` yields sizes in `[block_size, block_size + max_rg)`. That
    /// range is harmless where a block is a unit of decode batching — but callers
    /// that rely on exact `total_variants` per block, or on `global_start_snp`
    /// landing at a specific multiple, should stay unaligned.
    ///
    /// Under [`Self::count_selected_variants`] every segment keeps the pushdown,
    /// so alignment only coarsens the blocks there.
    pub fn row_group_aligned(mut self, aligned: bool) -> Self {
        self.row_group_aligned = aligned;
        self
    }

    pub fn with_sample_filter(mut self, ids: &'a [String]) -> Self {
        self.sample_filter = Some(ids);
        self
    }

    /// Restrict roaring deserialization to the containers `samples` touches.
    ///
    /// The bitmap is in master-index space. A scope that covers every container
    /// the dataset can occupy collapses to a full decode. When this is unset,
    /// [`GenotypeRepository::plan_blocks`] decodes every container and a sample
    /// filter only remaps. A caller that counts an absent bit as hom-ref must
    /// leave this unset.
    pub fn with_decode_scope(mut self, samples: &'a Bitmap) -> Self {
        self.decode_scope = Some(samples);
        self
    }

    pub fn with_selection_plan(mut self, plan: &'a VariantSelectionPlan) -> Self {
        self.selection_plan = Some(plan);
        self
    }

    /// Convenience for callers that already hold an `Option<&VariantSelectionPlan>`
    /// (e.g. `variant_filter` after applying `pruning_hint`, or
    /// `gwas/streaming_runner` after merging effective chromosomes). Avoids an
    /// outer `match` at every call site.
    pub fn with_selection_plan_opt(mut self, plan: Option<&'a VariantSelectionPlan>) -> Self {
        self.selection_plan = plan;
        self
    }

    pub fn sample_filter(&self) -> Option<&[String]> {
        self.sample_filter
    }

    pub fn decode_scope(&self) -> Option<&Bitmap> {
        self.decode_scope
    }

    pub fn block_size(&self) -> NonZeroUsize {
        self.block_size
    }

    pub fn selection_plan(&self) -> Option<&VariantSelectionPlan> {
        self.selection_plan
    }

    pub fn is_row_group_aligned(&self) -> bool {
        self.row_group_aligned
    }

    pub fn counts_selected_variants(&self) -> bool {
        self.count_selected_variants
    }
}

/// A planned row group with its metadata, for [`plan_block_segments`].
struct PlannedMetadata<'a> {
    rows: RowGroupRows,
    metadata: &'a RowGroupMetadataWithPosition,
}

impl AsRef<RowGroupRows> for PlannedMetadata<'_> {
    fn as_ref(&self) -> &RowGroupRows {
        &self.rows
    }
}

/// Static methods for block formation and processing.
impl ParquetGenotypeRepository {
    /// Pack row groups of `files` into fixed-size blocks, splitting row
    /// groups across block boundaries and flushing at chromosome
    /// transitions: [`plan_block_segments`] over each row group's position
    /// and rows, each segment carrying its row group's metadata.
    ///
    /// When `row_group_aligned` is set the split is suppressed: a row group is
    /// always taken whole, so `target_block_size` becomes a lower bound. See
    /// [`BlockPlanRequest::row_group_aligned`] for why that matters to allowlist
    /// pushdown.
    pub(super) fn form_blocks_from_row_groups(
        row_groups: Vec<RowGroupMetadataWithPosition>,
        files: &[ChromosomeFileMapping],
        target_block_size: NonZeroUsize,
        row_group_aligned: bool,
    ) -> GenericResult<Vec<BlockMetadata>> {
        check_cancelled()?;
        let mut rows_by_file: HashMap<&str, Vec<PlannedMetadata<'_>>> = HashMap::new();
        for row_group in &row_groups {
            rows_by_file
                .entry(row_group.file_path.as_str())
                .or_default()
                .push(PlannedMetadata {
                    rows: RowGroupRows {
                        index: row_group.row_group_index,
                        rows: row_group.estimated_variant_count,
                        position_range: Some((row_group.min_position, row_group.max_position)),
                    },
                    metadata: row_group,
                });
        }
        let mut global_snp_position = 0;
        let blocks: Vec<BlockMetadata> =
            plan_block_segments(files, &rows_by_file, target_block_size, row_group_aligned)
                .into_iter()
                .enumerate()
                .map(|(block_index, segments)| {
                    let total_variants: usize = segments.iter().map(|segment| segment.rows).sum();
                    let block = BlockMetadata {
                        chromosome: segments[0].file.chrom.clone(),
                        row_groups: segments
                            .iter()
                            .map(|segment| RowGroupWithOffset {
                                metadata: segment.row_group.metadata.clone(),
                                start_offset: segment.offset,
                                variant_count: segment.rows,
                            })
                            .collect(),
                        block_index,
                        total_variants,
                        global_start_snp: global_snp_position,
                        global_end_snp: global_snp_position + total_variants,
                    };
                    global_snp_position += total_variants;
                    block
                })
                .collect();

        let total_variants: usize = blocks.iter().map(|b| b.total_variants).sum();
        info!(
            "Block formation: {} blocks (avg {} variants/block, {} total variants)",
            blocks.len(),
            if blocks.is_empty() {
                0
            } else {
                total_variants / blocks.len()
            },
            total_variants
        );

        Ok(blocks)
    }
}

impl ParquetGenotypeRepository {
    /// Plan one whole-row-group block per row group selected by `plan`.
    ///
    /// The id- and interval-oriented reads share this so they inherit
    /// [`GenotypeRepository::plan_blocks`]: footer-only planning, file min/max
    /// prefiltering, row-group statistics pruning and — for a plan carrying a
    /// variant-id set — the parquet `RowFilter` pushdown. Only the selected row
    /// groups' selected column chunks cross the network, where the previous
    /// implementation downloaded each candidate file whole.
    pub(crate) fn plan_row_group_blocks(
        &self,
        plan: &VariantSelectionPlan,
    ) -> GenericResult<Vec<BlockMetadata>> {
        let request = BlockPlanRequest::new(UNSPLIT_BLOCK_VARIANTS).with_selection_plan(plan);
        Ok(Self::split_blocks_by_row_group(
            GenotypeRepository::plan_blocks(self, &request)?,
        ))
    }

    /// Re-chunk a whole-row-group block plan into one block per row group.
    ///
    /// `plan_blocks` packs row groups up to the requested block size, so the
    /// unbounded request [`plan_row_group_blocks`](Self::plan_row_group_blocks)
    /// makes yields one block per chromosome. Splitting it back out bounds a
    /// streaming caller's peak memory at one row group instead of a whole locus.
    /// Segments are moved, not resliced, so every segment stays full and the
    /// `RowFilter` pushdown guard in
    /// [`Self::process_block_oriented_from_metadata`] keeps applying.
    pub(super) fn split_blocks_by_row_group(blocks: Vec<BlockMetadata>) -> Vec<BlockMetadata> {
        let mut split = Vec::new();
        let mut global_snp_position = 0;
        for block in blocks {
            for segment in block.row_groups {
                let total_variants = segment.variant_count;
                split.push(BlockMetadata {
                    chromosome: segment.metadata.chromosome.clone(),
                    row_groups: vec![segment],
                    block_index: split.len(),
                    total_variants,
                    global_start_snp: global_snp_position,
                    global_end_snp: global_snp_position + total_variants,
                });
                global_snp_position += total_variants;
            }
        }
        split
    }

    /// Decode one planned block, keeping only rows on `chromosome` whose
    /// position falls in `[start_pos, end_pos]`.
    ///
    /// Row-group statistics prune whole row groups, never individual rows, so a
    /// block straddling an interval edge still needs per-row positions. They come
    /// from the same read as the genotypes — `process_block_genotype_batch`
    /// projects `chrom`/`pos` alongside the payload — rather than from a second
    /// identity-only read, which would double the request count on exactly the
    /// narrow-interval queries this path exists to make cheap. A block whose
    /// statistics already prove every row is inside the interval skips those
    /// columns entirely and uses the narrow genotype projection.
    pub(super) fn block_genotypes_in_interval(
        block: &BlockMetadata,
        chromosome: &str,
        start_pos: u32,
        end_pos: u32,
    ) -> GenericResult<Vec<ETXRoaringGenotype>> {
        if Self::block_positions_within_interval(block, chromosome, start_pos, end_pos) {
            return Self::process_block_from_metadata(block);
        }
        Ok(Self::process_block_genotype_batch(block)?
            .rows
            .into_iter()
            .filter(|row| {
                let metadata = row.metadata();
                metadata.chrom == chromosome && metadata.pos >= start_pos && metadata.pos <= end_pos
            })
            .map(|row| row.into_parts().2)
            .collect())
    }

    /// True when every row group in `block` lies wholly inside the interval,
    /// according to the position statistics `plan_blocks` read from the footer.
    /// Statistics are absolute bounds, so this is a sound proof that no row needs
    /// filtering; when they are absent `plan_blocks` substitutes the (wider) file
    /// bounds, which can only make this conservative.
    fn block_positions_within_interval(
        block: &BlockMetadata,
        chromosome: &str,
        start_pos: u32,
        end_pos: u32,
    ) -> bool {
        block.row_groups.iter().all(|segment| {
            segment.metadata.chromosome == chromosome
                && segment.metadata.min_position >= start_pos
                && segment.metadata.max_position <= end_pos
        })
    }

    /// Replace each row group's stored row count with the number of its rows
    /// passing `ids`, dropping row groups with none. `footers[i]` is the
    /// Phase 2 footer of `row_groups[i]`'s file, so no read re-fetches one.
    pub(super) fn retain_selected_row_counts(
        &self,
        row_groups: Vec<RowGroupMetadataWithPosition>,
        footers: &[Arc<parquet::file::metadata::ParquetMetaData>],
        ids: &AHashSet<Arc<str>>,
    ) -> GenericResult<Vec<RowGroupMetadataWithPosition>> {
        let targets: Vec<CountTarget<'_>> = row_groups.iter().zip(footers).collect();
        let counts = self.count_rows(&targets, &|column, row| allowlist_keeps(column, row, ids))?;
        let considered = row_groups.len();
        let selected: Vec<RowGroupMetadataWithPosition> = row_groups
            .into_iter()
            .zip(counts)
            .filter(|&(_, count)| count > 0)
            .map(|(mut row_group, count)| {
                row_group.estimated_variant_count = count;
                row_group
            })
            .collect();
        info!(
            "Selected-variant counting: {}/{} row groups keep {} variants",
            selected.len(),
            considered,
            selected
                .iter()
                .map(|row_group| row_group.estimated_variant_count)
                .sum::<usize>()
        );
        Ok(selected)
    }

    /// Rows of `blocks` that `selection.matches_variant_id` keeps: the rows a
    /// decode of them keeps after that post-decode filter. `blocks` must be
    /// every [`BlockMetadata`] of the chromosomes counted, from one
    /// [`GenotypeRepository::plan_blocks`] call: those cover each row group
    /// they touch whole, and each row group is counted whole.
    ///
    /// Without a row-level filter (id list or interval) every row counts, and
    /// no file is opened. With one, each file's footer is read once and every
    /// row group reads its id column: the filter parses each id, and no
    /// footer statistic proves that every id in a row group parses to a
    /// position inside an interval.
    pub(super) fn count_selected_block_rows(
        &self,
        blocks: &[&BlockMetadata],
        selection: &VariantSelectionPlan,
    ) -> GenericResult<SelectedRows> {
        use arrow::array::Array;

        let mut covered: HashMap<(&str, usize), (&RowGroupMetadataWithPosition, usize)> =
            HashMap::new();
        let mut order = Vec::new();
        for segment in blocks.iter().flat_map(|block| &block.row_groups) {
            let key = (
                segment.metadata.file_path.as_str(),
                segment.metadata.row_group_index,
            );
            let (_, rows) = covered.entry(key).or_insert_with(|| {
                order.push(key);
                (&segment.metadata, 0)
            });
            *rows += segment.variant_count;
        }
        let row_groups: Vec<&RowGroupMetadataWithPosition> = order
            .into_iter()
            .map(|key| {
                let (row_group, rows) = covered[&key];
                if rows == row_group.estimated_variant_count {
                    Ok(row_group)
                } else {
                    Err(format!(
                        "internal error: the blocks cover {rows} of the {} rows of row group {} \
                         of '{}'",
                        row_group.estimated_variant_count,
                        row_group.row_group_index,
                        row_group.file_path
                    ))
                }
            })
            .collect::<Result<_, _>>()?;
        let interval_map = selection.regional_interval_map();
        let filters_ids = selection.variant_id_set().is_some() || selection.allowlist().is_some();
        if !filters_ids && interval_map.is_none() {
            return Ok(SelectedRows {
                rows: row_groups.iter().map(|rg| rg.stored_row_count).sum(),
                row_groups_read: 0,
            });
        }
        let footers = self.footers_by_file(&row_groups)?;
        let targets: Vec<CountTarget<'_>> = row_groups
            .iter()
            .map(|row_group| (*row_group, &footers[row_group.file_path.as_str()]))
            .collect();
        let read = self.count_rows(&targets, &|column, row| {
            column.is_valid(row) && selection.matches_variant_id(column.value(row), interval_map)
        })?;
        Ok(SelectedRows {
            rows: read.into_iter().sum(),
            row_groups_read: targets.len(),
        })
    }

    /// Each file's footer, parsed once: the planner's copy on the remote
    /// path, read from the file on the local one.
    fn footers_by_file<'a>(
        &self,
        row_groups: &[&'a RowGroupMetadataWithPosition],
    ) -> GenericResult<HashMap<&'a str, Arc<parquet::file::metadata::ParquetMetaData>>> {
        use parquet::arrow::arrow_reader::ArrowReaderMetadata;

        let mut footers = HashMap::new();
        for row_group in row_groups {
            let file_path = row_group.file_path.as_str();
            if footers.contains_key(file_path) {
                continue;
            }
            let footer = match &row_group.parquet_metadata {
                Some(footer) => Arc::clone(footer),
                None => {
                    check_cancelled()?;
                    let full_path = self.base_path.join(file_path);
                    let file = std::fs::File::open(&full_path)
                        .map_err(|e| format!("Failed to open '{}': {}", full_path.display(), e))?;
                    Arc::clone(
                        ArrowReaderMetadata::load(&file, ArrowReaderOptions::new())?.metadata(),
                    )
                }
            };
            footers.insert(file_path, footer);
        }
        Ok(footers)
    }

    /// Rows `keep` keeps in each target row group, reading its id column only.
    fn count_rows(
        &self,
        targets: &[CountTarget<'_>],
        keep: &KeepRow<'_>,
    ) -> GenericResult<Vec<usize>> {
        check_cancelled()?;
        match self.store.as_ref() {
            Some(store) => Self::count_selected_rows_remote(store, targets, keep),
            None => Self::count_selected_rows_local(&self.base_path, targets, keep),
        }
    }

    fn count_selected_rows_local(
        base_path: &Path,
        targets: &[CountTarget<'_>],
        keep: &KeepRow<'_>,
    ) -> GenericResult<Vec<usize>> {
        use rayon::prelude::*;

        // `Box<dyn Error>` is not `Send`, so errors cross the rayon boundary as `String`.
        targets
            .par_iter()
            .map(|&(row_group, footer)| {
                Self::count_row_group_selected_local(base_path, row_group, footer, keep)
                    .map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>, String>>()
            .map_err(Into::into)
    }

    fn count_row_group_selected_local(
        base_path: &Path,
        row_group: &RowGroupMetadataWithPosition,
        footer: &Arc<parquet::file::metadata::ParquetMetaData>,
        keep: &KeepRow<'_>,
    ) -> GenericResult<usize> {
        use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};

        check_cancelled()?;
        let file_path = row_group.file_path.as_str();
        let full_path = base_path.join(file_path);
        let file = std::fs::File::open(&full_path)
            .map_err(|e| format!("Failed to open '{}': {}", full_path.display(), e))?;
        let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(
            file,
            ArrowReaderMetadata::try_new(Arc::clone(footer), ArrowReaderOptions::new())?,
        );
        let projection = id_only_projection(builder.parquet_schema());
        let reader = builder
            .with_projection(projection)
            .with_row_groups(vec![row_group.row_group_index])
            .build()
            .map_err(|e| format!("Failed to build reader for '{file_path}': {e}"))?;
        let mut count = 0;
        for batch in reader {
            let batch =
                batch.map_err(|e| format!("Failed to read batch from '{file_path}': {e}"))?;
            count += count_kept_rows(&batch, keep)?;
        }
        Ok(count)
    }

    fn count_selected_rows_remote(
        store: &Arc<dyn ObjectStore>,
        targets: &[CountTarget<'_>],
        keep: &KeepRow<'_>,
    ) -> GenericResult<Vec<usize>> {
        use futures::stream::{self, StreamExt, TryStreamExt};

        let store =
            S3IoProfiler::global().observe(Arc::clone(store), s3_phases::ROW_GROUP_IDENTITIES);
        let store = &store;
        object_store_runtime()?.block_on(async move {
            let mut counts: Vec<(usize, usize)> = stream::iter(targets.iter().enumerate())
                .map(|(idx, &(row_group, footer))| async move {
                    let count =
                        Self::count_row_group_selected_remote(store, row_group, footer, keep)
                            .await?;
                    Ok::<_, Box<dyn Error>>((idx, count))
                })
                .buffer_unordered(REMOTE_FOOTER_CONCURRENCY)
                .try_collect()
                .await?;
            counts.sort_unstable_by_key(|&(idx, _)| idx);
            Ok(counts.into_iter().map(|(_, count)| count).collect())
        })
    }

    async fn count_row_group_selected_remote(
        store: &Arc<dyn ObjectStore>,
        row_group: &RowGroupMetadataWithPosition,
        footer: &Arc<parquet::file::metadata::ParquetMetaData>,
        keep: &KeepRow<'_>,
    ) -> GenericResult<usize> {
        use futures::StreamExt;
        use object_store::path::Path as ObjectPath;
        use parquet::arrow::async_reader::SpawnedReader;

        check_cancelled()?;
        let file_path = row_group.file_path.as_str();
        let row_group_index = row_group.row_group_index;
        let reader = SpawnedReader::new(
            crate::parquet_async::ObjectStoreParquetReader::new(
                Arc::clone(store),
                ObjectPath::from(file_path),
            ),
            object_store_runtime()?.handle().clone(),
        );
        let builder = open_row_group_stream_builder(
            reader,
            file_path,
            Some(footer),
            ArrowReaderOptions::new(),
        )
        .await?;
        let projection = id_only_projection(builder.parquet_schema());
        let mut stream = builder
            .with_projection(projection)
            .with_row_groups(vec![row_group_index])
            .build()
            .map_err(|e| format!("Failed to build stream for '{file_path}': {e}"))?;
        let mut count = 0;
        while let Some(batch) = stream.next().await {
            let batch =
                batch.map_err(|e| format!("Failed to read batch from '{file_path}': {e}"))?;
            count += count_kept_rows(&batch, keep)?;
        }
        Ok(count)
    }
}

/// A row group to count, with its file's footer.
type CountTarget<'a> = (
    &'a RowGroupMetadataWithPosition,
    &'a Arc<parquet::file::metadata::ParquetMetaData>,
);

/// What [`ParquetGenotypeRepository::count_selected_block_rows`] counted.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct SelectedRows {
    pub(super) rows: usize,
    /// Row groups whose id column was read.
    pub(super) row_groups_read: usize,
}
