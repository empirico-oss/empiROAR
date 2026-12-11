//! The widest phenotype slice a memory budget fits, from the run's shape.

use std::collections::{HashMap, HashSet};
use std::error::Error;

use log::{info, warn};

use empiroar_genotype_io::genetic_entity_repo::{
    plan_block_segments, ParquetGenotypeRepository, PlannedSegment, RowGroupRows,
};
use empiroar_genotype_io::parquet_utils::ChromosomeFileMapping;
use empiroar_repos::phenotype_repo::{PhenotypeRepository, PhenotypeType};
use empiroar_repos::sample_intersection::PhenotypeAvailability;
use empiroar_runtime::run_metadata::detect_usable_ram_bytes;

use super::inputs::{InputsError, OpenedCohort, OpenedInputs};
use super::GwasConfig;
use crate::metadata::{BudgetEstimate, SchedulingEstimate, SliceWidthSource};
use crate::slice_cost_model::{
    BlockFootprint, MemoryBudget, RowGroupDecode, SliceCostModel, SliceShape,
};
use empiroar_identity::sample_set_config::{
    MultiAncestrySampleSetConfig, SampleSetVariantQcConfig,
};

/// Genotype footers read at once to size the decoded blocks.
const FOOTER_READ_CONCURRENCY: usize = 16;
/// Genotype footers held at once to size the decoded blocks.
const FOOTER_CHUNK: usize = 256;

const MIB: f64 = (1u64 << 20) as f64;

/// Measured peaks check the estimates in #1661.
const UNCHECKED: &str = "(estimate not yet checked against measured peaks)";

/// What a budget admits.
#[derive(Debug)]
pub(super) struct BudgetDecision {
    pub(super) schedule: SchedulingEstimate,
    pub(super) pass_scan_budget: usize,
}

/// The width `budget` admits for the run `inputs` and `cohort` describe,
/// logged, or a refusal.
pub(super) fn decide(
    budget: MemoryBudget,
    config: &GwasConfig,
    inputs: &OpenedInputs,
    cohort: &OpenedCohort,
) -> Result<BudgetDecision, InputsError> {
    decide_budget(
        budget,
        inputs.phenotype_count(),
        || slice_shape(config, inputs, cohort),
        detect_usable_ram_bytes,
    )
}

/// The widest slice `budget` fits and the availability pass budget it
/// leaves, or a refusal. `usable` (detected memory) is read only for
/// `auto`; an `auto` that cannot detect memory, like a budget the run
/// cannot meet, is a budget refusal.
pub(super) fn decide_budget(
    budget: MemoryBudget,
    phenotypes: usize,
    shape: impl FnOnce() -> Result<SliceShape, Box<dyn Error>>,
    usable: impl FnOnce() -> Option<u64>,
) -> Result<BudgetDecision, InputsError> {
    let budget_bytes = budget
        .bytes(usable)
        .map_err(|error| InputsError::Budget(error.into()))?;
    let model = SliceCostModel::new(shape().map_err(InputsError::Failed)?);
    let plan = model
        .plan(budget_bytes)
        .map_err(|error| InputsError::Budget(format!("{error} {UNCHECKED}").into()))?;
    let width = plan.width.get();
    let demand = model.pass_footer_demand();
    let capped = model.capped_pass(plan.pass_scan_budget);
    let held_mib = capped.map_or(demand, |capped| capped.held_bytes) as f64 / MIB;
    let demand_mib = demand as f64 / MIB;
    info!(
        "Phenotype slices: width {width} over {phenotypes} phenotype(s), up to {} pass(es), \
         from --memory-budget {budget}; estimated peak {}; the availability pass holds \
         {held_mib:.1} of {demand_mib:.1} MiB of phenotype footers, estimated peak {} {UNCHECKED}",
        phenotypes.div_ceil(width),
        plan.scan,
        plan.union_pass,
    );
    if let Some(capped) = capped {
        warn!(
            "--memory-budget {budget} caps the availability pass at {:.1} MiB of phenotype \
             footers: it holds {held_mib:.1} of {demand_mib:.1} MiB; {} of {} phenotype \
             shard(s) do not fit and are reopened by each availability load that reads them, \
             at most {} reopen(s) {UNCHECKED}",
            plan.pass_scan_budget as f64 / MIB,
            capped.unheld,
            capped.shards,
            capped.reopens,
        );
    }
    let preferred = model.preferred_min_width();
    if width < preferred {
        info!(
            "--memory-budget {budget} fits {width} phenotype(s) per slice, below \
             min(phenotypes, 2 x threads) = {preferred}, so some workers may idle"
        );
    }
    let estimate = BudgetEstimate {
        budget_bytes,
        baseline_bytes: plan.scan.baseline_bytes(),
        per_phenotype_bytes: plan.scan.per_phenotype_bytes(),
        availability_pass_bytes: plan.union_pass.bytes(),
    };
    Ok(BudgetDecision {
        schedule: SchedulingEstimate {
            source: if budget.is_auto() {
                SliceWidthSource::Auto(estimate)
            } else {
                SliceWidthSource::Budget(estimate)
            },
            width: plan.width,
        },
        pass_scan_budget: plan.pass_scan_budget,
    })
}

/// The run as the cost model sees it. Sample sets are sized by their
/// genotyped members, an upper bound on the live sets the availability
/// union leaves.
pub(super) fn slice_shape(
    config: &GwasConfig,
    inputs: &OpenedInputs,
    cohort: &OpenedCohort,
) -> Result<SliceShape, Box<dyn Error>> {
    let phenotypes = inputs.phenotype_count();
    let sample_set_sizes = match &cohort.sample_sets {
        Some(sets) => sets
            .iter()
            .map(|set| set.samples.cardinality() as usize)
            .collect(),
        None => vec![inputs.sample_ids.len()],
    };
    let binary_possible = match config.trait_type.as_deref() {
        Some(trait_type) => trait_type.parse::<PhenotypeType>()? != PhenotypeType::Quantitative,
        None => true,
    };
    let planned = inputs.planned_chromosomes();
    let blocks = block_sizing(
        &inputs.genotype_repo,
        &planned,
        BlockShape {
            block_size: std::num::NonZeroUsize::new(config.block_size)
                .ok_or("--block-size must be at least 1")?,
            prunes_row_groups: cohort.prunes_row_groups,
        },
    )?;
    let phenotype_repo = &inputs.phenotype_repo;
    Ok(SliceShape {
        phenotypes,
        chromosomes: planned.len(),
        master_samples: inputs.sample_ids.len(),
        sample_set_sizes,
        design_columns: cohort
            .covariates
            .as_ref()
            .map_or(0, |covariates| covariates.found.len())
            + 1
            + config.conditioning_covariates.len(),
        threads: config.num_threads.max(1),
        blocks,
        decode_threads: crate::streaming_runner::resolved_gwas_decode_threads(
            config.prefetch_depth,
            config.prefetch_read_concurrency,
        ),
        prefetch_depth: crate::streaming_runner::resolved_gwas_prefetch_depth(
            config.prefetch_depth,
        ),
        loco: cohort.loco_roots.iter().any(|(_, root)| root.is_some()),
        binary_possible,
        phenotype_load_bytes: phenotype_repo.load_bytes_per_phenotype()?,
        kept_footer_bytes: phenotype_repo.kept_scan_bytes(),
        availability_chunk_bytes: PhenotypeAvailability::chunk_load_bytes(
            phenotype_repo,
            phenotypes,
        )?,
        pass_footers: phenotype_repo.pass_scan_footers()?,
        availability_loads: PhenotypeAvailability::chunk_loads(phenotype_repo, phenotypes)?,
    })
}

/// Whether the run's variant selection can drop row groups from inside a
/// chromosome, so a block packs row groups that are not adjacent: a
/// `--variant-list` (an allowlist or regions), a configured region, or any
/// sample set's QC variant list.
pub(super) fn selection_may_prune_row_groups(
    config: &GwasConfig,
    sample_set_configs: Option<&[MultiAncestrySampleSetConfig]>,
) -> bool {
    let has_qc_list = |sample_set_id: &str, jsonl: Option<&SampleSetVariantQcConfig>| {
        config
            .variant_qc_cli_policy
            .resolve(sample_set_id, jsonl)
            .variant_list_filter
            .is_some()
    };
    config.variant_list.is_some()
        || !config.regional_analyses.is_empty()
        || match sample_set_configs {
            Some(configs) => configs
                .iter()
                .any(|set| has_qc_list(&set.sample_set_id, set.variant_qc.as_ref())),
            None => has_qc_list("all_samples", None),
        }
}

/// The planned blocks' stored bytes, from every planned genotype footer,
/// [`FOOTER_CHUNK`] at a time. A footer that cannot be read fails the
/// estimate, naming the file.
fn block_sizing(
    repo: &ParquetGenotypeRepository,
    planned: &[&str],
    block: BlockShape,
) -> Result<BlockFootprint, Box<dyn Error>> {
    let loader = repo.file_loader();
    size_blocks(
        &repo.metadata.file_mappings,
        planned,
        block,
        FOOTER_CHUNK,
        |paths| {
            let footers = loader.parquet_footers(paths, FOOTER_READ_CONCURRENCY)?;
            paths
                .iter()
                .zip(footers)
                .map(|(path, footer)| {
                    let footer = footer.map_err(|error| {
                        format!(
                            "Genotype footer '{path}' unreadable for sizing the decoded blocks: \
                             {error}"
                        )
                    })?;
                    Ok(RowGroupSize::from_footer(footer.metadata()))
                })
                .collect()
        },
    )
}

/// One row group as its footer reads it, with its stored uncompressed
/// bytes.
#[derive(Debug, Clone, Copy, PartialEq)]
struct RowGroupSize {
    keyed: RowGroupRows,
    bytes: u64,
}

impl RowGroupSize {
    /// Every row group of a footer, in index order.
    fn from_footer(metadata: &parquet::file::metadata::ParquetMetaData) -> Vec<Self> {
        metadata
            .row_groups()
            .iter()
            .zip(RowGroupRows::from_footer(metadata))
            .map(|(row_group, keyed)| Self {
                keyed,
                bytes: row_group.total_byte_size().max(0) as u64,
            })
            .collect()
    }

    fn rows(&self) -> u64 {
        self.keyed.rows() as u64
    }
}

impl AsRef<RowGroupRows> for RowGroupSize {
    fn as_ref(&self) -> &RowGroupRows {
        &self.keyed
    }
}

/// The blocks the scan forms: at most `block_size` rows of one chromosome,
/// from consecutive row groups unless the selection prunes some.
#[derive(Debug, Clone, Copy)]
struct BlockShape {
    block_size: std::num::NonZeroUsize,
    prunes_row_groups: bool,
}

/// The [`BlockFootprint`] of `block`, per planned chromosome, from the
/// footers of its files, one mapping per path as an opened repository's
/// metadata holds, in the planner's `(chrom, min_pos)` order. The file
/// map's row counts are not read.
///
/// - Unless the selection prunes row groups, the blocks are the planner's
///   own: [`plan_block_segments`], which `plan_blocks` forms its blocks
///   through, over each footer's row counts and minimum positions. Each
///   block's stored bytes spread each row group's bytes evenly over its
///   rows, a partial group's share rounded up; the decode keeps as many of
///   the chromosome's largest row groups as a block reads at most.
/// - When the selection prunes row groups, a block packs survivors no
///   footer names, so a block is `block.block_size` rows, or the
///   chromosome's when fewer, at the densest row group's rate, reading as
///   many row groups as any packing of that many rows can, and the
///   chromosome plans `ceil(rows / block_size)` blocks at most.
///
/// `row_groups` reads the row groups of a chunk of at most `chunk` paths;
/// each planned path is read once.
fn size_blocks(
    mappings: &[ChromosomeFileMapping],
    planned: &[&str],
    block: BlockShape,
    chunk: usize,
    mut row_groups: impl FnMut(&[String]) -> Result<Vec<Vec<RowGroupSize>>, Box<dyn Error>>,
) -> Result<BlockFootprint, Box<dyn Error>> {
    let planned: HashSet<&str> = planned.iter().copied().collect();
    let mut files: Vec<&ChromosomeFileMapping> = mappings
        .iter()
        .filter(|mapping| planned.contains(mapping.chrom.as_str()))
        .collect();
    files.sort_by(|a, b| {
        empiroar_core::chromosome::compare(&a.chrom, &b.chrom).then(a.min_pos.cmp(&b.min_pos))
    });
    info!(
        "Sizing decoded blocks from {} genotype footer(s)",
        files.len()
    );
    let mut sized: Vec<(&ChromosomeFileMapping, Vec<RowGroupSize>)> =
        Vec::with_capacity(files.len());
    for paths in files.chunks(chunk.max(1)) {
        let names: Vec<String> = paths.iter().map(|file| file.file_path.clone()).collect();
        sized.extend(paths.iter().copied().zip(row_groups(&names)?));
    }
    let mut footprint = BlockFootprint::default();
    for chrom in sized.chunk_by(|(a, _), (b, _)| a.chrom == b.chrom) {
        let sizing = if block.prunes_row_groups {
            ChromosomeBlocks::packing_survivors(chrom, block.block_size)
        } else {
            ChromosomeBlocks::as_planned(mappings, chrom, block.block_size)
        };
        let group_bytes = chrom
            .iter()
            .flat_map(|(_, groups)| groups.iter())
            .filter(|group| group.rows() > 0)
            .map(|group| group.bytes)
            .collect();
        footprint.add_chromosome(
            sizing.block_rows,
            sizing.block_bytes,
            sizing.blocks,
            RowGroupDecode::from_group_bytes(group_bytes, sizing.segments),
        );
    }
    Ok(footprint)
}

/// One chromosome's files with their row groups as their footers read.
type ChromosomeFiles<'a> = [(&'a ChromosomeFileMapping, Vec<RowGroupSize>)];

/// What one chromosome's blocks come to at most.
struct ChromosomeBlocks {
    block_rows: usize,
    block_bytes: u64,
    blocks: usize,
    /// Row groups one block reads.
    segments: usize,
}

impl ChromosomeBlocks {
    /// The planner's blocks over the chromosome's files.
    fn as_planned(
        mappings: &[ChromosomeFileMapping],
        chrom: &ChromosomeFiles<'_>,
        block_size: std::num::NonZeroUsize,
    ) -> Self {
        let groups: HashMap<&str, Vec<&RowGroupSize>> = chrom
            .iter()
            .map(|(file, groups)| (file.file_path.as_str(), groups.iter().collect()))
            .collect();
        let blocks = plan_block_segments(mappings, &groups, block_size, false);
        let share = |segment: &PlannedSegment<'_, &RowGroupSize>| {
            let group = segment.row_group();
            (u128::from(group.bytes) * segment.rows() as u128).div_ceil(u128::from(group.rows()))
                as u64
        };
        Self {
            block_rows: blocks
                .iter()
                .map(|block| block.iter().map(|segment| segment.rows()).sum())
                .max()
                .unwrap_or(0),
            block_bytes: blocks
                .iter()
                .map(|block| block.iter().map(share).sum())
                .max()
                .unwrap_or(0),
            blocks: blocks.len(),
            segments: blocks.iter().map(Vec::len).max().unwrap_or(0),
        }
    }

    /// Blocks of `block_size` rows packed from whichever of the
    /// chromosome's row groups survive a selection.
    fn packing_survivors(chrom: &ChromosomeFiles<'_>, block_size: std::num::NonZeroUsize) -> Self {
        let groups = || {
            chrom
                .iter()
                .flat_map(|(_, groups)| groups.iter())
                .filter(|group| group.rows() > 0)
        };
        let rows: u64 = groups().map(RowGroupSize::rows).sum();
        let block_size = block_size.get() as u64;
        let window = block_size.min(rows);
        Self {
            block_rows: window as usize,
            block_bytes: groups()
                .map(|group| {
                    (u128::from(group.bytes) * u128::from(window))
                        .div_ceil(u128::from(group.rows())) as u64
                })
                .max()
                .unwrap_or(0),
            blocks: rows.div_ceil(block_size) as usize,
            segments: most_segments(groups().map(RowGroupSize::rows).collect(), window),
        }
    }
}

/// The most row groups of `rows` that `window` rows can touch when a block
/// may pack any of them: two partial end groups around the smallest whole
/// ones.
fn most_segments(mut rows: Vec<u64>, window: u64) -> usize {
    if rows.is_empty() {
        return 0;
    }
    if window < 2 {
        return 1;
    }
    rows.sort_unstable();
    let mut inner = 0u64;
    let whole = rows
        .iter()
        .take_while(|&&group| {
            inner += group;
            inner + 2 <= window
        })
        .count();
    (whole + 2).min(rows.len())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::error::Error;

    use rand::{Rng, SeedableRng};

    use super::{
        selection_may_prune_row_groups, size_blocks, BlockFootprint, BlockShape,
        ChromosomeFileMapping, RowGroupDecode, RowGroupSize, SliceCostModel, SliceShape,
    };

    /// The row groups of a footer holding `(min, rows, bytes)` groups, as
    /// sizing reads them: `rows` rows, `bytes` stored bytes, and `pos`
    /// statistics at `min` when it is given.
    fn footer_groups(groups: &[(Option<u32>, u64, u64)]) -> Vec<RowGroupSize> {
        use parquet::file::metadata::{
            ColumnChunkMetaData, FileMetaData, ParquetMetaData, RowGroupMetaData,
        };
        use parquet::file::statistics::Statistics;
        use parquet::schema::{parser::parse_message_type, types::SchemaDescriptor};

        let message = parse_message_type("message footer { required int32 pos; }").unwrap();
        let schema = std::sync::Arc::new(SchemaDescriptor::new(std::sync::Arc::new(message)));
        let row_groups = groups
            .iter()
            .map(|&(min, rows, bytes)| {
                let mut column = ColumnChunkMetaData::builder(schema.column(0));
                if let Some(min) = min {
                    let min = i32::try_from(min).expect("a position fits the int32 column");
                    column = column.set_statistics(Statistics::int32(
                        Some(min),
                        Some(min),
                        None,
                        Some(0),
                        false,
                    ));
                }
                RowGroupMetaData::builder(std::sync::Arc::clone(&schema))
                    .set_num_rows(rows as i64)
                    .set_total_byte_size(bytes as i64)
                    .set_column_metadata(vec![column.build().unwrap()])
                    .build()
                    .unwrap()
            })
            .collect();
        let rows = groups.iter().map(|&(_, rows, _)| rows as i64).sum();
        let file = FileMetaData::new(1, rows, None, None, schema, None);
        RowGroupSize::from_footer(&ParquetMetaData::new(file, row_groups))
    }

    /// A file-map entry without a row count, as metadata written before
    /// row counts reads: sizing takes rows from the footers.
    fn file(chrom: &str, path: &str, min_pos: u32) -> ChromosomeFileMapping {
        spanning(chrom, path, min_pos, min_pos)
    }

    fn spanning(chrom: &str, path: &str, min_pos: u32, max_pos: u32) -> ChromosomeFileMapping {
        ChromosomeFileMapping {
            chrom: chrom.to_string(),
            min_pos,
            max_pos,
            file_path: path.to_string(),
            row_count: 0,
        }
    }

    fn rows(block_size: usize) -> BlockShape {
        BlockShape {
            block_size: block(block_size),
            prunes_row_groups: false,
        }
    }

    fn block(rows: usize) -> std::num::NonZeroUsize {
        std::num::NonZeroUsize::new(rows).expect("a block holds a row")
    }

    /// Footers of row groups `(rows, bytes)` without position statistics.
    type Footers = HashMap<String, Vec<RowGroupSize>>;

    /// A footprint of planned chromosomes, each `(largest block's rows,
    /// its stored bytes, blocks planned, row-group bytes, most segments a
    /// block reads)`.
    fn footprint(chromosomes: &[(usize, u64, usize, &[u64], usize)]) -> BlockFootprint {
        let mut blocks = BlockFootprint::default();
        for &(rows, bytes, planned, groups, segments) in chromosomes {
            blocks.add_chromosome(
                rows,
                bytes,
                planned,
                RowGroupDecode::from_group_bytes(groups.to_vec(), segments),
            );
        }
        blocks
    }

    /// [`size_blocks`] over `footers`, and the chunks of paths it read.
    fn sized(
        mappings: &[ChromosomeFileMapping],
        planned: &[&str],
        block: BlockShape,
        chunk: usize,
        footers: &Footers,
    ) -> (BlockFootprint, Vec<Vec<String>>) {
        let mut reads = Vec::new();
        let sizing = size_blocks(mappings, planned, block, chunk, |paths| {
            reads.push(paths.to_vec());
            Ok::<_, Box<dyn Error>>(paths.iter().map(|path| footers[path].clone()).collect())
        })
        .expect("sized");
        (sizing, reads)
    }

    fn window(mappings: &[ChromosomeFileMapping], block: BlockShape, footers: &Footers) -> u64 {
        sized(mappings, &["chr1"], block, 256, footers)
            .0
            .stored_bytes()
    }

    fn footers(entries: &[(&str, &[(u64, u64)])]) -> Footers {
        entries
            .iter()
            .map(|(path, groups)| {
                let groups: Vec<_> = groups
                    .iter()
                    .map(|&(rows, bytes)| (None, rows, bytes))
                    .collect();
                (path.to_string(), footer_groups(&groups))
            })
            .collect()
    }

    /// Footers of row groups `(min position, rows, bytes)`.
    fn positioned(entries: &[(&str, &[(u32, u64, u64)])]) -> Footers {
        entries
            .iter()
            .map(|(path, groups)| {
                let groups: Vec<_> = groups
                    .iter()
                    .map(|&(min, rows, bytes)| (Some(min), rows, bytes))
                    .collect();
                (path.to_string(), footer_groups(&groups))
            })
            .collect()
    }

    #[test]
    fn only_planned_chromosomes_are_read_and_sized() {
        let mappings = [file("chr1", "a", 0), file("chr2", "b", 0)];
        let sizes = footers(&[("a", &[(10, 1_000)]), ("b", &[(10, 10_000)])]);
        let (sizing, reads) = sized(&mappings, &["chr1"], rows(5), 256, &sizes);
        assert_eq!(sizing, footprint(&[(5, 500, 2, &[1_000], 1)]));
        assert_eq!(reads, [["a"]]);
    }

    /// The footers' row counts form the blocks whatever the file map
    /// records: none (metadata written before row counts) or a wrong one.
    /// Four rows then one: the larger block is the 1,000-byte row; the
    /// densest row would charge 4 x 1,000.
    #[test]
    fn the_blocks_take_their_rows_from_the_footers_not_the_file_map() {
        let sizes = footers(&[("a", &[(4, 400), (1, 1_000)])]);
        let miscounted = ChromosomeFileMapping {
            row_count: 999,
            ..file("chr1", "a", 0)
        };
        for mapping in [file("chr1", "a", 0), miscounted] {
            let (sizing, _) = sized(&[mapping], &["chr1"], rows(4), 256, &sizes);
            assert_eq!(sizing, footprint(&[(4, 1_000, 2, &[400, 1_000], 1)]));
        }
    }

    /// A chromosome shorter than the block is one block of its own rows,
    /// charged whole, ordered or not.
    #[test]
    fn a_chromosome_shorter_than_the_block_is_charged_whole() {
        let sizes = footers(&[("a", &[(3, 900)])]);
        for prunes_row_groups in [false, true] {
            let block = BlockShape {
                block_size: block(10),
                prunes_row_groups,
            };
            let (sizing, _) = sized(&[file("chr1", "a", 0)], &["chr1"], block, 256, &sizes);
            assert_eq!((sizing.block_variants(), sizing.stored_bytes()), (3, 900));
        }
    }

    /// The densest row is charged over the chromosome's own rows when it
    /// is shorter than the block: 30 rows at the 10-byte rate, not 100.
    #[test]
    fn the_densest_row_is_charged_over_the_rows_a_short_chromosome_holds() {
        let sizes = footers(&[("a", &[(10, 100), (20, 20)])]);
        let pruned = BlockShape {
            block_size: block(100),
            prunes_row_groups: true,
        };
        assert_eq!(window(&[file("chr1", "a", 0)], pruned, &sizes), 30 * 10);
    }

    /// The largest block is `block_size`, or the most rows one planned
    /// chromosome's footers hold when that is fewer.
    #[test]
    fn the_largest_block_is_the_most_rows_one_planned_chromosome_holds() {
        let mappings = [
            file("chr1", "a", 0),
            file("chr1", "b", 10),
            file("chr2", "c", 0),
        ];
        let sizes = footers(&[
            ("a", &[(2, 20), (3, 30)]),
            ("b", &[(4, 40)]),
            ("c", &[(7, 70)]),
        ]);
        let largest = |planned: &[&str], block_size: usize| {
            sized(&mappings, planned, rows(block_size), 256, &sizes)
                .0
                .block_variants()
        };
        assert_eq!(largest(&["chr1", "chr2"], 100), 9, "chr1's three groups");
        assert_eq!(largest(&["chr1", "chr2"], 6), 6);
        assert_eq!(largest(&["chr2"], 100), 7, "chr1 is not planned");
    }

    #[test]
    fn footers_are_read_a_chunk_at_a_time() {
        let paths: Vec<String> = (0..257).map(|k| format!("f{k:03}")).collect();
        let mappings: Vec<_> = paths
            .iter()
            .enumerate()
            .map(|(k, path)| file("chr1", path, k as u32))
            .collect();
        let sizes: Vec<(&str, Vec<(u64, u64)>)> = paths
            .iter()
            .enumerate()
            .map(|(k, path)| (path.as_str(), vec![(1, k as u64 + 1)]))
            .collect();
        let sizes = footers(
            &sizes
                .iter()
                .map(|(path, groups)| (*path, groups.as_slice()))
                .collect::<Vec<_>>(),
        );
        let (sizing, reads) = sized(&mappings, &["chr1"], rows(1), 256, &sizes);
        assert_eq!(sizing.stored_bytes(), 257);
        assert_eq!(
            reads.iter().map(Vec::len).collect::<Vec<_>>(),
            [256, 1],
            "two reads for 257 paths"
        );
        assert_eq!(reads.concat(), paths);
    }

    /// A dense row group between sparse ones: the block holding it holds
    /// the sparse rows beside it, not the dense rate throughout. A partial
    /// group's share is rounded up, so the block of a third of each of two
    /// 10-byte groups is 4 + 4.
    #[test]
    fn a_block_over_mixed_row_groups_pro_rates_the_partial_ones() {
        let sizes = footers(&[("a", &[(100, 100), (10, 1_000)]), ("b", &[(100, 100)])]);
        let mappings = [file("chr1", "a", 0), file("chr1", "b", 500)];
        assert_eq!(window(&mappings, rows(20), &sizes), 1_000 + 10);

        let even = footers(&[("a", &[(3, 10), (3, 10)])]);
        assert_eq!(window(&[file("chr1", "a", 0)], rows(2), &even), 4 + 4);
    }

    /// A selection that prunes the sparse middle group packs the two dense
    /// groups into one block, which the planner's unpruned blocks miss.
    #[test]
    fn a_selection_that_prunes_row_groups_is_charged_the_densest_row() {
        let sizes = footers(&[("a", &[(10, 1_000), (100, 100), (10, 1_000)])]);
        let mappings = [file("chr1", "a", 0)];
        let pruned = BlockShape {
            block_size: block(20),
            prunes_row_groups: true,
        };
        assert_eq!(window(&mappings, pruned, &sizes), 2_000);
        assert_eq!(window(&mappings, rows(20), &sizes), 1_010);
    }

    /// Files are packed in the planner's position order, not file-map
    /// order: here the two dense files are adjacent by position.
    #[test]
    fn files_are_packed_in_position_order() {
        let sizes = footers(&[
            ("late", &[(10, 1_000)]),
            ("early", &[(100, 100)]),
            ("mid", &[(10, 1_000)]),
        ]);
        let mappings = [
            file("chr1", "late", 1_000),
            file("chr1", "early", 0),
            file("chr1", "mid", 500),
        ];
        assert_eq!(window(&mappings, rows(20), &sizes), 2_000);
    }

    /// Row groups are ordered by their own minimum positions, as the
    /// planner orders them: b's dense group sits between a's two, so it
    /// shares a block with a's dense one. Without statistics a row group
    /// takes its file's minimum, and a's groups stay together.
    #[test]
    fn overlapping_files_pack_in_row_group_position_order() {
        let mappings = [
            spanning("chr1", "a", 0, 500),
            spanning("chr1", "b", 200, 300),
        ];
        let interleaved = positioned(&[
            ("a", &[(0, 10, 1_000), (300, 100, 100)]),
            ("b", &[(200, 10, 1_000)]),
        ]);
        assert_eq!(window(&mappings, rows(20), &interleaved), 2_000);
        let unpositioned = footers(&[("a", &[(10, 1_000), (100, 100)]), ("b", &[(10, 1_000)])]);
        assert_eq!(window(&mappings, rows(20), &unpositioned), 1_010);
    }

    /// Files that share only a boundary position, as two files of a
    /// real panel can, keep their order in the plan.
    #[test]
    fn files_sharing_a_boundary_position_keep_their_order() {
        let sizes = footers(&[("a", &[(10, 1_000), (100, 100)]), ("b", &[(10, 1_000)])]);
        let touching = [
            spanning("chr1", "a", 0, 500),
            spanning("chr1", "b", 500, 700),
        ];
        assert_eq!(window(&touching, rows(20), &sizes), 1_010);
    }

    /// The default 20,000-row block over 1,000-row row groups: blocks start
    /// at the chromosome's first row, so each takes 20 whole groups.
    #[test]
    fn a_block_over_small_row_groups_takes_the_groups_it_fills() {
        let sizes = footers(&[("a", &[(1_000, 1_000_000); 40])]);
        let (sizing, _) = sized(
            &[file("chr1", "a", 0)],
            &["chr1"],
            rows(20_000),
            256,
            &sizes,
        );
        assert_eq!(
            sizing,
            footprint(&[(20_000, 20_000_000, 2, &[1_000_000; 40], 20)])
        );
    }

    /// Three chromosomes are sized apart: the densest block is chr1's, the
    /// larger row groups chr2's; chr3's first block reads its three groups.
    /// The plan forms 2 + 10 + 2 blocks of at most 10 rows.
    #[test]
    fn each_planned_chromosome_is_sized_on_its_own() {
        let sizes = footers(&[
            ("a", &[(5, 2_500); 4]),
            ("b", &[(100, 10_000)]),
            ("c", &[(4, 400), (2, 100), (8, 800)]),
        ]);
        let mappings = [
            file("chr1", "a", 0),
            file("chr2", "b", 0),
            file("chr3", "c", 0),
        ];
        let (sizing, _) = sized(&mappings, &["chr1", "chr2", "chr3"], rows(10), 256, &sizes);
        assert_eq!(
            sizing,
            footprint(&[
                (10, 5_000, 2, &[2_500; 4], 2),
                (10, 1_000, 10, &[10_000], 1),
                (10, 900, 2, &[400, 100, 800], 3),
            ])
        );
    }

    /// A synthetic dense imputed panel for one chromosome: 10 files of one
    /// row group each, in position order, as (min pos, max pos, rows,
    /// stored bytes). The panel has no row counts in its `metadata.json`
    /// file map, so the planner reads them from the footers.
    const PANEL: [(u32, u32, u64, u64); 10] = [
        (1_000_000, 6_000_000, 10_000, 300_000_000),
        (6_000_001, 10_000_000, 10_000, 400_000_000),
        (10_000_001, 13_000_000, 10_000, 300_000_000),
        (13_000_001, 15_000_000, 10_000, 150_000_000),
        (15_000_001, 17_000_000, 10_000, 200_000_000),
        (17_000_001, 18_500_000, 10_000, 150_000_000),
        (18_500_001, 20_000_000, 10_000, 250_000_000),
        (20_000_001, 22_000_000, 10_000, 100_000_000),
        (22_000_001, 24_000_000, 10_000, 200_000_000),
        (24_000_001, 25_000_000, 5_000, 100_000_000),
    ];

    /// A model check on a synthetic single-chromosome run: a binary Firth
    /// phenotype with LOCO, three sample sets, 8 threads and
    /// `--block-size 250000`, over [`PANEL`] and a 500,000-sample master
    /// cohort with 25 design columns. The sample sets sum to 400,000
    /// members; the largest is 250,000.
    fn panel_chr(phenotypes: usize) -> SliceShape {
        let mappings: Vec<_> = PANEL
            .iter()
            .enumerate()
            .map(|(k, &(min, max, _, _))| spanning("chr1", &format!("part-{k}"), min, max))
            .collect();
        let sizes: Footers = PANEL
            .iter()
            .enumerate()
            .map(|(k, &(min, _, rows, bytes))| {
                (
                    format!("part-{k}"),
                    footer_groups(&[(Some(min), rows, bytes)]),
                )
            })
            .collect();
        let (blocks, _) = sized(&mappings, &["chr1"], rows(250_000), 256, &sizes);
        SliceShape {
            phenotypes,
            chromosomes: 1,
            master_samples: 500_000,
            sample_set_sizes: vec![250_000, 75_000, 75_000],
            design_columns: 25,
            threads: 8,
            blocks,
            decode_threads: 8,
            prefetch_depth: 2,
            loco: true,
            binary_possible: true,
            phenotype_load_bytes: 6_000_000,
            kept_footer_bytes: 150_000_000,
            availability_chunk_bytes: phenotypes * 6_000_000,
            pass_footers: Vec::new(),
            availability_loads: 1,
        }
    }

    /// The panel is one block of its 95,000 rows, windowed whole at their
    /// ~2.0 GiB stored; its 8 largest row groups decode at once, one per decode thread.
    #[test]
    fn the_panel_footers_size_one_whole_block() {
        let bytes: Vec<u64> = PANEL.iter().map(|&(_, _, _, bytes)| bytes).collect();
        assert_eq!(
            panel_chr(1).blocks,
            footprint(&[(95_000, bytes.iter().sum(), 1, &bytes, 10)])
        );
    }

    /// Each charge of the synthetic panel run's decision line follows from
    /// its inputs: kept footers and phenotype loads are the stated byte
    /// counts, the decoded blocks are one whole-chromosome block with three
    /// identity maps, and the staged rows are one 95,000-row block.
    #[test]
    fn the_panel_estimate_charges_what_its_inputs_fix() {
        let model = SliceCostModel::new(panel_chr(2));
        let printed = model.scan(1).to_string();
        for charge in [
            "kept phenotype footers 143.1 MiB",
            "covariates 381.5 MiB",
            "worker scratch 885.0 MiB",
            "phenotype state 126.3 MiB",
            "LOCO offsets 51.5 MiB",
            "process 361.0 MiB",
            "decoded blocks 2749.7 MiB",
            "row-group decode 2324.6 MiB",
            "staged rows 217.4 MiB",
        ] {
            assert!(printed.contains(charge), "{charge} missing from: {printed}");
        }

        // The total holds at least every listed charge at once, and a wider
        // slice never costs less.
        const MIB: f64 = (1u64 << 20) as f64;
        let listed_mib = 143.1 + 381.5 + 885.0 + 126.3 + 51.5 + 361.0 + 2749.7 + 2324.6 + 217.4;
        let width_1 = model.scan(1).bytes();
        let width_2 = model.scan(2).bytes();
        assert!(
            width_1 as f64 / MIB >= listed_mib,
            "width 1 total {:.1} MiB is below its listed charges {listed_mib:.1} MiB: {printed}",
            width_1 as f64 / MIB
        );
        assert!(
            width_2 > width_1,
            "width 2 ({width_2} B) must cost more than width 1 ({width_1} B)"
        );
    }

    #[test]
    fn a_variant_list_a_region_or_a_qc_list_may_prune_row_groups() {
        use empiroar_identity::sample_set_config::{
            MultiAncestrySampleSetConfig, SampleSetVariantQcConfig,
        };

        let listed_qc = || SampleSetVariantQcConfig {
            variant_list_filter: Some("variants.txt".to_string()),
            ..SampleSetVariantQcConfig::default()
        };
        let set = |id: &str| MultiAncestrySampleSetConfig {
            sample_set_id: id.to_string(),
            sample_set_ids: format!("{id}.txt"),
            loco_offsets_root: None,
            variant_qc: None,
            parsed_sample_ids: None,
        };
        let plain = crate::test_support::minimal_gwas_config("out");
        let sets = [set("pop1"), set("pop2")];
        assert!(!selection_may_prune_row_groups(&plain, None));
        assert!(!selection_may_prune_row_groups(&plain, Some(&sets)));

        let mut listed = plain.clone();
        listed.variant_list = Some("variants.txt".to_string());
        assert!(selection_may_prune_row_groups(&listed, None));

        let mut regional = plain.clone();
        regional.regional_analyses = vec![empiroar_identity::variant_utils::RegionalInterval {
            chromosome: "chr1".to_string(),
            start_pos: 1,
            end_pos: 10,
        }];
        assert!(selection_may_prune_row_groups(&regional, None));

        let mut jsonl = sets.clone();
        jsonl[0].variant_qc = Some(listed_qc());
        assert!(selection_may_prune_row_groups(&plain, Some(&jsonl)));

        let mut cli_default = plain.clone();
        cli_default.variant_qc_cli_policy.global_defaults = listed_qc();
        assert!(selection_may_prune_row_groups(&cli_default, None));
        assert!(selection_may_prune_row_groups(&cli_default, Some(&sets)));

        let mut cli_one_set = plain.clone();
        cli_one_set
            .variant_qc_cli_policy
            .sample_set_overrides
            .insert("pop2".to_string(), listed_qc());
        assert!(selection_may_prune_row_groups(&cli_one_set, Some(&sets)));
    }

    /// A random genotype layout: files in file-map order, each with its
    /// row groups as `(min position or none, rows, bytes)`.
    struct Layout {
        files: Vec<ChromosomeFileMapping>,
        footers: Footers,
        block_size: usize,
    }

    /// Up to three chromosomes of up to four files of up to four row
    /// groups. Files may overlap, touch (start at the previous file's last
    /// position), or be a single position; a row group's minimum may equal
    /// a shared position, be absent (no statistics), and its rows may be 0.
    /// The file map is shuffled. (A repeated path never reaches the sizing:
    /// opening the repository collapses or refuses it.)
    fn random_layout(rng: &mut impl Rng) -> Layout {
        let mut files = Vec::new();
        let mut footers = Footers::new();
        for chrom in ["chr1", "chr2", "chr10"]
            .into_iter()
            .take(rng.gen_range(1..=3))
        {
            let mut end = rng.gen_range(0..50u32);
            for _ in 0..rng.gen_range(1..=4) {
                let start = match rng.gen_range(0..4) {
                    0 => end,
                    1 => end.saturating_sub(rng.gen_range(0..30)),
                    _ => end + rng.gen_range(1..30),
                };
                let span = if rng.gen_bool(0.2) {
                    0
                } else {
                    rng.gen_range(0..60)
                };
                let mut at = start;
                let groups: Vec<(Option<u32>, u64, u64)> = (0..rng.gen_range(1..=4))
                    .map(|_| {
                        at = (at + rng.gen_range(0..=span / 2)).min(start + span);
                        let rows = if rng.gen_bool(0.1) {
                            0
                        } else {
                            rng.gen_range(1..30)
                        };
                        let min = rng.gen_bool(0.8).then_some(at);
                        (min, rows, rng.gen_range(0..5_000))
                    })
                    .collect();
                let path = format!("{chrom}-{}", files.len());
                files.push(spanning(chrom, &path, start, start + span));
                footers.insert(path, footer_groups(&groups));
                end = end.max(start + span);
            }
        }
        for k in (1..files.len()).rev() {
            files.swap(k, rng.gen_range(0..=k));
        }
        Layout {
            files,
            footers,
            block_size: rng.gen_range(1..40),
        }
    }

    /// `layout` after a selection: each row group survives or not.
    fn survivors(layout: &Layout, rng: &mut impl Rng) -> Layout {
        let footers = layout
            .footers
            .iter()
            .map(|(path, groups)| {
                let groups: Vec<_> = groups
                    .iter()
                    .map(|group| {
                        let min = group.keyed.position_range().map(|(min, _)| min);
                        let rows = if rng.gen_bool(0.6) { group.rows() } else { 0 };
                        (min, rows, group.bytes)
                    })
                    .collect();
                (path.clone(), footer_groups(&groups))
            })
            .collect();
        Layout {
            files: layout.files.clone(),
            footers,
            block_size: layout.block_size,
        }
    }

    /// One chromosome of the planner's blocks.
    struct ReferenceChromosome {
        most_rows: usize,
        /// The most stored bytes of a block, each partial group's share
        /// rounded up, as the footprint charges.
        most_bytes: u64,
        /// The most bytes of the rows a block keeps after `keep_row`, exact.
        most_kept_bytes: f64,
        blocks: usize,
        most_segments: usize,
        group_bytes: Vec<u64>,
    }

    /// The planner's blocks over `layout`, one row at a time: files in
    /// `(chrom, min_pos)` order, stably from the file map; their row groups in file order, sorted stably by `(chrom,
    /// min position or the file's minimum)`; each run of one chromosome cut
    /// every `block_size` rows. `keep_row` says which rows a decode keeps,
    /// which does not move the blocks.
    fn planner_blocks(
        layout: &Layout,
        keep_row: &mut impl FnMut() -> bool,
    ) -> Vec<ReferenceChromosome> {
        let mut files: Vec<&ChromosomeFileMapping> = layout.files.iter().collect();
        files.sort_by(|a, b| {
            empiroar_core::chromosome::compare(&a.chrom, &b.chrom).then(a.min_pos.cmp(&b.min_pos))
        });
        let mut groups: Vec<(&str, u32, RowGroupSize)> = files
            .iter()
            .flat_map(|file| {
                layout.footers[&file.file_path].iter().map(|group| {
                    let key = group
                        .keyed
                        .position_range()
                        .map_or(file.min_pos, |(min, _)| min);
                    (file.chrom.as_str(), key, *group)
                })
            })
            .collect();
        groups.sort_by(|a, b| empiroar_core::chromosome::compare(a.0, b.0).then(a.1.cmp(&b.1)));
        let mut chromosomes = Vec::new();
        for chrom in groups.chunk_by(|a, b| a.0 == b.0) {
            // Each row as (its row group, its block, kept by the decode).
            let rows: Vec<(usize, usize, bool)> = chrom
                .iter()
                .enumerate()
                .flat_map(|(group, &(_, _, size))| (0..size.rows()).map(move |_| group))
                .enumerate()
                .map(|(row, group)| (group, row / layout.block_size, keep_row()))
                .collect();
            let blocks = rows.last().map_or(0, |&(_, block, _)| block + 1);
            let mut reference = ReferenceChromosome {
                most_rows: 0,
                most_bytes: 0,
                most_kept_bytes: 0.0,
                blocks,
                most_segments: 0,
                group_bytes: chrom
                    .iter()
                    .filter(|(_, _, size)| size.rows() > 0)
                    .map(|(_, _, size)| size.bytes)
                    .collect(),
            };
            for block in 0..blocks {
                let in_block: Vec<(usize, bool)> = rows
                    .iter()
                    .filter(|&&(_, at, _)| at == block)
                    .map(|&(group, _, kept)| (group, kept))
                    .collect();
                let mut segments: Vec<(usize, u64)> = Vec::new();
                for &(group, _) in &in_block {
                    match segments.last_mut() {
                        Some((last, count)) if *last == group => *count += 1,
                        _ => segments.push((group, 1)),
                    }
                }
                let rate = |group: usize| {
                    let size = chrom[group].2;
                    size.bytes as f64 / size.rows() as f64
                };
                let bytes: u64 = segments
                    .iter()
                    .map(|&(group, count)| {
                        let size = chrom[group].2;
                        (size.bytes * count).div_ceil(size.rows())
                    })
                    .sum();
                let kept_bytes: f64 = in_block
                    .iter()
                    .filter(|&&(_, kept)| kept)
                    .map(|&(group, _)| rate(group))
                    .sum();
                reference.most_rows = reference.most_rows.max(in_block.len());
                reference.most_bytes = reference.most_bytes.max(bytes);
                reference.most_kept_bytes = reference.most_kept_bytes.max(kept_bytes);
                reference.most_segments = reference.most_segments.max(segments.len());
            }
            chromosomes.push(reference);
        }
        chromosomes
    }

    fn reference_footprint(chromosomes: Vec<ReferenceChromosome>) -> BlockFootprint {
        let mut footprint = BlockFootprint::default();
        for chrom in chromosomes {
            footprint.add_chromosome(
                chrom.most_rows,
                chrom.most_bytes,
                chrom.blocks,
                RowGroupDecode::from_group_bytes(chrom.group_bytes, chrom.most_segments),
            );
        }
        footprint
    }

    /// Over random layouts the footprint is the planner's blocks' own.
    /// Under a pruning selection it bounds the planner's blocks over any
    /// surviving row groups, and the bytes of any rows their decode keeps,
    /// on every field: rows, blocks, bytes and the row groups decoding at
    /// once.
    #[test]
    fn the_footprint_matches_the_planners_blocks_over_random_layouts() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(1661);
        for case in 0..2_000 {
            let layout = random_layout(&mut rng);
            let chromosomes = ["chr1", "chr2", "chr10"];
            let size = |prunes_row_groups| {
                let block = BlockShape {
                    block_size: block(layout.block_size),
                    prunes_row_groups,
                };
                sized(&layout.files, &chromosomes, block, 3, &layout.footers).0
            };
            let planner = reference_footprint(planner_blocks(&layout, &mut || true));
            assert_eq!(size(false), planner, "case {case}: {:?}", layout.files);

            let pruned = size(true);
            let survived = survivors(&layout, &mut rng);
            let mut decode = rand::rngs::StdRng::seed_from_u64(case);
            let kept = planner_blocks(&survived, &mut || decode.gen_bool(0.7));
            let most_kept_bytes = kept
                .iter()
                .map(|chrom| chrom.most_kept_bytes)
                .fold(0.0, f64::max);
            let survivors = reference_footprint(kept);
            assert!(
                pruned.block_variants() >= survivors.block_variants()
                    && pruned.planned_blocks() >= survivors.planned_blocks()
                    && pruned.stored_bytes() as f64 >= most_kept_bytes - 1e-6
                    && (1..=8).all(|threads| {
                        pruned.in_flight_bytes(threads) >= survivors.in_flight_bytes(threads)
                    }),
                "case {case}: pruned {pruned:?} below survivors {survivors:?} \
                 ({most_kept_bytes} kept bytes)"
            );
        }
    }

    /// One `pos` file of row groups, each `(first position, rows, padding
    /// bytes per row)`; `stats` false writes no position statistics. An empty
    /// row group has no rows.
    fn write_pos_file(path: &std::path::Path, groups: &[(u32, usize, usize)], stats: bool) {
        use arrow::array::{ArrayRef, BinaryArray, UInt32Array};
        use arrow::datatypes::{DataType, Field, Schema};
        use parquet::file::properties::{EnabledStatistics, WriterProperties};

        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let schema = std::sync::Arc::new(Schema::new(vec![
            Field::new("pos", DataType::UInt32, false),
            Field::new("genotypes", DataType::Binary, false),
        ]));
        let statistics = if stats {
            EnabledStatistics::Chunk
        } else {
            EnabledStatistics::None
        };
        let props = WriterProperties::builder()
            .set_statistics_enabled(statistics)
            .set_max_row_group_row_count(Some(usize::MAX))
            .build();
        let file = std::fs::File::create(path).unwrap();
        let (mut writer, factory) =
            parquet::arrow::ArrowWriter::try_new(file, schema.clone(), Some(props))
                .unwrap()
                .into_serialized_writer()
                .unwrap();
        for (index, &(first, rows, padding)) in groups.iter().enumerate() {
            let positions: Vec<u32> = (0..rows as u32).map(|k| first + k).collect();
            let payload = vec![7u8; padding];
            let columns: Vec<ArrayRef> = vec![
                std::sync::Arc::new(UInt32Array::from(positions)),
                std::sync::Arc::new(BinaryArray::from_iter_values(
                    (0..rows).map(|_| payload.as_slice()),
                )),
            ];
            let mut column_writers = factory.create_column_writers(index).unwrap();
            for ((column, field), array) in
                column_writers.iter_mut().zip(schema.fields()).zip(&columns)
            {
                for leaf in parquet::arrow::arrow_writer::compute_leaves(field, array).unwrap() {
                    column.write(&leaf).unwrap();
                }
            }
            let mut group = writer.next_row_group().unwrap();
            for column in column_writers {
                column
                    .close()
                    .unwrap()
                    .append_to_row_group(&mut group)
                    .unwrap();
            }
            group.close().unwrap();
        }
        writer.close().unwrap();
    }

    /// A small real dataset whose footers are what the planner reads:
    /// chr1's `a` and `b` overlap in position, `b` has an empty row group,
    /// `c` has no position statistics; chr2 has `d`; the metadata lists `a`
    /// twice. [`super::block_sizing`] over the real footers is the footprint
    /// of the blocks `plan_blocks` forms.
    #[test]
    fn the_sizing_of_a_real_dataset_is_its_plans_footprint() {
        use empiroar_genotype_io::genetic_entity_repo::{
            BlockMetadata, BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
        };
        use parquet::file::reader::{FileReader, SerializedFileReader};

        type File<'a> = (&'a str, &'a str, bool, &'a [(u32, usize, usize)]);
        let temp = tempfile::tempdir().unwrap();
        let template = crate::test_support::runnable_gwas_config(temp.path());
        let root = temp.path().join("planned.roar");
        let layout: [File<'_>; 4] = [
            (
                "chr1",
                "chrom=chr1/a.parquet",
                true,
                &[(100, 20, 40), (300, 10, 400)],
            ),
            (
                "chr1",
                "chrom=chr1/b.parquet",
                true,
                &[(200, 15, 80), (0, 0, 0), (250, 8, 10)],
            ),
            ("chr1", "chrom=chr1/c.parquet", false, &[(400, 12, 200)]),
            ("chr2", "chrom=chr2/d.parquet", true, &[(50, 25, 60)]),
        ];
        let mut mappings = Vec::new();
        for (chrom, path, stats, groups) in layout {
            write_pos_file(&root.join(path), groups, stats);
            let filled = || groups.iter().filter(|group| group.1 > 0);
            let min = filled().map(|group| group.0).min().unwrap();
            let max = filled()
                .map(|group| group.0 + group.1 as u32 - 1)
                .max()
                .unwrap();
            mappings.push(spanning(chrom, path, min, max));
        }
        mappings.push(mappings[0].clone());
        let template_metadata =
            std::path::Path::new(&template.genetic_data_path).join("metadata.json");
        let mut metadata: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(template_metadata).unwrap()).unwrap();
        metadata["file_mappings"] = serde_json::to_value(&mappings).unwrap();
        metadata["total_entity_count"] = serde_json::json!(90);
        std::fs::write(root.join("metadata.json"), metadata.to_string()).unwrap();

        let repo = ParquetGenotypeRepository::new(&root).expect("open");
        let blocks = repo.plan_blocks(&BlockPlanRequest::new(7)).expect("plan");
        let total: usize = blocks.iter().map(|block| block.total_variants).sum();
        assert_eq!(total, 90, "a's repeat is planned once");
        let mut order: Vec<(String, usize)> = Vec::new();
        for segment in blocks.iter().flat_map(|block| &block.row_groups) {
            let group = (
                segment.metadata.file_path.clone(),
                segment.metadata.row_group_index,
            );
            if order.last() != Some(&group) {
                order.push(group);
            }
        }
        let interleaved: Vec<(String, usize)> = [("a", 0), ("b", 0), ("b", 2), ("a", 1), ("c", 0)]
            .into_iter()
            .map(|(file, group)| (format!("chrom=chr1/{file}.parquet"), group))
            .chain([("chrom=chr2/d.parquet".to_string(), 0)])
            .collect();
        assert_eq!(order, interleaved, "b's groups sit between a's");

        let group_bytes = |path: &str| -> Vec<u64> {
            let file = std::fs::File::open(root.join(path)).unwrap();
            let reader = SerializedFileReader::new(file).unwrap();
            let bytes = reader.metadata().row_groups().iter();
            bytes.map(|group| group.total_byte_size() as u64).collect()
        };
        let block_bytes = |block: &&BlockMetadata| -> u64 {
            block
                .row_groups
                .iter()
                .map(|segment| {
                    let stored =
                        group_bytes(&segment.metadata.file_path)[segment.metadata.row_group_index];
                    let rows = segment.metadata.stored_row_count as u64;
                    (stored * segment.variant_count as u64).div_ceil(rows)
                })
                .sum()
        };
        let mut expected = BlockFootprint::default();
        for chrom in ["chr1", "chr2"] {
            let planned: Vec<&BlockMetadata> = blocks
                .iter()
                .filter(|block| block.chromosome == chrom)
                .collect();
            let filled_bytes: Vec<u64> = layout
                .iter()
                .filter(|file| file.0 == chrom)
                .flat_map(|file| {
                    let rows = file.3.iter().map(|group| group.1);
                    rows.zip(group_bytes(file.1)).filter(|&(rows, _)| rows > 0)
                })
                .map(|(_, bytes)| bytes)
                .collect();
            expected.add_chromosome(
                planned
                    .iter()
                    .map(|block| block.total_variants)
                    .max()
                    .unwrap(),
                planned.iter().map(block_bytes).max().unwrap(),
                planned.len(),
                RowGroupDecode::from_group_bytes(
                    filled_bytes,
                    planned
                        .iter()
                        .map(|block| block.row_groups.len())
                        .max()
                        .unwrap(),
                ),
            );
        }
        let sized = super::block_sizing(&repo, &["chr1", "chr2"], rows(7)).expect("sized");
        assert_eq!(sized, expected);
    }
}
