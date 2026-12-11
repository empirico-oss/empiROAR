//! The run's one loop: phenotype slices outer, chromosomes inner.
//!
//! The block plan is built once per run and grouped by canonical
//! chromosome, in the order the plan first reaches each, so a slice enters
//! each chromosome once. Under a work manifest a slice scans only the
//! chromosomes where it has a pair that will write a partition. A
//! chromosome whose every pair of the slice is written already, case-gated,
//! below the quantitative floor, degenerate or LOCO-skipped is not decoded
//! and opens no scope: it reads no LOCO offsets and fits no null model. A
//! scanned chromosome's scope opens at its first
//! scored block and finishes after its last, publishing the slice's planned
//! partitions of the chromosome.
//!
//! A planned block is grouped by the chromosome its plan names. Its rows can
//! still decode to another chromosome in a malformed dataset. A sealing run
//! refuses such a block; a run that seals nothing (in memory, conditional
//! rounds) scores its off-plan rows in the plan's scope, and
//! the processor serves them as a block spanning a boundary. A resume does
//! not decode a group without work, so off-plan rows inside it are not
//! scored there.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::error::Error;
use std::sync::Arc;
use std::time::{Duration, Instant};

use log::{debug, info, warn};

use empiroar_core::phenotype::PhenotypeBitmap;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockMetadata, DecodedVariantIdentity, VariantIdentityMap,
};
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_runtime::allocator::release_freed_pages;

use crate::block_consolidation::{BlockConsolidationEngine, VariantBlock};
use crate::entities::GwasWorkUnit;

use super::prefetch::{fallback_locus, PlannedBlockSource};
use super::run_scan::block_variant_identities;
use super::StreamingGwasRunner;
use empiroar_core::chromosome::canonical_or_given;

/// One chromosome's blocks, in plan order.
pub(super) struct ChromosomeBlocks<B> {
    canonical: String,
    blocks: Vec<B>,
}

/// The run's blocks by chromosome. Built once per run.
pub(super) enum RunBlocks {
    Planned {
        groups: Vec<ChromosomeBlocks<BlockMetadata>>,
        /// The group of each planned block, by block index: a decoded block
        /// names its own group.
        group_of_block: HashMap<usize, usize>,
    },
    /// The metadata-free stream, held decoded. Its variants are grouped by
    /// chromosome before they are blocked, so no block spans two.
    Streamed(Vec<ChromosomeBlocks<VariantBlock>>),
}

impl RunBlocks {
    pub(super) fn planned(blocks: Vec<BlockMetadata>) -> Result<Self, String> {
        let groups = by_chromosome(blocks, |block| canonical_or_given(&block.chromosome));
        let mut group_of_block = HashMap::new();
        for (group, chromosome) in groups.iter().enumerate() {
            for block in &chromosome.blocks {
                if group_of_block.insert(block.block_index, group).is_some() {
                    return Err(format!(
                        "internal error: the block plan lists block {} twice",
                        block.block_index
                    ));
                }
            }
        }
        Ok(Self::Planned {
            groups,
            group_of_block,
        })
    }

    /// Blocks of at most `block_size` variants over `variants`, one
    /// chromosome at a time.
    pub(super) fn streamed(
        variants: Vec<empiroar_core::genetic_utils::ETXRoaringGenotype>,
        block_size: std::num::NonZeroUsize,
    ) -> Self {
        let mut engine = BlockConsolidationEngine::new(block_size);
        let groups = by_chromosome(variants, |variant| {
            Cow::Owned(canonical_or_given(&fallback_locus(&variant.variant_id).0).into_owned())
        })
        .into_iter()
        .map(|group| {
            // One engine, so block ids stay unique across chromosomes.
            engine
                .accumulate_chunk(group.blocks)
                .expect("accumulating owned variants cannot fail");
            ChromosomeBlocks {
                canonical: group.canonical,
                blocks: engine.finalize_all_blocks(),
            }
        })
        .collect();
        Self::Streamed(groups)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.chromosome_count() == 0
    }

    pub(super) fn chromosome_count(&self) -> usize {
        match self {
            Self::Planned { groups, .. } => groups.len(),
            Self::Streamed(groups) => groups.len(),
        }
    }

    fn canonical(&self, group: usize) -> &str {
        match self {
            Self::Planned { groups, .. } => &groups[group].canonical,
            Self::Streamed(groups) => &groups[group].canonical,
        }
    }

    fn block_count(&self, group: usize) -> usize {
        match self {
            Self::Planned { groups, .. } => groups[group].blocks.len(),
            Self::Streamed(groups) => groups[group].blocks.len(),
        }
    }

    pub(super) fn total_blocks(&self) -> usize {
        (0..self.chromosome_count())
            .map(|group| self.block_count(group))
            .sum()
    }

    /// The variants the plan lists on chromosome `group`. Exact for the
    /// stream, which is filtered before it is blocked; a planned count is
    /// the stored rows of the planned row groups.
    fn planned_variants(&self, group: usize) -> usize {
        match self {
            Self::Planned { groups, .. } => groups[group]
                .blocks
                .iter()
                .map(|block| block.total_variants)
                .sum(),
            Self::Streamed(groups) => groups[group]
                .blocks
                .iter()
                .map(|block| block.variants.len())
                .sum(),
        }
    }

    pub(super) fn total_variants(&self) -> usize {
        (0..self.chromosome_count())
            .map(|group| self.planned_variants(group))
            .sum()
    }

    /// The blocks of the chromosomes in `groups`, in that order, each with
    /// its group. A planned run decodes them through one source, so
    /// decode-ahead crosses each chromosome's end.
    fn source<'a>(
        &'a self,
        groups: &'a [usize],
        runner: &StreamingGwasRunner,
    ) -> Result<SliceBlocks<'a>, Box<dyn Error>> {
        Ok(match self {
            Self::Planned {
                groups: planned,
                group_of_block,
            } => SliceBlocks::Planned {
                source: PlannedBlockSource::start(
                    groups
                        .iter()
                        .flat_map(|&group| planned[group].blocks.iter().cloned())
                        .collect(),
                    runner.prefetch_depth,
                    runner.prefetch_read_concurrency,
                    runner.identity_columns,
                )?,
                group_of_block,
            },
            Self::Streamed(streamed) => {
                SliceBlocks::Streamed(Box::new(groups.iter().flat_map(move |&group| {
                    streamed[group]
                        .blocks
                        .iter()
                        .map(move |block| (group, block))
                })))
            }
        })
    }
}

/// `items` grouped by the chromosome `chromosome` names, in first-seen
/// order, each group keeping the items' order.
fn by_chromosome<B>(
    items: Vec<B>,
    chromosome: impl Fn(&B) -> Cow<'_, str>,
) -> Vec<ChromosomeBlocks<B>> {
    let mut at: HashMap<String, usize> = HashMap::new();
    let mut groups: Vec<ChromosomeBlocks<B>> = Vec::new();
    for item in items {
        let canonical = chromosome(&item);
        let group = match at.get(canonical.as_ref()) {
            Some(&group) => group,
            None => {
                let canonical = canonical.into_owned();
                at.insert(canonical.clone(), groups.len());
                groups.push(ChromosomeBlocks {
                    canonical,
                    blocks: Vec::new(),
                });
                groups.len() - 1
            }
        };
        groups[group].blocks.push(item);
    }
    groups
}

/// The blocks one slice pulls, each with the chromosome group it belongs to.
enum SliceBlocks<'a> {
    Planned {
        source: PlannedBlockSource,
        group_of_block: &'a HashMap<usize, usize>,
    },
    Streamed(Box<dyn Iterator<Item = (usize, &'a VariantBlock)> + 'a>),
}

/// A pulled block: its group, the block, and its decoded identities.
type PulledBlock<'a> = (usize, Cow<'a, VariantBlock>, VariantIdentityMap);

impl<'a> SliceBlocks<'a> {
    /// The next block and the group its own index names. `None` once the
    /// slice's blocks are exhausted.
    fn next(&mut self) -> Result<Option<PulledBlock<'a>>, Box<dyn Error>> {
        match self {
            Self::Planned {
                source,
                group_of_block,
            } => {
                let Some((block, identities)) = source.next_block()? else {
                    return Ok(None);
                };
                let group = *group_of_block.get(&block.block_id).ok_or_else(|| {
                    format!(
                        "internal error: decoded block {} is not in the block plan",
                        block.block_id
                    )
                })?;
                Ok(Some((group, Cow::Owned(block), identities)))
            }
            Self::Streamed(blocks) => Ok(blocks
                .next()
                .map(|(group, block)| (group, Cow::Borrowed(block), streamed_identities(block)))),
        }
    }
}

/// A metadata-free block's identities, read from its variant ids.
fn streamed_identities(block: &VariantBlock) -> VariantIdentityMap {
    block
        .variants
        .iter()
        .map(|variant| {
            let (chrom, position) = fallback_locus(&variant.variant_id);
            (
                variant.variant_id.clone(),
                DecodedVariantIdentity {
                    chrom: chrom.into_owned(),
                    position,
                    alleles: None,
                },
            )
        })
        .collect()
}

/// What the run's scans add up to.
#[derive(Default)]
pub(super) struct ScanTally {
    pub(super) results_emitted: u64,
    /// Variants that pass the global selection, counted the first time a
    /// slice scans their chromosome. A chromosome no slice scans adds the
    /// variants a scan of it would keep, so a resume counts what a clean run
    /// does. The per-set QC and row-filter stats cover scanned work only.
    pub(super) variants_considered: u64,
    /// Phenotypes per slice, after dropping ids with no work.
    pub(super) width: usize,
    /// Phenotype slices the run planned, after dropping ids with no work.
    pub(super) slices: u32,
    /// Blocks decoded by each slice, in slice order.
    pub(super) blocks_decoded_by_slice: Vec<u32>,
    pub(super) genotype_passes: u32,
    /// Release decisions: scored slices that another planned slice followed,
    /// each released and trimmed.
    #[cfg(test)]
    pub(super) released_slices: u32,
    /// Blocks scored so far over every slice: the number observers see.
    blocks_scored: u64,
    counted: Vec<bool>,
}

impl ScanTally {
    pub(super) fn blocks_decoded(&self) -> u32 {
        self.blocks_decoded_by_slice.iter().sum()
    }

    /// The slices the scan ran; `None` when no phenotype had work.
    pub(super) fn slice_plan(&self) -> Option<crate::metadata::SchedulingExecuted> {
        let width = std::num::NonZeroUsize::new(self.width)?;
        (self.slices > 0).then_some(crate::metadata::SchedulingExecuted {
            width,
            slice_count: self.slices,
            genotype_passes: self.genotype_passes,
        })
    }
}

/// One slice's phenotypes, as the processor holds them.
#[derive(Default)]
struct SlicePhenotypes {
    binary: Arc<Vec<PhenotypeBitmap>>,
    quantitative: Vec<String>,
}

/// One chromosome's scan in a slice: its scope opens at the first scored
/// block and finishes after the last.
struct ChromosomeScan<'a> {
    group: usize,
    canonical: &'a str,
    /// The spellings of the chromosome its scored rows used.
    spellings: BTreeSet<Arc<str>>,
    opened: bool,
}

impl StreamingGwasRunner {
    /// Score every slice of `phenotype_ids` over `blocks`, loading each.
    pub(super) fn scan_slices(
        &mut self,
        phenotype_ids: &[String],
        blocks: &RunBlocks,
        genetic_data_chromosomes: &std::collections::HashSet<String>,
        selection_plan: &VariantSelectionPlan,
    ) -> Result<ScanTally, Box<dyn Error>> {
        let with_work = self.phenotype_ids_with_work(phenotype_ids)?;
        let plan =
            empiroar_core::PhenotypeBatchPlan::resolve(with_work.len(), self.phenotype_batch_size);
        let slices: Vec<&[String]> = plan.batches(&with_work).collect();
        if self.phenotype_batch_size.is_some() {
            info!(
                "Phenotype slice plan: width {} over {} phenotype(s) with work, {} pass(es)",
                plan.batch_size(),
                with_work.len(),
                slices.len()
            );
        }
        let last_slice = slices.len().saturating_sub(1);
        let required_chromosomes: Vec<String> = genetic_data_chromosomes.iter().cloned().collect();
        let mut tally = ScanTally {
            width: plan.batch_size(),
            slices: slices.len() as u32,
            counted: vec![false; blocks.chromosome_count()],
            ..ScanTally::default()
        };
        let mut loaded_any = false;
        let mut released_slices = 0u32;
        let mut release_time = Duration::ZERO;
        for (slice_idx, slice) in slices.into_iter().enumerate() {
            empiroar_core::cancel::check_cancelled()?;
            self.load_phenotype_slice(slice)?;
            let phenotypes = self.slice_phenotypes();
            // A slice that loads nothing (every id missing from the input, or
            // with no value) is planned for its diagnostics and skipped.
            self.plan_loaded_slice(genetic_data_chromosomes);
            let mut decoded = 0;
            if !phenotypes.binary.is_empty() || !phenotypes.quantitative.is_empty() {
                loaded_any = true;
                self.plan_slice_null_fits(
                    &phenotypes,
                    &required_chromosomes,
                    genetic_data_chromosomes,
                )?;
                let slice_start = Instant::now();
                decoded = self.scan_slice(&phenotypes, blocks, selection_plan, &mut tally)?;
                let scanned = slice_start.elapsed();
                if let Some(released) = self.finish_slice(phenotypes, slice_idx < last_slice) {
                    released_slices += 1;
                    release_time += released;
                }
                tally.genotype_passes += u32::from(decoded > 0);
                debug!("Phenotype slice {slice_idx} decoded {decoded} blocks in {scanned:.2?}");
            }
            tally.blocks_decoded_by_slice.push(decoded);
        }
        if released_slices > 0 {
            info!(
                "Released {released_slices} finished phenotype slice(s) before the next slice \
                 loaded: {release_time:.2?} in total"
            );
        }
        #[cfg(test)]
        {
            tally.released_slices = released_slices;
        }
        // A run with nothing to score is an error only when no phenotype was
        // left out as complete: a resume whose remaining ids load nothing has
        // already written everything it can.
        if !loaded_any && with_work.len() == phenotype_ids.len() {
            return Err("No phenotypes available for processing".into());
        }
        let skipped: Vec<usize> = (0..blocks.chromosome_count())
            .filter(|&group| !tally.counted[group])
            .collect();
        tally.variants_considered += self.skipped_variants(blocks, &skipped, selection_plan)?;
        Ok(tally)
    }

    /// End a scored slice. Its chunk timing is kept and its per-set caches
    /// dropped. When another planned slice follows, its loaded phenotypes
    /// are dropped too and the freed pages go back to the OS before the next
    /// slice allocates; the time that release took is returned. The last
    /// planned slice leaves its phenotypes to the runner's drop, so a
    /// one-pass run does no extra work.
    ///
    /// Scoring records chunk time under the configured sample-set id, so the
    /// snapshot covers every configured id and must precede the clears,
    /// which drop the timing accumulator.
    fn finish_slice(
        &mut self,
        phenotypes: SlicePhenotypes,
        another_slice_follows: bool,
    ) -> Option<Duration> {
        self.snapshot_phenotype_chunk_ns();
        self.clear_configured_sample_set_caches();
        if !another_slice_follows {
            return None;
        }
        let start = Instant::now();
        drop(phenotypes);
        if let Some(processor) = self.vectorized_processor.as_mut() {
            processor.release_slice();
        }
        release_freed_pages();
        Some(start.elapsed())
    }

    /// The variants of the chromosomes no slice scanned, as a scan would
    /// have counted them. A planned run asks the repository, in one call
    /// over every skipped chromosome's blocks, for the rows the selection
    /// keeps. The scanned chromosomes' partitions are published by now, so a
    /// count that fails for any reason but a cancel warns and keeps the
    /// planned rows, which a row-level filter can exceed. The metadata-free stream is
    /// filtered before it is blocked, so its held blocks count exactly.
    fn skipped_variants(
        &self,
        blocks: &RunBlocks,
        skipped: &[usize],
        selection_plan: &VariantSelectionPlan,
    ) -> Result<u64, Box<dyn Error>> {
        let planned = || -> u64 {
            skipped
                .iter()
                .map(|&group| blocks.planned_variants(group) as u64)
                .sum()
        };
        let RunBlocks::Planned { groups, .. } = blocks else {
            return Ok(planned());
        };
        if skipped.is_empty() {
            return Ok(0);
        }
        let listed: Vec<&BlockMetadata> = skipped
            .iter()
            .flat_map(|&group| &groups[group].blocks)
            .collect();
        match self
            .genotype_repository
            .count_selected_rows(&listed, selection_plan)
        {
            Ok(rows) => Ok(rows as u64),
            Err(error)
                if error.is::<empiroar_core::cancel::Cancelled>()
                    || empiroar_core::cancel::is_cancelled() =>
            {
                Err(Box::new(empiroar_core::cancel::Cancelled))
            }
            Err(error) => {
                warn!(
                    "Counting the selected variants of the {} chromosome(s) this resume did not \
                     scan failed ({error}); variants_considered_count uses their planned rows",
                    skipped.len()
                );
                Ok(planned())
            }
        }
    }

    /// `phenotype_ids` less those the work manifest leaves no partition in
    /// any sample set, so a resume plans no slice that would score nothing.
    /// An id the phenotype input lacks is kept: its load diagnoses it.
    fn phenotype_ids_with_work<'a>(
        &self,
        phenotype_ids: &'a [String],
    ) -> Result<Cow<'a, [String]>, Box<dyn Error>> {
        if self.work_manifest.is_none() {
            return Ok(Cow::Borrowed(phenotype_ids));
        }
        let available: std::collections::HashSet<String> = self
            .phenotype_repository
            .get_available_phenotype_ids()?
            .into_iter()
            .collect();
        let with_work: Vec<String> = phenotype_ids
            .iter()
            .filter(|phenotype_id| {
                !available.contains(phenotype_id.as_str())
                    || self.sample_sets.iter().any(|sample_set| {
                        self.has_remaining_work(&sample_set.sample_set_id, phenotype_id)
                    })
            })
            .cloned()
            .collect();
        if with_work.len() < phenotype_ids.len() {
            info!(
                "{} of {} phenotypes have every partition written and are not loaded",
                phenotype_ids.len() - with_work.len(),
                phenotype_ids.len()
            );
        }
        Ok(Cow::Owned(with_work))
    }

    /// The loaded slice's phenotypes; none when the slice loaded nothing.
    /// A slice load always builds the processor, so its absence here is an
    /// internal error.
    fn slice_phenotypes(&self) -> SlicePhenotypes {
        self.processor()
            .loaded_phenotypes()
            .map(|index| SlicePhenotypes {
                binary: index.binary(),
                quantitative: index.quantitative_ids().map(str::to_owned).collect(),
            })
            .unwrap_or_default()
    }

    /// Per sample set, decline the slice's pairs that cannot be scored, then
    /// fit what remains: the slice's null models without LOCO, or a plan
    /// each chromosome scope fits under LOCO. A pair whose every partition
    /// exists is neither declined nor fit.
    ///
    /// A missing LOCO offset in any set fails the slice after every set is
    /// checked, so one refusal names every missing pair. A set checked after
    /// a refusal is not fit; one checked before it already was.
    fn plan_slice_null_fits(
        &self,
        phenotypes: &SlicePhenotypes,
        required_chromosomes: &[String],
        genetic_data_chromosomes: &std::collections::HashSet<String>,
    ) -> Result<(), Box<dyn Error>> {
        let mut absent: Vec<crate::loco_offset_repo::AbsentLocoOffsets> = Vec::new();
        for sample_set in &self.sample_sets {
            let set_id = sample_set.sample_set_id.as_str();
            // A gated pair is omitted before LOCO coverage is consulted, so
            // a missing offset is not rewritten into `insufficient_cases`.
            // A pair WGR gated and this run kept has no partition and is a
            // missing offset.
            let post_gate_binary: Vec<PhenotypeBitmap> = phenotypes
                .binary
                .iter()
                .filter(|phenotype| {
                    !self.is_case_gated(set_id, &phenotype.id)
                        && self.has_remaining_work(set_id, &phenotype.id)
                })
                .cloned()
                .collect();
            // A degenerate pair is declined before LOCO coverage is
            // consulted, so it is recorded once, as degenerate.
            let analyzable_binary = self.processor().decline_degenerate_binary_phenotypes(
                &post_gate_binary,
                set_id,
                Some(&sample_set.samples),
                required_chromosomes,
            );
            let fit: Vec<PhenotypeBitmap> = if self.loco_source.is_some() {
                let loco_quantitative_ids: Vec<String> = phenotypes
                    .quantitative
                    .iter()
                    .filter(|phenotype_id| {
                        !self.is_quantitative_floor_declined(set_id, phenotype_id)
                            && self.has_remaining_work(set_id, phenotype_id)
                    })
                    .cloned()
                    .collect();
                let outcome = match self.processor().filter_phenotypes_with_loco_for_ancestry(
                    &analyzable_binary,
                    &loco_quantitative_ids,
                    set_id,
                    required_chromosomes,
                    &sample_set.samples,
                    self.processor_config.min_qt_samples,
                ) {
                    Ok(outcome) => outcome,
                    Err(crate::loco_offset_repo::LocoCoverageError::Absent(set_absent)) => {
                        absent.push(set_absent);
                        continue;
                    }
                    Err(crate::loco_offset_repo::LocoCoverageError::Read(error)) => {
                        if absent.is_empty() {
                            return Err(error.into());
                        }
                        return Err(
                            format!("{error}\n{}", missing_loco_offsets_error(&absent)).into()
                        );
                    }
                };
                let surviving_qt = loco_quantitative_ids.len() - outcome.skipped_quantitative_count;
                if outcome.valid_binary_indices.is_empty() && surviving_qt == 0 {
                    // Planned with nothing to fit: a LOCO scope refuses
                    // to open while a listed set has no plan.
                    if outcome.skipped_binary_count + outcome.skipped_quantitative_count > 0 {
                        warn!(
                            "No phenotypes (binary or quantitative) survive LOCO coverage for ancestry '{set_id}'; its pairs are recorded as loco_skip and nothing is scored for it"
                        );
                    } else {
                        info!(
                            "Ancestry '{set_id}' has nothing left to fit (gated, degenerate, \
                             floor-declined, or already written)"
                        );
                    }
                    Vec::new()
                } else {
                    info!(
                        "Ancestry '{set_id}': {} binary, {surviving_qt} quantitative survive LOCO coverage ({} binary skipped, {} quantitative skipped)",
                        outcome.valid_binary_indices.len(),
                        outcome.skipped_binary_count,
                        outcome.skipped_quantitative_count
                    );
                    outcome
                        .valid_binary_indices
                        .iter()
                        .map(|&idx| analyzable_binary[idx].clone())
                        .collect()
                }
            } else {
                analyzable_binary.into_iter().cloned().collect()
            };
            if !phenotypes.binary.is_empty() && absent.is_empty() {
                self.processor().fit_null_models(
                    &fit,
                    set_id,
                    Some(&sample_set.samples),
                    Some(genetic_data_chromosomes),
                )?;
            }
        }
        if !absent.is_empty() {
            return Err(missing_loco_offsets_error(&absent).into());
        }
        Ok(())
    }

    /// Scan the chromosomes the slice has work on, one scope each. Returns
    /// how many blocks it decoded.
    fn scan_slice(
        &self,
        phenotypes: &SlicePhenotypes,
        blocks: &RunBlocks,
        selection_plan: &VariantSelectionPlan,
        tally: &mut ScanTally,
    ) -> Result<u32, Box<dyn Error>> {
        let groups: Vec<usize> = (0..blocks.chromosome_count())
            .filter(|&group| self.slice_has_work_on(blocks.canonical(group)))
            .collect();
        if groups.is_empty() {
            info!("Every partition of this phenotype slice exists; no block is decoded");
            return Ok(0);
        }
        let planned_blocks: usize = groups.iter().map(|&group| blocks.block_count(group)).sum();
        let has_binary = !phenotypes.binary.is_empty();
        let has_quantitative = !phenotypes.quantitative.is_empty();
        let master_bitmap = self.processor().covariate_present_mask();
        let checks_plan = matches!(blocks, RunBlocks::Planned { .. })
            && self
                .results_repository()
                .is_some_and(|repo| repo.seals_partitions());
        let interval_map = selection_plan.regional_interval_map();
        let mut source = blocks.source(&groups, self)?;
        let mut left = vec![false; blocks.chromosome_count()];
        let mut scan: Option<ChromosomeScan<'_>> = None;
        let mut decoded = 0u32;
        const PROGRESS_LOG_EVERY_N_BLOCKS: u32 = 10;
        while let Some((group, mut block, block_identities)) = source.next()? {
            decoded += 1;
            if decoded.is_multiple_of(PROGRESS_LOG_EVERY_N_BLOCKS)
                || decoded as usize == planned_blocks
            {
                info!("Block progress: {decoded}/{planned_blocks} decoded");
            }
            if scan.as_ref().is_none_or(|scan| scan.group != group) {
                if let Some(done) = scan.take() {
                    self.leave_chromosome(done, &mut left, tally)?;
                }
                if left[group] {
                    return Err(format!(
                        "internal error: the slice's blocks return to chromosome {}",
                        blocks.canonical(group)
                    )
                    .into());
                }
                empiroar_core::cancel::check_cancelled()?;
                scan = Some(ChromosomeScan {
                    group,
                    canonical: blocks.canonical(group),
                    spellings: BTreeSet::new(),
                    opened: false,
                });
            }
            let scan = scan.as_mut().expect("a scan is open for the pulled block");
            if let Cow::Owned(decoded_block) = &mut block {
                decoded_block.variants.retain(|variant| {
                    selection_plan.matches_variant_id(&variant.variant_id, interval_map)
                });
            }
            if block.variants.is_empty() {
                continue;
            }
            if !tally.counted[group] {
                tally.variants_considered += block.variants.len() as u64;
            }
            tally.blocks_scored += 1;
            let (identities, chromosomes) = block_variant_identities(
                &block,
                &block_identities,
                &self.processor().string_interner(),
            )?;
            drop(block_identities);
            if checks_plan {
                check_block_on_plan(block.block_id, &chromosomes, scan.canonical)?;
            }
            scan.note(&chromosomes);
            if !scan.opened {
                let canonical = scan.canonical;
                self.processor()
                    .open_chromosome_scope(canonical, |set, phenotype| {
                        self.get_phenotypes_from_manifest(set, canonical)
                            .selects(phenotype)
                    })?;
                scan.opened = true;
            }
            self.processor().set_variant_metadata(Arc::new(identities));
            tally.results_emitted += self.process_block_for_all_sample_sets_with_flush(
                &block,
                &phenotypes.binary,
                has_binary,
                has_quantitative,
                master_bitmap,
            )? as u64;
            empiroar_core::cancel::check_cancelled()?;
            self.notify_observers_block_complete(tally.blocks_scored)?;
        }
        if let Some(done) = scan.take() {
            self.leave_chromosome(done, &mut left, tally)?;
        }
        Ok(decoded)
    }

    /// The scan has left `scan`'s chromosome: its variants are counted, and
    /// an opened scope finishes.
    fn leave_chromosome(
        &self,
        scan: ChromosomeScan<'_>,
        left: &mut [bool],
        tally: &mut ScanTally,
    ) -> Result<(), Box<dyn Error>> {
        left[scan.group] = true;
        tally.counted[scan.group] = true;
        if scan.opened {
            self.finish_chromosome(&scan)?;
        }
        Ok(())
    }

    /// Whether a scope of the slice on `canonical` would write a partition:
    /// the slice planned a pair there that its null-fit planning did not
    /// decline. Planning already left out what the manifest marks complete,
    /// case-gated pairs and quantitative pairs below the floor; the decline
    /// covers degenerate and LOCO-skipped pairs. A pair that never writes a
    /// partition stays in the manifest on every resume, so asking the
    /// manifest alone would decode the chromosome each time. Answered before
    /// anything is decoded, so a planned group's off-plan rows are not
    /// scored when the group has no work. Without a manifest every
    /// chromosome is scanned, as a clean run does.
    fn slice_has_work_on(&self, canonical: &str) -> bool {
        if self.work_manifest.is_none() {
            return true;
        }
        self.slice_partitions.get(canonical).is_some_and(|pairs| {
            pairs.iter().any(|(sample_set_id, phenotype_id)| {
                !self
                    .processor()
                    .is_pair_declined(sample_set_id, phenotype_id)
            })
        })
    }

    /// Publish every planned partition of the slice on the chromosome under
    /// each spelling its rows used, then tell observers the scan has left
    /// it and which phenotypes it published in every sample set. The
    /// processor then closes the scope, also when an observer failed, so a
    /// failed run does not keep the chromosome's state. A cancel during
    /// publication is returned as [`Cancelled`] so the caller's abort runs.
    ///
    /// [`Cancelled`]: empiroar_core::cancel::Cancelled
    fn finish_chromosome(&self, scan: &ChromosomeScan<'_>) -> Result<(), Box<dyn Error>> {
        let partitions = self.planned_partitions(scan);
        let published = self.publish_partitions(&partitions);
        let notified = match &published {
            Ok(count) => scan.spellings.iter().try_for_each(|spelling| {
                self.notify_observers_chrom_complete(spelling)?;
                self.notify_observers_phenotypes_published(
                    spelling,
                    &fully_published_phenotypes(&partitions, *count, spelling),
                )
            }),
            Err(_) => Ok(()),
        };
        self.processor().close_chromosome_scope();
        #[cfg(feature = "test-hooks")]
        if published.is_ok() {
            hold_after_publication(scan.canonical, &partitions);
        }
        published.and(notified)
    }

    /// Publish `partitions` in order and return how many were published.
    /// Each publication waits for the partition's in-flight writes, so it
    /// never publishes fewer rows than were stored, and once committed it
    /// survives a later cancel. The first error other than a cancel stops
    /// the chromosome's publication with one warning: the remaining
    /// partitions are left to finalize. Without a repository nothing waits,
    /// and every partition counts as published.
    fn publish_partitions(&self, partitions: &[GwasWorkUnit]) -> Result<usize, Box<dyn Error>> {
        let Some(repo) = self.results_repository() else {
            return Ok(partitions.len());
        };
        for (published, partition) in partitions.iter().enumerate() {
            let Err(error) = crate::results_repo::gwas_partition_key(partition).and_then(|key| {
                #[cfg(feature = "test-hooks")]
                fail_publication(&partition.chromosome)?;
                repo.on_partition_complete(&key)
            }) else {
                continue;
            };
            if error.is::<empiroar_core::cancel::Cancelled>()
                || empiroar_core::cancel::is_cancelled()
            {
                return Err(Box::new(empiroar_core::cancel::Cancelled));
            }
            warn!(
                "Published {published} of {} partitions of this chromosome; finalize publishes \
                 the rest. Publishing {}/{}/{} failed: {error}",
                partitions.len(),
                partition.sample_set_id,
                partition.phenotype_id,
                partition.chromosome
            );
            return Ok(published);
        }
        Ok(partitions.len())
    }

    /// The slice's planned partitions on the scanned chromosome, once under
    /// each spelling its rows used: rows carry that spelling, so their
    /// partition keys do.
    fn planned_partitions(&self, scan: &ChromosomeScan<'_>) -> Vec<GwasWorkUnit> {
        let Some(pairs) = self.slice_partitions.get(scan.canonical) else {
            return Vec::new();
        };
        scan.spellings
            .iter()
            .flat_map(|spelling| {
                pairs.iter().map(|(sample_set_id, phenotype_id)| {
                    GwasWorkUnit::new(
                        Arc::clone(sample_set_id),
                        Arc::clone(phenotype_id),
                        Arc::clone(spelling),
                    )
                })
            })
            .collect()
    }
}

impl ChromosomeScan<'_> {
    /// Record the spellings of this chromosome among a scored block's
    /// chromosomes. Another chromosome's rows, which only a planned block
    /// decoding off its plan carries in a run that seals nothing, are not
    /// this scope's to publish: finalize publishes them.
    fn note(&mut self, chromosomes: &[Arc<str>]) {
        for chrom in chromosomes {
            if !self.spellings.contains(chrom) && canonical_or_given(chrom) == self.canonical {
                self.spellings.insert(Arc::clone(chrom));
            }
        }
    }
}

/// The phenotypes whose every partition spelled `spelling` is among the
/// first `published` of `partitions`, in first-seen order.
fn fully_published_phenotypes(
    partitions: &[GwasWorkUnit],
    published: usize,
    spelling: &str,
) -> Vec<Arc<str>> {
    let (done, left) = partitions.split_at(published);
    let mut excluded: HashSet<&str> = left
        .iter()
        .filter(|unit| &*unit.chromosome == spelling)
        .map(|unit| &*unit.phenotype_id)
        .collect();
    done.iter()
        .filter(|unit| &*unit.chromosome == spelling && excluded.insert(&*unit.phenotype_id))
        .map(|unit| Arc::clone(&unit.phenotype_id))
        .collect()
}

/// Refuse a planned block that decodes to another chromosome than the one
/// its plan names. Against a repository that seals, the scan could
/// otherwise store into a partition it already published. A run that seals
/// nothing does not call this and scores the block as one spanning a
/// boundary.
fn check_block_on_plan(
    block_id: usize,
    chromosomes: &[Arc<str>],
    planned: &str,
) -> Result<(), Box<dyn Error>> {
    match chromosomes
        .iter()
        .find(|chrom| canonical_or_given(chrom) != planned)
    {
        Some(chrom) => Err(format!(
            "block {block_id} decodes chromosome {chrom}, but the block plan places it on \
             {planned}: each file mapping holds one chromosome, and a scan never returns to a \
             chromosome it left"
        )
        .into()),
        None => Ok(()),
    }
}

/// Feature `test-hooks` only: `<chromosome>` or `<chromosome>:<phenotype>`.
/// The scan waits the first time it publishes `<chromosome>` (or, with
/// `:<phenotype>`, the first time in the slice holding that phenotype),
/// once per process (a static latch), until the run is cancelled, so a
/// subprocess test can signal at a known point.
#[cfg(feature = "test-hooks")]
const HOLD_AFTER_CHROMOSOME_ENV: &str = "EMPIROAR_GWAS_TEST_HOLD_AFTER_CHROM";

/// Feature `test-hooks` only: names a chromosome whose partitions fail to
/// publish, as a transient repository error would, so they are left to
/// finalize to compact unsealed.
#[cfg(feature = "test-hooks")]
const FAIL_PUBLICATION_ENV: &str = "EMPIROAR_GWAS_TEST_FAIL_PUBLISH_CHROM";

#[cfg(feature = "test-hooks")]
fn fail_publication(chromosome: &str) -> Result<(), Box<dyn Error>> {
    match std::env::var(FAIL_PUBLICATION_ENV) {
        Ok(failed) if canonical_or_given(&failed) == canonical_or_given(chromosome) => {
            Err(format!("injected publication failure on {chromosome}").into())
        }
        _ => Ok(()),
    }
}

#[cfg(feature = "test-hooks")]
fn hold_after_publication(canonical: &str, partitions: &[GwasWorkUnit]) {
    static HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let Ok(spec) = std::env::var(HOLD_AFTER_CHROMOSOME_ENV) else {
        return;
    };
    let (held, phenotype) = match spec.split_once(':') {
        Some((chrom, phenotype)) => (chrom, Some(phenotype)),
        None => (spec.as_str(), None),
    };
    let held = canonical_or_given(held);
    let in_slice = phenotype.is_none_or(|phenotype| {
        partitions
            .iter()
            .any(|unit| &*unit.phenotype_id == phenotype)
    });
    if held != canonical || !in_slice || HELD.swap(true, std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    info!("Holding the scan after publishing {held} until the run is cancelled");
    let deadline = Instant::now() + std::time::Duration::from_secs(120);
    while !empiroar_core::cancel::is_cancelled() && Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// The run's refusal for `absent`, with the remediation the gwas surfaces
/// (CLI and Python) offer.
fn missing_loco_offsets_error(absent: &[crate::loco_offset_repo::AbsentLocoOffsets]) -> String {
    format!(
        "{}Check each sample set's LOCO root and that its phenotype and chromosome names match \
         the wgr output. A pair wgr skipped (--min-case-count, --min-control-count, \
         --min-qt-samples) needs the same thresholds here. Otherwise rerun wgr for the missing \
         pairs, or pass --allow-missing-loco-offsets (allow_missing_loco_offsets=True from \
         Python) to record them as loco_skip and analyze the rest.",
        crate::loco_offset_repo::AbsentLocoOffsets::refusal(absent)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chroms(names: &[&str]) -> Vec<Arc<str>> {
        names.iter().map(|name| Arc::from(*name)).collect()
    }

    /// A chromosome's blocks stay in plan order, and a chromosome the plan
    /// returns to, under the same or another spelling, joins its first
    /// group.
    #[test]
    fn blocks_group_by_canonical_chromosome_in_first_seen_order() {
        let groups = by_chromosome(vec!["chr1", "chr2", "1", "chrX", "chr2"], |name| {
            canonical_or_given(name)
        });
        let read: Vec<(&str, Vec<&str>)> = groups
            .iter()
            .map(|group| (group.canonical.as_str(), group.blocks.clone()))
            .collect();
        assert_eq!(
            read,
            [
                ("chr1", vec!["chr1", "1"]),
                ("chr2", vec!["chr2", "chr2"]),
                ("chrX", vec!["chrX"]),
            ]
        );
    }

    /// A block plan that lists one block twice cannot name the group a
    /// decoded block belongs to, so it is refused.
    #[test]
    fn a_plan_listing_a_block_twice_is_refused() {
        let block = |index: usize, chromosome: &str| BlockMetadata {
            row_groups: Vec::new(),
            block_index: index,
            total_variants: 1,
            global_start_snp: 0,
            global_end_snp: 1,
            chromosome: chromosome.to_string(),
        };
        let error = RunBlocks::planned(vec![block(0, "chr1"), block(1, "chr2"), block(0, "chr2")])
            .err()
            .expect("a repeated block index");
        assert!(error.contains("lists block 0 twice"), "{error}");
        let RunBlocks::Planned { group_of_block, .. } =
            RunBlocks::planned(vec![block(0, "chr1"), block(1, "chr2"), block(2, "1")]).unwrap()
        else {
            unreachable!("a plan groups planned blocks")
        };
        assert_eq!(group_of_block, HashMap::from([(0, 0), (1, 1), (2, 0)]));
    }

    /// A planned block that decodes to another chromosome is refused by
    /// name, also when that chromosome sits inside the block; another
    /// spelling of the planned chromosome is not.
    #[test]
    fn a_block_off_its_planned_chromosome_is_refused() {
        for decoded in [&["chr2"][..], &["1", "chr2"][..]] {
            let error = check_block_on_plan(7, &chroms(decoded), "chr1")
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(
                    "block 7 decodes chromosome chr2, but the block plan places it on chr1"
                ),
                "{error}"
            );
            assert!(
                error.contains("each file mapping holds one chromosome"),
                "{error}"
            );
        }
        check_block_on_plan(7, &chroms(&["1", "chr1"]), "chr1").unwrap();
    }

    /// A phenotype is fully published under a spelling only when every one
    /// of its partitions spelled so falls in the published prefix.
    #[test]
    fn a_phenotype_is_published_only_with_all_its_partitions() {
        let units = |list: &[(&str, &str, &str)]| -> Vec<GwasWorkUnit> {
            list.iter()
                .map(|(set, phenotype, chrom)| {
                    GwasWorkUnit::new(Arc::from(*set), Arc::from(*phenotype), Arc::from(*chrom))
                })
                .collect()
        };
        let one_spelling = units(&[
            ("pop1", "a", "chr1"),
            ("pop2", "a", "chr1"),
            ("pop1", "b", "chr1"),
            ("pop2", "b", "chr1"),
        ]);
        let two_spellings = units(&[
            ("pop1", "a", "1"),
            ("pop2", "a", "1"),
            ("pop1", "a", "chr1"),
            ("pop2", "a", "chr1"),
        ]);
        let set_major = units(&[
            ("pop1", "a", "chr1"),
            ("pop1", "b", "chr1"),
            ("pop2", "a", "chr1"),
            ("pop2", "b", "chr1"),
        ]);
        let cases: [(&str, &[GwasWorkUnit], usize, &str, &[&str]); 11] = [
            ("nothing published", &one_spelling, 0, "chr1", &[]),
            ("stop inside a's sets", &one_spelling, 1, "chr1", &[]),
            ("stop at the a/b boundary", &one_spelling, 2, "chr1", &["a"]),
            ("stop inside b's sets", &one_spelling, 3, "chr1", &["a"]),
            ("all published", &one_spelling, 4, "chr1", &["a", "b"]),
            ("first spelling complete", &two_spellings, 3, "1", &["a"]),
            (
                "stop inside the second spelling",
                &two_spellings,
                3,
                "chr1",
                &[],
            ),
            ("both spellings complete", &two_spellings, 4, "chr1", &["a"]),
            ("set-major: first set done", &set_major, 2, "chr1", &[]),
            (
                "set-major: stop inside the second set",
                &set_major,
                3,
                "chr1",
                &["a"],
            ),
            (
                "set-major: all published",
                &set_major,
                4,
                "chr1",
                &["a", "b"],
            ),
        ];
        for (case, partitions, published, spelling, expected) in cases {
            let phenotypes = fully_published_phenotypes(partitions, published, spelling);
            let names: Vec<&str> = phenotypes.iter().map(|id| &**id).collect();
            assert_eq!(names, expected, "{case}");
        }
    }

    /// Spellings of the scope's chromosome are kept once each; another
    /// chromosome's rows are not this scope's to publish.
    #[test]
    fn a_scan_keeps_each_spelling_of_its_chromosome_once() {
        let mut scan = ChromosomeScan {
            group: 0,
            canonical: "chr1",
            spellings: BTreeSet::new(),
            opened: false,
        };
        scan.note(&chroms(&["chr1", "1"]));
        scan.note(&chroms(&["1", "chr2"]));
        let spellings: Vec<&str> = scan.spellings.iter().map(|s| &**s).collect();
        assert_eq!(spellings, ["1", "chr1"]);
    }
}
