//! Parallel block loop: decode raw storage, classify alleles, accumulate.

use std::error::Error;
use std::time::Instant;

use rayon::prelude::*;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_genotype_io::container_scope::{union_decode_scope, ContainerScope};
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, IdentityColumns, ParquetGenotypeRepository,
};
use empiroar_identity::sample_utils::SampleSet;
use empiroar_identity::variant_utils::VariantFilter;

use super::accumulator::{Accumulator, CompactIndex, SampleQcCounts, VariantTotals};
use super::allele_type::AlleleBucket;
use super::kernel::{accumulate_rows, KernelRow, KernelTuning, SetView};
use super::slots::{MemoryBudget, SlotPlan, SlotPool};
use crate::variant_qc::selection_plan;
use crate::variant_qc_timing::PhaseTimer;

/// Runner knobs resolved from the CLI or an embedder.
#[derive(Debug, Clone, Copy)]
pub struct SampleQcRunnerConfig {
    pub num_threads: usize,
    pub batch_size: usize,
    pub budget: MemoryBudget,
}

/// Reduced counters for every sample in the evaluated sample sets.
pub struct SampleQcOutcome {
    acc: Accumulator,
    index: CompactIndex,
    pub slot_plan: SlotPlan,
    pub budget: MemoryBudget,
    pub processing_time_ms: u64,
}

impl SampleQcOutcome {
    /// Outcome with fixed totals and no samples, for payload golden tests.
    #[cfg(test)]
    pub(crate) fn fixed(
        totals: VariantTotals,
        slot_plan: SlotPlan,
        budget: MemoryBudget,
        processing_time_ms: u64,
    ) -> Self {
        let index = CompactIndex::from_sample_sets(&[]);
        let mut acc = Accumulator::new(&index, 0);
        acc.totals = totals;
        Self {
            acc,
            index,
            slot_plan,
            budget,
            processing_time_ms,
        }
    }

    pub fn totals(&self) -> &VariantTotals {
        self.acc.totals()
    }

    /// `(master sample index, metrics)` for every sample of `sample_sets[set]`,
    /// in ascending master order.
    pub fn rows_for<'a>(
        &'a self,
        set: usize,
        sample_set: &'a SampleSet,
    ) -> impl Iterator<Item = (u32, SampleQcCounts)> + 'a {
        sample_set.samples.iter().map(move |idx| {
            let position = self
                .index
                .position(idx)
                .expect("every sample-set member is in the union index");
            (idx, self.acc.derive(position, set))
        })
    }
}

/// Samples whose roaring containers `plan_blocks` kept.
///
/// The planning bitmap can name an index in a container it does not touch.
/// That index is not decoded, so it is not in this bitmap.
fn materialized_universe(scope: Option<&ContainerScope>, master_len: u32) -> croaring::Bitmap {
    let Some(scope) = scope else {
        return croaring::Bitmap::from_range(0..master_len);
    };
    let mut universe = croaring::Bitmap::new();
    for range in scope.materialized_ranges(master_len) {
        universe.add_range(range.start..range.end);
    }
    universe
}

/// Run sample QC over `sample_sets` in one pass over genotypes.
pub fn run_sample_qc(
    repo: &ParquetGenotypeRepository,
    coding: DatasetGenotypeCoding,
    sample_sets: &[SampleSet],
    variant_filter: Option<&VariantFilter>,
    chromosomes: Option<&[String]>,
    config: SampleQcRunnerConfig,
    timer: &PhaseTimer,
) -> Result<SampleQcOutcome, Box<dyn Error>> {
    let planning = union_decode_scope(
        &sample_sets
            .iter()
            .map(|set| &set.samples)
            .collect::<Vec<_>>(),
    );
    run_sample_qc_with_planning(
        repo,
        coding,
        sample_sets,
        &planning,
        variant_filter,
        chromosomes,
        config,
        timer,
    )
}

pub(crate) fn run_sample_qc_with_planning(
    repo: &ParquetGenotypeRepository,
    coding: DatasetGenotypeCoding,
    sample_sets: &[SampleSet],
    planning: &croaring::Bitmap,
    variant_filter: Option<&VariantFilter>,
    chromosomes: Option<&[String]>,
    config: SampleQcRunnerConfig,
    timer: &PhaseTimer,
) -> Result<SampleQcOutcome, Box<dyn Error>> {
    let start = Instant::now();
    let index = CompactIndex::from_sample_sets(sample_sets);
    let slot_plan = SlotPlan::new(
        &index,
        sample_sets.len(),
        config.num_threads,
        config.budget.bytes,
    )?;
    log::info!(
        "sample-qc accumulators: {} slot(s) x {} MiB for {} samples across {} sample set(s) \
         (budget {} MiB, {})",
        slot_plan.slots,
        slot_plan.slot_bytes / (1024 * 1024),
        index.len(),
        sample_sets.len(),
        config.budget.bytes / (1024 * 1024),
        config.budget.source.as_str(),
    );

    let plan_g = timer.start();
    let selection = selection_plan(variant_filter, chromosomes, &[]);
    let request = BlockPlanRequest::new(config.batch_size)
        .with_selection_plan_opt(selection.as_ref())
        .with_decode_scope(planning);
    let blocks = repo.plan_blocks(&request)?;
    let materialized = materialized_universe(
        blocks.first().and_then(|block| {
            block
                .row_groups
                .first()
                .and_then(|group| group.metadata.decode_scope.as_ref())
        }),
        repo.sample_index().len() as u32,
    );
    timer.stop("compute.parquet_planning", plan_g);
    log::info!("sample-qc block plan: {} blocks", blocks.len());

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(config.num_threads.max(1))
        .build()?;
    let slots = SlotPool::new(slot_plan, &index, sample_sets.len());
    let views = SetView::from_sample_sets(sample_sets);

    pool.install(|| {
        blocks
            .into_par_iter()
            .try_for_each(|block| -> Result<(), String> {
                let decode_g = timer.start();
                let genotypes: Vec<ETXRoaringGenotype> =
                    ParquetGenotypeRepository::process_block_oriented_from_metadata(&block)
                        .map_err(|e| format!("genotype decode failed: {e}"))?
                        .into_iter()
                        .map(ETXRoaringGenotype::from_oriented_owned)
                        .filter(|g| variant_filter.is_none_or(|f| f.matches_variant(&g.variant_id)))
                        .collect();
                timer.stop("io.process_block", decode_g);
                if genotypes.is_empty() {
                    return Ok(());
                }

                let ids_g = timer.start();
                let identities = ParquetGenotypeRepository::process_block_identities_from_metadata(
                    &block,
                    IdentityColumns::LocusAndAlleles,
                )
                .map_err(|e| format!("allele decode failed: {e}"))?;
                timer.stop("io.identities", ids_g);

                let mut rows = Vec::with_capacity(genotypes.len());
                for g in &genotypes {
                    coding.validate_variant(g).map_err(|e| e.to_string())?;
                    let alleles = identities
                        .get(&g.variant_id)
                        .and_then(|identity| identity.alleles.as_deref());
                    let bucket = alleles.map_or(AlleleBucket::Other, |a| {
                        AlleleBucket::classify(a.reference(), a.alternate())
                    });
                    rows.push(KernelRow::new(g, bucket, coding, alleles.is_some()));
                }

                let kernel_g = timer.start();
                slots.with_slot(|acc| {
                    accumulate_rows(
                        acc,
                        &rows,
                        &index,
                        &views,
                        Some(&materialized),
                        KernelTuning::DEFAULT,
                    )
                });
                timer.stop("compute.sample_qc_kernel", kernel_g);
                empiroar_core::cancel::check_cancelled().map_err(|e| e.to_string())
            })
    })?;

    let reduce_g = timer.start();
    let acc = pool.install(|| slots.reduce());
    timer.stop("compute.reduce", reduce_g);

    Ok(SampleQcOutcome {
        acc,
        index,
        slot_plan,
        budget: config.budget,
        processing_time_ms: start.elapsed().as_millis() as u64,
    })
}
