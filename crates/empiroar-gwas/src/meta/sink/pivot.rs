//! Per-block `(phenotype, variant)` pivot for the meta sink.
//!
//! Owns the contribution map, the block-scoped variant-id interner, and the
//! cohort-duplicate collapse that runs before the min-cohort gate.

use std::collections::hash_map::Entry;
use std::sync::Arc;

use ahash::AHashMap;

use crate::meta::aggregator::VariantMetaAggregator;
use crate::meta::cohort_resolver::CohortResolver;
use crate::meta::contribution::{
    admit_row, CohortAdmission, ContributionsByAllele, MetaContribution, VariantContributions,
    VariantKey,
};
use crate::meta::input_row::MetaInputRow;
use crate::meta::regression_allowlist::RegressionAllowlist;
use crate::meta::result_record::MetaResult;

use super::{MetaCounters, MinCohortFilter};

/// Per-block contribution map.
///
/// Holds the `(phenotype, variant) -> VariantContributions` accumulator plus
/// a block-scoped `variant_id` interner. Both are cleared together on every
/// drain (never across a block) so the interner cannot become a second source
/// of truth or grow unbounded; they retain bucket capacity to avoid per-block
/// rehash churn.
///
/// Interning collapses the same CPRA `variant_id` that recurs once per
/// phenotype within a block into a single `Arc<str>` allocation. It does not
/// reduce the number of pivot entries (still one per `(variant, phenotype)`),
/// only the duplicated id-string bytes.
pub(in crate::meta) struct VariantPivot {
    grouped: AHashMap<VariantKey, VariantContributions>,
    variant_id_interner: AHashMap<Box<str>, Arc<str>>,
}

impl VariantPivot {
    pub(super) fn new() -> Self {
        Self {
            grouped: AHashMap::new(),
            variant_id_interner: AHashMap::new(),
        }
    }

    /// Return the interned `Arc<str>` for `variant_id`, allocating once on
    /// first sight within the current block window.
    fn intern_variant_id(&mut self, variant_id: &str) -> Arc<str> {
        if let Some(existing) = self.variant_id_interner.get(variant_id) {
            return Arc::clone(existing);
        }
        let arc: Arc<str> = Arc::from(variant_id);
        self.variant_id_interner
            .insert(Box::from(variant_id), Arc::clone(&arc));
        arc
    }

    pub(super) fn accept(
        &mut self,
        row: &MetaInputRow<'_>,
        resolver: &CohortResolver,
        counters: &mut MetaCounters,
        min_cohort_mcc: u32,
        admission: CohortAdmission,
        regression_types: &RegressionAllowlist,
    ) {
        // Count the label before the cohort gate. An unknown cohort is
        // otherwise silent, and the warning is about the label, not admission.
        // The shared gate owns the counter order after that resolve.
        let Some(idx) = resolver.resolve(row.sample_set_id) else {
            if row.unrecognized_regression_type {
                counters.n_unrecognized_regression_type += 1;
            }
            return;
        };
        let Some((contribution, allele)) = admit_row(
            row,
            idx,
            counters,
            min_cohort_mcc,
            admission,
            regression_types,
        ) else {
            return;
        };
        let variant_id = self.intern_variant_id(row.variant_id);
        let key = VariantKey::new(Arc::clone(row.phenotype_id), variant_id);
        // Only the first contribution seeds chrom/position; they are invariant
        // per variant_id, so later contributions reuse the stored value.
        match self.grouped.entry(key) {
            Entry::Occupied(mut entry) => entry.get_mut().contributions.push(allele, contribution),
            Entry::Vacant(entry) => {
                entry.insert(VariantContributions {
                    chrom: Arc::clone(row.chrom),
                    position: row.position,
                    contributions: ContributionsByAllele::new(allele, contribution),
                });
            }
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.grouped.is_empty()
    }

    /// Number of distinct `(variant, phenotype)` keys currently buffered.
    pub(super) fn len(&self) -> usize {
        self.grouped.len()
    }

    /// Drain the contribution map into `out` through [`pool_variant`],
    /// incrementing `counters` for every drop. The emitted records are
    /// counted by the caller once the batch is stored.
    pub(super) fn drain_into(
        &mut self,
        out: &mut Vec<MetaResult>,
        agg: &dyn VariantMetaAggregator,
        filter: &MinCohortFilter,
        counters: &mut MetaCounters,
    ) {
        for (key, group) in self.grouped.drain() {
            let VariantContributions {
                chrom,
                position,
                contributions,
            } = group;
            if let Some(result) =
                pool_variant(&key, chrom, position, contributions, agg, filter, counters)
            {
                out.push(result);
            }
        }
        // Drain the interner in lockstep with the pivot map: the interned
        // Arcs are only valid for keys of this block, and holding them across
        // blocks would make the interner a second, drifting source of truth.
        self.variant_id_interner.clear();
    }
}

/// Pool one variant: keep the lowest cohort's allele, collapse duplicate
/// cohorts, apply the min-cohort gate, and aggregate. Every drop is counted
/// on `counters`; the emitted record is not, so each caller counts it with
/// [`MetaCounters::count_record`] at its own commit point.
///
/// Contributions are sorted by [`pooling_order`] so the aggregator output
/// and the surviving duplicate are bit-identical regardless of arrival or
/// spill order. Inline and replay parity depends on this.
pub(in crate::meta) fn pool_variant(
    key: &VariantKey,
    chrom: Arc<str>,
    position: u32,
    contributions: ContributionsByAllele,
    agg: &dyn VariantMetaAggregator,
    filter: &MinCohortFilter,
    counters: &mut MetaCounters,
) -> Option<MetaResult> {
    let mut contribs = contributions.into_reference(counters);
    // One row per cohort (at most MAX_COHORTS = 64) plus any duplicates, so
    // this sort is cheap; it lets the dedup below run in a single pass.
    contribs.sort_unstable_by(pooling_order);
    // Collapse duplicate contributions for the same cohort so a cohort is
    // never inverse-variance weighted twice. Duplicates arise when replaying
    // a non-compacted or legacy `append-naive` GWAS tree where one
    // `(sample_set_id, chrom, phenotype)` leaf holds several parquet files
    // that repeat a variant. In the intended (same-run, pre-compaction) case
    // those rows recompute identical statistics, so the collapse is
    // value-preserving. Output-directory reuse across differing runs (legacy
    // `append-naive` output) can instead place divergent beta/se under one
    // `cohort_idx`; the duplicate with the smallest standard error, then the
    // smallest beta, survives, and `dedup_collapse_cohorts` counts divergent
    // drops separately (`n_duplicate_cohort_divergent`). Must run before
    // `filter.admits` so the gate sees the distinct-cohort count, not the raw
    // row count.
    let n_before = contribs.len();
    let n_divergent = dedup_collapse_cohorts(&mut contribs);
    counters.n_dropped_duplicate_cohort += (n_before - contribs.len()) as u64;
    counters.n_duplicate_cohort_divergent += n_divergent;
    let cohort_bits = contribs.iter().fold(0u64, |bits, contribution| {
        bits | (1u64 << contribution.cohort_idx)
    });
    counters
        .cohort_coverage
        .observe(&key.phenotype_id, cohort_bits);

    if !filter.admits(contribs.len()) {
        counters.n_skipped_min_cohorts += 1;
        return None;
    }
    let result = agg.aggregate(key, chrom, position, &contribs);
    if result.is_none() {
        counters.n_dropped_bad_se += 1;
    }
    result
}

/// Total order over every pooled field: `cohort_idx`, then `se`, then
/// `beta`, then the counts and regression type. Floats use
/// [`f32::total_cmp`]. The first row of each cohort is the duplicate the
/// collapse keeps.
fn pooling_order(a: &MetaContribution, b: &MetaContribution) -> std::cmp::Ordering {
    let counts = |c: &MetaContribution| {
        (
            c.n_samples,
            c.n_cases,
            c.n_controls,
            c.n_alt_alleles,
            c.n_ref_alleles,
            c.min_cell_count,
            c.regression_type.index(),
        )
    };
    a.cohort_idx
        .cmp(&b.cohort_idx)
        .then_with(|| a.se.total_cmp(&b.se))
        .then_with(|| a.beta.total_cmp(&b.beta))
        .then_with(|| counts(a).cmp(&counts(b)))
}

/// Collapse runs of equal `cohort_idx` to their first element, retaining the
/// original `Vec`'s order for the surviving distinct cohorts. `contribs` must
/// already be sorted by `cohort_idx` (so duplicates are contiguous).
///
/// Returns the number of dropped rows whose pooled inputs (`beta`, `se`)
/// differed from the retained row for the same cohort. The retained row is the
/// first of each run in [`pooling_order`]: the duplicate with the smallest
/// standard error, then the smallest beta. A nonzero return means at least
/// one dropped duplicate would have changed the pool, so the collapse kept
/// the most precise row rather than deduplicating equal values. Reporting is
/// left to the caller (the CLI surfaces one aggregate warning from the run
/// counter) so this stays a pure compaction+counting pass with no I/O policy
/// or per-row logging.
///
/// Divergence is an exact `f32` bit compare via `to_bits`: two rows that
/// recomputed identical statistics (the intended duplicate case) compare
/// equal, and any genuine difference — including a `NaN`/`-0.0` distinction —
/// is surfaced rather than smoothed by an epsilon.
pub(super) fn dedup_collapse_cohorts(contribs: &mut Vec<MetaContribution>) -> u64 {
    if contribs.len() < 2 {
        return 0;
    }
    let mut divergent: u64 = 0;
    let mut write = 0usize;
    for read in 0..contribs.len() {
        if write > 0 && contribs[read].cohort_idx == contribs[write - 1].cohort_idx {
            let kept = &contribs[write - 1];
            let dropped = &contribs[read];
            if kept.beta.to_bits() != dropped.beta.to_bits()
                || kept.se.to_bits() != dropped.se.to_bits()
            {
                divergent += 1;
            }
            // Drop `read` by not advancing `write`.
            continue;
        }
        if read != write {
            contribs.swap(read, write);
        }
        write += 1;
    }
    contribs.truncate(write);
    divergent
}
