//! Shared value objects for the LD-clump engine.
//!
//! Clumping reduces to a **lexicographically-first maximal independent set
//! (LFMIS)** over a per-chromosome conflict graph: vertices are
//! lead-eligible variants (`p <= clump_p1`), an (undirected) edge joins two
//! of them iff they sit within `clump_kb` AND have genotypic `r2 >
//! clump_r2`, and the vertex priority is `(p ascending, seq ascending)`.
//! PLINK's greedy index selection and a parallel deterministic priority-MIS
//! compute the **same** lead set, so the two strategies behind
//! [`ChromosomeClumper`] differ only in how they find the leads — the
//! member-assignment and reporting passes in [`super::resolve`] are shared.
//!
//! These types carry the inputs/outputs that flow between the p-value
//! source, the strategies, and the resolver. The genotype payloads are
//! reused from the LD-prune engine ([`PreparedVariant`]); clumping decodes
//! only its working set (variants with `p <= clump_p2`) via the prune
//! source's allowlist path, so the resident set per `(phenotype,
//! sample_set, chromosome)` is small.

use crate::ld_prune::R2BoundSkip;
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::ld_prune::kernel::pair_r2_with_planes;
use crate::ld_prune::model::PreparedVariant;

/// Per-chromosome lead-selection strategy. Both modes produce the exact
/// same lead set (LFMIS); they differ only in orchestration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default, Serialize, Deserialize)]
#[clap(rename_all = "lowercase")]
#[serde(rename_all = "snake_case")]
pub enum ClumpMode {
    /// Deterministic parallel priority-MIS. Builds the conflict graph among
    /// lead-eligible variants in parallel, then resolves the MIS in priority
    /// order. Bit-identical leads to [`ClumpMode::Greedy`], independent of
    /// thread count. Parallelizes *within* a chromosome; that intra-chromosome
    /// `par_iter` composes under the runner's flat `(unit, chromosome)`
    /// work-list via rayon work-stealing — best when a single dense
    /// "tall-pole" chromosome dominates the run.
    Parallel,
    /// Single-threaded greedy index selection (default): walk
    /// lead-eligible variants in `(p, seq)` order, the first unclaimed one
    /// becomes a lead and claims its in-window `r2 > clump_r2` neighbours.
    /// Single-threaded per chromosome; parallelism comes entirely from the
    /// runner's flat `(unit, chromosome)` work-list, so many chromosomes across
    /// units run concurrently — the better default for phenome-wide runs with
    /// many small per-unit working sets. Produces identical clumps to
    /// [`ClumpMode::Parallel`].
    #[default]
    Greedy,
}

/// How clump results are written out.
///
/// The two layouts are byte-for-byte the same clumps, differing only in the
/// on-disk shape and therefore the write concurrency:
///
/// - [`ClumpOutputLayout::Flat`] (default): one set of
///   `<sample_set>__<phenotype>.{clumps.tsv,clumps.parquet,clumped}`
///   files per unit, accumulated then written once. The `.clumped` file
///   reuses the PLINK 1.9 header and is not a drop-in for `TOTAL` or the
///   histogram.
/// - [`ClumpOutputLayout::Hive`] (the mega-run layout): a Hive-partitioned
///   `sample_set_id=…/phenotype_id=…/clumps.parquet` dataset, each unit written
///   independently with no cross-unit accumulation, so phenome-wide runs scale
///   without a single writer bottleneck.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default, Serialize, Deserialize)]
#[clap(rename_all = "lowercase")]
#[serde(rename_all = "snake_case")]
pub enum ClumpOutputLayout {
    #[default]
    Flat,
    Hive,
}

/// All inputs one chromosome's lead selection + member assignment needs.
///
/// The variant slice is in `seq == position` order (ascending), every
/// entry has `p <= clump_p2`, and `lead_eligible[seq]` marks the
/// `p <= clump_p1` subset that may become a lead.
///
/// `variants` holds *borrows* rather than owned genotypes so a batch of units
/// can share one decode of the panel: the runner decodes the union working set
/// for a chromosome once, then hands each unit a compacted `Vec<&_>` of just
/// its own working set. Every unit therefore still sees a dense `seq` space
/// covering exactly its own variants — the algorithms below are unchanged and
/// the clumps are byte-identical to a per-unit decode — while the ~20 KB
/// roaring payloads are never copied.
pub(crate) struct ChromClumpContext<'a> {
    pub chrom: &'a str,
    /// Working-set variants for this chromosome, ascending by position.
    pub variants: &'a [&'a PreparedVariant],
    /// Headline p-value per `seq` (parallel to `variants`).
    pub p_by_seq: &'a [f64],
    /// Optional effect size per `seq` (parallel to `variants`), carried
    /// through to the lead output. Never used for lead selection.
    pub effect_by_seq: &'a [Option<f64>],
    /// `p <= clump_p1` per `seq` (lead-eligible). A `false` entry is
    /// member-only (`clump_p1 < p <= clump_p2`).
    pub lead_eligible: &'a [bool],
    /// Number of samples the LD/r² is computed over (the sample subset).
    pub total_samples: u32,
    /// Inclusive base-pair radius of the clump window. A pair `(a, b)` is
    /// in-window iff `|pos_a - pos_b| <= bp_radius`. PLINK maps
    /// `--clump-kb K` to `bp_radius = K * 1000 - 1`.
    pub bp_radius: u64,
    /// Minimum genotypic r² for a conflict edge / clump membership.
    pub r2_threshold: f64,
    /// Which pairs skip exact r² because their genotype r² upper bound is
    /// below `r2_threshold`; see [`R2BoundSkip`].
    pub r2_bound_skip: R2BoundSkip,
}

impl ChromClumpContext<'_> {
    /// Inclusive `seq` range `[lo, hi]` of variants within `bp_radius` of
    /// `seq`. Uses binary search over the position-sorted slice.
    #[inline]
    pub(crate) fn window_bounds(&self, seq: usize) -> (usize, usize) {
        let n = self.variants.len();
        if n == 0 {
            return (0, 0);
        }
        let pos = self.variants[seq].position;
        let lo_target = pos.saturating_sub(self.bp_radius);
        let hi_target = pos.saturating_add(self.bp_radius);
        let lo = self.variants.partition_point(|v| v.position < lo_target);
        let hi_excl = self.variants.partition_point(|v| v.position <= hi_target);
        (lo, hi_excl.saturating_sub(1).min(n - 1))
    }

    /// Genotypic r² between two working-set variants (reuses the prune
    /// kernel, so it is bit-identical to `plink2 --clump-unphased`).
    #[inline]
    pub(crate) fn pair_r2(&self, a: usize, b: usize) -> f64 {
        pair_r2_with_planes(self.variants[a], self.variants[b], self.total_samples)
    }

    /// True when the genotype r² upper bound proves the pair cannot reach
    /// the threshold, so exact r² evaluation can be skipped.
    #[inline]
    pub(crate) fn r2_bound_skips(&self, a: usize, b: usize) -> bool {
        self.r2_bound_skip.skips_pair(
            self.variants[a],
            self.variants[b],
            self.total_samples,
            self.r2_threshold,
        )
    }

    /// Clump edge test (`r2 > clump_r2`, strict).
    #[inline]
    pub(crate) fn is_edge(&self, r2: f64) -> bool {
        r2 > self.r2_threshold
    }
}

/// Strict total-order priority predicate: `true` iff variant `a` outranks
/// `b`. Lower p-value wins; ties break on the smaller `seq` (PLINK breaks
/// equal p-values by variant index, which is position order here). The
/// strict total order is what makes the LFMIS — and hence both
/// strategies — deterministic.
#[inline]
pub(crate) fn priority_higher(a_seq: usize, a_p: f64, b_seq: usize, b_p: f64) -> bool {
    if a_p < b_p {
        true
    } else if a_p > b_p {
        false
    } else {
        a_seq < b_seq
    }
}

/// Per-chromosome lead-selection result: which `seq`s are clump leads plus
/// the r² work counters for the run summary.
pub(crate) struct LeadSelection {
    /// `is_lead[seq] == true` iff `seq` is a clump index (lead). Only
    /// lead-eligible variants can be leads.
    pub is_lead: Vec<bool>,
    /// Number of exact r² evaluations performed during lead selection.
    pub comparisons: u64,
    /// Number of in-window pairs skipped via the genotype r² bound.
    pub r2_bound_skipped: u64,
}

/// Per-chromosome lead-selection strategy. Implementors are stateless
/// dispatch tags; they must return the **same** lead set (the LFMIS).
pub(crate) trait ChromosomeClumper: Sync {
    /// Select clump leads for one chromosome's working set.
    fn select_leads(&self, ctx: &ChromClumpContext<'_>) -> LeadSelection;
}
