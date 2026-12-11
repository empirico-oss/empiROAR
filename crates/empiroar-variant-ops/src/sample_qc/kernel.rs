//! Accumulation over raw storage bitmaps.
//!
//! Work per variant is `O(min(het + stored-hom + missing, span / 64))`, where
//! `span` is the master index range of the evaluated samples: sparse rows
//! visit each stored call, dense rows are added a 64-sample word at a time.
//! The implicit class on either orientation (hom-REF on a direct row,
//! hom-ALT on a complemented one) is never iterated, and no complement bitmap
//! is built.
//!
//! The same mask is what `seed_materialized` walks and what a subset dense
//! row is subtracted against. Dropping it would count samples the decoder
//! did not materialize.

use croaring::Bitmap;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_identity::sample_utils::SampleSet;

use super::accumulator::{Accumulator, CompactIndex, DenseTarget};
use super::allele_type::AlleleBucket;

/// Sample sets as the kernel reads them: the bitmap and its cardinality,
/// resolved once.
pub(crate) struct SetView<'a> {
    samples: &'a Bitmap,
    size: u64,
}

impl<'a> SetView<'a> {
    pub(crate) fn from_sample_sets(sample_sets: &'a [SampleSet]) -> Vec<Self> {
        sample_sets
            .iter()
            .map(|set| SetView {
                samples: &set.samples,
                size: set.samples.cardinality(),
            })
            .collect()
    }
}

/// One storage row plus what the kernel needs to read it.
pub(crate) struct KernelRow<'a> {
    pub genotype: &'a ETXRoaringGenotype,
    pub bucket: AlleleBucket,
    /// The stored hom bitmap holds hom-REF samples; hom-ALT is implicit.
    pub complemented: bool,
    pub has_alleles: bool,
}

impl<'a> KernelRow<'a> {
    pub(crate) fn new(
        genotype: &'a ETXRoaringGenotype,
        bucket: AlleleBucket,
        coding: DatasetGenotypeCoding,
        has_alleles: bool,
    ) -> Self {
        Self {
            genotype,
            bucket,
            complemented: coding.requires_alt_complement(genotype),
            has_alleles,
        }
    }
}

/// How a block is split between the carrier scatter and the sliced counters.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KernelTuning {
    /// Master samples per scatter tile. A block's sparse rows are scattered
    /// one tile at a time, so the counters they write stay cache resident
    /// instead of every variant streaming whole planes through memory.
    pub tile: u32,
    /// A row whose stored calls reach `span / dense_divisor` is added a word
    /// at a time instead of a call at a time; `0` disables that path. `span`
    /// is the master index range, the width of the sliced planes.
    pub dense_divisor: u64,
}

impl KernelTuning {
    pub(crate) const DEFAULT: Self = Self {
        tile: 1 << 14,
        dense_divisor: 32,
    };
}

/// Fold `rows` into `acc`.
///
/// `universe` is the decode scope. On a complemented row, implicit hom-alt is
/// that universe minus het, stored hom, and missing. `None` is the evaluated
/// index.
pub(crate) fn accumulate_rows(
    acc: &mut Accumulator,
    rows: &[KernelRow<'_>],
    index: &CompactIndex,
    sets: &[SetView<'_>],
    universe: Option<&Bitmap>,
    tuning: KernelTuning,
) {
    debug_assert!(tuning.tile > 0);
    let span = index.master_span();
    let seeded = materialized_mask(index, universe);
    // A master-space plane needs its own mask: `seeded` is in compact space.
    let master_scope = acc
        .dense_in_master_space()
        .then(|| master_scope(index, universe));
    let mut scratch = Vec::new();
    let mut sparse = Vec::with_capacity(rows.len());
    let mut complemented = [0u32; AlleleBucket::COUNT];
    for row in rows {
        if row.complemented {
            complemented[row.bucket.index()] += 1;
        }
        record_row(acc, row, index, sets, universe);
        let g = row.genotype;
        let stored = g.hets.cardinality() + g.encoded_homs.cardinality() + g.missings.cardinality();
        if !(tuning.dense_divisor > 0
            && stored.saturating_mul(tuning.dense_divisor) >= span
            && match &master_scope {
                None => add_dense_row(acc, row, &seeded),
                Some(scope) => add_dense_row_in_master_space(acc, row, scope, &mut scratch),
            })
        {
            sparse.push(row);
        }
    }
    seed_materialized(acc, rows.len() as u32, &complemented, &seeded);
    let mut lo: u64 = 0;
    while lo < span {
        let hi = (lo + u64::from(tuning.tile)).min(u64::from(u32::MAX));
        for row in &sparse {
            scatter_row(acc, row, index, lo as u32, hi as u32, &seeded);
        }
        lo = hi;
    }
    acc.drain_dense();
}

/// Word mask of compact positions the block universe materialized.
///
/// Identity indexes copy the universe bitset. A sparse index walks the
/// universe and sets compact bits through `position`, which is `None` for
/// masters outside `U`. Built once per block. A scoped bitmap's bitset stops
/// at its highest container; missing words are zeros.
fn materialized_mask(index: &CompactIndex, universe: Option<&Bitmap>) -> Vec<u64> {
    let words = index.len().div_ceil(64);
    let mut mask = vec![0u64; words.max(1)];
    match universe {
        None => {
            mask.fill(u64::MAX);
            let tail = index.len() % 64;
            if tail != 0 {
                if let Some(last) = mask.last_mut() {
                    *last = (1u64 << tail) - 1;
                }
            }
        }
        Some(universe) if index.is_identity() => {
            if let Some(bits) = universe.to_bitset() {
                let src = bits.as_slice();
                let ncopy = src.len().min(mask.len());
                mask[..ncopy].copy_from_slice(&src[..ncopy]);
            } else {
                for master in universe.iter() {
                    let position = master as usize;
                    if position < index.len() {
                        mask[position / 64] |= 1u64 << (position % 64);
                    }
                }
            }
            let tail = index.len() % 64;
            if tail != 0 {
                if let Some(last) = mask.last_mut() {
                    *last &= (1u64 << tail) - 1;
                }
            }
        }
        Some(universe) => {
            // A sparse universe is cheaper to walk than the `span / 64` words
            // `to_bitset` would allocate and then scan for zeros.
            let sparse = index.master_span() > 0
                && universe.cardinality().saturating_mul(64) < index.master_span();
            if sparse {
                for master in universe.iter() {
                    set_compact_member(&mut mask, index, master);
                }
            } else if let Some(bits) = universe.to_bitset() {
                for (word, &src) in bits.as_slice().iter().enumerate() {
                    let mut src = src;
                    let base = word * 64;
                    while src != 0 {
                        let master = (base + src.trailing_zeros() as usize) as u32;
                        set_compact_member(&mut mask, index, master);
                        src &= src - 1;
                    }
                }
            } else {
                for master in universe.iter() {
                    set_compact_member(&mut mask, index, master);
                }
            }
        }
    }
    mask
}

/// Set the compact bit of `master` when it is inside the evaluated index.
fn set_compact_member(mask: &mut [u64], index: &CompactIndex, master: u32) {
    let Some(position) = index.position(master) else {
        return;
    };
    if position < index.len() {
        mask[position / 64] |= 1u64 << (position % 64);
    }
}

/// Add a block's `rows` observed variants, and its `complemented[b]` hom-ALT
/// seeds per bucket, to each compact position set in `mask`. Every row of a
/// block shares one mask, so the seed depends only on these counts.
fn seed_materialized(
    acc: &mut Accumulator,
    rows: u32,
    complemented: &[u32; AlleleBucket::COUNT],
    mask: &[u64],
) {
    if rows == 0 {
        return;
    }
    let n = acc.n();
    add_masked(&mut acc.observed, mask, n, |c| *c += rows);
    for (b, &count) in complemented.iter().enumerate() {
        if count != 0 {
            let plane = &mut acc.adj[b * n..(b + 1) * n];
            add_masked(plane, mask, n, |c| *c += count as i32);
        }
    }
}

#[inline]
fn add_masked<T>(plane: &mut [T], mask: &[u64], n: usize, mut add: impl FnMut(&mut T)) {
    for (word, &bits) in mask.iter().enumerate() {
        let base = word * 64;
        if bits == u64::MAX && base + 64 <= n {
            plane[base..base + 64].iter_mut().for_each(&mut add);
            continue;
        }
        let mut bits = bits;
        while bits != 0 {
            let position = base + bits.trailing_zeros() as usize;
            if position >= n {
                break;
            }
            add(&mut plane[position]);
            bits &= bits - 1;
        }
    }
}

/// Add `row` through the sliced counters. `false` (nothing added) when a
/// bitset could not be allocated, so the caller scatters it instead.
///
/// `seeded` is the once-per-block materialized mask. A genotype bitset is
/// sized to its highest stored call, so its length is not that universe.
fn add_dense_row(acc: &mut Accumulator, row: &KernelRow<'_>, seeded: &[u64]) -> bool {
    let g = row.genotype;
    let (Some(het), Some(hom), Some(missing)) = (
        g.hets.to_bitset(),
        g.encoded_homs.to_bitset(),
        g.missings.to_bitset(),
    ) else {
        return false;
    };
    let (het, hom, missing) = (het.as_slice(), hom.as_slice(), missing.as_slice());
    acc.add_dense(DenseTarget::Het, row.bucket, het);
    acc.add_dense(DenseTarget::Missing, row.bucket, missing);
    if row.complemented {
        let words = acc.n().div_ceil(64);
        let word = |bits: &[u64], w: usize| bits.get(w).copied().unwrap_or(0);
        let seeded_word = |w: usize| seeded.get(w).copied().unwrap_or(0);
        // Genotype bitset length is the highest stored call, not the universe.
        // A word the seed omitted subtracts nothing; a seeded word with no
        // stored call keeps the hom-alt seed.
        acc.add_complemented_called(row.bucket, words, |w| {
            seeded_word(w) & (word(het, w) | word(hom, w) | word(missing, w))
        });
    } else {
        acc.add_dense(DenseTarget::StoredHomAlt, row.bucket, hom);
    }
    true
}

/// Master-index words of `U` that `universe` materialized: the master-space
/// counterpart of the seed mask.
fn master_scope(index: &CompactIndex, universe: Option<&Bitmap>) -> Vec<u64> {
    let mut scope = index
        .master_members()
        .expect("master-space planes imply a non-identity index")
        .to_vec();
    let Some(universe) = universe else {
        return scope;
    };
    match universe.to_bitset() {
        Some(bits) => {
            let bits = bits.as_slice();
            for (w, word) in scope.iter_mut().enumerate() {
                *word &= bits.get(w).copied().unwrap_or(0);
            }
        }
        None => {
            let mut kept = vec![0u64; scope.len()];
            for master in universe.iter() {
                if let Some(word) = kept.get_mut(master as usize / 64) {
                    *word |= 1 << (master % 64);
                }
            }
            for (word, kept) in scope.iter_mut().zip(kept) {
                *word &= kept;
            }
        }
    }
    scope
}

/// [`add_dense_row`] over master-indexed planes. Every stored word is masked
/// to `scope`, as [`scatter_row`] keeps only materialized members of `U`.
fn add_dense_row_in_master_space(
    acc: &mut Accumulator,
    row: &KernelRow<'_>,
    scope: &[u64],
    scratch: &mut Vec<u64>,
) -> bool {
    let g = row.genotype;
    let (Some(het), Some(hom), Some(missing)) = (
        g.hets.to_bitset(),
        g.encoded_homs.to_bitset(),
        g.missings.to_bitset(),
    ) else {
        return false;
    };
    let (het, hom, missing) = (het.as_slice(), hom.as_slice(), missing.as_slice());
    let masked = |out: &mut Vec<u64>, bits: &[u64]| {
        out.clear();
        out.extend(bits.iter().zip(scope).map(|(b, s)| b & s));
    };
    masked(scratch, het);
    acc.add_dense(DenseTarget::Het, row.bucket, scratch);
    masked(scratch, missing);
    acc.add_dense(DenseTarget::Missing, row.bucket, scratch);
    if row.complemented {
        let word = |bits: &[u64], w: usize| bits.get(w).copied().unwrap_or(0);
        acc.add_complemented_called(row.bucket, scope.len(), |w| {
            scope[w] & (word(het, w) | word(hom, w) | word(missing, w))
        });
    } else {
        masked(scratch, hom);
        acc.add_dense(DenseTarget::StoredHomAlt, row.bucket, scratch);
    }
    true
}

/// Carrier counters for the samples of `row` in master range `[lo, hi)`.
#[inline]
fn scatter_row(
    acc: &mut Accumulator,
    row: &KernelRow<'_>,
    index: &CompactIndex,
    lo: u32,
    hi: u32,
    seeded: &[u64],
) {
    let g = row.genotype;
    let n = acc.n();
    let base = row.bucket.index() * n;
    let het = &mut acc.het[base..base + n];
    let adj = &mut acc.adj[base..base + n];
    let missing = &mut acc.missing;
    let materialized = |p: usize| {
        seeded
            .get(p / 64)
            .is_some_and(|word| word & (1u64 << (p % 64)) != 0)
    };
    if row.complemented {
        index.for_each_position_in(&g.hets, lo, hi, |p| {
            if materialized(p) {
                het[p] += 1;
                adj[p] -= 1;
            }
        });
        index.for_each_position_in(&g.encoded_homs, lo, hi, |p| {
            if materialized(p) {
                adj[p] -= 1;
            }
        });
        index.for_each_position_in(&g.missings, lo, hi, |p| {
            if materialized(p) {
                missing[p] += 1;
                adj[p] -= 1;
            }
        });
    } else {
        index.for_each_position_in(&g.hets, lo, hi, |p| {
            if materialized(p) {
                het[p] += 1;
            }
        });
        index.for_each_position_in(&g.encoded_homs, lo, hi, |p| {
            if materialized(p) {
                adj[p] += 1;
            }
        });
        index.for_each_position_in(&g.missings, lo, hi, |p| {
            if materialized(p) {
                missing[p] += 1;
            }
        });
    }
}

/// Run-level scalars and per-set singletons for `row`: everything that is
/// decided once per variant rather than once per carrier.
fn record_row(
    acc: &mut Accumulator,
    row: &KernelRow<'_>,
    index: &CompactIndex,
    sets: &[SetView<'_>],
    universe: Option<&Bitmap>,
) {
    let g = row.genotype;
    let n = acc.n();
    let b = row.bucket.index();
    let complemented = row.complemented;
    debug_assert_eq!(g.hets.and_cardinality(&g.missings), 0);
    debug_assert_eq!(g.encoded_homs.and_cardinality(&g.missings), 0);

    let totals = &mut acc.totals;
    totals.n_variants += 1;
    totals.per_bucket[b] += 1;
    if complemented {
        totals.complemented[b] += 1;
    }
    if !row.has_alleles {
        totals.n_without_alleles += 1;
    }
    let _ = totals;

    if g.hets.is_empty() {
        return;
    }
    for (k, set) in sets.iter().enumerate() {
        if let Some(carrier) = singleton_carrier(g, complemented, set, universe) {
            // A carrier outside the universe is not a call.
            if universe.is_none_or(|universe| universe.contains(carrier)) {
                if let Some(p) = index.position(carrier) {
                    acc.singletons[k * n + p] += 1;
                }
            }
        }
    }
}

/// The one het sample in `set` when the set's ALT allele count is exactly 1.
///
/// AC = 1 means one het and no hom-ALT. On a complemented row each undecoded
/// set member counts as hom-ALT, so that member blocks the singleton. The
/// returned carrier is not checked against the universe.
#[inline]
fn singleton_carrier(
    g: &ETXRoaringGenotype,
    complemented: bool,
    set: &SetView<'_>,
    universe: Option<&Bitmap>,
) -> Option<u32> {
    if g.hets.and_cardinality(set.samples) != 1 {
        return None;
    }
    let stored_hom = g.encoded_homs.and_cardinality(set.samples);
    let hom_alt = if complemented {
        let missing = g.missings.and_cardinality(set.samples);
        let observed = match universe {
            Some(universe) => set.samples.and_cardinality(universe),
            None => set.size,
        };
        let unobserved = set.size.saturating_sub(observed);
        observed
            .saturating_sub(1)
            .saturating_sub(stored_hom)
            .saturating_sub(missing)
            + unobserved
    } else {
        stored_hom
    };
    if hom_alt != 0 {
        return None;
    }
    g.hets.iter().find(|&idx| set.samples.contains(idx))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn genotype(hets: &[u32], homs: &[u32], missing: &[u32]) -> ETXRoaringGenotype {
        let mut g = ETXRoaringGenotype::new("v".to_string());
        g.hets = Bitmap::of(hets);
        g.encoded_homs = Bitmap::of(homs);
        g.missings = Bitmap::of(missing);
        g
    }

    fn run(
        rows: &[(ETXRoaringGenotype, AlleleBucket)],
        coding: DatasetGenotypeCoding,
        sets: &[SampleSet],
    ) -> Accumulator {
        run_tuned(rows, coding, sets, KernelTuning::DEFAULT)
    }

    fn run_tuned(
        rows: &[(ETXRoaringGenotype, AlleleBucket)],
        coding: DatasetGenotypeCoding,
        sets: &[SampleSet],
        tuning: KernelTuning,
    ) -> Accumulator {
        let index = CompactIndex::from_sample_sets(sets);
        let views = SetView::from_sample_sets(sets);
        let mut acc = Accumulator::new(&index, sets.len());
        let rows: Vec<_> = rows
            .iter()
            .map(|(g, bucket)| KernelRow::new(g, *bucket, coding, true))
            .collect();
        accumulate_rows(&mut acc, &rows, &index, &views, None, tuning);
        acc
    }

    #[test]
    fn dense_and_sparse_paths_agree_across_container_boundaries() {
        // Word and 2^16-container edges, plus bits past `n` from samples
        // outside the evaluated set.
        let n = 70_000;
        let edges = [0, 63, 64, 65_535, 65_536, 65_600, n - 1];
        let mut direct = genotype(&edges[..4], &edges[4..], &[1, 2, 66_000]);
        direct.hets.add(n + 5);
        let mut flipped = genotype(&edges[2..], &[0, 3, 69_000], &[4, 65_537]);
        flipped.set_encoded_allele_flip(true);
        let rows = [
            (direct, AlleleBucket::Transition),
            (flipped, AlleleBucket::Deletion),
        ];
        let sets = [SampleSet::all_samples(n, "all".into())];
        let coding = DatasetGenotypeCoding::from_metadata(true);
        let sparse = run_tuned(
            &rows,
            coding,
            &sets,
            KernelTuning {
                tile: 1 << 14,
                dense_divisor: 0,
            },
        );
        let dense = run_tuned(
            &rows,
            coding,
            &sets,
            KernelTuning {
                tile: 1 << 14,
                dense_divisor: u64::MAX,
            },
        );
        for s in 0..n as usize {
            assert_eq!(dense.derive(s, 0), sparse.derive(s, 0), "sample {s}");
        }
    }

    #[test]
    fn subset_dense_and_sparse_paths_agree_inside_a_partial_universe() {
        // A subset spread over two containers, decoded in only part of each.
        // Stored calls land inside and outside the subset and the universe.
        let members: Vec<u32> = (0..140_000).step_by(7).collect();
        let sets = [SampleSet::from_indices(&members, "sub".into())];
        let mut universe = Bitmap::new();
        universe.add_range(0..40_000);
        universe.add_range(65_536..100_000);
        let calls = |offset: u32| (offset..140_000).step_by(3).collect::<Vec<_>>();
        let mut direct = genotype(&calls(0), &calls(1), &calls(2)[..500]);
        direct.set_encoded_allele_is_alt(true);
        let mut flipped = genotype(&calls(1), &calls(2)[..900], &calls(0)[..300]);
        flipped.set_encoded_allele_flip(true);
        let coding = DatasetGenotypeCoding::from_metadata(true);
        let index = CompactIndex::from_sample_sets(&sets);
        let views = SetView::from_sample_sets(&sets);
        let rows = [
            KernelRow::new(&direct, AlleleBucket::Transition, coding, true),
            KernelRow::new(&flipped, AlleleBucket::Deletion, coding, true),
        ];
        let run = |dense_divisor| {
            let mut acc = Accumulator::new(&index, sets.len());
            accumulate_rows(
                &mut acc,
                &rows,
                &index,
                &views,
                Some(&universe),
                KernelTuning {
                    tile: 1 << 14,
                    dense_divisor,
                },
            );
            acc
        };
        let (sparse, dense) = (run(0), run(u64::MAX));
        assert!(dense.dense_in_master_space());
        for p in 0..index.len() {
            assert_eq!(dense.derive(p, 0), sparse.derive(p, 0), "position {p}");
        }
        let outside = index.position(42_000).expect("member outside the universe");
        assert_eq!(dense.derive(outside, 0).call_rate, None);
    }

    #[test]
    fn direct_row_counts_carriers() {
        let sets = [SampleSet::all_samples(4, "all".into())];
        let acc = run(
            &[(genotype(&[0], &[1], &[3]), AlleleBucket::Transition)],
            DatasetGenotypeCoding::STANDARD,
            &sets,
        );
        let s0 = acc.derive(0, 0);
        assert_eq!((s0.n_het, s0.n_hom_var, s0.n_transition), (1, 0, 1));
        assert_eq!(s0.n_singleton, 0, "AC = 1 + 2");
        let s1 = acc.derive(1, 0);
        assert_eq!((s1.n_hom_var, s1.n_transition, s1.n_singleton), (1, 2, 0));
        let s2 = acc.derive(2, 0);
        assert_eq!((s2.n_hom_ref, s2.n_called), (1, 1));
        let s3 = acc.derive(3, 0);
        assert_eq!((s3.n_not_called, s3.call_rate), (1, Some(0.0)));
    }

    #[test]
    fn complemented_row_recovers_hom_alt_without_visiting_it() {
        // Stored hom slot holds hom-REF (sample 1); samples 2 and 3 are hom-ALT.
        let mut g = genotype(&[0], &[1], &[4]);
        g.set_encoded_allele_is_alt(false);
        let sets = [SampleSet::all_samples(5, "all".into())];
        let acc = run(
            &[(g, AlleleBucket::Deletion)],
            DatasetGenotypeCoding::from_dataset_metadata(false, true),
            &sets,
        );
        assert_eq!(acc.derive(0, 0).n_het, 1);
        assert_eq!(acc.derive(1, 0).n_hom_ref, 1);
        for s in [2, 3] {
            let c = acc.derive(s, 0);
            assert_eq!((c.n_hom_var, c.n_deletion, c.n_hom_ref), (1, 2, 0));
        }
        let missing = acc.derive(4, 0);
        assert_eq!((missing.n_not_called, missing.n_hom_var), (1, 0));
        assert_eq!(acc.derive(0, 0).n_singleton, 0, "AC = 1 + 2*2");
    }

    #[test]
    fn singleton_is_relative_to_the_sample_set() {
        // Full cohort AC = 2 (samples 0 and 5); subset {0,1,2} sees AC = 1.
        let sets = [
            SampleSet::all_samples(6, "all".into()),
            SampleSet::from_indices(&[0, 1, 2], "sub".into()),
        ];
        let acc = run(
            &[(genotype(&[0, 5], &[], &[]), AlleleBucket::Transversion)],
            DatasetGenotypeCoding::STANDARD,
            &sets,
        );
        assert_eq!(acc.derive(0, 0).n_singleton, 0);
        assert_eq!(acc.derive(0, 1).n_singleton, 1);
    }

    #[test]
    fn complemented_subset_singleton_is_not_the_cohort_first_het() {
        // Cohort hets are 0 then 4. Subset {2, 4} keeps only sample 4, and
        // the stored hom slot holds hom-REF for sample 2, so the set AC is 1.
        let mut g = genotype(&[0, 4], &[2], &[]);
        g.set_encoded_allele_flip(true);
        let sets = [SampleSet::from_indices(&[2, 4], "sub".into())];
        let acc = run(
            &[(g, AlleleBucket::Transversion)],
            DatasetGenotypeCoding::from_metadata(true),
            &sets,
        );
        assert_eq!(acc.n(), 2);
        assert_eq!(acc.derive(0, 0).n_hom_ref, 1, "sample 2");
        assert_eq!(
            acc.derive(1, 0).n_singleton,
            1,
            "sample 4, not the cohort's first het"
        );
        assert_eq!(acc.derive(1, 0).n_het, 1);
    }

    #[test]
    fn complemented_subset_implicit_hom_alt_is_not_a_singleton() {
        // Subset {0, 1}: sample 0 is the only het, sample 1 is in no stored
        // bitmap, so it is hom-ALT. Treating the empty stored-hom bitmap as
        // "no hom-ALT" would mark sample 0 a singleton.
        let mut g = genotype(&[0], &[], &[]);
        g.set_encoded_allele_is_alt(false);
        let sets = [SampleSet::from_indices(&[0, 1], "sub".into())];
        let acc = run(
            &[(g, AlleleBucket::Insertion)],
            DatasetGenotypeCoding::from_dataset_metadata(false, true),
            &sets,
        );
        assert_eq!(acc.derive(0, 0).n_het, 1);
        assert_eq!(acc.derive(0, 0).n_singleton, 0);
        assert_eq!(acc.derive(1, 0).n_hom_var, 1);
    }

    #[test]
    fn complemented_singleton_needs_every_other_call_hom_ref() {
        // Stored hom slot = hom-REF {1, 2}; sample 3 missing; sample 0 het.
        let mut g = genotype(&[0], &[1, 2], &[3]);
        g.set_encoded_allele_flip(true);
        let sets = [SampleSet::all_samples(4, "all".into())];
        let acc = run(
            &[(g, AlleleBucket::Insertion)],
            DatasetGenotypeCoding::from_metadata(true),
            &sets,
        );
        assert_eq!(acc.derive(0, 0).n_singleton, 1);
        assert_eq!(acc.derive(0, 0).n_insertion, 1);
    }

    fn flipped(hets: &[u32], homs: &[u32], missing: &[u32]) -> ETXRoaringGenotype {
        let mut g = genotype(hets, homs, missing);
        g.set_encoded_allele_flip(true);
        g
    }

    fn accumulate_coded(
        g: &ETXRoaringGenotype,
        sets: &[SampleSet],
        universe: &Bitmap,
        dense: bool,
        coding: DatasetGenotypeCoding,
    ) -> Accumulator {
        let index = CompactIndex::from_sample_sets(sets);
        let views = SetView::from_sample_sets(sets);
        let mut acc = Accumulator::new(&index, sets.len());
        let row = KernelRow::new(g, AlleleBucket::Transition, coding, true);
        accumulate_rows(
            &mut acc,
            &[row],
            &index,
            &views,
            Some(universe),
            KernelTuning {
                tile: 1 << 14,
                dense_divisor: if dense { u64::MAX } else { 0 },
            },
        );
        acc
    }

    fn accumulate(
        g: &ETXRoaringGenotype,
        sets: &[SampleSet],
        universe: &Bitmap,
        dense: bool,
    ) -> Accumulator {
        accumulate_coded(
            g,
            sets,
            universe,
            dense,
            DatasetGenotypeCoding::from_metadata(true),
        )
    }

    fn assert_unobserved(counts: super::super::accumulator::SampleQcCounts, label: &str) {
        assert_eq!(counts.n_called, 0, "{label}");
        assert_eq!(counts.n_not_called, 0, "{label}");
        assert_eq!(counts.n_hom_ref, 0, "{label}");
        assert_eq!(counts.n_het, 0, "{label}");
        assert_eq!(counts.n_hom_var, 0, "{label}");
        assert_eq!(counts.n_singleton, 0, "{label}");
        assert_eq!(counts.n_transition, 0, "{label}");
        assert_eq!(counts.call_rate, None, "{label}");
    }

    #[test]
    fn undecoded_in_set_sample_is_not_hom_alt() {
        let sets = [SampleSet::all_samples(130, "all".into())];
        let universe = Bitmap::of(&[0]);
        let g = flipped(&[70_000], &[], &[70_001]);
        for dense in [false, true] {
            let acc = accumulate(&g, &sets, &universe, dense);
            assert_unobserved(acc.derive(70, 0), &format!("dense={dense}"));
            assert_eq!(acc.derive(0, 0).n_hom_var, 1, "dense={dense}");
            assert_eq!(acc.derive(0, 0).n_called, 1, "dense={dense}");
        }
    }

    /// Independent of the kernel: seed every materialized sample, then remove
    /// stored calls that land inside that mask.
    fn expected_complemented(
        n: usize,
        universe: &Bitmap,
        hets: &[u32],
        homs: &[u32],
        missing: &[u32],
    ) -> (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) {
        let mut observed = vec![0i64; n];
        let mut hom_var = vec![0i64; n];
        let mut het = vec![0i64; n];
        let mut not_called = vec![0i64; n];
        for sample in universe.iter() {
            let sample = sample as usize;
            if sample < n {
                observed[sample] = 1;
                hom_var[sample] = 1;
            }
        }
        for sample in hets {
            let sample = *sample as usize;
            if sample < n && observed[sample] == 1 {
                het[sample] = 1;
                hom_var[sample] = 0;
            }
        }
        for sample in homs {
            let sample = *sample as usize;
            if sample < n && observed[sample] == 1 {
                hom_var[sample] = 0;
            }
        }
        for sample in missing {
            let sample = *sample as usize;
            if sample < n && observed[sample] == 1 {
                not_called[sample] = 1;
                hom_var[sample] = 0;
            }
        }
        (observed, hom_var, het, not_called)
    }

    fn assert_matches_expected(
        acc: &Accumulator,
        expected: &(Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>),
        label: &str,
    ) {
        let (observed, hom_var, het, not_called) = expected;
        for sample in 0..acc.n() {
            let counts = acc.derive(sample, 0);
            let n_called = observed[sample] - not_called[sample];
            assert_eq!(counts.n_called, n_called, "{label} sample {sample}");
            assert_eq!(counts.n_hom_var, hom_var[sample], "{label} sample {sample}");
            assert_eq!(counts.n_het, het[sample], "{label} sample {sample}");
            assert_eq!(
                counts.n_not_called, not_called[sample],
                "{label} sample {sample}"
            );
            assert_eq!(
                counts.n_hom_ref,
                n_called - het[sample] - hom_var[sample],
                "{label} sample {sample}"
            );
        }
    }

    #[test]
    fn dense_complement_uses_the_seed_mask_not_bitset_length() {
        let n = 130;
        let sets = [SampleSet::all_samples(n, "all".into())];
        let mut universe = Bitmap::new();
        universe.add_range(0..128);
        let early = flipped(&[0], &[], &[]);
        let late = flipped(&[70], &[], &[]);
        let expected_early = expected_complemented(n as usize, &universe, &[0], &[], &[]);
        let expected_late = expected_complemented(n as usize, &universe, &[70], &[], &[]);
        for (label, genotype, expected) in [
            ("stored-at-0", &early, &expected_early),
            ("stored-at-70", &late, &expected_late),
        ] {
            for dense in [false, true] {
                let acc = accumulate(genotype, &sets, &universe, dense);
                assert_matches_expected(&acc, expected, &format!("{label} dense={dense}"));
            }
        }
        // Sample 70 is inside the universe and absent from every stored bitmap.
        // On a complemented row that is implicit hom-alt. A bitset sized to
        // index 0 must not subtract that word, and must not disagree with scatter.
        let dense = accumulate(&early, &sets, &universe, true);
        let sparse = accumulate(&early, &sets, &universe, false);
        assert_eq!(dense.derive(70, 0), sparse.derive(70, 0));
        assert_eq!(dense.derive(70, 0).n_hom_var, 1);
        assert_eq!(dense.derive(70, 0).n_hom_ref, 0);
        assert_eq!(dense.derive(70, 0).n_called, 1);
        assert_eq!(dense.derive(0, 0).n_het, 1);
        assert_eq!(dense.derive(0, 0).n_hom_var, 0);

        let mut direct = genotype(&[0], &[], &[]);
        direct.set_encoded_allele_is_alt(true);
        let index = CompactIndex::from_sample_sets(&sets);
        let views = SetView::from_sample_sets(&sets);
        let coding = DatasetGenotypeCoding::STANDARD;
        for dense_divisor in [0, u64::MAX] {
            let mut acc = Accumulator::new(&index, sets.len());
            let rows = [KernelRow::new(
                &direct,
                AlleleBucket::Transition,
                coding,
                true,
            )];
            accumulate_rows(
                &mut acc,
                &rows,
                &index,
                &views,
                Some(&universe),
                KernelTuning {
                    tile: 1 << 14,
                    dense_divisor,
                },
            );
            assert_eq!(
                acc.derive(0, 0).n_called,
                1,
                "dense_divisor={dense_divisor}"
            );
            assert_eq!(acc.derive(0, 0).n_het, 1, "dense_divisor={dense_divisor}");
            assert_eq!(
                acc.derive(70, 0).n_called,
                1,
                "dense_divisor={dense_divisor}"
            );
            assert_eq!(acc.derive(70, 0).n_het, 0, "dense_divisor={dense_divisor}");
            assert_eq!(
                acc.derive(70, 0).n_hom_ref,
                1,
                "dense_divisor={dense_divisor}"
            );
            assert_eq!(
                acc.derive(70, 0).n_hom_var,
                0,
                "dense_divisor={dense_divisor}"
            );
        }
    }

    #[test]
    fn undecoded_sample_stays_zero_on_reference_swapped_and_mixed_rows() {
        let sets = [SampleSet::all_samples(8, "all".into())];
        let universe = Bitmap::of(&[0]);
        let mut swapped = genotype(&[], &[], &[]);
        swapped.set_encoded_allele_is_alt(false);
        let mut direct = genotype(&[0], &[], &[]);
        direct.set_encoded_allele_is_alt(true);
        let index = CompactIndex::from_sample_sets(&sets);
        let views = SetView::from_sample_sets(&sets);
        let mut acc = Accumulator::new(&index, sets.len());
        let coding = DatasetGenotypeCoding::from_dataset_metadata(false, true);
        let rows = [
            KernelRow::new(&swapped, AlleleBucket::Transition, coding, true),
            KernelRow::new(&direct, AlleleBucket::Transversion, coding, true),
        ];
        accumulate_rows(
            &mut acc,
            &rows,
            &index,
            &views,
            Some(&universe),
            KernelTuning::DEFAULT,
        );
        assert_unobserved(acc.derive(3, 0), "mixed");
        assert_eq!(acc.derive(0, 0).n_called, 2);
        assert_eq!(acc.derive(0, 0).n_hom_var, 1);
        assert_eq!(acc.derive(0, 0).n_het, 1);
    }

    #[test]
    fn denominator_is_the_variants_that_materialized_the_sample() {
        let sets = [SampleSet::all_samples(4, "all".into())];
        let wide = Bitmap::of(&[0, 1]);
        let narrow = Bitmap::of(&[0]);
        let mut missing_on_wide = genotype(&[], &[], &[1]);
        let mut called_on_wide = genotype(&[], &[], &[]);
        let mut absent = genotype(&[], &[], &[]);
        for row in [&mut missing_on_wide, &mut called_on_wide, &mut absent] {
            row.set_encoded_allele_flip(true);
        }
        let index = CompactIndex::from_sample_sets(&sets);
        let views = SetView::from_sample_sets(&sets);
        let mut acc = Accumulator::new(&index, sets.len());
        let coding = DatasetGenotypeCoding::from_metadata(true);
        let rows = [
            KernelRow::new(&missing_on_wide, AlleleBucket::Transition, coding, true),
            KernelRow::new(&called_on_wide, AlleleBucket::Transition, coding, true),
            KernelRow::new(&absent, AlleleBucket::Transversion, coding, true),
        ];
        let universes = [&wide, &wide, &narrow];
        for (row, universe) in rows.iter().zip(universes) {
            accumulate_rows(
                &mut acc,
                std::slice::from_ref(row),
                &index,
                &views,
                Some(universe),
                KernelTuning::DEFAULT,
            );
        }
        let partial = acc.derive(1, 0);
        assert_eq!(partial.n_called, 1);
        assert_eq!(partial.n_not_called, 1);
        assert_eq!(partial.call_rate, Some(0.5));
        assert_eq!(partial.n_hom_var, 1);
        assert_unobserved(acc.derive(2, 0), "never materialized");
    }

    #[test]
    fn singleton_stays_zero_when_the_partner_was_not_materialized() {
        let sets = [SampleSet::from_indices(&[0, 70_000], "sub".into())];
        let universe = Bitmap::of(&[0]);
        let g = flipped(&[0], &[], &[]);
        for dense in [false, true] {
            let acc = accumulate(&g, &sets, &universe, dense);
            let carrier = acc.derive(0, 0);
            assert_eq!(carrier.n_singleton, 0, "dense={dense}");
            assert!(carrier.n_hom_var >= 0, "dense={dense}");
            assert_unobserved(acc.derive(1, 0), &format!("dense={dense}"));
        }
    }

    #[test]
    fn unmaterialized_stored_het_and_missing_stay_unobserved() {
        let sets = [SampleSet::from_indices(&[0, 70_000, 70_001], "sub".into())];
        let universe = Bitmap::of(&[0]);
        let g = flipped(&[70_000], &[], &[70_001]);
        for dense in [false, true] {
            let acc = accumulate(&g, &sets, &universe, dense);
            for position in [1, 2] {
                assert_unobserved(
                    acc.derive(position, 0),
                    &format!("dense={dense} pos={position}"),
                );
            }
        }
    }

    #[test]
    fn singleton_when_every_other_materialized_call_is_hom_ref() {
        let sets = [SampleSet::from_indices(&[0, 70_000], "sub".into())];
        let universe = sets[0].samples.clone();
        let g = flipped(&[0], &[70_000], &[]);
        for dense in [false, true] {
            let acc = accumulate(&g, &sets, &universe, dense);
            assert_eq!(acc.derive(0, 0).n_singleton, 1, "dense={dense}");
            assert_eq!(acc.derive(0, 0).n_hom_var, 0, "dense={dense}");
            assert_eq!(acc.derive(1, 0).n_hom_ref, 1, "dense={dense}");
        }
    }

    #[test]
    fn direct_row_does_not_credit_a_singleton_outside_the_universe() {
        // Set {in-universe hom-ref, out-of-universe het}. The stored het is the
        // set's only ALT call, but it was not materialized, so it is not a
        // singleton and the in-universe sample stays hom-ref.
        let sets = [SampleSet::from_indices(&[0, 997], "sub".into())];
        let universe = Bitmap::of(&[0]);
        let g = genotype(&[997], &[], &[]);
        for dense in [false, true] {
            let acc =
                accumulate_coded(&g, &sets, &universe, dense, DatasetGenotypeCoding::STANDARD);
            assert_eq!(acc.derive(0, 0).n_hom_ref, 1, "dense={dense}");
            assert_eq!(acc.derive(0, 0).n_singleton, 0, "dense={dense}");
            assert_unobserved(acc.derive(1, 0), &format!("dense={dense}"));
        }
    }

    #[test]
    fn complemented_singleton_is_not_ac_one_when_the_other_member_is_undecoded() {
        // Set {het, partner}. The universe keeps only the het, so the partner
        // is undecoded and counts as hom-alt. Set AC is not 1. Dropping that
        // unobserved term marks the het a singleton and fails this test.
        // The partner's row is the pair a null call rate never carries a
        // singleton: both columns stay unset.
        let sets = [SampleSet::from_indices(&[0, 50_000], "sub".into())];
        let universe = Bitmap::of(&[0]);
        let g = flipped(&[0], &[], &[]);
        for dense in [false, true] {
            let acc = accumulate(&g, &sets, &universe, dense);
            let het = acc.derive(0, 0);
            assert_eq!(het.n_het, 1, "dense={dense}");
            assert_eq!(het.n_singleton, 0, "dense={dense}");
            assert_eq!(het.call_rate, Some(1.0), "dense={dense}");
            let partner = acc.derive(1, 0);
            assert_eq!(partner.call_rate, None, "dense={dense}");
            assert_eq!(partner.n_singleton, 0, "dense={dense}");
            assert_unobserved(partner, &format!("dense={dense}"));
        }
    }

    #[test]
    fn complemented_singleton_when_the_other_member_is_stored_hom_ref() {
        // Both members are in the universe. Stored hom-REF is the other
        // member, so the het is the set's only ALT allele.
        let sets = [SampleSet::from_indices(&[2, 4], "sub".into())];
        let universe = sets[0].samples.clone();
        let g = flipped(&[4], &[2], &[]);
        for dense in [false, true] {
            let acc = accumulate(&g, &sets, &universe, dense);
            assert_eq!(acc.derive(0, 0).n_hom_ref, 1, "dense={dense}");
            assert_eq!(acc.derive(1, 0).n_het, 1, "dense={dense}");
            assert_eq!(acc.derive(1, 0).n_singleton, 1, "dense={dense}");
        }
    }

    #[test]
    fn non_identity_run_container_universe_seeds_only_members_inside_it() {
        // Run-container universe, non-identity index. The mask is one bit per
        // compact position whose master the universe contains.
        let members = [0, 50_000, 99_999];
        let sets = [SampleSet::from_indices(&members, "sub".into())];
        let universe = Bitmap::from_range(0..99_999);
        assert_eq!(universe.statistics().n_run_containers, 2);
        assert!(
            universe.to_bitset().is_some(),
            "croaring 2.3 expands a run container; None is only an allocation failure"
        );
        assert!(universe.contains(0));
        assert!(universe.contains(50_000));
        assert!(!universe.contains(99_999));
        let mut g = genotype(&[], &[], &[]);
        g.set_encoded_allele_flip(true);
        let coding = DatasetGenotypeCoding::from_metadata(true);
        let index = CompactIndex::from_sample_sets(&sets);
        assert!(!index.is_identity());
        let views = SetView::from_sample_sets(&sets);
        let rows = [KernelRow::new(&g, AlleleBucket::Transition, coding, true)];
        let run = |dense_divisor| {
            let mut acc = Accumulator::new(&index, sets.len());
            accumulate_rows(
                &mut acc,
                &rows,
                &index,
                &views,
                Some(&universe),
                KernelTuning {
                    tile: 1 << 14,
                    dense_divisor,
                },
            );
            acc
        };
        let sparse = run(0);
        let dense = run(u64::MAX);
        for (p, master) in members.iter().enumerate() {
            let inside = universe.contains(*master);
            for (label, acc) in [("sparse", &sparse), ("dense", &dense)] {
                let counts = acc.derive(p, 0);
                if inside {
                    assert_eq!(counts.n_called, 1, "{label} master {master}");
                    assert_eq!(counts.n_hom_var, 1, "{label} master {master}");
                    assert_eq!(counts.call_rate, Some(1.0), "{label} master {master}");
                } else {
                    assert_unobserved(counts, &format!("{label} master {master}"));
                }
            }
            assert_eq!(dense.derive(p, 0), sparse.derive(p, 0), "master {master}");
        }
    }

    #[test]
    fn sparse_universe_seeds_without_a_dense_bitset() {
        // Masters 0 and 200_000 are not an identity index. One of them in the
        // universe is sparse against that span, so the mask must not need a
        // dense bitset of the master range.
        let sets = [SampleSet::from_indices(&[0, 200_000], "sub".into())];
        let universe = Bitmap::of(&[0]);
        let g = flipped(&[], &[], &[]);
        let index = CompactIndex::from_sample_sets(&sets);
        assert!(!index.is_identity());
        assert!(universe.cardinality() * 64 < index.master_span());
        let views = SetView::from_sample_sets(&sets);
        let coding = DatasetGenotypeCoding::from_metadata(true);
        let rows = [KernelRow::new(&g, AlleleBucket::Transition, coding, true)];
        for dense_divisor in [0, u64::MAX] {
            let mut acc = Accumulator::new(&index, sets.len());
            accumulate_rows(
                &mut acc,
                &rows,
                &index,
                &views,
                Some(&universe),
                KernelTuning {
                    tile: 1 << 14,
                    dense_divisor,
                },
            );
            let seeded = acc.derive(0, 0);
            assert_eq!(seeded.n_hom_var, 1, "dense_divisor={dense_divisor}");
            assert_eq!(seeded.call_rate, Some(1.0), "dense_divisor={dense_divisor}");
            assert_unobserved(acc.derive(1, 0), &format!("dense_divisor={dense_divisor}"));
        }
    }

    #[test]
    fn samples_outside_every_set_are_ignored() {
        let sets = [SampleSet::from_indices(&[1, 3], "sub".into())];
        let acc = run(
            &[(genotype(&[0, 1], &[2, 3], &[]), AlleleBucket::Transition)],
            DatasetGenotypeCoding::STANDARD,
            &sets,
        );
        assert_eq!(acc.n(), 2);
        assert_eq!(acc.derive(0, 0).n_het, 1);
        assert_eq!(acc.derive(1, 0).n_hom_var, 1);
    }
}
