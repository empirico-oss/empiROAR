//! Per-sample counter planes and the rows derived from them.
//!
//! Counters are indexed by *compact* position: a sample's rank inside `U`,
//! the union of every evaluated sample set. Every counter except singletons is
//! a property of the sample alone, so one plane serves all sample sets.
//!
//! Hom-ALT calls on a complemented variant (stored hom bitmap holds hom-REF)
//! are never visited. They are recovered as
//! `hom_var_b[s] = adj_b[s]`. A complemented variant adds one to `adj_b` for
//! each sample its universe materialized, then subtracts one for every het,
//! stored-hom, or missing call. A sample the universe did not materialize is
//! not seeded. `observed[s]` is the call-rate denominator: variants whose
//! universe contained `s`.
//!
//! Dense rows go through bit-sliced planes indexed by *master* index when `U`
//! is not `0..n`, so a subset's dense rows are added a word at a time instead
//! of visiting every stored call of the cohort. Drains translate master index
//! to compact position.

use std::sync::Arc;

use croaring::Bitmap;
use rayon::prelude::*;

use empiroar_identity::sample_utils::SampleSet;

use super::allele_type::AlleleBucket;
use super::sliced::SlicedCounter;

const BUCKETS: usize = AlleleBucket::COUNT;

/// Master bitmap index to compact counter position.
#[derive(Debug, Clone)]
pub(crate) struct CompactIndex {
    /// `None` when `U` is exactly `0..len`, so the position is the index.
    /// Shared with every accumulator, whose dense drains translate through it.
    map: Option<Arc<[u32]>>,
    /// `U` as a word bitset over master indices. Omitted when the map is identity.
    members: Option<Vec<u64>>,
    len: usize,
}

impl CompactIndex {
    pub(super) const ABSENT: u32 = u32::MAX;

    /// Index over the union of `sample_sets`, in ascending master order.
    pub(crate) fn from_sample_sets(sample_sets: &[SampleSet]) -> Self {
        let mut union = Bitmap::new();
        for set in sample_sets {
            union.or_inplace(&set.samples);
        }
        let len = union.cardinality() as usize;
        let Some(max) = union.maximum() else {
            return Self {
                map: None,
                members: None,
                len: 0,
            };
        };
        if max as usize + 1 == len {
            return Self {
                map: None,
                members: None,
                len,
            };
        }
        let mut map = vec![Self::ABSENT; max as usize + 1];
        let mut members = vec![0u64; map.len().div_ceil(64)];
        for (position, idx) in union.iter().enumerate() {
            map[idx as usize] = position as u32;
            members[idx as usize / 64] |= 1 << (idx % 64);
        }
        Self {
            map: Some(map.into()),
            members: Some(members),
            len,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Compact position equals master index for every sample in `U`.
    #[inline]
    pub(crate) fn is_identity(&self) -> bool {
        self.map.is_none()
    }

    #[inline]
    pub(crate) fn position(&self, master_idx: u32) -> Option<usize> {
        match &self.map {
            None => ((master_idx as usize) < self.len).then_some(master_idx as usize),
            Some(map) => match map.get(master_idx as usize) {
                Some(&p) if p != Self::ABSENT => Some(p as usize),
                _ => None,
            },
        }
    }

    /// One past the largest master index in `U`; tiles over `0..master_span()`
    /// cover every counter.
    #[inline]
    pub(crate) fn master_span(&self) -> u64 {
        match &self.map {
            None => self.len as u64,
            Some(map) => map.len() as u64,
        }
    }

    /// `U` as a word bitset over `0..master_span()`, or `None` for an identity
    /// index, where compact positions are already master indices.
    #[inline]
    pub(crate) fn master_members(&self) -> Option<&[u64]> {
        self.members.as_deref()
    }

    /// Call `f` with the compact position of every bit of `bitmap` that lies in
    /// the master range `[lo, hi)` and inside `U`, in ascending order.
    #[inline]
    pub(crate) fn for_each_position_in(
        &self,
        bitmap: &Bitmap,
        lo: u32,
        hi: u32,
        mut f: impl FnMut(usize),
    ) {
        // Small, because every call reads up to one buffer past `hi`.
        let mut buf = [0u32; 128];
        let mut iter = bitmap.iter();
        iter.reset_at_or_after(lo);
        loop {
            let n = iter.next_many(&mut buf);
            if n == 0 {
                return;
            }
            let chunk = &buf[..n];
            let end = chunk.partition_point(|&idx| idx < hi);
            match &self.map {
                None => {
                    for &idx in &chunk[..end] {
                        let idx = idx as usize;
                        if idx < self.len {
                            f(idx);
                        }
                    }
                }
                Some(map) => {
                    for &idx in &chunk[..end] {
                        if let Some(&p) = map.get(idx as usize) {
                            if p != Self::ABSENT {
                                f(p as usize);
                            }
                        }
                    }
                }
            }
            if end < n {
                return;
            }
        }
    }
}

/// Counters for every sample in `U` plus run-level scalars.
///
/// Planes are bucket-major (`plane[bucket * n + position]`), so one variant's
/// writes stream through three contiguous planes.
#[derive(Debug, Clone)]
pub(crate) struct Accumulator {
    n: usize,
    n_sets: usize,
    pub(super) het: Vec<u32>,
    pub(super) adj: Vec<i32>,
    pub(super) missing: Vec<u32>,
    /// Variants whose materialized universe contained this compact position.
    pub(super) observed: Vec<u32>,
    /// `set * n + position`.
    pub(super) singletons: Vec<u32>,
    pub(super) totals: VariantTotals,
    /// Staging for dense rows; empty between [`accumulate_rows`] calls.
    ///
    /// [`accumulate_rows`]: super::kernel::accumulate_rows
    sliced: SlicedPlanes,
    /// Reused called-word OR for complemented dense rows (`het | hom | missing`).
    /// Grows to the plane width in words on first use; each row overwrites the
    /// prefix it reads.
    called_words: Vec<u64>,
    /// The index map when the sliced planes are indexed by master index.
    dense_map: Option<Arc<[u32]>>,
}

/// Compact position of sliced-plane bit `p`. Identity when `map` is `None`.
#[inline]
fn translate(map: Option<&[u32]>, p: usize) -> Option<usize> {
    match map {
        None => Some(p),
        Some(map) => match map[p] {
            CompactIndex::ABSENT => None,
            q => Some(q as usize),
        },
    }
}

/// Which flat counter a dense bitmap is added to.
#[derive(Debug, Clone, Copy)]
pub(crate) enum DenseTarget {
    /// `het[bucket]`.
    Het,
    /// `+1` into `adj[bucket]`: stored hom-ALT on a direct row.
    StoredHomAlt,
    Missing,
}

#[derive(Debug, Clone)]
struct SlicedPlanes {
    het: Vec<SlicedCounter>,
    stored_hom_alt: Vec<SlicedCounter>,
    complemented_call: Vec<SlicedCounter>,
    missing: SlicedCounter,
}

impl SlicedPlanes {
    const COUNTERS: usize = 3 * BUCKETS + 1;

    fn new(n: usize) -> Self {
        let per_bucket = || (0..BUCKETS).map(|_| SlicedCounter::new(n)).collect();
        Self {
            het: per_bucket(),
            stored_hom_alt: per_bucket(),
            complemented_call: per_bucket(),
            missing: SlicedCounter::new(n),
        }
    }
}

/// Run-level scalars shared by every sample.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VariantTotals {
    pub n_variants: u64,
    /// Variants per allele bucket, in [`AlleleBucket::ALL`] order.
    pub per_bucket: [u64; BUCKETS],
    /// Complemented variants (hom-ALT implicit) per bucket.
    pub complemented: [u64; BUCKETS],
    /// Rows whose shard carried no `ref`/`alt`; classified as `Other`.
    pub n_without_alleles: u64,
}

impl VariantTotals {
    fn merge(&mut self, other: &Self) {
        self.n_variants += other.n_variants;
        self.n_without_alleles += other.n_without_alleles;
        for b in 0..BUCKETS {
            self.per_bucket[b] += other.per_bucket[b];
            self.complemented[b] += other.complemented[b];
        }
    }
}

impl Accumulator {
    /// Bytes one accumulator holds over `index` for `n_sets` sample sets. The
    /// flat planes are `|U|` wide; the sliced planes span the master range.
    /// The index map is shared, so it is not counted per accumulator.
    pub(crate) fn bytes_for(index: &CompactIndex, n_sets: usize) -> usize {
        let flat = (2 * BUCKETS + 2 + n_sets) * std::mem::size_of::<u32>();
        let sliced = SlicedPlanes::COUNTERS * SlicedCounter::BYTES_PER_SAMPLE;
        let width = index.master_span() as usize;
        index
            .len()
            .saturating_mul(flat)
            .saturating_add(width.saturating_mul(sliced))
    }

    pub(crate) fn new(index: &CompactIndex, n_sets: usize) -> Self {
        let n = index.len();
        Self {
            n,
            n_sets,
            het: vec![0; BUCKETS * n],
            adj: vec![0; BUCKETS * n],
            missing: vec![0; n],
            observed: vec![0; n],
            singletons: vec![0; n_sets * n],
            totals: VariantTotals::default(),
            sliced: SlicedPlanes::new(index.master_span() as usize),
            called_words: Vec::new(),
            dense_map: index.map.clone(),
        }
    }

    /// The sliced planes are indexed by master index, not compact position.
    #[inline]
    pub(crate) fn dense_in_master_space(&self) -> bool {
        self.dense_map.is_some()
    }

    /// Stage the called-word OR of a complemented dense row into the reused
    /// scratch buffer, then subtract one from `adj[bucket]` for each set bit.
    ///
    /// The buffer grows to the plane width in words on the first row that needs
    /// it and is never reallocated after that. A word the caller does not fill
    /// stays clear, so the caller passes the plane width, not the stored-bitset
    /// width.
    #[inline]
    pub(crate) fn add_complemented_called(
        &mut self,
        bucket: AlleleBucket,
        words: usize,
        mut word: impl FnMut(usize) -> u64,
    ) {
        let cap = self.n.div_ceil(64).max(words);
        if self.called_words.len() < cap {
            self.called_words.resize(cap, 0);
        }
        for w in 0..words {
            self.called_words[w] = word(w);
        }
        let b = bucket.index();
        let n = self.n;
        let base = b * n;
        let called_words = std::mem::take(&mut self.called_words);
        if self.sliced.complemented_call[b].pending_full() {
            let Self {
                adj,
                sliced,
                dense_map,
                ..
            } = self;
            let map = dense_map.as_deref();
            sliced.complemented_call[b].drain(|p, c| {
                if let Some(p) = translate(map, p) {
                    adj[base + p] -= c as i32;
                }
            });
        }
        self.called_words = called_words;
        let Self {
            sliced,
            called_words,
            ..
        } = self;
        sliced.complemented_call[b].add_drained(&called_words[..words]);
    }

    /// Add one to `target` for every sample set in `bits`, a bitset over the
    /// sliced-plane index: compact position, or master index when
    /// [`Self::dense_in_master_space`].
    #[inline]
    pub(crate) fn add_dense(&mut self, target: DenseTarget, bucket: AlleleBucket, bits: &[u64]) {
        let n = self.n;
        let b = bucket.index();
        let base = b * n;
        let Self {
            het,
            adj,
            missing,
            sliced,
            dense_map,
            ..
        } = self;
        let map = dense_map.as_deref();
        match target {
            DenseTarget::Het => sliced.het[b].add(bits, |p, c| {
                if let Some(p) = translate(map, p) {
                    het[base + p] += c;
                }
            }),
            DenseTarget::StoredHomAlt => sliced.stored_hom_alt[b].add(bits, |p, c| {
                if let Some(p) = translate(map, p) {
                    adj[base + p] += c as i32;
                }
            }),
            DenseTarget::Missing => sliced.missing.add(bits, |p, c| {
                if let Some(p) = translate(map, p) {
                    missing[p] += c;
                }
            }),
        }
    }

    /// Move every staged dense count into the flat counters.
    pub(crate) fn drain_dense(&mut self) {
        let n = self.n;
        let Self {
            het,
            adj,
            missing,
            sliced,
            dense_map,
            ..
        } = self;
        let map = dense_map.as_deref();
        for b in 0..BUCKETS {
            let base = b * n;
            sliced.het[b].drain(|p, c| {
                if let Some(p) = translate(map, p) {
                    het[base + p] += c;
                }
            });
            sliced.stored_hom_alt[b].drain(|p, c| {
                if let Some(p) = translate(map, p) {
                    adj[base + p] += c as i32;
                }
            });
            sliced.complemented_call[b].drain(|p, c| {
                if let Some(p) = translate(map, p) {
                    adj[base + p] -= c as i32;
                }
            });
        }
        sliced.missing.drain(|p, c| {
            if let Some(p) = translate(map, p) {
                missing[p] += c;
            }
        });
    }

    #[inline]
    pub(crate) fn n(&self) -> usize {
        self.n
    }

    pub(crate) fn totals(&self) -> &VariantTotals {
        &self.totals
    }

    /// Add `other` into `self`, element-wise and in parallel.
    pub(crate) fn merge(&mut self, other: &Self) {
        debug_assert_eq!((self.n, self.n_sets), (other.n, other.n_sets));
        const CHUNK: usize = 1 << 14;
        self.het
            .par_chunks_mut(CHUNK)
            .zip(other.het.par_chunks(CHUNK))
            .for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(x, y)| *x += *y));
        self.adj
            .par_chunks_mut(CHUNK)
            .zip(other.adj.par_chunks(CHUNK))
            .for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(x, y)| *x += *y));
        self.missing
            .par_chunks_mut(CHUNK)
            .zip(other.missing.par_chunks(CHUNK))
            .for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(x, y)| *x += *y));
        self.observed
            .par_chunks_mut(CHUNK)
            .zip(other.observed.par_chunks(CHUNK))
            .for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(x, y)| *x += *y));
        self.singletons
            .par_chunks_mut(CHUNK)
            .zip(other.singletons.par_chunks(CHUNK))
            .for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(x, y)| *x += *y));
        self.totals.merge(&other.totals);
    }

    /// Hail `sample_qc` metrics for the sample at compact `position`, with
    /// singletons taken from sample set `set`.
    pub(crate) fn derive(&self, position: usize, set: usize) -> SampleQcCounts {
        let n = self.n;
        let mut het = [0i64; BUCKETS];
        let mut hom_var = [0i64; BUCKETS];
        for b in 0..BUCKETS {
            het[b] = self.het[b * n + position] as i64;
            hom_var[b] = self.adj[b * n + position] as i64;
        }
        let observed = self.observed[position] as i64;
        let n_not_called = self.missing[position] as i64;
        let n_called = observed - n_not_called;
        let n_het: i64 = het.iter().sum();
        let n_hom_var: i64 = hom_var.iter().sum();
        let alleles = |bucket: AlleleBucket| het[bucket.index()] + 2 * hom_var[bucket.index()];
        let n_transition = alleles(AlleleBucket::Transition);
        let n_transversion = alleles(AlleleBucket::Transversion);
        let n_insertion = alleles(AlleleBucket::Insertion);
        let n_deletion = alleles(AlleleBucket::Deletion);
        SampleQcCounts {
            n_called,
            n_not_called,
            n_hom_ref: n_called - n_het - n_hom_var,
            n_het,
            n_hom_var,
            n_non_ref: n_het + n_hom_var,
            n_singleton: self.singletons[set * n + position] as i64,
            n_snp: n_transition + n_transversion,
            n_insertion,
            n_deletion,
            n_transition,
            n_transversion,
            n_star: alleles(AlleleBucket::Star),
            call_rate: divide_null(n_called, observed),
            r_ti_tv: divide_null(n_transition, n_transversion),
            r_het_hom_var: divide_null(n_het, n_hom_var),
            r_insertion_deletion: divide_null(n_insertion, n_deletion),
        }
    }
}

/// Hail's `divide_null`: null when the denominator is zero.
#[inline]
fn divide_null(numerator: i64, denominator: i64) -> Option<f64> {
    (denominator != 0).then(|| numerator as f64 / denominator as f64)
}

/// One sample's `sample_qc` metrics, excluding identity columns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleQcCounts {
    pub n_called: i64,
    pub n_not_called: i64,
    pub n_hom_ref: i64,
    pub n_het: i64,
    pub n_hom_var: i64,
    pub n_non_ref: i64,
    pub n_singleton: i64,
    pub n_snp: i64,
    pub n_insertion: i64,
    pub n_deletion: i64,
    pub n_transition: i64,
    pub n_transversion: i64,
    pub n_star: i64,
    /// `n_called / observed`. `observed` is the variants whose materialized
    /// universe contained this sample. Null when that count is zero.
    pub call_rate: Option<f64>,
    pub r_ti_tv: Option<f64>,
    pub r_het_hom_var: Option<f64>,
    pub r_insertion_deletion: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(id: &str, indices: &[u32]) -> SampleSet {
        SampleSet::from_indices(indices, id.to_string())
    }

    #[test]
    fn compact_index_is_identity_for_a_dense_prefix() {
        let index = CompactIndex::from_sample_sets(&[set("a", &[0, 1, 2]), set("b", &[3])]);
        assert!(index.map.is_none());
        assert_eq!(index.len(), 4);
        assert_eq!(index.position(3), Some(3));
        assert_eq!(index.position(4), None);
    }

    #[test]
    fn compact_index_ranks_a_sparse_union() {
        let index = CompactIndex::from_sample_sets(&[set("a", &[2, 9]), set("b", &[5, 9])]);
        assert_eq!(index.len(), 3);
        assert_eq!(index.position(2), Some(0));
        assert_eq!(index.position(5), Some(1));
        assert_eq!(index.position(9), Some(2));
        assert_eq!(index.position(0), None);
        assert_eq!(index.position(100), None);

        assert_eq!(index.master_span(), 10);

        let bitmap = Bitmap::of(&[0, 2, 3, 5, 9, 50]);
        let collect = |lo, hi| {
            let mut seen = Vec::new();
            index.for_each_position_in(&bitmap, lo, hi, |p| seen.push(p));
            seen
        };
        assert_eq!(collect(0, u32::MAX), vec![0, 1, 2]);
        assert_eq!(collect(3, 9), vec![1]);
        assert_eq!(collect(9, 10), vec![2]);
        assert_eq!(collect(10, 60), Vec::<usize>::new());
    }

    #[test]
    fn range_iteration_stops_at_hi_across_buffer_refills() {
        let sets = [SampleSet::all_samples(1000, "all".into())];
        let index = CompactIndex::from_sample_sets(&sets);
        let bitmap: Bitmap = (0..1000).collect();
        let mut seen = Vec::new();
        index.for_each_position_in(&bitmap, 100, 700, |p| seen.push(p));
        assert_eq!(seen, (100..700).collect::<Vec<_>>());
    }

    #[test]
    fn empty_union_has_no_positions() {
        let index = CompactIndex::from_sample_sets(&[set("a", &[])]);
        assert_eq!(index.len(), 0);
        assert_eq!(index.position(0), None);
    }

    #[test]
    fn ratios_are_null_on_divide_by_zero() {
        let acc = Accumulator::new(&CompactIndex::from_sample_sets(&[set("a", &[0])]), 1);
        let counts = acc.derive(0, 0);
        assert_eq!(counts.call_rate, None);
        assert_eq!(counts.r_ti_tv, None);
        assert_eq!(counts.r_het_hom_var, None);
        assert_eq!(counts.r_insertion_deletion, None);
        assert_eq!(counts.n_called, 0);
    }

    #[test]
    fn bytes_for_counts_every_plane() {
        let identity = CompactIndex::from_sample_sets(&[SampleSet::all_samples(10, "a".into())]);
        assert_eq!(Accumulator::bytes_for(&identity, 0), 10 * (14 * 4 + 19));
        assert_eq!(Accumulator::bytes_for(&identity, 2), 10 * (16 * 4 + 19));
        // Flat planes over the 2 samples of `U`; sliced planes over masters 0..=9.
        let subset = CompactIndex::from_sample_sets(&[set("a", &[3, 9])]);
        assert_eq!(Accumulator::bytes_for(&subset, 1), 2 * (15 * 4) + 10 * 19);
    }
}
