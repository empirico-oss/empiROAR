//! Cached master-to-local sample index used when a genotype bitmap is remapped.

use std::cell::RefCell;

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_identity::sample_utils::SampleIndex;

thread_local! {
    /// Reusable vector for bitmap iteration - reduces allocation pressure
    /// when re-indexing per-variant bitmaps via [`CachedSampleFilter`].
    static BITMAP_INDICES_POOL: RefCell<Vec<u32>> = RefCell::new(Vec::with_capacity(10000));

    /// Reusable bitmap for intermediate operations
    static TEMP_BITMAP_POOL: RefCell<Bitmap> = RefCell::new(Bitmap::new());
}

/// Pre-computed sample filter with cached index mappings.
/// Eliminates the need to recompute index mappings for every variant.
///
/// Used both for subsetting (variant-filter) and for full permutations
/// (layout optimization). `SamplePermutation` owns one of these as the
/// sole bitmap-remap view of a new sample ordering.
///
/// The mapping is encoded as `Vec<u32>` with `u32::MAX` as the
/// "not-in-subset" sentinel. This halves the table size relative to a
/// `Vec<Option<u32>>` (4 B vs 8 B per entry, ~2 MiB vs ~4 MiB at
/// N=500k) and drops one of two per-element branches in the hot
/// `apply_to_genotype` loop. For permutation use (no holes), the
/// sentinel-branch is perfectly predicted.
#[derive(Clone)]
pub struct CachedSampleFilter {
    /// `index_mapping[old_idx as usize]` = new_idx, or
    /// [`Self::DROPPED`] when the sample is not in the subset.
    index_mapping: Vec<u32>,
    /// Kept master indices. QC counts against this set before remap when
    /// `--qc-samples` is unset, so a failing row never walks the mapping table.
    keep: Bitmap,
}

impl CachedSampleFilter {
    /// Sentinel value in `index_mapping` meaning "this old sample is not
    /// in the subset". `u32::MAX` is well outside any biobank-scale
    /// sample count.
    pub const DROPPED: u32 = u32::MAX;

    /// Create a new cached sample filter using the shared master `SampleIndex`.
    ///
    /// The mapping table is sized to `master_index.len()` so it always
    /// covers the full master sample-index space. This is what lets the
    /// per-element bounds check be hoisted into a single
    /// `debug_assert!` per bitmap inside `apply_to_genotype` — every
    /// bitmap built against the same master is guaranteed to have
    /// `bitmap.maximum() < master_index.len() == self.index_mapping.len()`.
    pub fn new(sample_ids: &[String], master_index: &SampleIndex) -> Self {
        // Collect ordered indices for samples that exist in the master index.
        let ordered_indices: Vec<u32> = sample_ids
            .iter()
            .filter_map(|sample_id| master_index.get_index(sample_id))
            .collect();

        let mut index_mapping = vec![Self::DROPPED; master_index.len()];
        let mut keep = Bitmap::new();
        for (new_idx, &old_idx) in ordered_indices.iter().enumerate() {
            index_mapping[old_idx as usize] = new_idx as u32;
            keep.add(old_idx);
        }

        Self {
            index_mapping,
            keep,
        }
    }

    /// Apply index mapping to genotype bitmaps in a single pass.
    ///
    /// The remap is the bit-walk. Rank-on-keep and drop-then-rank were slower
    /// on the 8,192-sample smoke, and a 2M rank pass did not return inside
    /// the scale budget, so they are not a production path. Callers do not
    /// pick a strategy.
    pub fn apply_to_genotype(&self, genotype: &mut ETXRoaringGenotype) {
        BITMAP_INDICES_POOL.with(|pool_cell| {
            let mut indices_buffer = pool_cell.borrow_mut();
            self.reindex_bitmap_inplace(&mut genotype.hets, &mut indices_buffer);
            self.reindex_bitmap_inplace(&mut genotype.encoded_homs, &mut indices_buffer);
            self.reindex_bitmap_inplace(&mut genotype.missings, &mut indices_buffer);
        });
    }

    /// Borrow the master->local index mapping table. `index_mapping[old_idx]`
    /// is the new local index, or [`Self::DROPPED`] when the master sample is
    /// not in the subset. Used by collaborators that need to remap individual
    /// bitmaps (not whole `ETXRoaringGenotype`s) into the same local space.
    #[inline]
    pub fn index_mapping(&self) -> &[u32] {
        &self.index_mapping
    }

    /// Bitmap of kept master indices. QC counts against this set before remap
    /// when `--qc-samples` is unset. The remap bench times rank candidates
    /// against the same set. A block plan does not turn this bitmap into a
    /// decode scope: dropping a container would count its samples as hom-ref.
    pub fn keep_bitmap(&self) -> &Bitmap {
        &self.keep
    }

    /// Re-index bitmap in-place using a pooled buffer.
    ///
    /// Bounds check is hoisted out of the hot loop: we verify the
    /// invariant once via `debug_assert!` (it caught every bitmap built
    /// against this filter's master `SampleIndex`) and then use
    /// `get_unchecked` inside the per-element loop. Release builds drop
    /// the per-element bounds check; debug builds catch any caller that
    /// somehow passed a bitmap with an out-of-range index.
    pub(crate) fn reindex_bitmap_inplace(&self, bitmap: &mut Bitmap, buffer: &mut Vec<u32>) {
        if bitmap.cardinality() == 0 {
            return;
        }

        // SAFETY invariant for the `get_unchecked` inside the loop below:
        // every bitmap fed into a `CachedSampleFilter` is constructed
        // against the same master `SampleIndex`, so its maximum set bit
        // must be < `self.index_mapping.len()`. The assert below catches
        // violations in debug builds.
        debug_assert!(
            bitmap
                .maximum()
                .is_none_or(|m| (m as usize) < self.index_mapping.len()),
            "bitmap.maximum() exceeds index_mapping length; constructed against wrong master?"
        );

        buffer.clear();
        let mapping = self.index_mapping.as_slice();
        for old_idx in bitmap.iter() {
            let idx = old_idx as usize;
            // SAFETY: invariant verified by the debug_assert! above.
            let new_idx = unsafe { *mapping.get_unchecked(idx) };
            if new_idx != Self::DROPPED {
                buffer.push(new_idx);
            }
        }

        bitmap.clear();
        if !buffer.is_empty() {
            bitmap.add_many(buffer);
        }
    }
}

impl std::fmt::Debug for CachedSampleFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedSampleFilter")
            .field("master_len", &self.index_mapping.len())
            .field("kept", &self.keep.cardinality())
            .finish()
    }
}

#[cfg(test)]
mod remap_kernel_tests {
    use super::*;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;

    fn filter_for(samples: usize, keep: &[usize]) -> CachedSampleFilter {
        let ids: Vec<String> = (0..samples).map(|index| format!("s{index}")).collect();
        let master = SampleIndex::from_owned(ids);
        let kept: Vec<String> = keep.iter().map(|index| format!("s{index}")).collect();
        CachedSampleFilter::new(&kept, &master)
    }

    fn bits(values: &[u32]) -> Bitmap {
        let mut bitmap = Bitmap::new();
        for &value in values {
            bitmap.add(value);
        }
        bitmap
    }

    fn positions(bitmap: &Bitmap) -> Vec<u32> {
        bitmap.iter().collect()
    }

    fn rank_expected(filter: &CachedSampleFilter, bitmap: &Bitmap) -> Vec<u32> {
        let kept: Vec<u32> = filter.keep_bitmap().iter().collect();
        bitmap
            .iter()
            .filter_map(|old| kept.iter().position(|&kept_index| kept_index == old))
            .map(|index| index as u32)
            .collect()
    }

    fn assert_matches_bit_walk(filter: &CachedSampleFilter, genotype: &ETXRoaringGenotype) {
        let mut walked = genotype.clone();
        let mut buffer = Vec::new();
        filter.reindex_bitmap_inplace(&mut walked.hets, &mut buffer);
        filter.reindex_bitmap_inplace(&mut walked.encoded_homs, &mut buffer);
        filter.reindex_bitmap_inplace(&mut walked.missings, &mut buffer);

        let mut got = genotype.clone();
        filter.apply_to_genotype(&mut got);

        assert_eq!(positions(&got.hets), rank_expected(filter, &genotype.hets));
        assert_eq!(
            positions(&got.encoded_homs),
            rank_expected(filter, &genotype.encoded_homs)
        );
        assert_eq!(
            positions(&got.missings),
            rank_expected(filter, &genotype.missings)
        );
        assert_eq!(positions(&got.hets), positions(&walked.hets));
        assert_eq!(
            positions(&got.encoded_homs),
            positions(&walked.encoded_homs)
        );
        assert_eq!(positions(&got.missings), positions(&walked.missings));
    }

    #[test]
    fn order_across_a_hole_maps_kept_bits_to_dense_indices() {
        let filter = filter_for(6, &[0, 2, 5]);
        let mut genotype = ETXRoaringGenotype::from_bitmaps(
            "hole".to_string(),
            bits(&[0, 2, 5]),
            bits(&[1]),
            Bitmap::new(),
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        );
        filter.apply_to_genotype(&mut genotype);
        assert_eq!(positions(&genotype.hets), vec![0, 1, 2]);
        assert!(genotype.encoded_homs.is_empty());
    }

    #[test]
    fn three_bitmaps_remap_in_one_call_and_keep_overlap() {
        let filter = filter_for(6, &[0, 2, 5]);
        let mut genotype = ETXRoaringGenotype::from_bitmaps(
            "three".to_string(),
            bits(&[0, 5]),
            bits(&[2]),
            bits(&[1, 2]),
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        );
        filter.apply_to_genotype(&mut genotype);
        assert_eq!(positions(&genotype.hets), vec![0, 2]);
        assert_eq!(positions(&genotype.encoded_homs), vec![1]);
        assert_eq!(positions(&genotype.missings), vec![1]);
    }

    #[test]
    fn run_and_scattered_bits_match_the_bit_walk() {
        let samples = 300usize;
        let keep: Vec<usize> = (0..samples).filter(|index| index % 4 != 0).collect();
        let filter = filter_for(samples, &keep);
        let mut run = Bitmap::new();
        run.add_range(10..210);
        let mut scattered = Bitmap::new();
        for index in (0..7).map(|step| step * 40) {
            scattered.add(index);
        }
        let genotype = ETXRoaringGenotype::from_bitmaps(
            "run".to_string(),
            run,
            scattered,
            Bitmap::new(),
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        );
        assert_matches_bit_walk(&filter, &genotype);
    }

    #[test]
    fn full_cohort_keeps_indices_and_last_sample_maps_to_zero() {
        let full = filter_for(8, &[0, 1, 2, 3, 4, 5, 6, 7]);
        let mut run = Bitmap::new();
        run.add_range(0..8);
        let genotype = ETXRoaringGenotype::from_bitmaps(
            "full".to_string(),
            run,
            bits(&[1, 4, 6]),
            Bitmap::new(),
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        );
        assert_matches_bit_walk(&full, &genotype);

        let last = filter_for(8, &[7]);
        let mut genotype = ETXRoaringGenotype::from_bitmaps(
            "last".to_string(),
            bits(&[7]),
            bits(&[1, 2]),
            Bitmap::new(),
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        );
        last.apply_to_genotype(&mut genotype);
        assert_eq!(positions(&genotype.hets), vec![0]);
        assert!(genotype.encoded_homs.is_empty());
    }

    #[test]
    fn container_boundary_keeps_the_bits_on_either_side_of_the_hole() {
        let samples = 70_000usize;
        let keep: Vec<usize> = (0..samples)
            .filter(|index| !(65530..=65540).contains(index))
            .collect();
        let filter = filter_for(samples, &keep);
        let mut genotype = ETXRoaringGenotype::from_bitmaps(
            "boundary".to_string(),
            bits(&[65529, 65535, 65541]),
            Bitmap::new(),
            Bitmap::new(),
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        );
        filter.apply_to_genotype(&mut genotype);
        assert_eq!(positions(&genotype.hets), vec![65529, 65530]);
    }

    #[test]
    fn dense_and_sparse_bitmaps_match_the_bit_walk() {
        let samples = 20_000usize;
        let keep: Vec<usize> = (0..samples).filter(|index| index % 4 != 0).collect();
        let filter = filter_for(samples, &keep);
        let mapped: Vec<u32> = filter
            .index_mapping()
            .iter()
            .copied()
            .filter(|index| *index != CachedSampleFilter::DROPPED)
            .collect();
        assert_eq!(mapped.len() as u64, filter.keep_bitmap().cardinality());
        assert!(filter
            .keep_bitmap()
            .iter()
            .all(|old| filter.index_mapping()[old as usize] != CachedSampleFilter::DROPPED));
        for cardinality in [64u64, 4_160] {
            let mut bitmap = Bitmap::new();
            for index in 0..cardinality {
                bitmap.add((index * 3) as u32);
            }
            let genotype = ETXRoaringGenotype::from_bitmaps(
                format!("card-{cardinality}"),
                bitmap,
                Bitmap::new(),
                Bitmap::new(),
                empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
            );
            assert_matches_bit_walk(&filter, &genotype);
        }
    }
}
