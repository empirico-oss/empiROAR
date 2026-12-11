use croaring::Bitmap;

/// "Which variants in a BT batch should be scored?" — value object that
/// collapses the `Option<&Bitmap>` question threaded through the
/// score-path call chain into one named type the planner and the per-task
/// inner loop both consume.
///
/// Construction is allocation-free in both cases. Chunk sizing lives in
/// `chunk_planner` and keys off carrier counts over the variant slice.
/// `Filtered` keeps the bitmap reference and answers `contains` once per
/// variant inside the inner loop.
#[derive(Clone, Copy, Debug)]
pub enum VariantSelection<'a> {
    All {
        batch_len: usize,
    },
    Filtered {
        bitmap: &'a Bitmap,
        batch_len: usize,
    },
}

impl<'a> VariantSelection<'a> {
    #[inline]
    pub fn all(batch_len: usize) -> Self {
        VariantSelection::All { batch_len }
    }

    /// Adapter for callers still holding an `Option<&Bitmap>`. Lets the
    /// public API boundary preserve its existing shape while the internal
    /// chain consumes the value object directly.
    #[inline]
    pub fn from_optional_bitmap(batch_len: usize, bitmap: Option<&'a Bitmap>) -> Self {
        match bitmap {
            Some(bm) => VariantSelection::Filtered {
                bitmap: bm,
                batch_len,
            },
            None => VariantSelection::All { batch_len },
        }
    }

    /// Index domain `contains` answers. Chunk bounds come from selected
    /// carrier counts, not from partitioning the slice on this length.
    #[inline]
    pub fn batch_len(&self) -> usize {
        match self {
            VariantSelection::All { batch_len } => *batch_len,
            VariantSelection::Filtered { batch_len, .. } => *batch_len,
        }
    }

    /// Number of selected indices in `0..batch_len`. A bitmap bit at or past
    /// `batch_len` is outside the domain and does not count.
    #[inline]
    pub fn selected_count(&self) -> usize {
        match self {
            VariantSelection::All { batch_len } => *batch_len,
            VariantSelection::Filtered { bitmap, batch_len } => {
                bitmap.range_cardinality(0..*batch_len as u32) as usize
            }
        }
    }

    /// Whether the variant index is selected. Branch-free in the `All`
    /// arm; one roaring `contains` call in the `Filtered` arm.
    #[inline]
    pub fn contains(&self, variant_idx: usize) -> bool {
        match self {
            VariantSelection::All { .. } => true,
            VariantSelection::Filtered { bitmap, .. } => bitmap.contains(variant_idx as u32),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bitmap_from(indices: &[u32]) -> Bitmap {
        let mut bm = Bitmap::new();
        for &i in indices {
            bm.add(i);
        }
        bm
    }

    #[test]
    fn all_selects_every_variant_in_range() {
        let selection = VariantSelection::all(5);
        assert_eq!(selection.batch_len(), 5);
        for i in 0..5 {
            assert!(selection.contains(i));
        }
    }

    #[test]
    fn filtered_respects_bitmap_membership() {
        let bm = bitmap_from(&[0, 2, 4]);
        let selection = VariantSelection::Filtered {
            bitmap: &bm,
            batch_len: 5,
        };
        assert_eq!(selection.batch_len(), 5);
        assert!(selection.contains(0));
        assert!(!selection.contains(1));
        assert!(selection.contains(2));
        assert!(!selection.contains(3));
        assert!(selection.contains(4));
    }

    #[test]
    fn selected_count_counts_only_selected_indices_in_the_domain() {
        assert_eq!(VariantSelection::all(5).selected_count(), 5);
        assert_eq!(VariantSelection::all(0).selected_count(), 0);

        let bm = bitmap_from(&[0, 2, 4]);
        let filtered = VariantSelection::Filtered {
            bitmap: &bm,
            batch_len: 5,
        };
        assert_eq!(filtered.selected_count(), 3);

        let past_domain = bitmap_from(&[1, 3, 5, 9]);
        let selection = VariantSelection::Filtered {
            bitmap: &past_domain,
            batch_len: 5,
        };
        assert_eq!(selection.selected_count(), 2);
    }

    #[test]
    fn from_optional_bitmap_none_yields_all() {
        let selection = VariantSelection::from_optional_bitmap(7, None);
        assert!(matches!(selection, VariantSelection::All { batch_len: 7 }));
        assert_eq!(selection.batch_len(), 7);
        for i in 0..7 {
            assert!(selection.contains(i));
        }
    }

    #[test]
    fn from_optional_bitmap_some_preserves_filter() {
        let bm = bitmap_from(&[1, 3]);
        let selection = VariantSelection::from_optional_bitmap(4, Some(&bm));
        assert_eq!(selection.batch_len(), 4);
        assert!(!selection.contains(0));
        assert!(selection.contains(1));
        assert!(!selection.contains(2));
        assert!(selection.contains(3));
    }
}
