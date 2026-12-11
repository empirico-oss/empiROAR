//! Roaring container keys a sample bitmap touches.
//!
//! A portable bitmap is a sequence of 2^16-key containers. A GWAS ancestry
//! that occupies a contiguous index range touches one or two of those keys.
//! [`ContainerScope`] names that set so the deserializer can copy only those
//! containers instead of materialising the whole master-space bitmap.

use croaring::Bitmap;

/// Width of one CRoaring container, in sample indices.
pub const CONTAINER_WIDTH: u32 = 1 << 16;

/// Sorted 16-bit container keys of the samples a decode may keep.
///
/// A scope that covers every key the master length can occupy is [`Self::full`]:
/// the deserializer then takes the plain path and copies nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContainerScope {
    keys: Vec<u16>,
    full: bool,
}

impl ContainerScope {
    /// No restriction. `deserialize` uses this so exporters keep the old path.
    pub fn full() -> Self {
        Self {
            keys: Vec::new(),
            full: true,
        }
    }

    /// Keys touched by `samples`, collapsed to [`Self::full`] when every key
    /// the master length can occupy is present.
    ///
    /// `master_len` is the dataset sample count, not `samples.maximum() + 1`.
    /// A trailing empty container is not part of the universe, so a scope that
    /// covers every occupied key of a shorter bitmap is still full.
    ///
    /// The walk is O(kept bits). Callers build one scope per analysis, in
    /// `plan_blocks`, and clone that scope onto each row group. Do not call
    /// this once per variant.
    pub fn from_samples(samples: &Bitmap, master_len: u32) -> Self {
        if master_len == 0 {
            return Self::full();
        }
        let universe = container_count(master_len);
        let mut keys = Vec::new();
        let mut previous = u32::MAX;
        for index in samples.iter() {
            if index >= master_len {
                continue;
            }
            let key = index / CONTAINER_WIDTH;
            if key != previous {
                keys.push(key as u16);
                previous = key;
            }
        }
        if keys.len() as u32 == universe {
            return Self::full();
        }
        Self { keys, full: false }
    }

    pub fn is_full(&self) -> bool {
        self.full
    }

    /// Sorted container keys. Empty when the scope is full or selects nothing.
    pub fn keys(&self) -> &[u16] {
        &self.keys
    }

    pub fn contains_key(&self, key: u16) -> bool {
        self.full || self.keys.binary_search(&key).is_ok()
    }

    /// Master indices this scope materialized. A full scope is `0..master_len`.
    /// A partial scope is the occupied range of each kept container, cut by
    /// `master_len`, so a complement cannot paint an undecoded container.
    pub fn materialized_ranges(&self, master_len: u32) -> Vec<std::ops::Range<u32>> {
        if master_len == 0 {
            return Vec::new();
        }
        if self.full {
            return vec![0..master_len];
        }
        self.keys
            .iter()
            .filter_map(|key| {
                let start = u32::from(*key).checked_mul(CONTAINER_WIDTH)?;
                if start >= master_len {
                    return None;
                }
                let end = start.saturating_add(CONTAINER_WIDTH).min(master_len);
                Some(start..end)
            })
            .collect()
    }
}

/// Master-space union of the bitmaps a caller already decided to observe.
///
/// Empty input is an empty bitmap. One bitmap is cloned. Several are OR'd.
/// This does not collapse to a full scope: [`ContainerScope::from_samples`]
/// is the only collapse, and `plan_blocks` is the only caller of it.
pub fn union_decode_scope(bitmaps: &[&Bitmap]) -> Bitmap {
    match bitmaps {
        [] => Bitmap::new(),
        [one] => (*one).clone(),
        [first, rest @ ..] => {
            let mut union = (*first).clone();
            for bitmap in rest {
                union.or_inplace(bitmap);
            }
            union
        }
    }
}

/// Containers a master of `master_len` samples can occupy. A length that lands
/// on a container boundary still occupies that last container.
pub fn container_count(master_len: u32) -> u32 {
    if master_len == 0 {
        0
    } else {
        (master_len - 1) / CONTAINER_WIDTH + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_master_is_full() {
        let scope = ContainerScope::from_samples(&Bitmap::new(), 0);
        assert!(scope.is_full());
    }

    #[test]
    fn contiguous_ancestry_touches_one_container() {
        let samples = Bitmap::from_range(100..10_100);
        let scope = ContainerScope::from_samples(&samples, 450_000);
        assert!(!scope.is_full());
        assert_eq!(scope.keys(), &[0]);
    }

    #[test]
    fn boundary_crossing_ancestry_touches_two_containers() {
        let samples = Bitmap::from_range(65_000..66_000);
        let scope = ContainerScope::from_samples(&samples, 450_000);
        assert_eq!(scope.keys(), &[0, 1]);
    }

    #[test]
    fn every_occupied_key_collapses_to_full() {
        let samples = Bitmap::from_range(0..450_000);
        let scope = ContainerScope::from_samples(&samples, 450_000);
        assert!(scope.is_full());
        assert!(scope.keys().is_empty());
    }

    #[test]
    fn partial_scope_materializes_only_kept_containers() {
        let mut samples = Bitmap::new();
        samples.add(10);
        samples.add(CONTAINER_WIDTH + 4);
        let master_len = CONTAINER_WIDTH * 3 + 100;
        let scope = ContainerScope::from_samples(&samples, master_len);
        assert_eq!(
            scope.materialized_ranges(master_len),
            vec![0..CONTAINER_WIDTH, CONTAINER_WIDTH..CONTAINER_WIDTH * 2]
        );
        assert!(scope.materialized_ranges(0).is_empty());
        assert_eq!(
            ContainerScope::full().materialized_ranges(master_len),
            vec![0..master_len]
        );
    }

    #[test]
    fn union_decode_scope_ors_bitmaps_without_collapsing() {
        let mut first = Bitmap::new();
        first.add(10);
        let mut second = Bitmap::new();
        second.add(CONTAINER_WIDTH + 4);
        let union = union_decode_scope(&[&first, &second]);
        assert!(union.contains(10));
        assert!(union.contains(CONTAINER_WIDTH + 4));
        assert_eq!(union.cardinality(), 2);
        // A union that covers every key the master occupies is still a bitmap.
        // Collapse-to-full belongs to ContainerScope::from_samples.
        let covering = Bitmap::from_range(0..CONTAINER_WIDTH * 2);
        let still_a_bitmap = union_decode_scope(&[&covering]);
        assert_eq!(still_a_bitmap.cardinality(), covering.cardinality());
    }

    #[test]
    fn union_decode_scope_empty_input_is_empty() {
        let union = union_decode_scope(&[]);
        assert!(union.is_empty());
    }

    #[test]
    fn union_decode_scope_keeps_a_container_only_the_second_bitmap_touches() {
        let mut first = Bitmap::new();
        first.add(3);
        let mut second = Bitmap::new();
        second.add(CONTAINER_WIDTH * 2 + 9);
        let union = union_decode_scope(&[&first, &second]);
        let master_len = CONTAINER_WIDTH * 3;
        let scope = ContainerScope::from_samples(&union, master_len);
        assert_eq!(scope.keys(), &[0, 2]);
        assert!(scope.contains_key(2));
    }

    #[test]
    fn indices_past_master_len_are_ignored() {
        let mut samples = Bitmap::new();
        samples.add(200_000);
        samples.add(10);
        // 100 samples occupy one container, so the in-range bit covers the
        // universe and the scope collapses to full. The out-of-range bit does
        // not add a key.
        let scope = ContainerScope::from_samples(&samples, 100);
        assert!(scope.is_full());
        let wider = ContainerScope::from_samples(&samples, 300_000);
        assert_eq!(wider.keys(), &[0, 3]);
    }
}
