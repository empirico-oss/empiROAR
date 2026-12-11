//! `GenotypeBatchSource` decorator that applies a [`SamplePermutation`].
//!
//! Wraps any inner `GenotypeBatchSource` and rewrites the bitmap indices
//! of every emitted `ETXRoaringGenotype` so they reference the permuted
//! sample order. Holds a single [`SamplePermutation`] field — both views of
//! the new order (the ordered ID list returned by `get_sample_ids` and the
//! `CachedSampleFilter` used by the per-variant remap) come from one
//! source of truth, so there is no possibility of drift between them.

use std::io;
use std::sync::Arc;

use rayon::prelude::*;

use crate::optimize_layout::SamplePermutation;
use empiroar_core::hard_call_rule::HardCallRule;
use empiroar_genotype_io::genetic_entity_repo::ROW_PAR_THRESHOLD;
use empiroar_genotype_io::parquet_utils::genotype_source::{GenotypeBatch, GenotypeBatchSource};

/// Decorates a `GenotypeBatchSource` with a per-batch bitmap remap driven
/// by `permutation`. Transparent at the trait level — the parquet writer
/// above and the input source below see only the trait surface.
///
/// Holds an `Arc<SamplePermutation>` so the same heavy value object (the
/// ordered ID list + `Vec<Option<u32>>` mapping table, several MiB at
/// biobank scale) can be shared across many parallel per-chromosome /
/// per-triplet wrappers in the convert pipeline without cloning the
/// underlying data.
pub struct ReorderingGenotypeSource<S: GenotypeBatchSource> {
    inner: S,
    permutation: Arc<SamplePermutation>,
}

impl<S: GenotypeBatchSource> ReorderingGenotypeSource<S> {
    /// Wrap `inner` with `permutation`. The caller is responsible for
    /// constructing `permutation` against the same master sample list that
    /// `inner.get_sample_ids()` reports — the runner does this once at the
    /// CLI boundary.
    pub fn wrap(inner: S, permutation: impl Into<Arc<SamplePermutation>>) -> Self {
        Self {
            inner,
            permutation: permutation.into(),
        }
    }
}

impl<S: GenotypeBatchSource> GenotypeBatchSource for ReorderingGenotypeSource<S> {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        let mut batch = self.inner.next_batch(chrom, start, count)?;
        let filter = self.permutation.cached_filter();
        // `CachedSampleFilter::apply_to_genotype` is `Sync` and only mutates
        // its mutable bitmap argument, so `par_iter_mut` over the
        // per-variant slice is safe. `with_min_len(ROW_PAR_THRESHOLD)`
        // prevents task-spawn overhead for small batches.
        batch
            .rows
            .par_iter_mut()
            .with_min_len(ROW_PAR_THRESHOLD)
            .for_each(|row| filter.apply_to_genotype(row.genotype_mut()));
        Ok(batch)
    }

    fn get_chromosomes(&self) -> Vec<String> {
        self.inner.get_chromosomes()
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        self.inner.get_variants_per_chrom(chrom)
    }

    fn get_sample_ids(&self) -> Vec<String> {
        self.permutation.ordered_ids().to_vec()
    }

    fn hard_calls(&self) -> Option<HardCallRule> {
        self.inner.hard_calls()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_genotype_io::parquet_utils::SimulatedGenotypeSource;
    use empiroar_identity::sample_utils::SampleIndex;

    /// Wrap a `SimulatedGenotypeSource` with a known permutation. For each
    /// emitted variant, assert that the carrier bitmaps were remapped to
    /// the new positions consistent with the permutation table. This is
    /// the contract that lets the convert pipeline rely on the decorator
    /// being a pure layout operation — no data loss, no extra variants,
    /// no order skew.
    #[test]
    fn reordering_source_remaps_carriers_by_permutation() {
        let inner = SimulatedGenotypeSource;
        let original_ids = inner.get_sample_ids();
        // Build a reverse-order permutation so we can verify remap with a
        // simple closed form: new index = (N - 1) - old index.
        let n = original_ids.len();
        let mut reversed = original_ids.clone();
        reversed.reverse();
        let master = SampleIndex::from_borrowed(&original_ids);
        let permutation =
            SamplePermutation::from_groups(vec![reversed.clone()], &master).expect("permutation");

        let decorator = ReorderingGenotypeSource::wrap(SimulatedGenotypeSource, permutation);
        assert_eq!(
            decorator.get_sample_ids(),
            reversed,
            "decorator.get_sample_ids must return the permuted order"
        );

        let original_batch = inner.next_batch("chr1", 0, 5).unwrap();
        let new_batch = decorator.next_batch("chr1", 0, 5).unwrap();
        assert_eq!(new_batch.len(), original_batch.len());
        assert_eq!(
            new_batch
                .rows
                .iter()
                .map(|r| r.metadata())
                .collect::<Vec<_>>(),
            original_batch
                .rows
                .iter()
                .map(|r| r.metadata())
                .collect::<Vec<_>>()
        );

        for (orig, new) in original_batch.rows.iter().zip(new_batch.rows.iter()) {
            let orig = orig.genotype();
            let new = new.genotype();
            for old_idx in orig.hets.iter() {
                let expected = (n as u32) - 1 - old_idx;
                assert!(
                    new.hets.contains(expected),
                    "expected het carrier old={old_idx} -> new={expected}"
                );
            }
            for old_idx in orig.encoded_homs.iter() {
                let expected = (n as u32) - 1 - old_idx;
                assert!(new.encoded_homs.contains(expected));
            }
            for old_idx in orig.missings.iter() {
                let expected = (n as u32) - 1 - old_idx;
                assert!(new.missings.contains(expected));
            }
            assert_eq!(orig.hets.cardinality(), new.hets.cardinality());
            assert_eq!(
                orig.encoded_homs.cardinality(),
                new.encoded_homs.cardinality()
            );
            assert_eq!(orig.missings.cardinality(), new.missings.cardinality());
        }
    }

    #[test]
    fn reordering_source_identity_permutation_is_noop() {
        let inner = SimulatedGenotypeSource;
        let ids = inner.get_sample_ids();
        let master = SampleIndex::from_borrowed(&ids);
        let permutation =
            SamplePermutation::from_groups(vec![ids.clone()], &master).expect("identity");

        let decorator = ReorderingGenotypeSource::wrap(SimulatedGenotypeSource, permutation);
        let original = inner.next_batch("chr2", 0, 4).unwrap();
        let new = decorator.next_batch("chr2", 0, 4).unwrap();

        for (a, b) in original.rows.iter().zip(new.rows.iter()) {
            assert_eq!(a.genotype().hets.to_vec(), b.genotype().hets.to_vec());
            assert_eq!(
                a.genotype().encoded_homs.to_vec(),
                b.genotype().encoded_homs.to_vec()
            );
            assert_eq!(
                a.genotype().missings.to_vec(),
                b.genotype().missings.to_vec()
            );
        }
    }
}
