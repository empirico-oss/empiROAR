//! Single source of truth for loaded phenotypes (binary and quantitative).
//!
//! Owned by `VectorizedBatchProcessor`. Replaces the dual cache
//! (`cached_phenotypes` on `StreamingGwasRunner` for BT and
//! `cached_original_quantitative_phenotypes` on the processor for QT) so that
//! callers cannot read one and forget the other.
//!
//! Binary phenotypes are stored behind `Arc` so the runner can hand a cheap
//! borrow-disjoint clone to the per-block processing loop without contesting
//! `&mut self.vectorized_processor` access.

use std::collections::HashMap;
use std::sync::Arc;

use ndarray::Array1;

use empiroar_core::phenotype::PhenotypeBitmap;
use empiroar_repos::phenotype_repo::PhenotypeType;

/// Aligned quantitative phenotype payload: continuous values plus a per-sample
/// missing mask, both indexed against the master sample list.
pub type AlignedQuantitative = HashMap<String, (Array1<f64>, Vec<bool>)>;

/// Read-only view over all phenotypes loaded for a GWAS run.
#[derive(Debug)]
pub struct LoadedPhenotypeIndex {
    binary: Arc<Vec<PhenotypeBitmap>>,
    quantitative: AlignedQuantitative,
    trait_types: HashMap<String, PhenotypeType>,
    /// Dropped with the index, so with its quantitative values. This holds
    /// only while `quantitative` is owned by the index: shared through an
    /// `Arc`, the values could outlive the token.
    #[cfg(test)]
    lifetime: Arc<()>,
}

impl LoadedPhenotypeIndex {
    pub fn new(
        binary: Vec<PhenotypeBitmap>,
        quantitative: AlignedQuantitative,
        trait_types: HashMap<String, PhenotypeType>,
    ) -> Self {
        Self {
            binary: Arc::new(binary),
            quantitative,
            trait_types,
            #[cfg(test)]
            lifetime: Arc::new(()),
        }
    }

    /// Weak handles to the binary bitmaps and to a token the quantitative
    /// values drop with.
    #[cfg(test)]
    pub(crate) fn payload_handles(
        &self,
    ) -> (std::sync::Weak<Vec<PhenotypeBitmap>>, std::sync::Weak<()>) {
        (Arc::downgrade(&self.binary), Arc::downgrade(&self.lifetime))
    }

    /// Cheap (Arc bump) clone of the binary phenotype list.
    ///
    /// The returned `Arc` detaches the borrow from the processor so the runner
    /// may keep using it across `&mut self.vectorized_processor` calls.
    pub fn binary(&self) -> Arc<Vec<PhenotypeBitmap>> {
        Arc::clone(&self.binary)
    }

    pub fn quantitative(&self) -> &AlignedQuantitative {
        &self.quantitative
    }

    pub fn trait_types(&self) -> &HashMap<String, PhenotypeType> {
        &self.trait_types
    }

    pub fn binary_ids(&self) -> impl Iterator<Item = &str> {
        self.binary.iter().map(|p| p.id.as_str())
    }

    pub fn quantitative_ids(&self) -> impl Iterator<Item = &str> {
        self.quantitative.keys().map(String::as_str)
    }

    /// Iterator over BT IDs followed by QT IDs. No duplicates are produced as
    /// long as the loader places each phenotype in exactly one bucket.
    pub fn all_ids(&self) -> impl Iterator<Item = &str> {
        self.binary_ids().chain(self.quantitative_ids())
    }

    pub fn has_binary(&self) -> bool {
        !self.binary.is_empty()
    }

    pub fn has_quantitative(&self) -> bool {
        !self.quantitative.is_empty()
    }

    pub fn binary_count(&self) -> usize {
        self.binary.len()
    }

    pub fn quantitative_count(&self) -> usize {
        self.quantitative.len()
    }

    pub fn total_count(&self) -> usize {
        self.binary_count() + self.quantitative_count()
    }
}
