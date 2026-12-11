//! Sample utilities for efficient multi-ancestry processing
//!
//! This module provides centralized sample filtering and management utilities
//! that can be reused across VariantQC, WGR, and GWAS analyses.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::sync::Arc;

use ahash::AHashMap;
use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::phenotype::PhenotypeBitmap;
use polars::prelude::*;

/// Master sample-id list paired with an O(1) id-to-index lookup.
///
/// Built once by the genotype repository and shared by `Arc` into every
/// downstream consumer that needs to map sample IDs to their bitmap indices
/// (sample-set construction, cached sample filters, etc.). Centralising this
/// pairing avoids the bug class where two collaborators each cache the same
/// id-to-index mapping and silently drift apart.
///
/// Storage uses `Arc<str>` so each sample id is allocated **once** and shared
/// between the `Vec` and the `AHashMap`. With biobank-scale repos (~500k samples)
/// this halves the allocator pressure of the index-build step compared to the
/// `Vec<String> + HashMap<String, _>` pair, where every id is held twice in the
/// heap.
///
/// The lookup uses `ahash::AHashMap` rather than `std::collections::HashMap`:
/// for repositories with hundreds of thousands of samples, aHash's
/// SIMD-accelerated string fingerprint is consistently faster than the default
/// SipHash on short numeric strings.
#[derive(Debug)]
pub struct SampleIndex {
    sample_ids: Vec<Arc<str>>,
    id_to_index: AHashMap<Arc<str>, u32>,
}

impl SampleIndex {
    /// Build a new index from an owned vector of sample IDs. The input
    /// `String`s are converted to `Arc<str>` exactly once; the `Vec` and the
    /// `HashMap` then both hold cheap `Arc::clone` handles to the same heap
    /// allocations.
    pub fn from_owned(sample_ids: Vec<String>) -> Self {
        let arcs: Vec<Arc<str>> = sample_ids.into_iter().map(Arc::<str>::from).collect();
        let mut id_to_index: AHashMap<Arc<str>, u32> = AHashMap::with_capacity(arcs.len());
        for (idx, id) in arcs.iter().enumerate() {
            id_to_index.insert(Arc::clone(id), idx as u32);
        }
        Self {
            sample_ids: arcs,
            id_to_index,
        }
    }

    /// Build a new index from a borrowed sample-id slice. Allocates one
    /// `Arc<str>` per id; both the `Vec` and the `HashMap` share each
    /// allocation.
    pub fn from_borrowed(sample_ids: &[String]) -> Self {
        let arcs: Vec<Arc<str>> = sample_ids
            .iter()
            .map(|s| Arc::<str>::from(s.as_str()))
            .collect();
        let mut id_to_index: AHashMap<Arc<str>, u32> = AHashMap::with_capacity(arcs.len());
        for (idx, id) in arcs.iter().enumerate() {
            id_to_index.insert(Arc::clone(id), idx as u32);
        }
        Self {
            sample_ids: arcs,
            id_to_index,
        }
    }

    /// Master sample-id list as `Arc<str>` slices. Each entry is the canonical
    /// shared allocation that the `id_to_index` map also keys on, so
    /// `Arc::ptr_eq(&sample_ids()[i], <hashmap key for that id>)` holds.
    pub fn sample_ids(&self) -> &[Arc<str>] {
        &self.sample_ids
    }

    pub fn len(&self) -> usize {
        self.sample_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sample_ids.is_empty()
    }

    /// O(1) lookup: master sample-id → bitmap index. Lookup with `&str` works
    /// because `Arc<str>: Borrow<str>`.
    pub fn get_index(&self, sample_id: &str) -> Option<u32> {
        self.id_to_index.get(sample_id).copied()
    }

    /// Borrow the underlying id-to-index map for downstream consumers (e.g.
    /// cached sample filters) that need direct access to the lookup table.
    pub fn id_to_index(&self) -> &AHashMap<Arc<str>, u32> {
        &self.id_to_index
    }
}

/// Extract sample IDs from a Polars Column, casting to String if needed.
///
/// Handles Int32, Int64, UInt32, UInt64, and String columns uniformly.
/// Polars `cast(&DataType::String)` is a no-op when the column is already String.
pub fn extract_sample_ids(column: &Column) -> Result<Vec<String>, Box<dyn Error>> {
    let string_column = column
        .cast(&DataType::String)
        .map_err(|e| format!("Failed to cast sample ID column to string: {}", e))?;
    let sample_ids = string_column
        .str()
        .map_err(|e| format!("Failed to read sample ID column as strings: {}", e))?
        .iter()
        .map(|id| id.unwrap_or_default().to_string())
        .collect();
    Ok(sample_ids)
}

/// Sample set for efficient bitmap operations in genomics analysis
#[derive(Debug)]
pub struct SampleSet {
    /// Bitmap of included sample indices
    pub samples: Bitmap,
    /// Identifier for the sample set
    pub sample_set_id: String,
    /// Shared handle to `samples`, filled on first use. The GWAS block loop
    /// rebuilds a sample filter per block; this allocation is what the
    /// covariate-eligible cache keys on, so that rebuild does not re-hash
    /// every set bit. Empty until [`Self::shared_samples`] runs.
    ///
    /// Private so other crates cannot replace the lock or call `get_or_init`.
    /// [`Clone`] copies a filled `Arc` so the cache key stays stable.
    shared_samples: std::sync::OnceLock<Arc<Bitmap>>,
}

impl Clone for SampleSet {
    fn clone(&self) -> Self {
        let shared_samples = std::sync::OnceLock::new();
        if let Some(shared) = self.shared_samples.get() {
            // Share the existing allocation; do not clone the bitmap again.
            let _ = shared_samples.set(Arc::clone(shared));
        }
        Self {
            samples: self.samples.clone(),
            sample_set_id: self.sample_set_id.clone(),
            shared_samples,
        }
    }
}

impl SampleSet {
    /// Create a new sample set from a bitmap
    pub fn new(samples: Bitmap, sample_set_id: String) -> Self {
        Self {
            samples,
            sample_set_id,
            shared_samples: std::sync::OnceLock::new(),
        }
    }

    /// One shared allocation of [`Self::samples`] for the life of this set.
    ///
    /// The first call clones `samples` into an `Arc`. Later calls, including
    /// from another thread, return that same `Arc`. A caller that rebuilds a
    /// filter every block passes this into
    /// [`SampleFilterBuilder::with_shared_ancestry_filter`] so the
    /// covariate-eligible cache hits without hashing the bitmap again.
    ///
    /// Cloning a set that has already filled the lock shares that `Arc`.
    /// Cloning before the first call leaves the clone's lock empty; each side
    /// then fills its own. Production holds one set per ancestry for the pass.
    pub fn shared_samples(&self) -> Arc<Bitmap> {
        Arc::clone(
            self.shared_samples
                .get_or_init(|| Arc::new(self.samples.clone())),
        )
    }

    /// Create a sample set from sample indices
    pub fn from_indices(indices: &[u32], sample_set_id: String) -> Self {
        let mut samples = Bitmap::new();
        for &idx in indices {
            samples.add(idx);
        }
        Self {
            samples,
            sample_set_id,
            shared_samples: std::sync::OnceLock::new(),
        }
    }

    /// Create a sample set containing all samples up to a given count
    pub fn all_samples(sample_count: u32, sample_set_id: String) -> Self {
        let mut samples = Bitmap::new();
        for i in 0..sample_count {
            samples.add(i);
        }
        Self {
            samples,
            sample_set_id,
            shared_samples: std::sync::OnceLock::new(),
        }
    }

    /// Get the number of samples in this set
    pub fn sample_count(&self) -> u32 {
        self.samples.cardinality() as u32
    }

    /// Check if a sample index is included in this set
    pub fn contains(&self, sample_idx: u32) -> bool {
        self.samples.contains(sample_idx)
    }

    /// Create a sample set by looking up `sample_ids` in the shared
    /// [`SampleIndex`].
    ///
    /// Lookups are O(1) against the index's HashMap; resolved indices are
    /// sorted/deduped and bulk-loaded into the bitmap via `add_many`, matching
    /// the pattern used by `CachedSampleFilter::reindex_bitmap_inplace`. This
    /// avoids both the per-call rebuild of the master HashMap and the per-id
    /// `Bitmap::add` overhead that a per-id build incurs.
    pub fn from_sample_ids(
        sample_ids: &[String],
        master_index: &SampleIndex,
        sample_set_id: String,
    ) -> Result<Self, Box<dyn Error>> {
        let mut indices: Vec<u32> = Vec::with_capacity(sample_ids.len());
        let mut missing_count: usize = 0;

        for sample_id in sample_ids {
            match master_index.get_index(sample_id) {
                Some(idx) => indices.push(idx),
                None => missing_count += 1,
            }
        }

        // Sort + dedup before bulk add: croaring's `add_many` updates internal
        // containers more efficiently with monotonic input, and dedup avoids
        // double-counting when the caller's list contains repeats.
        indices.sort_unstable();
        indices.dedup();

        let mut samples = Bitmap::new();
        if !indices.is_empty() {
            samples.add_many(&indices);
        }

        if missing_count > 0 {
            log::warn!(
                "Sample set '{}': {} samples not found in master list",
                sample_set_id,
                missing_count
            );
        }

        Ok(Self {
            samples,
            sample_set_id,
            shared_samples: std::sync::OnceLock::new(),
        })
    }

    /// Create multiple sample sets from a mapping of set IDs to sample IDs
    pub fn create_multiple_sets(
        sample_set_definitions: &HashMap<String, Vec<String>>,
        master_index: &SampleIndex,
    ) -> Result<Vec<Self>, Box<dyn Error>> {
        sample_set_definitions
            .iter()
            .map(|(sample_set_id, sample_ids)| {
                Self::from_sample_ids(sample_ids, master_index, sample_set_id.clone())
            })
            .collect()
    }

    /// Create an index mapping from source sample IDs to target sample indices
    ///
    /// This replaces the common pattern of manually creating HashMap<usize, usize>
    /// for sample alignment between different repositories.
    ///
    /// # Arguments
    /// * `source_sample_ids` - The original sample ID ordering (e.g., from phenotype repo)
    /// * `target_sample_ids` - The target sample ID ordering (e.g., master/intersected samples)
    ///
    /// # Returns
    /// * `HashMap<usize, usize>` - Mapping from source index to target index
    pub fn create_index_mapping(
        source_sample_ids: &[String],
        target_sample_ids: &[String],
    ) -> HashMap<usize, usize> {
        // Create target ID to index lookup for O(1) access
        let target_id_to_index: HashMap<&String, usize> = target_sample_ids
            .iter()
            .enumerate()
            .map(|(idx, id)| (id, idx))
            .collect();

        // Build source index to target index mapping
        let mut source_to_target = HashMap::new();
        for (source_idx, sample_id) in source_sample_ids.iter().enumerate() {
            if let Some(&target_idx) = target_id_to_index.get(sample_id) {
                source_to_target.insert(source_idx, target_idx);
            }
        }

        source_to_target
    }

    /// Create a SampleSet representing the intersection of `source_sample_ids`
    /// with the master sample ordering carried by `master_index`.
    ///
    /// # Arguments
    /// * `source_sample_ids` - Source sample IDs (e.g., from phenotype repository)
    /// * `master_index` - Master sample index for O(1) lookup and ordering
    /// * `sample_set_id` - Identifier for the resulting sample set
    pub fn intersection_from_ids(
        source_sample_ids: &[String],
        master_index: &SampleIndex,
        sample_set_id: String,
    ) -> Result<Self, Box<dyn Error>> {
        let source_set: HashSet<&str> = source_sample_ids.iter().map(String::as_str).collect();
        let intersection_samples: Vec<String> = master_index
            .sample_ids()
            .iter()
            .filter(|id| source_set.contains(&***id))
            .map(|id| id.to_string())
            .collect();

        Self::from_sample_ids(&intersection_samples, master_index, sample_set_id)
    }

    /// Get a vector of sample IDs corresponding to the indices in this SampleSet
    ///
    /// # Arguments
    /// * `master_sample_ids` - The master sample ID list to extract from
    ///
    /// # Returns
    /// * `Vec<String>` - Sample IDs for the samples in this set
    pub fn get_sample_ids(&self, master_sample_ids: &[String]) -> Vec<String> {
        self.samples
            .iter()
            .filter_map(|idx| master_sample_ids.get(idx as usize).cloned())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_set() -> SampleSet {
        SampleSet::from_indices(&[1, 3, 5], "set".to_string())
    }

    #[test]
    fn shared_samples_returns_the_same_arc() {
        let set = sample_set();
        let first = set.shared_samples();
        let second = set.shared_samples();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(first.as_ref(), &set.samples);
    }

    #[test]
    fn clone_after_shared_samples_shares_the_arc() {
        let set = sample_set();
        let original = set.shared_samples();
        let cloned = set.clone();
        let from_clone = cloned.shared_samples();
        assert!(Arc::ptr_eq(&original, &from_clone));
        assert_eq!(cloned.samples, set.samples);
        assert_eq!(from_clone.as_ref(), &set.samples);
    }

    #[test]
    fn clone_before_shared_samples_fills_its_own_arc() {
        let set = sample_set();
        let cloned = set.clone();
        let original = set.shared_samples();
        let from_clone = cloned.shared_samples();
        assert!(!Arc::ptr_eq(&original, &from_clone));
        assert_eq!(original.as_ref(), from_clone.as_ref());
        assert_eq!(cloned.samples, set.samples);
    }
}

/// Builder for creating complex sample filters with multiple criteria.
///
/// Composes a base sample bitmap with optional LOCO and ancestry filters.
/// All bitmaps are in master sample-index space; callers consume the
/// composed mask via `phenotype_base_mask`, `apply_to_variant`, or
/// `apply_to_genotype`.
#[derive(Debug, Clone)]
pub struct SampleFilterBuilder {
    /// Master sample set (usually all samples from genotype data)
    master_samples: Bitmap,
    /// Optional LOCO sample filter (samples with valid LOCO offsets)
    loco_samples: Option<Bitmap>,
    /// Optional ancestry/population sample filter. `Arc` so a filter rebuilt
    /// every block still names the sample set's allocation.
    ancestry_samples: Option<Arc<Bitmap>>,
}

impl SampleFilterBuilder {
    /// Create a new sample filter builder with master samples
    pub fn new(master_samples: Bitmap) -> Self {
        Self {
            master_samples,
            loco_samples: None,
            ancestry_samples: None,
        }
    }

    /// Create a sample filter builder from master sample count
    pub fn from_sample_count(sample_count: u32) -> Self {
        let mut master_samples = Bitmap::new();
        for i in 0..sample_count {
            master_samples.add(i);
        }
        Self::new(master_samples)
    }

    /// Add LOCO sample filter (samples with valid LOCO offsets)
    pub fn with_loco_filter(mut self, loco_samples: Bitmap) -> Self {
        self.loco_samples = Some(loco_samples);
        self
    }

    /// Add ancestry/population sample filter.
    ///
    /// Clones the bitmap. The covariate-eligible cache cannot reuse an entry
    /// across blocks from this allocation; pass
    /// [`Self::with_shared_ancestry_filter`] when the same bitmap is rebuilt
    /// into a filter on every block.
    pub fn with_ancestry_filter(mut self, ancestry: &SampleSet) -> Self {
        self.ancestry_samples = Some(Arc::new(ancestry.samples.clone()));
        self
    }

    /// Add an ancestry filter that shares `ancestry`'s allocation.
    ///
    /// The GWAS block loop rebuilds a filter per block. Sharing the sample
    /// set's bitmap lets the covariate-eligible cache key on that allocation
    /// instead of hashing every set bit per block.
    pub fn with_shared_ancestry_filter(mut self, ancestry: Arc<Bitmap>) -> Self {
        self.ancestry_samples = Some(ancestry);
        self
    }

    /// Build the base filter shared by all phenotypes/variants:
    /// master ∩ loco ∩ ancestry
    #[inline]
    fn base_filter_mask(&self) -> Bitmap {
        let mut base = self.master_samples.clone();
        if let Some(ref loco) = self.loco_samples {
            base &= loco;
        }
        if let Some(ref ancestry) = self.ancestry_samples {
            base &= ancestry.as_ref();
        }
        base
    }

    /// Precompute a phenotype-static base mask:
    /// master ∩ loco ∩ ancestry ∩ !phenotype.missing
    #[inline]
    pub fn phenotype_base_mask(&self, phenotype: &PhenotypeBitmap) -> Bitmap {
        let mut base = self.base_filter_mask();
        base -= &phenotype.missing;
        #[cfg(debug_assertions)]
        {
            debug_assert_eq!(
                base.and_cardinality(&phenotype.missing),
                0,
                "Phenotype base mask must exclude phenotype-missing samples"
            );
        }
        base
    }

    /// QT analogue of `phenotype_base_mask`: master ∩ ancestry ∩ loco ∩ qt_present.
    ///
    /// `qt_present` is the per-(phenotype, ancestry) bitmap of samples whose
    /// residuals are finite and not phenotype-missing, built once per
    /// phenotype-ancestry by the QT orchestrator. This mirrors the BT
    /// `phenotype_base_mask` shape so QT and BT consume the same SIMD
    /// intersection pattern when later folding in per-(pheno, chr) LOCO
    /// presence.
    #[inline]
    pub fn qt_phenotype_base_mask(&self, qt_present: &Bitmap) -> Bitmap {
        let mut base = self.base_filter_mask();
        base &= qt_present;
        base
    }

    /// Apply variant-specific filtering on top of a phenotype base mask:
    /// valid = phenotype_base - genotype.missings
    #[inline]
    pub fn apply_variant_to_base_mask(
        &self,
        genotype: &ETXRoaringGenotype,
        phenotype_base_mask: &Bitmap,
    ) -> Bitmap {
        let mut valid_samples = phenotype_base_mask.clone();
        valid_samples -= &genotype.missings;
        valid_samples
    }

    /// Apply all filters to get valid samples for a specific variant and phenotype
    ///
    /// This replaces the complex filtering logic found throughout the codebase with
    /// a single, efficient bitmap operation.
    pub fn apply_to_variant(
        &self,
        genotype: &ETXRoaringGenotype,
        phenotype: &PhenotypeBitmap,
    ) -> Bitmap {
        let phenotype_base_mask = self.phenotype_base_mask(phenotype);
        self.apply_variant_to_base_mask(genotype, &phenotype_base_mask)
    }

    /// Apply filters without phenotype data (for genotype-only analyses)
    pub fn apply_to_genotype(&self, genotype: &ETXRoaringGenotype) -> Bitmap {
        let mut valid_samples = self.base_filter_mask();
        valid_samples -= &genotype.missings;
        valid_samples
    }

    /// Get the number of samples that would pass all current filters
    /// (without requiring actual genotype/phenotype data)
    pub fn count_valid_samples(&self) -> u32 {
        self.base_filter_mask().cardinality() as u32
    }

    /// Get ancestry filter bitmap for debugging purposes
    pub fn get_ancestry_bitmap(&self) -> Option<&Bitmap> {
        self.ancestry_samples.as_deref()
    }

    /// The ancestry allocation this filter was built from, if any.
    ///
    /// Distinct from [`Self::get_ancestry_bitmap`]: two filters with equal
    /// contents can hold different allocations, and the covariate-eligible
    /// cache hashes this `Arc`'s pointer identity. A hit requires the `Arc`
    /// from [`SampleSet::shared_samples`] passed through
    /// [`Self::with_shared_ancestry_filter`]. [`Self::with_ancestry_filter`]
    /// allocates a new `Arc` on every call, so a filter rebuilt that way misses.
    pub fn shared_ancestry_bitmap(&self) -> Option<&Arc<Bitmap>> {
        self.ancestry_samples.as_ref()
    }
}
