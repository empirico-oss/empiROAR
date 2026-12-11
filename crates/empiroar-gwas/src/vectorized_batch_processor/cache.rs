use std::hash::{Hash, Hasher};

/// Efficient cache key using pre-computed hashes instead of String concatenation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct CacheKey {
    pub(super) hash: u64,
    /// Sample set ID stored separately for cache cleanup filtering.
    pub(super) sample_set_id: String,
}

impl CacheKey {
    /// Create a cache key from three strings (for projection cache, null model cache, etc.).
    #[inline]
    pub(super) fn from_triple(s1: &str, sample_set_id: &str, s3: &str) -> Self {
        let mut hasher = std::hash::DefaultHasher::new();
        s1.hash(&mut hasher);
        sample_set_id.hash(&mut hasher);
        s3.hash(&mut hasher);
        Self {
            hash: hasher.finish(),
            sample_set_id: sample_set_id.to_string(),
        }
    }

    /// Key for one `(phenotype, sample set)` in a map whose owner fixes the
    /// chromosome.
    #[inline]
    pub(super) fn for_pair(phenotype_id: &str, sample_set_id: &str) -> Self {
        let mut hasher = std::hash::DefaultHasher::new();
        phenotype_id.hash(&mut hasher);
        sample_set_id.hash(&mut hasher);
        Self {
            hash: hasher.finish(),
            sample_set_id: sample_set_id.to_string(),
        }
    }

    /// Check if this cache key belongs to the specified sample set.
    #[inline]
    pub(super) fn is_for_sample_set(&self, sample_set_id: &str) -> bool {
        self.sample_set_id == sample_set_id
    }
}
