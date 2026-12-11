//! The single value object for a new sample ordering.
//!
//! `SamplePermutation` owns both views of the new order — the ordered ID
//! list (consumed by the metadata writer) and the [`CachedSampleFilter`]
//! (consumed by the per-variant bitmap remap). The decorator holds one
//! `SamplePermutation` field and reads through to either view; no
//! collaborator stores the order separately. Per
//! `.cursor/rules/SOLID.mdc`: "Avoid duplicate identity caches across
//! collaborator boundaries."

use std::collections::HashSet;

use crate::optimize_layout::OptimizeError;
use empiroar_genotype_io::genetic_entity_repo::CachedSampleFilter;
use empiroar_identity::sample_utils::SampleIndex;

/// A new sample ordering plus its derived bitmap-remap table.
///
/// Construct via [`SamplePermutation::from_groups`]; the constructor
/// validates that the supplied groups form a bijection with the dataset's
/// master sample list before building the cached filter, so an invalid
/// permutation is rejected up front instead of producing silently wrong
/// remapped bitmaps later.
#[derive(Debug)]
pub struct SamplePermutation {
    ordered_ids: Vec<String>,
    cached_filter: CachedSampleFilter,
}

impl SamplePermutation {
    /// Build a permutation from a sequence of sample-set groups.
    ///
    /// Groups are concatenated in declaration order to form the output
    /// `metadata.json:sample_ids`. The union of all groups must equal the
    /// master sample list set-wise (no duplicates, no extras, no
    /// omissions). The cached filter is built from the same ordering, so
    /// the two views cannot drift.
    pub fn from_groups(
        groups: Vec<Vec<String>>,
        master_index: &SampleIndex,
    ) -> Result<Self, OptimizeError> {
        let total_supplied: usize = groups.iter().map(|g| g.len()).sum();
        if total_supplied != master_index.len() {
            return Err(OptimizeError::SizeMismatch {
                supplied: total_supplied,
                expected: master_index.len(),
            });
        }

        let mut ordered_ids: Vec<String> = Vec::with_capacity(total_supplied);
        let mut seen: HashSet<String> = HashSet::with_capacity(total_supplied);
        for group in groups {
            for id in group {
                if master_index.get_index(&id).is_none() {
                    return Err(OptimizeError::UnknownSampleId(id));
                }
                if !seen.insert(id.clone()) {
                    return Err(OptimizeError::DuplicateSampleId(id));
                }
                ordered_ids.push(id);
            }
        }

        // Size check above + dup check here is sufficient to guarantee
        // bijection because every supplied ID was confirmed present in the
        // master; matching cardinality without duplicates implies
        // surjection. We still surface a precise diagnostic for the rare
        // case where the size check passes but a master sample was somehow
        // omitted (defense-in-depth against logic errors above).
        if ordered_ids.len() != master_index.len() {
            return Err(OptimizeError::MissingMasterSamples {
                missing: master_index.len() - ordered_ids.len(),
                total: master_index.len(),
            });
        }

        let cached_filter = CachedSampleFilter::new(&ordered_ids, master_index);

        Ok(Self {
            ordered_ids,
            cached_filter,
        })
    }

    /// Sample IDs in the new order. This is the canonical view consumed by
    /// `write_metadata_file_incremental_*` so the output dataset's
    /// `metadata.json:sample_ids` matches what the bitmap-remap step
    /// produced.
    pub fn ordered_ids(&self) -> &[String] {
        &self.ordered_ids
    }

    /// The bitmap-remap view. Borrowed by the reordering decorator and
    /// applied to every emitted `ETXRoaringGenotype`.
    pub fn cached_filter(&self) -> &CachedSampleFilter {
        &self.cached_filter
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn master(ids: &[&str]) -> SampleIndex {
        let owned: Vec<String> = ids.iter().map(|s| (*s).to_string()).collect();
        SampleIndex::from_owned(owned)
    }

    #[test]
    fn identity_permutation_builds() {
        let m = master(&["a", "b", "c", "d"]);
        let groups = vec![vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "d".to_string(),
        ]];
        let p = SamplePermutation::from_groups(groups, &m).expect("identity ok");
        assert_eq!(p.ordered_ids(), ["a", "b", "c", "d"]);
    }

    #[test]
    fn reorder_permutation_builds() {
        let m = master(&["a", "b", "c", "d"]);
        let groups = vec![
            vec!["c".to_string(), "a".to_string()],
            vec!["d".to_string(), "b".to_string()],
        ];
        let p = SamplePermutation::from_groups(groups, &m).expect("reorder ok");
        assert_eq!(p.ordered_ids(), ["c", "a", "d", "b"]);
    }

    #[test]
    fn unknown_sample_id_rejects_with_named_error() {
        let m = master(&["a", "b", "c"]);
        let groups = vec![vec!["a".to_string(), "b".to_string(), "z".to_string()]];
        let err = SamplePermutation::from_groups(groups, &m).expect_err("should reject z");
        match err {
            OptimizeError::UnknownSampleId(id) => assert_eq!(id, "z"),
            other => panic!("expected UnknownSampleId, got {other:?}"),
        }
    }

    #[test]
    fn duplicate_sample_id_rejects() {
        let m = master(&["a", "b", "c"]);
        let groups = vec![vec!["a".to_string(), "b".to_string(), "a".to_string()]];
        let err = SamplePermutation::from_groups(groups, &m).expect_err("should reject duplicate");
        match err {
            OptimizeError::DuplicateSampleId(id) => assert_eq!(id, "a"),
            other => panic!("expected DuplicateSampleId, got {other:?}"),
        }
    }

    #[test]
    fn size_mismatch_rejects() {
        let m = master(&["a", "b", "c"]);
        let groups = vec![vec!["a".to_string(), "b".to_string()]];
        let err = SamplePermutation::from_groups(groups, &m).expect_err("should reject short");
        match err {
            OptimizeError::SizeMismatch { supplied, expected } => {
                assert_eq!(supplied, 2);
                assert_eq!(expected, 3);
            }
            other => panic!("expected SizeMismatch, got {other:?}"),
        }
    }
}
