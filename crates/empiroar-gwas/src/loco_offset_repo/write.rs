//! Store decoded LOCO partitions and expose the resident offset maps.
//!
//! Loading parquet stays in `read`. This module keeps the in-memory form:
//! alignment to the master sample index, scatter of decoded rows, and the
//! lookups callers use after a load.

#[cfg(test)]
use super::LocoOffsetData;
use super::LocoTraitType;
use crate::loco_offset_store::{
    AlignedChromosomeOffsets, LeafOverlap, MasterIndex, MasterToken, OffsetRows, RowMap,
};
use croaring::Bitmap;
use ndarray::Array1;
use std::collections::HashMap;
use std::sync::Arc;

/// One parquet file after its columns have been read and before alignment.
#[derive(Debug, Clone)]
pub(crate) struct DecodedPartition {
    pub(crate) phenotype_id: String,
    pub(crate) chromosome: String,
    pub(crate) offsets: OffsetRows,
    pub(crate) trait_type: Option<LocoTraitType>,
    /// This file's path when the listing showed its leaf holding other files.
    pub(crate) shared_leaf_file: Option<String>,
    #[cfg(test)]
    pub(crate) alive: super::read::decode_spy::Alive,
}

impl DecodedPartition {
    pub(crate) fn new(
        phenotype_id: String,
        chromosome: String,
        offsets: OffsetRows,
        trait_type: Option<LocoTraitType>,
    ) -> Self {
        Self {
            phenotype_id,
            chromosome,
            offsets,
            trait_type,
            shared_leaf_file: None,
            #[cfg(test)]
            alive: Default::default(),
        }
    }

    pub(crate) fn in_shared_leaf(self, file: String) -> Self {
        Self {
            shared_leaf_file: Some(file),
            ..self
        }
    }
}

/// The refusal of a leaf whose files cover one sample twice.
pub(crate) fn ambiguous_leaf(
    sample_set_id: &str,
    partition: &DecodedPartition,
    overlap: &LeafOverlap,
) -> String {
    format!(
        "LOCO offsets for sample set '{sample_set_id}', chromosome '{}', phenotype '{}' are \
         ambiguous: {overlap}. The files of one leaf must cover disjoint samples; rerun \
         `empiroar wgr --write-mode overwrite` for this phenotype, or remove the file that is \
         not current.",
        partition.chromosome, partition.phenotype_id
    )
}

/// One `(sample set, phenotype)` in the form the regression reads.
#[derive(Debug, Clone)]
struct PhenotypeOffsets {
    chromosomes: HashMap<String, AlignedChromosomeOffsets>,
}

/// Repository for loading and managing LOCO offset data.
///
/// Each chromosome is one `f64` vector in master-sample order. Phenotype files
/// inside one chromosome decode in parallel. Within one file a later row for
/// the same sample overwrites; the files of a leaf that holds several must
/// cover disjoint samples.
#[derive(Debug, Clone)]
pub(crate) struct LocoOffsetRepository {
    /// Offsets by (sample_set_id, phenotype_id).
    offset_data: HashMap<(String, String), PhenotypeOffsets>,
    /// `sample_id -> position in the vector`, shared with every repository
    /// aligned to the same list.
    master: Arc<MasterIndex>,
}

impl LocoOffsetRepository {
    /// The installed index. A repository built from it with
    /// [`Self::with_master`] shares its token.
    pub(crate) fn master(&self) -> &Arc<MasterIndex> {
        &self.master
    }

    /// An empty repository with an empty master index.
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::with_master(Arc::new(MasterIndex::new(&[])))
    }

    /// An empty repository aligned to `master_sample_ids`.
    #[cfg(test)]
    pub(crate) fn aligned(master_sample_ids: &[String]) -> Self {
        Self::with_master(Arc::new(MasterIndex::new(master_sample_ids)))
    }

    /// An empty repository aligned to `master`.
    pub(crate) fn with_master(master: Arc<MasterIndex>) -> Self {
        Self {
            offset_data: HashMap::new(),
            master,
        }
    }

    #[cfg(test)]
    fn require_aligned(&self) -> Result<(), String> {
        if self.master.is_empty() {
            return Err(
                "LOCO offsets have not been aligned to the master sample index".to_string(),
            );
        }
        Ok(())
    }

    /// Turn a caller-built sample-id map into the aligned resident form. A
    /// sample absent from the master index is dropped.
    #[cfg(test)]
    fn phenotype_from_data(&self, data: LocoOffsetData) -> PhenotypeOffsets {
        let n_master = self.master.len();
        let mut chromosomes = HashMap::with_capacity(data.chromosome_offsets.len());
        for (chromosome, sample_offsets) in data.chromosome_offsets {
            let mut sample_ids = Vec::with_capacity(sample_offsets.len());
            let mut offsets = Vec::with_capacity(sample_offsets.len());
            for (sample_id, offset) in sample_offsets {
                sample_ids.push(sample_id);
                offsets.push(offset);
            }
            chromosomes.insert(
                chromosome,
                OffsetRows::new(sample_ids, offsets).align(self.master.positions(), n_master),
            );
        }
        PhenotypeOffsets { chromosomes }
    }

    /// Insert one phenotype aligned to `master_sample_ids`. The first insert
    /// installs the list; later inserts must use the same one.
    #[cfg(test)]
    pub(crate) fn insert_aligned(
        &mut self,
        sample_set_id: String,
        phenotype_id: String,
        offset_data: LocoOffsetData,
        master_sample_ids: &[String],
    ) {
        if !self.master.matches(master_sample_ids) {
            assert!(
                self.offset_data.is_empty(),
                "every inserted phenotype is aligned to one master list"
            );
            self.master = Arc::new(MasterIndex::new(master_sample_ids));
        }
        let stored = self.phenotype_from_data(offset_data);
        self.offset_data
            .insert((sample_set_id, phenotype_id), stored);
    }

    /// Scatter every partition into its chromosome vector, in order, through
    /// the row map built for it against this repository's master index.
    pub(crate) fn scatter(&mut self, sample_set_id: &str, mapped: Vec<(DecodedPartition, RowMap)>) {
        let n_master = self.master.len();
        for (partition, row_to_master) in mapped {
            let chromosome = self
                .offset_data
                .entry((sample_set_id.to_string(), partition.phenotype_id))
                .or_insert_with(|| PhenotypeOffsets {
                    chromosomes: HashMap::new(),
                })
                .chromosomes
                .entry(partition.chromosome)
                .or_insert_with(|| {
                    AlignedChromosomeOffsets::from_aligned(
                        Array1::from_elem(n_master, f64::NAN),
                        Bitmap::new(),
                    )
                });
            partition
                .offsets
                .scatter_mapped(row_to_master.rows(), chromosome);
        }
    }

    fn phenotype<'a>(
        &'a self,
        sample_set_id: &str,
        phenotype_id: &str,
    ) -> Option<&'a PhenotypeOffsets> {
        self.offset_data
            .get(&(sample_set_id.to_string(), phenotype_id.to_string()))
    }

    fn chromosome<'a>(
        &'a self,
        sample_set_id: &str,
        phenotype_id: &str,
        chromosome: &str,
    ) -> Result<&'a AlignedChromosomeOffsets, String> {
        let phenotype = self.phenotype(sample_set_id, phenotype_id).ok_or_else(|| {
            format!(
                "LOCO offset ancestry-phenotype '{}'-'{}' not found",
                sample_set_id, phenotype_id
            )
        })?;
        phenotype.chromosomes.get(chromosome).ok_or_else(|| {
            format!(
                "LOCO offset chromosome '{}' not found for phenotype '{}'",
                chromosome, phenotype_id
            )
        })
    }

    /// Get LOCO offsets for a specific ancestry-phenotype and chromosome as an Array1
    ///
    /// Returns offsets aligned with the provided sample_ids vector.
    /// Missing samples get offset value of 0.0.
    #[cfg(test)]
    pub(crate) fn get_offsets_for_chromosome(
        &self,
        sample_set_id: &str,
        phenotype_id: &str,
        chromosome: &str,
        sample_ids: &[String],
    ) -> Result<Array1<f64>, String> {
        let chromosome_offsets = self.chromosome(sample_set_id, phenotype_id, chromosome)?;
        self.require_aligned()?;
        Ok(chromosome_offsets.gather_impute_missing(sample_ids, self.master.positions()))
    }

    /// Get LOCO offsets with sample filtering (correct approach for subset analysis)
    ///
    /// Returns both offsets and valid sample indices - only includes samples with real LOCO data.
    /// This prevents incorrect 0.0 imputation for subset datasets.
    #[cfg(test)]
    pub(crate) fn get_offsets_for_chromosome_filtered(
        &self,
        sample_set_id: &str,
        phenotype_id: &str,
        chromosome: &str,
        sample_ids: &[String],
    ) -> Result<(Array1<f64>, Vec<usize>), String> {
        let chromosome_offsets = self.chromosome(sample_set_id, phenotype_id, chromosome)?;
        self.require_aligned()?;
        let (offsets, indices) = chromosome_offsets.gather(sample_ids, self.master.positions());
        if offsets.is_empty() {
            return Err(format!(
                "No samples have LOCO offsets for phenotype '{}' chromosome '{}'",
                phenotype_id, chromosome
            ));
        }
        Ok((offsets, indices))
    }

    /// Insert pre-built offset data for a `(sample_set_id, phenotype_id)` pair
    /// without going through parquet I/O. Test-only, used by sibling-module
    /// unit tests that need to exercise the consumer side of the repository.
    #[cfg(test)]
    pub(crate) fn insert_for_test(
        &mut self,
        sample_set_id: String,
        phenotype_id: String,
        data: LocoOffsetData,
        master_sample_ids: &[String],
    ) {
        self.insert_aligned(sample_set_id, phenotype_id, data, master_sample_ids);
    }

    /// Each of `sample_set_id`'s phenotypes with offsets on `chromosome`, as
    /// the rows of a file in master order: one per sample with an offset.
    #[cfg(test)]
    pub(crate) fn rows_on(
        &self,
        sample_set_id: &str,
        chromosome: &str,
    ) -> Vec<(String, OffsetRows)> {
        let mut ids = vec![String::new(); self.master.len()];
        for (id, &index) in self.master.positions() {
            ids[index] = id.clone();
        }
        self.offset_data
            .iter()
            .filter(|((set, _), _)| set == sample_set_id)
            .filter_map(|((_, phenotype_id), phenotype)| {
                let offsets = phenotype.chromosomes.get(chromosome)?;
                let (sample_ids, values) = offsets
                    .has_offset()
                    .iter()
                    .map(|index| {
                        (
                            ids[index as usize].clone(),
                            offsets.values()[index as usize],
                        )
                    })
                    .unzip();
                Some((phenotype_id.clone(), OffsetRows::new(sample_ids, values)))
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn sample_set_ids(&self) -> Vec<&str> {
        let mut ids: Vec<&str> = self
            .offset_data
            .keys()
            .map(|(set, _)| set.as_str())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// Chromosomes any phenotype of `sample_set_id` has offsets on.
    #[cfg(test)]
    pub(crate) fn chromosomes_of(&self, sample_set_id: &str) -> Vec<&str> {
        let mut chromosomes: Vec<&str> = self
            .offset_data
            .iter()
            .filter(|((set, _), _)| set == sample_set_id)
            .flat_map(|(_, phenotype)| phenotype.chromosomes.keys().map(String::as_str))
            .collect();
        chromosomes.sort_unstable();
        chromosomes.dedup();
        chromosomes
    }

    /// Copy `sample_set_id`'s vectors of `phenotypes` on `chromosome` from
    /// `other`, which shares this repository's master index.
    #[cfg(test)]
    pub(crate) fn copy_chromosome_from(
        &mut self,
        other: &Self,
        sample_set_id: &str,
        chromosome: &str,
        phenotypes: &std::collections::HashSet<&str>,
    ) {
        assert_eq!(self.master.token(), other.master.token());
        for ((set, phenotype_id), phenotype) in &other.offset_data {
            let Some(offsets) = phenotype.chromosomes.get(chromosome) else {
                continue;
            };
            if set != sample_set_id || !phenotypes.contains(phenotype_id.as_str()) {
                continue;
            }
            self.offset_data
                .entry((set.clone(), phenotype_id.clone()))
                .or_insert_with(|| PhenotypeOffsets {
                    chromosomes: HashMap::new(),
                })
                .chromosomes
                .insert(chromosome.to_string(), offsets.clone());
        }
    }

    /// Chromosomes of one pair, in natural order.
    #[cfg(test)]
    pub(crate) fn get_available_chromosomes(
        &self,
        sample_set_id: &str,
        phenotype_id: &str,
    ) -> Option<Vec<String>> {
        self.phenotype(sample_set_id, phenotype_id).map(|data| {
            let mut chromosomes: Vec<String> = data.chromosomes.keys().cloned().collect();
            chromosomes.sort_by(|a, b| {
                empiroar_core::chromosome::sort_key(a).cmp(&empiroar_core::chromosome::sort_key(b))
            });
            chromosomes
        })
    }

    /// One `(sample set, phenotype, chromosome)` in master order: the offsets
    /// (`NaN` where a sample has none) and the master indices that have one.
    ///
    /// `master` is the token of the index the caller checked its sample list
    /// against once; comparing it hashes no sample id. The QT and BT paths
    /// intersect `has_offset` with their cohort bitmaps.
    pub(crate) fn dense_offsets<'a>(
        &'a self,
        sample_set_id: &str,
        phenotype_id: &str,
        chromosome: &str,
        master: MasterToken,
    ) -> Result<(&'a Array1<f64>, &'a Bitmap), String> {
        let chromosome_offsets = self.chromosome(sample_set_id, phenotype_id, chromosome)?;
        if chromosome_offsets.is_empty() {
            return Err(format!(
                "No samples have LOCO offsets for phenotype '{}' chromosome '{}'",
                phenotype_id, chromosome
            ));
        }
        if master != self.master.token() {
            return Err(
                "LOCO offsets are aligned to a different master sample index than requested"
                    .to_string(),
            );
        }
        Ok((chromosome_offsets.values(), chromosome_offsets.has_offset()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entities::LocoSkipCause;
    use crate::loco_offset_repo::source::LocoSource;
    use crate::loco_offset_repo::{LocoCoverage, LocoOffsetData};
    use std::collections::HashMap;

    #[test]
    fn repeated_dense_offsets_calls_hash_no_master_id() {
        let master: Vec<String> = (0..64).map(|i| format!("s{i}")).collect();
        let offsets: Vec<(&str, f64)> = master.iter().map(|id| (id.as_str(), 0.5)).collect();
        let repo = build_repo_with_pair("pop1", "pheno1", &["chr1"], &offsets);
        let token = repo.master().token();
        let before = repo.master().id_lookups();
        for _ in 0..10 {
            repo.dense_offsets("pop1", "pheno1", "chr1", token).unwrap();
        }
        assert_eq!(repo.master().id_lookups() - before, 0);
    }

    fn build_repo_with_pair(
        sample_set_id: &str,
        phenotype_id: &str,
        chromosomes: &[&str],
        sample_offsets: &[(&str, f64)],
    ) -> LocoOffsetRepository {
        let master: Vec<&str> = sample_offsets.iter().map(|(id, _)| *id).collect();
        build_repo_over(
            sample_set_id,
            phenotype_id,
            chromosomes,
            sample_offsets,
            &master,
        )
    }

    /// [`build_repo_with_pair`] aligned to `master`, which may name samples
    /// that have no offset.
    fn build_repo_over(
        sample_set_id: &str,
        phenotype_id: &str,
        chromosomes: &[&str],
        sample_offsets: &[(&str, f64)],
        master: &[&str],
    ) -> LocoOffsetRepository {
        let mut repo = LocoOffsetRepository::new();
        let mut offset_data = LocoOffsetData {
            chromosome_offsets: HashMap::new(),
            sample_ids: sample_offsets.iter().map(|(s, _)| s.to_string()).collect(),
        };
        for chr in chromosomes {
            let mut chr_map = HashMap::new();
            for (sid, value) in sample_offsets {
                chr_map.insert((*sid).to_string(), *value);
            }
            offset_data
                .chromosome_offsets
                .insert((*chr).to_string(), chr_map);
        }
        let master: Vec<String> = master.iter().map(|id| id.to_string()).collect();
        repo.insert_aligned(
            sample_set_id.to_string(),
            phenotype_id.to_string(),
            offset_data,
            &master,
        );
        repo
    }

    /// The coverage a resident source over `repo` counts for `samples`, which
    /// are master ids.
    fn classify(
        repo: &LocoOffsetRepository,
        sample_set_id: &str,
        phenotype_id: &str,
        required_chromosomes: &[String],
        samples: &[String],
        min_samples: usize,
    ) -> LocoCoverage {
        let positions = repo.master().positions();
        let ancestry: Bitmap = samples
            .iter()
            .filter_map(|id| positions.get(id).map(|&index| index as u32))
            .collect();
        LocoSource::resident(repo.clone())
            .coverage(sample_set_id, &ancestry)
            .expect("resident offsets read")
            .classify(phenotype_id, required_chromosomes, min_samples)
    }

    #[test]
    fn test_classify_coverage_set_with_nothing_listed_is_search_path_empty() {
        let repo = LocoOffsetRepository::new();
        let samples = vec!["s1".to_string(); 10];
        let result = classify(&repo, "pop1", "pheno_x", &["chr1".to_string()], &samples, 1);
        match result {
            LocoCoverage::Missing { cause, reason } => {
                assert_eq!(cause, LocoSkipCause::SearchPathEmpty);
                assert!(reason.contains("'pop1' has no LOCO root"), "{reason}");
            }
            other => panic!("expected Missing for an empty set, got {:?}", other),
        }
    }

    /// chr1 is sparse and chr2 and chr3 are absent: the pair is a missing
    /// offset naming both, not a sparse partition.
    #[test]
    fn test_an_absent_chromosome_outranks_a_sparse_one() {
        let repo = build_repo_over("pop1", "pheno1", &["chr1"], &[("s1", 0.5)], &["s1", "s2"]);
        let samples = vec!["s1".to_string(), "s2".to_string()];
        let required = ["chr1", "chr2", "chr3"].map(String::from);
        assert_eq!(
            classify(&repo, "pop1", "pheno1", &required, &samples, 2),
            LocoCoverage::Missing {
                cause: LocoSkipCause::PartitionAbsent,
                reason: "chromosomes 'chr2', 'chr3' absent from LOCO offsets".to_string(),
            }
        );
    }

    /// The cause order is absent > no sample overlap > sparse, whatever the
    /// chromosome order: chr1 holds only `other`; chr2 holds `s1` alone.
    #[test]
    fn test_classify_coverage_ranks_absent_over_no_overlap_over_sparse() {
        let mut repo = LocoOffsetRepository::new();
        let master: Vec<String> = ["s1", "s2", "other"].map(String::from).to_vec();
        let chromosome_offsets = HashMap::from([
            (
                "chr1".to_string(),
                HashMap::from([("other".to_string(), 0.5)]),
            ),
            ("chr2".to_string(), HashMap::from([("s1".to_string(), 0.5)])),
        ]);
        repo.insert_aligned(
            "pop1".to_string(),
            "pheno1".to_string(),
            LocoOffsetData {
                chromosome_offsets,
                sample_ids: master.clone(),
            },
            &master,
        );
        let samples = vec!["s1".to_string(), "s2".to_string()];
        let cause = |required: &[&str], samples: &[String]| {
            let required: Vec<String> = required.iter().map(|c| c.to_string()).collect();
            match classify(&repo, "pop1", "pheno1", &required, samples, 2) {
                LocoCoverage::Missing { cause, .. } => Some(cause),
                LocoCoverage::Sufficient => None,
            }
        };
        assert_eq!(
            cause(&["chr1", "chr3"], &samples),
            Some(LocoSkipCause::PartitionAbsent)
        );
        assert_eq!(
            cause(&["chr2", "chr1"], &samples),
            Some(LocoSkipCause::NoSampleOverlap)
        );
        assert_eq!(
            cause(&["chr2"], &samples),
            Some(LocoSkipCause::BelowMinSamples)
        );
        assert_eq!(
            cause(&["chr1"], &[]),
            Some(LocoSkipCause::BelowMinSamples),
            "an empty ancestry overlaps nothing and is not no_sample_overlap"
        );
    }

    /// A refusal groups pairs by reason, so a missing-offset reason must not
    /// name the phenotype.
    #[test]
    fn test_phenotypes_missing_one_chromosome_share_a_reason() {
        let samples = vec!["s1".to_string()];
        let mut repo = LocoOffsetRepository::new();
        for phenotype in ["pheno1", "pheno2"] {
            let chromosome_offsets =
                HashMap::from([("chr1".to_string(), HashMap::from([("s1".to_string(), 0.5)]))]);
            repo.insert_aligned(
                "pop1".to_string(),
                phenotype.to_string(),
                LocoOffsetData {
                    chromosome_offsets,
                    sample_ids: samples.clone(),
                },
                &samples,
            );
        }
        let required = ["chr1".to_string(), "chr2".to_string()];
        let reasons: Vec<LocoCoverage> = ["pheno1", "pheno2"]
            .map(|phenotype| classify(&repo, "pop1", phenotype, &required, &samples, 1))
            .to_vec();
        assert_eq!(reasons[0], reasons[1]);
        assert!(matches!(
            &reasons[0],
            LocoCoverage::Missing {
                cause: LocoSkipCause::PartitionAbsent,
                ..
            }
        ));
    }

    #[test]
    fn test_classify_coverage_absent_phenotype_is_partition_absent() {
        let repo = build_repo_with_pair("pop1", "pheno1", &["chr1"], &[("s1", 0.5)]);
        let samples = vec!["s1".to_string()];
        let result = classify(&repo, "pop1", "pheno_x", &["chr1".to_string()], &samples, 1);
        match result {
            LocoCoverage::Missing { cause, reason } => {
                assert_eq!(cause, LocoSkipCause::PartitionAbsent);
                assert_eq!(reason, "no LOCO offset partition for this phenotype");
            }
            other => panic!("expected Missing for absent phenotype, got {:?}", other),
        }
    }

    #[test]
    fn test_classify_coverage_chromosome_missing() {
        let repo = build_repo_with_pair("pop1", "pheno1", &["chr1"], &[("s1", 0.5), ("s2", -0.3)]);
        let samples = vec!["s1".to_string(), "s2".to_string()];
        let result = classify(
            &repo,
            "pop1",
            "pheno1",
            &["chr1".to_string(), "chr2".to_string()],
            &samples,
            1,
        );
        match result {
            LocoCoverage::Missing { cause, reason } => {
                assert_eq!(cause, LocoSkipCause::PartitionAbsent);
                assert!(reason.contains("chr2"));
                assert!(reason.contains("absent"));
            }
            other => panic!("expected Missing for absent chromosome, got {:?}", other),
        }
    }

    #[test]
    fn test_classify_coverage_zero_usable_samples_is_no_sample_overlap() {
        let repo = build_repo_over(
            "pop1",
            "pheno1",
            &["chr1"],
            &[("loaded_a", 0.5), ("loaded_b", -0.3)],
            &["loaded_a", "loaded_b", "unrelated_x", "unrelated_y"],
        );
        let samples = vec!["unrelated_x".to_string(), "unrelated_y".to_string()];
        let result = classify(&repo, "pop1", "pheno1", &["chr1".to_string()], &samples, 1);
        match result {
            LocoCoverage::Missing { cause, reason } => {
                assert_eq!(cause, LocoSkipCause::NoSampleOverlap);
                assert!(
                    reason.contains("none of the 2 ancestry samples"),
                    "{reason}"
                );
                assert!(reason.contains("'chr1'"), "{reason}");
            }
            other => panic!(
                "expected Missing when no ancestry samples have offsets, got {:?}",
                other
            ),
        }
    }

    /// The set's samples are in the partition, but no offset is finite:
    /// sparse, not keyed on other ids.
    #[test]
    fn test_classify_coverage_all_non_finite_offsets_are_below_min_samples() {
        let repo = build_repo_with_pair(
            "pop1",
            "pheno1",
            &["chr1"],
            &[("s1", f64::NAN), ("s2", f64::NAN)],
        );
        let samples = vec!["s1".to_string(), "s2".to_string()];
        let result = classify(&repo, "pop1", "pheno1", &["chr1".to_string()], &samples, 1);
        assert!(
            matches!(
                result,
                LocoCoverage::Missing {
                    cause: LocoSkipCause::BelowMinSamples,
                    ..
                }
            ),
            "{result:?}"
        );
    }

    #[test]
    fn test_classify_coverage_below_min_samples() {
        let repo = build_repo_over(
            "pop1",
            "pheno1",
            &["chr1"],
            &[("s1", 0.5), ("s2", -0.3)],
            &["s1", "s2", "s3"],
        );
        let samples = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
        let result = classify(&repo, "pop1", "pheno1", &["chr1".to_string()], &samples, 5);
        match result {
            LocoCoverage::Missing { cause, reason } => {
                assert_eq!(cause, LocoSkipCause::BelowMinSamples);
                assert!(reason.contains("2/3"));
                assert!(reason.contains("min required: 5"));
            }
            other => panic!("expected Missing when below min_samples, got {:?}", other),
        }
    }

    #[test]
    fn test_classify_coverage_sufficient() {
        let repo = build_repo_with_pair(
            "pop1",
            "pheno1",
            &["chr1", "chr2"],
            &[("s1", 0.5), ("s2", -0.3), ("s3", 1.2)],
        );
        let samples = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
        let result = classify(
            &repo,
            "pop1",
            "pheno1",
            &["chr1".to_string(), "chr2".to_string()],
            &samples,
            2,
        );
        assert_eq!(result, LocoCoverage::Sufficient);
    }

    #[test]
    fn test_classify_coverage_skips_non_finite_offsets() {
        let repo = build_repo_with_pair(
            "pop1",
            "pheno1",
            &["chr1"],
            &[("s1", f64::NAN), ("s2", 0.4)],
        );
        let samples = vec!["s1".to_string(), "s2".to_string()];
        let result = classify(&repo, "pop1", "pheno1", &["chr1".to_string()], &samples, 2);
        match result {
            LocoCoverage::Missing { cause, reason } => {
                assert_eq!(cause, LocoSkipCause::BelowMinSamples);
                assert!(reason.contains("1/2"));
            }
            other => panic!(
                "expected Missing when only some offsets are finite, got {:?}",
                other
            ),
        }
    }

    #[test]
    fn test_classify_coverage_empty_required_chromosomes_is_sufficient() {
        // Vacuous truth: no chromosomes asked for means no chromosome can fail
        // the per-chrom checks. Locks in the documented degenerate behavior so
        // a future caller passing `&[]` knows what to expect.
        let repo = build_repo_with_pair("pop1", "pheno1", &["chr1"], &[("s1", 0.5)]);
        let samples = vec!["s1".to_string()];
        assert_eq!(
            classify(&repo, "pop1", "pheno1", &[], &samples, 1),
            LocoCoverage::Sufficient
        );
    }

    #[test]
    fn test_classify_coverage_empty_ancestry_samples_is_missing() {
        let repo = build_repo_with_pair("pop1", "pheno1", &["chr1"], &[("s1", 0.5), ("s2", 0.4)]);
        let result = classify(&repo, "pop1", "pheno1", &["chr1".to_string()], &[], 1);
        match result {
            LocoCoverage::Missing { cause, reason } => {
                assert_eq!(cause, LocoSkipCause::BelowMinSamples);
                assert!(reason.contains("0/0"));
                assert!(reason.contains("chr1"));
            }
            other => panic!(
                "expected Missing when ancestry has no samples, got {:?}",
                other
            ),
        }
    }

    #[test]
    fn test_classify_coverage_min_samples_zero_is_sufficient_with_no_overlap() {
        // `min_samples == 0` means "any coverage at all is fine" -- a usable
        // contract for callers that only care that the pair and chromosomes
        // exist. The unsigned `usable < 0` comparison must never trigger.
        let repo = build_repo_with_pair(
            "pop1",
            "pheno1",
            &["chr1"],
            &[("loaded_a", 0.5), ("loaded_b", 0.4)],
        );
        let samples = vec!["unrelated_x".to_string(), "unrelated_y".to_string()];
        assert_eq!(
            classify(&repo, "pop1", "pheno1", &["chr1".to_string()], &samples, 0),
            LocoCoverage::Sufficient
        );
    }

    #[test]
    fn test_classify_coverage_per_chromosome_locality_names_failing_chrom() {
        // chr1 has full coverage; chr2 has only 3 samples while we require 5.
        // The reason must name chr2 specifically (not chr1) and report 3/N --
        // protects against a regression that would short-circuit on the wrong
        // chromosome or bury the failing one in a generic message.
        let mut repo = LocoOffsetRepository::new();
        let mut chr1_offsets = HashMap::new();
        let mut chr2_offsets = HashMap::new();
        let mut sample_ids: Vec<String> = Vec::new();
        for i in 0..10 {
            let sid = format!("s{}", i);
            chr1_offsets.insert(sid.clone(), 0.1 * i as f64);
            if i < 3 {
                chr2_offsets.insert(sid.clone(), 0.2 * i as f64);
            }
            sample_ids.push(sid);
        }
        let mut chromosome_offsets = HashMap::new();
        chromosome_offsets.insert("chr1".to_string(), chr1_offsets);
        chromosome_offsets.insert("chr2".to_string(), chr2_offsets);
        repo.insert_aligned(
            "pop1".to_string(),
            "pheno1".to_string(),
            LocoOffsetData {
                chromosome_offsets,
                sample_ids: sample_ids.clone(),
            },
            &sample_ids,
        );

        let result = classify(
            &repo,
            "pop1",
            "pheno1",
            &["chr1".to_string(), "chr2".to_string()],
            &sample_ids,
            5,
        );
        match result {
            LocoCoverage::Missing { cause, reason } => {
                assert_eq!(cause, LocoSkipCause::BelowMinSamples);
                assert!(
                    reason.contains("chr2"),
                    "reason must name the failing chromosome chr2, got: {}",
                    reason
                );
                assert!(
                    reason.contains("3/"),
                    "reason must report the actual usable count 3/N, got: {}",
                    reason
                );
                assert!(
                    !reason.contains("chr1"),
                    "reason must not blame chr1 (which is fully covered), got: {}",
                    reason
                );
            }
            other => panic!(
                "expected Missing for partial chr2 coverage, got {:?}",
                other
            ),
        }
    }

    #[test]
    fn test_get_offsets_with_missing_samples() {
        let mut repo = LocoOffsetRepository::new();

        // Create test data
        let mut offset_data = LocoOffsetData {
            chromosome_offsets: HashMap::new(),
            sample_ids: vec!["sample1".to_string(), "sample2".to_string()],
        };

        let mut chr1_offsets = HashMap::new();
        chr1_offsets.insert("sample1".to_string(), 1.5);
        chr1_offsets.insert("sample2".to_string(), -0.8);
        offset_data
            .chromosome_offsets
            .insert("chr1".to_string(), chr1_offsets);

        let master = offset_data.sample_ids.clone();
        repo.insert_aligned(
            "test_ancestry".to_string(),
            "test".to_string(),
            offset_data,
            &master,
        );

        // Test with some missing samples
        let sample_ids = vec![
            "sample1".to_string(),
            "missing_sample".to_string(),
            "sample2".to_string(),
        ];
        let offsets = repo
            .get_offsets_for_chromosome("test_ancestry", "test", "chr1", &sample_ids)
            .unwrap();

        assert_eq!(offsets.len(), 3);
        assert_eq!(offsets[0], 1.5); // sample1
        assert_eq!(offsets[1], 0.0); // missing_sample -> 0.0
        assert_eq!(offsets[2], -0.8); // sample2
    }

    #[test]
    fn test_chromosome_sorting() {
        let mut repo = LocoOffsetRepository::new();

        // Create test data with chromosomes in random order
        let mut offset_data = LocoOffsetData {
            chromosome_offsets: HashMap::new(),
            sample_ids: vec!["sample1".to_string()],
        };

        // Add chromosomes in non-sorted order
        for chr in &["chr22", "chr2", "chr1", "chr10", "chrX", "chr3", "chrY"] {
            let mut chr_offsets = HashMap::new();
            chr_offsets.insert("sample1".to_string(), 1.0);
            offset_data
                .chromosome_offsets
                .insert(chr.to_string(), chr_offsets);
        }

        let master = offset_data.sample_ids.clone();
        repo.insert_aligned(
            "test_ancestry".to_string(),
            "test".to_string(),
            offset_data,
            &master,
        );

        // Get chromosomes - should be sorted naturally
        let chromosomes = repo
            .get_available_chromosomes("test_ancestry", "test")
            .unwrap();

        // Verify natural sorting: chr1, chr2, chr3, chr10, chr22, chrX, chrY
        assert_eq!(
            chromosomes,
            vec!["chr1", "chr2", "chr3", "chr10", "chr22", "chrX", "chrY"]
        );
    }
}
