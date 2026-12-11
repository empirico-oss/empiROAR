//! Global sample intersection computation.
//!
//! Computes the three-way intersection (genotype ∩ phenotype ∩ covariate) using
//! roaring bitmaps, then derives per-phenotype and per-sample-set counts for
//! metadata reporting.
//!
//! The core types ([`PhenotypeNonNullInfo`], [`SampleIntersectionBuilder`],
//! [`SampleIntersectionResult`]) are independent of I/O — they operate on
//! bitmaps and primitives.  The builder also provides a convenience method
//! [`SampleIntersectionBuilder::populate_from_phenotype_repo`] to load
//! phenotype bitmaps from a [`PhenotypeRepository`], keeping that bridging
//! logic testable and out of main.
//!
//! [`PhenotypeAvailability::stream`] is the bounded-memory alternative: it
//! loads a chunk of phenotypes at a time, folds each into the non-null union
//! and the counts its sample sets report, and keeps no per-phenotype mask.

use croaring::Bitmap;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::num::NonZeroUsize;

use crate::phenotype_repo::{
    load_phenotypes, PhenotypeLoadResult, PhenotypeRepository, PhenotypeType,
};

/// Per-phenotype sample counts (non-null, and optionally case/control for BT).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenotypeSampleCounts {
    pub phenotype_id: String,
    pub non_null_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_cases: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_controls: Option<usize>,
}

impl PhenotypeSampleCounts {
    pub fn from_binary_bitmaps(
        phenotype_id: &str,
        non_null: &Bitmap,
        cases_bitmap: &Bitmap,
    ) -> Self {
        let non_null_count = non_null.cardinality() as usize;
        let cases = (non_null & cases_bitmap).cardinality() as usize;
        Self {
            phenotype_id: phenotype_id.to_string(),
            non_null_count,
            n_cases: Some(cases),
            n_controls: Some(non_null_count.saturating_sub(cases)),
        }
    }

    pub fn from_non_null_bitmap(phenotype_id: &str, non_null: &Bitmap) -> Self {
        Self {
            phenotype_id: phenotype_id.to_string(),
            non_null_count: non_null.cardinality() as usize,
            n_cases: None,
            n_controls: None,
        }
    }

    /// Whether the phenotype was loaded as binary: only binary columns carry
    /// case and control counts.
    pub fn is_binary(&self) -> bool {
        self.n_cases.is_some()
    }
}

/// Scalar input counts from genotype and covariate sources.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InputSampleCounts {
    pub genotype: usize,
    pub covariate: usize,
}

/// Global sample intersection summary.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GlobalSampleIntersection {
    pub before_intersection: InputSampleCounts,
    pub per_phenotype: Vec<PhenotypeSampleCounts>,
    pub intersected_count: usize,
}

/// Per-phenotype bitmap state used during intersection computation.
///
/// Constructed once from phenotype data, then owned by the intersection pipeline.
/// Use the factory methods rather than constructing directly.
#[derive(Debug, Clone)]
pub struct PhenotypeNonNullInfo {
    phenotype_id: String,
    non_null_bitmap: Bitmap,
    cases_bitmap: Option<Bitmap>,
}

impl PhenotypeNonNullInfo {
    /// Build from a binary trait's missing and cases bitmaps.
    ///
    /// `genotype_count` is the total number of genotype samples (universe size).
    /// `missing` marks indices with null phenotype values.
    /// `cases` marks indices that are cases (may overlap with missing).
    pub fn from_binary(
        phenotype_id: &str,
        genotype_count: usize,
        missing: &Bitmap,
        cases: &Bitmap,
    ) -> Self {
        let all_samples = Bitmap::from_range(0..genotype_count as u32);
        let non_null = all_samples.andnot(missing);
        Self {
            phenotype_id: phenotype_id.to_string(),
            non_null_bitmap: non_null,
            cases_bitmap: Some(cases.clone()),
        }
    }

    /// Build from a quantitative trait's boolean missing mask.
    ///
    /// `missing_mask[i] == true` means sample i is missing.
    pub fn from_quantitative(phenotype_id: &str, missing_mask: &[bool]) -> Self {
        let mut non_null = Bitmap::new();
        for (idx, &is_missing) in missing_mask.iter().enumerate() {
            if !is_missing {
                non_null.add(idx as u32);
            }
        }
        Self {
            phenotype_id: phenotype_id.to_string(),
            non_null_bitmap: non_null,
            cases_bitmap: None,
        }
    }

    /// Compute [`PhenotypeSampleCounts`] for a given sample universe bitmap.
    ///
    /// The universe is intersected with this phenotype's non-null bitmap before
    /// counting, so counts are always bounded by the universe size.
    fn counts_within(&self, universe: &Bitmap) -> PhenotypeSampleCounts {
        let scoped_non_null = universe & &self.non_null_bitmap;
        match &self.cases_bitmap {
            Some(cases_bmp) => PhenotypeSampleCounts::from_binary_bitmaps(
                &self.phenotype_id,
                &scoped_non_null,
                cases_bmp,
            ),
            None => {
                PhenotypeSampleCounts::from_non_null_bitmap(&self.phenotype_id, &scoped_non_null)
            }
        }
    }

    /// Compute global (pre-intersection) counts across all genotype samples.
    fn global_counts(&self) -> PhenotypeSampleCounts {
        match &self.cases_bitmap {
            Some(cases_bmp) => PhenotypeSampleCounts::from_binary_bitmaps(
                &self.phenotype_id,
                &self.non_null_bitmap,
                cases_bmp,
            ),
            None => PhenotypeSampleCounts::from_non_null_bitmap(
                &self.phenotype_id,
                &self.non_null_bitmap,
            ),
        }
    }
}

/// Accumulates phenotype and covariate data, then builds a [`SampleIntersectionResult`].
///
/// Usage:
/// 1. Create with `new(genotype_count)`.
/// 2. Call `add_phenotype` for each phenotype.
/// 3. Call `set_covariate_bitmap` or `set_covariate_ids` (optional; defaults to all).
///    A caller that drops incomplete-covariate samples passes the complete
///    samples as the bitmap and the raw covariate row count as the count.
/// 4. Call `build()` to produce the result.
pub struct SampleIntersectionBuilder {
    genotype_count: usize,
    phenotype_infos: Vec<PhenotypeNonNullInfo>,
    covariate_bitmap: Option<Bitmap>,
    covariate_count: Option<usize>,
}

impl SampleIntersectionBuilder {
    pub fn new(genotype_count: usize) -> Self {
        Self {
            genotype_count,
            phenotype_infos: Vec::new(),
            covariate_bitmap: None,
            covariate_count: None,
        }
    }

    /// Register a phenotype for intersection computation.
    pub fn add_phenotype(&mut self, info: PhenotypeNonNullInfo) {
        self.phenotype_infos.push(info);
    }

    /// Master-index samples with a non-null value for at least one
    /// registered phenotype: the analysis cohort before sample-set scoping
    /// and covariate completeness.
    pub fn phenotype_available_bitmap(&self) -> Bitmap {
        let mut any_non_null = Bitmap::new();
        for info in &self.phenotype_infos {
            any_non_null |= &info.non_null_bitmap;
        }
        any_non_null
    }

    /// Set the covariate bitmap directly.
    ///
    /// `covariate_count` is the number of samples with covariate data
    /// (independent of genotype indexing -- this is the raw count reported in
    /// `InputSampleCounts`).
    pub fn set_covariate_bitmap(&mut self, bitmap: Bitmap, covariate_count: usize) {
        self.covariate_bitmap = Some(bitmap);
        self.covariate_count = Some(covariate_count);
    }

    /// Build a covariate bitmap from sample ID overlap.
    ///
    /// For each genotype sample index, sets the bit if that sample's ID appears
    /// in `covariate_ids`.
    pub fn set_covariate_ids(&mut self, covariate_ids: &[String], genotype_sample_ids: &[String]) {
        let cov_set: HashSet<&str> = covariate_ids.iter().map(|s| s.as_str()).collect();
        let mut bitmap = Bitmap::new();
        for (idx, sid) in genotype_sample_ids.iter().enumerate() {
            if cov_set.contains(sid.as_str()) {
                bitmap.add(idx as u32);
            }
        }
        self.covariate_count = Some(covariate_ids.len());
        self.covariate_bitmap = Some(bitmap);
    }

    /// Populate the builder from a [`PhenotypeRepository`].
    ///
    /// Loads `target_phenotypes` under [`load_phenotypes`]'s trait-type rule
    /// and registers each loaded phenotype with the builder. `Detect` is the
    /// "unresolved" sentinel and auto-detects, as `None` does.
    pub fn populate_from_phenotype_repo(
        &mut self,
        repo: &dyn PhenotypeRepository,
        target_phenotypes: &[String],
        explicit_trait_type: Option<PhenotypeType>,
    ) -> Result<PhenotypeLoadResult, Box<dyn Error>> {
        let load_result = load_phenotypes(repo, target_phenotypes, explicit_trait_type.as_ref())?;

        for pheno in &load_result.binary_phenotypes {
            self.add_phenotype(PhenotypeNonNullInfo::from_binary(
                &pheno.id,
                self.genotype_count,
                &pheno.missing,
                &pheno.cases,
            ));
        }

        for (pheno_id, (_values, missing_mask)) in &load_result.quantitative_phenotypes {
            self.add_phenotype(PhenotypeNonNullInfo::from_quantitative(
                pheno_id,
                missing_mask,
            ));
        }

        Ok(load_result)
    }

    /// Consume the builder and produce the intersection result.
    ///
    /// If no covariate bitmap was set, all genotype samples are assumed to have
    /// covariate data (equivalent to `NullCovariateRepository`).
    pub fn build(self) -> SampleIntersectionResult {
        let phenotype_available = self.phenotype_available_bitmap();
        let covariate_bitmap = self
            .covariate_bitmap
            .unwrap_or_else(|| Bitmap::from_range(0..self.genotype_count as u32));
        let covariate_count = self.covariate_count.unwrap_or(self.genotype_count);

        // Global intersection: genotype ∩ union(phenotype non-nulls) ∩ covariate
        let intersected_bitmap = &phenotype_available & &covariate_bitmap;
        let intersected_count = intersected_bitmap.cardinality() as usize;

        // Global per-phenotype counts (before intersection, across all genotype samples)
        let per_phenotype: Vec<PhenotypeSampleCounts> = self
            .phenotype_infos
            .iter()
            .map(|info| info.global_counts())
            .collect();

        let global_sample_intersection = GlobalSampleIntersection {
            before_intersection: InputSampleCounts {
                genotype: self.genotype_count,
                covariate: covariate_count,
            },
            per_phenotype,
            intersected_count,
        };

        SampleIntersectionResult {
            intersected_bitmap,
            phenotype_counts: PhenotypeCounts::Masks(self.phenotype_infos),
            global_sample_intersection,
        }
    }
}

/// Upper bound on the bytes one availability chunk loads at once.
const AVAILABILITY_CHUNK_BYTES: usize = 256 << 20;

/// Phenotypes per availability load, given one phenotype's load bytes and
/// what a load holds beside its phenotypes.
///
/// The overhead counts against the budget but never takes more than half of
/// it: past that, smaller chunks repeat the overhead without lowering the
/// peak it sets.
fn availability_chunk(load_bytes_per_phenotype: usize, overhead: usize) -> NonZeroUsize {
    let for_values = AVAILABILITY_CHUNK_BYTES
        .saturating_sub(overhead)
        .max(AVAILABILITY_CHUNK_BYTES / 2);
    NonZeroUsize::new(for_values / load_bytes_per_phenotype.max(1)).unwrap_or(NonZeroUsize::MIN)
}

/// A sample set and the samples its phenotype counts are taken over.
pub struct CountScope {
    members: Bitmap,
    eligible: Bitmap,
}

impl CountScope {
    /// Count over `members`, restricted to `restriction` when one is given.
    pub fn within(members: Bitmap, restriction: Option<&Bitmap>) -> Self {
        let eligible = match restriction {
            Some(restriction) => &members & restriction,
            None => members.clone(),
        };
        Self { members, eligible }
    }
}

/// One count scope's per-phenotype counts, keyed by the scope's members.
struct ScopedCounts {
    members: Bitmap,
    counts: Vec<PhenotypeSampleCounts>,
}

/// Request-wide phenotype availability: the non-null union over every
/// requested phenotype, each phenotype's counts over all samples, and each
/// count scope's per-phenotype counts. Holds no phenotype values and no
/// per-phenotype mask.
pub struct PhenotypeAvailability {
    genotype_count: usize,
    union: Bitmap,
    global: Vec<PhenotypeSampleCounts>,
    scopes: Vec<(Bitmap, ScopedCounts)>,
}

impl PhenotypeAvailability {
    /// Upper bound on the bytes one chunk load of [`Self::stream`] holds
    /// over `phenotype_count` phenotypes: the chunk's phenotypes and what a
    /// load holds beside them.
    pub fn chunk_load_bytes(
        repo: &dyn PhenotypeRepository,
        phenotype_count: usize,
    ) -> Result<usize, Box<dyn Error>> {
        let per_phenotype = repo.load_bytes_per_phenotype()?;
        let overhead = repo.load_overhead_bytes()?;
        let chunk = availability_chunk(per_phenotype, overhead)
            .get()
            .min(phenotype_count);
        Ok(chunk.saturating_mul(per_phenotype).saturating_add(overhead))
    }

    /// Loads [`Self::stream`] makes over `phenotype_count` phenotypes.
    pub fn chunk_loads(
        repo: &dyn PhenotypeRepository,
        phenotype_count: usize,
    ) -> Result<usize, Box<dyn Error>> {
        let chunk = availability_chunk(
            repo.load_bytes_per_phenotype()?,
            repo.load_overhead_bytes()?,
        );
        Ok(phenotype_count.div_ceil(chunk.get()))
    }

    /// Stream `phenotype_ids` through [`load_phenotypes`] a byte-bounded
    /// chunk at a time, sized by
    /// [`PhenotypeRepository::load_bytes_per_phenotype`]. Each loaded
    /// phenotype is folded into the union and the counts, then dropped with
    /// its chunk before the next load.
    pub fn stream(
        repo: &dyn PhenotypeRepository,
        phenotype_ids: &[String],
        explicit_trait_type: Option<&PhenotypeType>,
        genotype_count: usize,
        scopes: Vec<CountScope>,
    ) -> Result<Self, Box<dyn Error>> {
        Self::stream_in_chunks(
            repo,
            phenotype_ids,
            explicit_trait_type,
            genotype_count,
            scopes,
            availability_chunk(
                repo.load_bytes_per_phenotype()?,
                repo.load_overhead_bytes()?,
            ),
        )
    }

    fn stream_in_chunks(
        repo: &dyn PhenotypeRepository,
        phenotype_ids: &[String],
        explicit_trait_type: Option<&PhenotypeType>,
        genotype_count: usize,
        scopes: Vec<CountScope>,
        chunk: NonZeroUsize,
    ) -> Result<Self, Box<dyn Error>> {
        let mut availability = Self {
            genotype_count,
            union: Bitmap::new(),
            global: Vec::new(),
            scopes: scopes
                .into_iter()
                .map(|scope| {
                    let counts = ScopedCounts {
                        members: scope.members,
                        counts: Vec::new(),
                    };
                    (scope.eligible, counts)
                })
                .collect(),
        };
        let mut seen = HashSet::with_capacity(phenotype_ids.len());
        let unique: Vec<String> = phenotype_ids
            .iter()
            .filter(|id| seen.insert(id.as_str()))
            .cloned()
            .collect();
        let everyone = Bitmap::from_range(0..genotype_count as u32);
        let mut present_indices: Vec<u32> = Vec::with_capacity(genotype_count);
        let mut fold_chunk = |ids: &[String], loaded: PhenotypeLoadResult| {
            let mut binary: HashMap<String, _> = loaded
                .binary_phenotypes
                .into_iter()
                .map(|phenotype| (phenotype.id.clone(), phenotype))
                .collect();
            let mut quantitative = loaded.quantitative_phenotypes;
            for id in ids {
                if let Some(phenotype) = binary.remove(id) {
                    let present = everyone.andnot(&phenotype.missing);
                    availability.fold(id, present, Some(&phenotype.cases));
                } else if let Some((_, missing)) = quantitative.remove(id) {
                    present_indices.clear();
                    present_indices.extend(
                        missing
                            .iter()
                            .enumerate()
                            .filter(|(_, &is_missing)| !is_missing)
                            .map(|(idx, _)| idx as u32),
                    );
                    availability.fold(id, Bitmap::of(&present_indices), None);
                }
            }
            Ok(())
        };
        repo.load_phenotype_chunks(
            &mut unique.chunks(chunk.get()),
            explicit_trait_type,
            &mut fold_chunk,
        )?;
        Ok(availability)
    }

    fn fold(&mut self, id: &str, present: Bitmap, cases: Option<&Bitmap>) {
        let present_cases = cases.map(|cases| &present & cases);
        self.global
            .push(counts_within(id, &present, present_cases.as_ref(), None));
        for (eligible, scoped) in &mut self.scopes {
            scoped.counts.push(counts_within(
                id,
                &present,
                present_cases.as_ref(),
                Some(eligible),
            ));
        }
        self.union |= &present;
    }

    /// Samples with a non-null value for at least one requested phenotype.
    pub fn union(&self) -> &Bitmap {
        &self.union
    }
}

/// Non-null, case and control counts of one phenotype, over `within` when
/// given and over every sample otherwise.
fn counts_within(
    id: &str,
    present: &Bitmap,
    present_cases: Option<&Bitmap>,
    within: Option<&Bitmap>,
) -> PhenotypeSampleCounts {
    let cardinality = |bitmap: &Bitmap| {
        within.map_or_else(|| bitmap.cardinality(), |w| bitmap.and_cardinality(w)) as usize
    };
    let non_null_count = cardinality(present);
    let n_cases = present_cases.map(cardinality);
    PhenotypeSampleCounts {
        phenotype_id: id.to_string(),
        non_null_count,
        n_cases,
        n_controls: n_cases.map(|cases| non_null_count.saturating_sub(cases)),
    }
}

/// The complete-covariate samples and the covariate file's row count.
pub struct CovariateIntersection {
    complete_samples: Bitmap,
    row_count: usize,
}

impl CovariateIntersection {
    pub fn new(complete_samples: Bitmap, row_count: usize) -> Self {
        Self {
            complete_samples,
            row_count,
        }
    }
}

/// How a result answers per-phenotype counts for a sample set.
enum PhenotypeCounts {
    /// Per-phenotype masks, counted against any sample set on request.
    Masks(Vec<PhenotypeNonNullInfo>),
    /// Counts streamed for the sample sets named at stream time.
    Scoped(Vec<ScopedCounts>),
}

/// Result of the global sample intersection computation.
///
/// Owns the intersected bitmap and phenotype info. Call
/// [`compute_sample_set_counts`] or [`compute_default_counts`] to derive
/// per-sample-set metadata.
pub struct SampleIntersectionResult {
    intersected_bitmap: Bitmap,
    phenotype_counts: PhenotypeCounts,
    global_sample_intersection: GlobalSampleIntersection,
}

impl SampleIntersectionResult {
    /// The intersection of a streamed availability with the covariate
    /// cohort; `None` means every genotype sample has covariates.
    ///
    /// A scope may have been streamed restricted to a superset of
    /// `covariates`' complete samples, provided the two agree inside the
    /// union. A phenotype's counts only include samples where it is
    /// present, which lie inside the union, so samples outside it cannot
    /// change a count.
    pub fn from_availability(
        availability: PhenotypeAvailability,
        covariates: Option<CovariateIntersection>,
    ) -> Self {
        let genotype_count = availability.genotype_count;
        let (intersected_bitmap, covariate_count) = match covariates {
            Some(covariates) => (
                &availability.union & &covariates.complete_samples,
                covariates.row_count,
            ),
            None => (availability.union, genotype_count),
        };
        let global_sample_intersection = GlobalSampleIntersection {
            before_intersection: InputSampleCounts {
                genotype: genotype_count,
                covariate: covariate_count,
            },
            per_phenotype: availability.global,
            intersected_count: intersected_bitmap.cardinality() as usize,
        };
        Self {
            intersected_bitmap,
            phenotype_counts: PhenotypeCounts::Scoped(
                availability
                    .scopes
                    .into_iter()
                    .map(|(_, scoped)| scoped)
                    .collect(),
            ),
            global_sample_intersection,
        }
    }

    /// The global metadata struct, ready for serialization.
    pub fn global_intersection(&self) -> &GlobalSampleIntersection {
        &self.global_sample_intersection
    }

    /// Number of samples in the global intersection.
    pub fn intersected_count(&self) -> usize {
        self.global_sample_intersection.intersected_count
    }

    /// Master-index bitmap of samples that survived the phenotype/covariate
    /// intersection. Callers that further restrict by sample set AND this
    /// mask; they do not own a second copy of the intersection policy.
    pub fn intersected_bitmap(&self) -> &Bitmap {
        &self.intersected_bitmap
    }

    /// Compute per-phenotype counts for an ancestry / sample-set subset.
    ///
    /// Returns `(intersected_sample_count, phenotype_counts)` where every
    /// `phenotype_counts[i].non_null_count <= intersected_sample_count`.
    pub fn compute_sample_set_counts(
        &self,
        sample_set_bitmap: &Bitmap,
    ) -> (usize, Vec<PhenotypeSampleCounts>) {
        let subset_intersected = sample_set_bitmap & &self.intersected_bitmap;
        let intersected_sample_count = subset_intersected.cardinality() as usize;

        let phenotype_counts = match &self.phenotype_counts {
            PhenotypeCounts::Masks(infos) => infos
                .iter()
                .map(|info| info.counts_within(&subset_intersected))
                .collect(),
            PhenotypeCounts::Scoped(scopes) => scopes
                .iter()
                .find(|scope| scope.members == *sample_set_bitmap)
                .map(|scope| scope.counts.clone())
                .expect("phenotype counts are streamed for every reported sample set"),
        };

        (intersected_sample_count, phenotype_counts)
    }

    /// Compute per-phenotype counts for the global set (single sample-set mode).
    ///
    /// The global set is every genotype sample; its intersection with the
    /// intersected bitmap is that bitmap.
    pub fn compute_default_counts(&self) -> (usize, Vec<PhenotypeSampleCounts>) {
        let genotype_count = self.global_sample_intersection.before_intersection.genotype;
        self.compute_sample_set_counts(&Bitmap::from_range(0..genotype_count as u32))
    }

    /// Extract intersected sample IDs in bitmap order.
    ///
    /// Maps each set bit in the intersected bitmap back to its sample ID
    /// using the original genotype sample ID list.
    pub fn intersected_sample_ids(&self, genotype_sample_ids: &[String]) -> Vec<String> {
        self.intersected_bitmap
            .iter()
            .map(|idx| genotype_sample_ids[idx as usize].clone())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: build a simple builder with one binary phenotype.
    fn builder_with_binary_phenotype(
        genotype_count: usize,
        missing_indices: &[u32],
        case_indices: &[u32],
    ) -> SampleIntersectionBuilder {
        let mut missing = Bitmap::new();
        for &i in missing_indices {
            missing.add(i);
        }
        let mut cases = Bitmap::new();
        for &i in case_indices {
            cases.add(i);
        }
        let info = PhenotypeNonNullInfo::from_binary("bt_pheno", genotype_count, &missing, &cases);
        let mut builder = SampleIntersectionBuilder::new(genotype_count);
        builder.add_phenotype(info);
        builder
    }

    #[test]
    fn test_single_set_covariate_exclusion() {
        // 10 genotype samples, phenotype non-null for 8 (missing: 2,5),
        // covariates available for 7 (missing: 0,3,5 from covariate perspective).
        // intersected = non_null ∩ covariate = {1,4,6,7,8,9} (6 samples).
        // Per-phenotype non_null within intersected must be <= 6.
        let genotype_count = 10;
        let mut builder = builder_with_binary_phenotype(
            genotype_count,
            &[2, 5],    // phenotype missing
            &[1, 3, 7], // cases
        );
        let cov_bitmap = {
            let mut b = Bitmap::from_range(0..10);
            b.remove(0);
            b.remove(3);
            b.remove(5);
            b
        };
        builder.set_covariate_bitmap(cov_bitmap, 7);

        let result = builder.build();
        let (intersected_count, pheno_counts) = result.compute_default_counts();

        // intersected = {1,4,6,7,8,9} (non_null={0,1,3,4,6,7,8,9} & cov={1,2,4,6,7,8,9})
        assert_eq!(intersected_count, 6);
        assert_eq!(pheno_counts.len(), 1);
        let pc = &pheno_counts[0];
        assert!(
            pc.non_null_count <= intersected_count,
            "non_null_count {} must be <= intersected_count {}",
            pc.non_null_count,
            intersected_count
        );
        // cases within intersected non-null: {1, 7}
        assert_eq!(pc.n_cases, Some(2));
        if let (Some(cases), Some(controls)) = (pc.n_cases, pc.n_controls) {
            assert_eq!(cases + controls, pc.non_null_count);
        }
    }

    // -----------------------------------------------------------------
    // Multi-ancestry subset
    // -----------------------------------------------------------------

    #[test]
    fn test_multi_ancestry_subset() {
        let genotype_count = 20;
        let mut builder = builder_with_binary_phenotype(
            genotype_count,
            &[3, 7, 15],     // missing
            &[1, 5, 12, 18], // cases
        );
        // Covariates available for all
        builder.set_covariate_bitmap(Bitmap::from_range(0..20), 20);
        let result = builder.build();

        // Ancestry A: samples 0..10, Ancestry B: samples 10..20
        let ancestry_a = Bitmap::from_range(0..10);
        let ancestry_b = Bitmap::from_range(10..20);

        let (count_a, counts_a) = result.compute_sample_set_counts(&ancestry_a);
        let (count_b, counts_b) = result.compute_sample_set_counts(&ancestry_b);

        // Each ancestry's non_null must be <= its intersected count
        for pc in &counts_a {
            assert!(pc.non_null_count <= count_a);
        }
        for pc in &counts_b {
            assert!(pc.non_null_count <= count_b);
        }
        // Sum of per-ancestry intersected counts <= global
        assert!(count_a + count_b <= result.intersected_count());

        // Ancestry A: non_null = {0,1,2,4,5,6,8,9} (8), cases ∩ non_null = {1,5} (2)
        assert_eq!(count_a, 8);
        assert_eq!(counts_a[0].non_null_count, 8);
        assert_eq!(counts_a[0].n_cases, Some(2));
        assert_eq!(counts_a[0].n_controls, Some(6));

        // Ancestry B: non_null = {10,11,12,13,14,16,17,18,19} (9), cases ∩ non_null = {12,18} (2)
        assert_eq!(count_b, 9);
        assert_eq!(counts_b[0].non_null_count, 9);
        assert_eq!(counts_b[0].n_cases, Some(2));
        assert_eq!(counts_b[0].n_controls, Some(7));
    }

    // -----------------------------------------------------------------
    // BT case/control consistency
    // -----------------------------------------------------------------

    #[test]
    fn test_bt_case_control_consistency() {
        // Cases overlap with missing -- phantom cases must not leak through.
        let genotype_count = 10;
        let mut builder = builder_with_binary_phenotype(
            genotype_count,
            &[2, 5],          // missing
            &[1, 2, 3, 5, 8], // cases (2 and 5 overlap with missing)
        );
        builder.set_covariate_bitmap(Bitmap::from_range(0..10), 10);
        let result = builder.build();

        // Check global counts
        let global = result.global_intersection();
        for pc in &global.per_phenotype {
            if let (Some(cases), Some(controls)) = (pc.n_cases, pc.n_controls) {
                assert_eq!(cases + controls, pc.non_null_count);
            }
        }

        // Check default counts (single-set)
        let (_count, pheno_counts) = result.compute_default_counts();
        for pc in &pheno_counts {
            if let (Some(cases), Some(controls)) = (pc.n_cases, pc.n_controls) {
                assert_eq!(
                    cases + controls,
                    pc.non_null_count,
                    "cases + controls must equal non_null_count"
                );
            }
        }

        // Check with a subset
        let subset = Bitmap::from_range(0..5);
        let (_count, pheno_counts) = result.compute_sample_set_counts(&subset);
        for pc in &pheno_counts {
            if let (Some(cases), Some(controls)) = (pc.n_cases, pc.n_controls) {
                assert_eq!(cases + controls, pc.non_null_count);
            }
        }
    }

    // -----------------------------------------------------------------
    // No covariate defaults to all samples
    // -----------------------------------------------------------------

    #[test]
    fn test_no_covariate_defaults_to_all() {
        let genotype_count = 10;
        let builder = builder_with_binary_phenotype(
            genotype_count,
            &[2, 5], // missing
            &[1, 3], // cases
        );
        // No set_covariate_* call

        let result = builder.build();

        // intersected = non_null (since covariate = all)
        assert_eq!(result.intersected_count(), 8);
        let global = result.global_intersection();
        assert_eq!(global.before_intersection.genotype, 10);
        assert_eq!(global.before_intersection.covariate, 10);
    }

    // -----------------------------------------------------------------
    // set_covariate_ids partial overlap
    // -----------------------------------------------------------------

    #[test]
    fn test_covariate_ids_partial_overlap() {
        let genotype_count = 5;
        let genotype_ids: Vec<String> = vec!["A", "B", "C", "D", "E"]
            .into_iter()
            .map(String::from)
            .collect();
        let covariate_ids: Vec<String> = vec!["B", "D", "F", "G"]
            .into_iter()
            .map(String::from)
            .collect();

        let mut builder = builder_with_binary_phenotype(
            genotype_count,
            &[],     // no missing
            &[0, 2], // cases at indices 0, 2
        );
        builder.set_covariate_ids(&covariate_ids, &genotype_ids);

        let result = builder.build();
        let global = result.global_intersection();
        // Only indices 1 (B) and 3 (D) have covariates -> intersected = 2
        assert_eq!(global.intersected_count, 2);
        assert_eq!(global.before_intersection.covariate, 4); // 4 covariate IDs total
    }

    // -----------------------------------------------------------------
    // Global intersection metadata fields
    // -----------------------------------------------------------------

    #[test]
    fn test_global_intersection_metadata_fields() {
        let genotype_count = 100;
        let mut builder = SampleIntersectionBuilder::new(genotype_count);

        // Binary phenotype: missing at indices 10..20
        let bt_missing = Bitmap::from_range(10..20);
        let mut bt_cases = Bitmap::new();
        for i in 0..5 {
            bt_cases.add(i);
        }
        builder.add_phenotype(PhenotypeNonNullInfo::from_binary(
            "bt_pheno",
            genotype_count,
            &bt_missing,
            &bt_cases,
        ));

        // Quantitative phenotype: missing at indices 50..60
        let mut qt_mask = vec![false; genotype_count];
        for slot in &mut qt_mask[50..60] {
            *slot = true;
        }
        builder.add_phenotype(PhenotypeNonNullInfo::from_quantitative(
            "qt_pheno", &qt_mask,
        ));

        // Covariates for indices 0..80
        builder.set_covariate_bitmap(Bitmap::from_range(0..80), 80);

        let result = builder.build();
        let gsi = result.global_intersection();

        assert_eq!(gsi.before_intersection.genotype, 100);
        assert_eq!(gsi.before_intersection.covariate, 80);
        assert_eq!(gsi.per_phenotype.len(), 2);

        // bt_pheno: 90 non-null (100 - 10 missing)
        assert_eq!(gsi.per_phenotype[0].phenotype_id, "bt_pheno");
        assert_eq!(gsi.per_phenotype[0].non_null_count, 90);

        // qt_pheno: 90 non-null (100 - 10 missing)
        assert_eq!(gsi.per_phenotype[1].phenotype_id, "qt_pheno");
        assert_eq!(gsi.per_phenotype[1].non_null_count, 90);

        // intersected = (bt_non_null | qt_non_null) & covariate
        // bt_non_null = {0..10, 20..100}, qt_non_null = {0..50, 60..100}
        // union = {0..100} (all samples have at least one non-null phenotype)
        // intersection with covariate {0..80} = 80
        assert_eq!(gsi.intersected_count, 80);

        // Default counts within intersected set
        let (count, counts) = result.compute_default_counts();
        assert_eq!(count, 80);
        for pc in &counts {
            assert!(pc.non_null_count <= count);
        }
    }

    // -----------------------------------------------------------------------
    // populate_from_phenotype_repo
    // -----------------------------------------------------------------------

    /// Minimal mock phenotype repository for testing the builder bridge.
    struct MockPhenotypeRepo {
        sample_ids: Vec<String>,
        binary: Vec<empiroar_core::phenotype::PhenotypeBitmap>,
        quantitative: std::collections::HashMap<String, (ndarray::Array1<f64>, Vec<bool>)>,
    }

    impl crate::phenotype_repo::PhenotypeRepository for MockPhenotypeRepo {
        fn get_binary_phenotypes(
            &self,
        ) -> Result<Vec<empiroar_core::phenotype::PhenotypeBitmap>, Box<dyn std::error::Error>>
        {
            Ok(self.binary.clone())
        }

        fn get_binary_phenotypes_by_ids(
            &self,
            ids: &[String],
        ) -> Result<Vec<empiroar_core::phenotype::PhenotypeBitmap>, Box<dyn std::error::Error>>
        {
            let id_set: std::collections::HashSet<&str> = ids.iter().map(|s| s.as_str()).collect();
            Ok(self
                .binary
                .iter()
                .filter(|p| id_set.contains(p.id.as_str()))
                .cloned()
                .collect())
        }

        fn get_quantitative_phenotypes(
            &self,
            ids: &[String],
        ) -> Result<
            std::collections::HashMap<String, (ndarray::Array1<f64>, Vec<bool>)>,
            Box<dyn std::error::Error>,
        > {
            let mut result = std::collections::HashMap::new();
            for id in ids {
                if let Some(entry) = self.quantitative.get(id) {
                    result.insert(id.clone(), entry.clone());
                }
            }
            Ok(result)
        }

        fn supports_quantitative_traits(&self) -> bool {
            true
        }

        fn get_original_sample_ids(&self) -> &[String] {
            &self.sample_ids
        }

        fn detect_trait_types(
            &self,
            ids: &[String],
        ) -> Result<
            std::collections::HashMap<String, crate::phenotype_repo::PhenotypeType>,
            Box<dyn std::error::Error>,
        > {
            let mut out = std::collections::HashMap::new();
            for id in ids {
                if self.binary.iter().any(|b| b.id == *id) {
                    out.insert(id.clone(), crate::phenotype_repo::PhenotypeType::Binary);
                } else if self.quantitative.contains_key(id) {
                    out.insert(
                        id.clone(),
                        crate::phenotype_repo::PhenotypeType::Quantitative,
                    );
                }
            }
            Ok(out)
        }
    }

    #[test]
    fn populate_from_repo_binary_and_quantitative() {
        let n = 50u32;
        let sample_ids: Vec<String> = (0..n).map(|i| format!("S{}", i)).collect();

        // Binary: missing={2,5}, cases={1,3,7}
        let mut bt_missing = Bitmap::new();
        bt_missing.add(2);
        bt_missing.add(5);
        let mut bt_cases = Bitmap::new();
        for i in [1, 3, 7] {
            bt_cases.add(i);
        }

        // Quantitative: missing mask for indices 10..15
        let mut qt_missing = vec![false; n as usize];
        for slot in &mut qt_missing[10..15] {
            *slot = true;
        }

        let repo = MockPhenotypeRepo {
            sample_ids: sample_ids.clone(),
            binary: vec![empiroar_core::phenotype::PhenotypeBitmap {
                id: "bt1".to_string(),
                cases: bt_cases,
                missing: bt_missing,
            }],
            quantitative: {
                let mut m = std::collections::HashMap::new();
                m.insert(
                    "qt1".to_string(),
                    (ndarray::Array1::zeros(n as usize), qt_missing),
                );
                m
            },
        };

        let mut builder = SampleIntersectionBuilder::new(n as usize);
        builder
            .populate_from_phenotype_repo(&repo, &["bt1".to_string(), "qt1".to_string()], None)
            .unwrap();
        let result = builder.build();

        // Global per-phenotype should have two entries
        let gsi = result.global_intersection();
        assert_eq!(gsi.per_phenotype.len(), 2);

        // BT: 50 - 2 missing = 48 non-null
        let bt_count = gsi
            .per_phenotype
            .iter()
            .find(|p| p.phenotype_id == "bt1")
            .unwrap();
        assert_eq!(bt_count.non_null_count, 48);
        assert!(bt_count.n_cases.is_some());

        // QT: 50 - 5 missing = 45 non-null
        let qt_count = gsi
            .per_phenotype
            .iter()
            .find(|p| p.phenotype_id == "qt1")
            .unwrap();
        assert_eq!(qt_count.non_null_count, 45);
        assert!(qt_count.n_cases.is_none());
    }

    /// `PhenotypeType::Detect` is a sentinel for "unresolved" and must behave
    /// identically to `None` (auto-detect via the repository), not pin every
    /// phenotype to a single bucket. Verifies that both BT and QT phenotypes
    /// are registered with the right non-null counts (and that BT keeps its
    /// case counts, which would be lost if Detect routed everything to QT).
    #[test]
    fn populate_from_repo_treats_explicit_detect_as_auto_detect() {
        let n = 50u32;
        let sample_ids: Vec<String> = (0..n).map(|i| format!("S{}", i)).collect();

        let mut bt_missing = Bitmap::new();
        bt_missing.add(2);
        bt_missing.add(5);
        let mut bt_cases = Bitmap::new();
        for i in [1, 3, 7] {
            bt_cases.add(i);
        }

        let mut qt_missing = vec![false; n as usize];
        for slot in &mut qt_missing[10..15] {
            *slot = true;
        }

        let repo = MockPhenotypeRepo {
            sample_ids: sample_ids.clone(),
            binary: vec![empiroar_core::phenotype::PhenotypeBitmap {
                id: "bt1".to_string(),
                cases: bt_cases,
                missing: bt_missing,
            }],
            quantitative: {
                let mut m = std::collections::HashMap::new();
                m.insert(
                    "qt1".to_string(),
                    (ndarray::Array1::zeros(n as usize), qt_missing),
                );
                m
            },
        };

        let mut builder = SampleIntersectionBuilder::new(n as usize);
        builder
            .populate_from_phenotype_repo(
                &repo,
                &["bt1".to_string(), "qt1".to_string()],
                Some(crate::phenotype_repo::PhenotypeType::Detect),
            )
            .unwrap();
        let result = builder.build();

        let gsi = result.global_intersection();
        assert_eq!(gsi.per_phenotype.len(), 2);

        let bt_count = gsi
            .per_phenotype
            .iter()
            .find(|p| p.phenotype_id == "bt1")
            .unwrap();
        assert_eq!(bt_count.non_null_count, 48);
        assert!(
            bt_count.n_cases.is_some(),
            "BT should retain case counts when Detect normalizes to auto-detect"
        );

        let qt_count = gsi
            .per_phenotype
            .iter()
            .find(|p| p.phenotype_id == "qt1")
            .unwrap();
        assert_eq!(qt_count.non_null_count, 45);
        assert!(qt_count.n_cases.is_none());
    }

    // -----------------------------------------------------------------
    // Streamed availability
    // -----------------------------------------------------------------

    const AVAILABILITY_N: u32 = 40;

    /// Two binary columns and one quantitative column over 40 samples.
    /// Sample 39 is missing everywhere, so it is outside the union; one
    /// `bt1` case is also missing, which no count may include.
    fn availability_repo() -> MockPhenotypeRepo {
        let n = AVAILABILITY_N;
        let mut qt_missing = vec![false; n as usize];
        for idx in [10, 11, 12, 13, 14, 33, 39] {
            qt_missing[idx] = true;
        }
        MockPhenotypeRepo {
            sample_ids: (0..n).map(|i| format!("S{i}")).collect(),
            binary: vec![
                empiroar_core::phenotype::PhenotypeBitmap {
                    id: "bt1".to_string(),
                    cases: Bitmap::of(&[1, 3, 5, 7, 20, 26]),
                    missing: Bitmap::of(&[2, 5, 30, 39]),
                },
                empiroar_core::phenotype::PhenotypeBitmap {
                    id: "bt_rare".to_string(),
                    cases: Bitmap::of(&[0]),
                    missing: Bitmap::of(&[39]),
                },
            ],
            quantitative: std::collections::HashMap::from([(
                "qt1".to_string(),
                (ndarray::Array1::zeros(n as usize), qt_missing),
            )]),
        }
    }

    fn availability_ids() -> Vec<String> {
        ["bt1", "qt1", "bt_rare", "absent", "bt1"]
            .map(String::from)
            .to_vec()
    }

    fn complete_covariates() -> Bitmap {
        let mut complete = Bitmap::from_range(0..AVAILABILITY_N);
        complete.remove_many(&[4, 17, 25]);
        complete
    }

    fn sample_set_members() -> [Bitmap; 2] {
        [
            Bitmap::from_range(0..20),
            Bitmap::from_range(20..AVAILABILITY_N),
        ]
    }

    type CountRow = (String, usize, Option<usize>, Option<usize>);

    fn rows(counts: &[PhenotypeSampleCounts]) -> Vec<CountRow> {
        let mut rows: Vec<CountRow> = counts
            .iter()
            .map(|c| {
                (
                    c.phenotype_id.clone(),
                    c.non_null_count,
                    c.n_cases,
                    c.n_controls,
                )
            })
            .collect();
        rows.sort();
        rows
    }

    /// The per-phenotype mask builder over the same repository and
    /// covariate mask: the reference the streamed result must equal.
    fn mask_reference(repo: &MockPhenotypeRepo) -> (Bitmap, SampleIntersectionResult) {
        let mut builder = SampleIntersectionBuilder::new(AVAILABILITY_N as usize);
        builder
            .populate_from_phenotype_repo(repo, &availability_ids(), None)
            .unwrap();
        let union = builder.phenotype_available_bitmap();
        builder.set_covariate_bitmap(complete_covariates(), 37);
        (union, builder.build())
    }

    fn streamed(
        repo: &dyn PhenotypeRepository,
        scopes: Vec<CountScope>,
        chunk: usize,
    ) -> PhenotypeAvailability {
        PhenotypeAvailability::stream_in_chunks(
            repo,
            &availability_ids(),
            None,
            AVAILABILITY_N as usize,
            scopes,
            std::num::NonZeroUsize::new(chunk).unwrap(),
        )
        .unwrap()
    }

    fn sample_set_scopes() -> Vec<CountScope> {
        let complete = complete_covariates();
        sample_set_members()
            .into_iter()
            .map(|members| CountScope::within(members, Some(&complete)))
            .collect()
    }

    #[test]
    fn streamed_availability_matches_the_mask_builder_at_every_chunk_width() {
        let repo = availability_repo();
        let (reference_union, reference) = mask_reference(&repo);
        for chunk in [1, 2, 5] {
            let availability = streamed(&repo, sample_set_scopes(), chunk);
            assert_eq!(availability.union(), &reference_union, "chunk {chunk}");
            let result = SampleIntersectionResult::from_availability(
                availability,
                Some(CovariateIntersection::new(complete_covariates(), 37)),
            );
            assert_eq!(result.intersected_bitmap(), reference.intersected_bitmap());
            assert_eq!(
                rows(&result.global_intersection().per_phenotype),
                rows(&reference.global_intersection().per_phenotype),
                "chunk {chunk}"
            );
            for members in sample_set_members() {
                let (count, phenotypes) = result.compute_sample_set_counts(&members);
                let (reference_count, reference_phenotypes) =
                    reference.compute_sample_set_counts(&members);
                assert_eq!(count, reference_count, "chunk {chunk}");
                assert_eq!(rows(&phenotypes), rows(&reference_phenotypes));
            }
        }
    }

    #[test]
    fn streamed_default_scope_matches_the_mask_builder_default_counts() {
        let repo = availability_repo();
        let (_, reference) = mask_reference(&repo);
        let everyone = CountScope::within(
            Bitmap::from_range(0..AVAILABILITY_N),
            Some(&complete_covariates()),
        );
        let result = SampleIntersectionResult::from_availability(
            streamed(&repo, vec![everyone], 2),
            Some(CovariateIntersection::new(complete_covariates(), 37)),
        );
        let (count, phenotypes) = result.compute_default_counts();
        let (reference_count, reference_phenotypes) = reference.compute_default_counts();
        assert_eq!(count, reference_count);
        assert_eq!(rows(&phenotypes), rows(&reference_phenotypes));
    }

    /// Ids keep request order. A repeated id is counted once and an id the
    /// table lacks is not reported, as the mask builder does.
    #[test]
    fn streamed_availability_keeps_request_order_once_per_id() {
        let availability = streamed(&availability_repo(), Vec::new(), 1);
        let result = SampleIntersectionResult::from_availability(availability, None);
        let ids: Vec<&str> = result
            .global_intersection()
            .per_phenotype
            .iter()
            .map(|c| c.phenotype_id.as_str())
            .collect();
        assert_eq!(ids, ["bt1", "qt1", "bt_rare"]);
    }

    /// Records the widest id list any load was asked for.
    struct LoadWidthSpy {
        inner: MockPhenotypeRepo,
        widest: std::sync::atomic::AtomicUsize,
    }

    impl LoadWidthSpy {
        fn note(&self, ids: &[String]) {
            self.widest
                .fetch_max(ids.len(), std::sync::atomic::Ordering::Relaxed);
        }
    }

    impl PhenotypeRepository for LoadWidthSpy {
        fn get_binary_phenotypes(
            &self,
        ) -> Result<Vec<empiroar_core::phenotype::PhenotypeBitmap>, Box<dyn Error>> {
            unreachable!("the stream loads by id")
        }

        fn get_binary_phenotypes_by_ids(
            &self,
            ids: &[String],
        ) -> Result<Vec<empiroar_core::phenotype::PhenotypeBitmap>, Box<dyn Error>> {
            self.note(ids);
            self.inner.get_binary_phenotypes_by_ids(ids)
        }

        fn get_quantitative_phenotypes(
            &self,
            ids: &[String],
        ) -> Result<
            std::collections::HashMap<String, (ndarray::Array1<f64>, Vec<bool>)>,
            Box<dyn Error>,
        > {
            self.note(ids);
            self.inner.get_quantitative_phenotypes(ids)
        }

        fn supports_quantitative_traits(&self) -> bool {
            true
        }

        fn get_original_sample_ids(&self) -> &[String] {
            &self.inner.sample_ids
        }

        fn detect_and_load_phenotypes(
            &self,
            ids: &[String],
        ) -> Result<PhenotypeLoadResult, Box<dyn Error>> {
            self.note(ids);
            self.inner.detect_and_load_phenotypes(ids)
        }
    }

    /// A load sees one chunk of ids, never the request, so at most one
    /// chunk of values is resident while the stream runs.
    #[test]
    fn streamed_availability_loads_one_chunk_at_a_time() {
        let spy = LoadWidthSpy {
            inner: availability_repo(),
            widest: std::sync::atomic::AtomicUsize::new(0),
        };
        streamed(&spy, sample_set_scopes(), 2);
        assert_eq!(spy.widest.load(std::sync::atomic::Ordering::Relaxed), 2);
    }

    const SHARDED_N: usize = 40;

    /// Two parquet shards over disjoint samples: `a` holds S0..S30 and `b`
    /// holds S30..S40 plus `only_b`, which `a` lacks. `bt` is 0/1 with
    /// nulls, `qt` has a null and a NaN, and S39 has no value anywhere.
    fn write_sharded_table(dir: &std::path::Path) {
        use polars::prelude::*;
        let ids: Vec<String> = (0..SHARDED_N).map(|i| format!("S{i}")).collect();
        let bt =
            |i: usize| (i % 7 != 3 && i != 39).then_some(f64::from(u8::from(i.is_multiple_of(3))));
        let qt = |i: usize| match i {
            8 | 39 => None,
            9 => Some(f64::NAN),
            _ => Some(i as f64 * 0.25),
        };
        let only_b = |i: usize| (i != 39).then_some(f64::from(u8::from(i.is_multiple_of(2))));
        let mut shard_a = df!(
            "eid" => &ids[..30],
            "bt" => (0..30).map(bt).collect::<Vec<_>>(),
            "qt" => (0..30).map(qt).collect::<Vec<_>>(),
        )
        .unwrap();
        let mut shard_b = df!(
            "eid" => &ids[30..],
            "bt" => (30..SHARDED_N).map(bt).collect::<Vec<_>>(),
            "qt" => (30..SHARDED_N).map(qt).collect::<Vec<_>>(),
            "only_b" => (30..SHARDED_N).map(only_b).collect::<Vec<_>>(),
        )
        .unwrap();
        for (name, frame) in [("a.parquet", &mut shard_a), ("b.parquet", &mut shard_b)] {
            ParquetWriter::new(std::fs::File::create(dir.join(name)).unwrap())
                .finish(frame)
                .unwrap();
        }
    }

    /// Over real shards, the streamed union and counts equal the mask
    /// builder's at chunk widths 1 and all, under auto-detection and both
    /// explicit trait types, including a column only one shard holds.
    #[test]
    fn sharded_availability_matches_the_mask_builder_at_widths_one_and_all() {
        use crate::phenotype_repo::ParquetWidePhenotypeRepo;

        let temp = tempfile::tempdir().unwrap();
        write_sharded_table(temp.path());
        let repo = ParquetWidePhenotypeRepo::new(
            temp.path(),
            (0..SHARDED_N).map(|i| format!("S{i}")).collect(),
            Some("eid".to_string()),
        );
        let mut complete = Bitmap::from_range(0..SHARDED_N as u32);
        complete.remove_many(&[1, 31]);
        let sets = [
            Bitmap::from_range(0..25),
            Bitmap::from_range(25..SHARDED_N as u32),
        ];
        let ids = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        for (explicit, requested) in [
            (None, ids(&["bt", "qt", "only_b"])),
            (Some(PhenotypeType::Binary), ids(&["bt", "only_b"])),
            (Some(PhenotypeType::Quantitative), ids(&["qt", "only_b"])),
        ] {
            let mut builder = SampleIntersectionBuilder::new(SHARDED_N);
            builder
                .populate_from_phenotype_repo(&repo, &requested, explicit.clone())
                .unwrap();
            let reference_union = builder.phenotype_available_bitmap();
            builder.set_covariate_bitmap(complete.clone(), 38);
            let reference = builder.build();
            assert_eq!(
                reference.global_intersection().per_phenotype.len(),
                requested.len()
            );

            for chunk in [1, requested.len()] {
                let availability = PhenotypeAvailability::stream_in_chunks(
                    &repo,
                    &requested,
                    explicit.as_ref(),
                    SHARDED_N,
                    sets.iter()
                        .map(|members| CountScope::within(members.clone(), Some(&complete)))
                        .collect(),
                    std::num::NonZeroUsize::new(chunk).unwrap(),
                )
                .unwrap();
                assert_eq!(availability.union(), &reference_union);
                assert!(!availability.union().contains(39));
                let result = SampleIntersectionResult::from_availability(
                    availability,
                    Some(CovariateIntersection::new(complete.clone(), 38)),
                );
                assert_eq!(
                    rows(&result.global_intersection().per_phenotype),
                    rows(&reference.global_intersection().per_phenotype),
                    "{explicit:?} chunk {chunk}"
                );
                for members in &sets {
                    let (count, counts) = result.compute_sample_set_counts(members);
                    let (reference_count, reference_counts) =
                        reference.compute_sample_set_counts(members);
                    assert_eq!(count, reference_count);
                    assert_eq!(
                        rows(&counts),
                        rows(&reference_counts),
                        "{explicit:?} chunk {chunk}"
                    );
                }
            }
        }
    }

    /// With no scan kept across loads, a many-chunk union still opens each
    /// shard once: discovery plus one pass, not one per shard per chunk.
    /// The pass holds nothing after it ends.
    #[test]
    fn a_union_pass_opens_each_shard_once_and_holds_nothing_after() {
        use crate::phenotype_repo::{load_phenotypes, ParquetWidePhenotypeRepo};

        let temp = tempfile::tempdir().unwrap();
        write_sharded_table(temp.path());
        let repo = ParquetWidePhenotypeRepo::new(
            temp.path(),
            (0..SHARDED_N).map(|i| format!("S{i}")).collect(),
            Some("eid".to_string()),
        )
        .with_kept_scan_budget(0);
        let requested: Vec<String> = ["bt", "qt", "only_b"].map(String::from).to_vec();
        PhenotypeAvailability::stream_in_chunks(
            &repo,
            &requested,
            None,
            SHARDED_N,
            Vec::new(),
            NonZeroUsize::MIN,
        )
        .unwrap();
        assert_eq!(
            repo.scans_opened(),
            2 * 2,
            "discovery and one pass over two shards"
        );
        load_phenotypes(&repo, &requested[..1], None).unwrap();
        assert_eq!(
            repo.scans_opened(),
            2 * 2 + 2,
            "a later load reopens both shards"
        );
    }

    /// A pass budget below the footers the union would hold opens the
    /// shards that do not fit once per chunk, and streams the same union
    /// and counts.
    #[test]
    fn a_capped_pass_budget_holds_fewer_scans_with_the_same_availability() {
        use crate::phenotype_repo::ParquetWidePhenotypeRepo;

        let temp = tempfile::tempdir().unwrap();
        write_sharded_table(temp.path());
        let requested: Vec<String> = ["bt", "qt", "only_b"].map(String::from).to_vec();
        let stream = |pass_budget: Option<usize>| {
            let mut repo = ParquetWidePhenotypeRepo::new(
                temp.path(),
                (0..SHARDED_N).map(|i| format!("S{i}")).collect(),
                Some("eid".to_string()),
            )
            .with_kept_scan_budget(0);
            if let Some(bytes) = pass_budget {
                repo = repo.with_pass_scan_budget(bytes);
            }
            let availability = PhenotypeAvailability::stream_in_chunks(
                &repo,
                &requested,
                None,
                SHARDED_N,
                vec![CountScope::within(Bitmap::from_range(0..20), None)],
                NonZeroUsize::MIN,
            )
            .unwrap();
            let demand: usize = repo.pass_scan_footers().unwrap().iter().sum();
            let result = SampleIntersectionResult::from_availability(availability, None);
            let counts = rows(
                &result
                    .compute_sample_set_counts(&Bitmap::from_range(0..20))
                    .1,
            );
            (
                repo.scans_opened(),
                demand,
                result.intersected_count(),
                counts,
            )
        };
        let (held, demand, union, counts) = stream(None);
        assert_eq!(held, 2 * 2, "discovery and one pass over two shards");
        assert!(demand > 0);
        let (capped, _, capped_union, capped_counts) = stream(Some(0));
        assert_eq!((capped_union, capped_counts), (union, counts));
        assert_eq!(
            capped,
            2 + 2 + 2 + 1,
            "discovery, then each shard holding the chunk's id, per chunk"
        );
    }

    /// One availability chunk holds at most the chunk's phenotypes plus the
    /// load overhead, and never more phenotypes than are requested.
    #[test]
    fn chunk_load_bytes_is_bounded_by_the_requested_phenotypes() {
        let repo = availability_repo();
        let per_phenotype = repo.load_bytes_per_phenotype().unwrap();
        assert_eq!(
            PhenotypeAvailability::chunk_load_bytes(&repo, 2).unwrap(),
            2 * per_phenotype
        );
        assert_eq!(
            PhenotypeAvailability::chunk_load_bytes(&repo, 0).unwrap(),
            0
        );
        let wide = PhenotypeAvailability::chunk_load_bytes(&repo, usize::MAX).unwrap();
        assert!(wide <= AVAILABILITY_CHUNK_BYTES.max(per_phenotype));
    }

    #[test]
    fn chunk_loads_count_the_loads_stream_makes() {
        // With no scan kept or held, each load opens both shards once.
        let temp = tempfile::tempdir().unwrap();
        write_sharded_table(temp.path());
        let repo = crate::phenotype_repo::ParquetWidePhenotypeRepo::new(
            temp.path(),
            (0..SHARDED_N).map(|i| format!("S{i}")).collect(),
            Some("eid".to_string()),
        )
        .with_kept_scan_budget(0)
        .with_pass_scan_budget(0);
        let requested: Vec<String> = ["bt", "qt", "only_b"].map(String::from).to_vec();
        // Discovering the shards opens each once; count after it.
        let loads = PhenotypeAvailability::chunk_loads(&repo, requested.len()).unwrap();
        let before = repo.scans_opened();
        PhenotypeAvailability::stream(
            &repo,
            &requested,
            None,
            SHARDED_N,
            vec![CountScope::within(Bitmap::from_range(0..20), None)],
        )
        .unwrap();
        assert_eq!(loads, 1);
        assert_eq!(repo.scans_opened() - before, 2 * loads);

        let repo = availability_repo();
        let per_chunk = availability_chunk(
            repo.load_bytes_per_phenotype().unwrap(),
            repo.load_overhead_bytes().unwrap(),
        )
        .get();
        for (phenotypes, loads) in [(0, 0), (1, 1), (per_chunk, 1), (per_chunk + 1, 2)] {
            assert_eq!(
                PhenotypeAvailability::chunk_loads(&repo, phenotypes).unwrap(),
                loads,
                "{phenotypes} phenotype(s)"
            );
        }
    }

    // -----------------------------------------------------------------
    // intersected_sample_ids
    // -----------------------------------------------------------------

    #[test]
    fn test_intersected_sample_ids_returns_correct_ids() {
        let genotype_count = 10;
        let genotype_ids: Vec<String> = (0..genotype_count).map(|i| format!("S{}", i)).collect();

        // Phenotype missing at indices 2,5 -> non-null = {0,1,3,4,6,7,8,9}
        let mut builder = builder_with_binary_phenotype(genotype_count, &[2, 5], &[1, 3]);

        // Covariates present for indices {0,1,3,6,7,8}  (missing 2,4,5,9)
        let mut cov_bitmap = Bitmap::new();
        for i in [0, 1, 3, 6, 7, 8] {
            cov_bitmap.add(i);
        }
        builder.set_covariate_bitmap(cov_bitmap, 6);

        let result = builder.build();

        // intersected = non_null ∩ covariate = {0,1,3,6,7,8}
        let ids = result.intersected_sample_ids(&genotype_ids);
        assert_eq!(ids, vec!["S0", "S1", "S3", "S6", "S7", "S8"]);
        assert_eq!(ids.len(), result.intersected_count());
    }

    // -----------------------------------------------------------------
    // Pre-intersection vs post-intersection per-phenotype count divergence
    //
    // This is the exact invariant the WGR bug violated: global per-phenotype
    // non_null_count (before covariate intersection) should be GREATER than
    // compute_default_counts non_null_count (after covariate intersection)
    // when covariates exclude some phenotype-non-null samples.
    // -----------------------------------------------------------------

    #[test]
    fn test_global_vs_default_counts_differ_with_covariates() {
        let genotype_count = 20;

        // Binary phenotype: missing at indices 10,11 -> 18 non-null across genotype
        let mut builder = builder_with_binary_phenotype(genotype_count, &[10, 11], &[0, 1, 2]);

        // Covariates available for only 15 of 20 samples (indices 0..15)
        builder.set_covariate_bitmap(Bitmap::from_range(0..15), 15);

        let result = builder.build();
        let gsi = result.global_intersection();

        // Global per-phenotype: 20 - 2 missing = 18 non-null (before covariate filter)
        assert_eq!(gsi.per_phenotype[0].non_null_count, 18);

        // Post-intersection per-phenotype: only 13 non-null survive (indices 0..10 + 12..15 minus 10,11)
        // non-null in 0..15 = {0..10, 12,13,14} = 13 samples
        let (intersected_count, default_counts) = result.compute_default_counts();
        assert_eq!(intersected_count, 13);
        assert_eq!(default_counts[0].non_null_count, 13);

        // The key invariant: global > post-intersection when covariates exclude non-null samples
        assert!(
            gsi.per_phenotype[0].non_null_count > default_counts[0].non_null_count,
            "Pre-intersection non_null ({}) should exceed post-intersection non_null ({}) \
             when covariates exclude phenotype-non-null samples",
            gsi.per_phenotype[0].non_null_count,
            default_counts[0].non_null_count,
        );
    }

    // -----------------------------------------------------------------
    // Multi-phenotype union-based intersection
    // -----------------------------------------------------------------

    #[test]
    fn test_multi_phenotype_union_intersection() {
        let genotype_count = 20;
        let mut builder = SampleIntersectionBuilder::new(genotype_count);

        // Phenotype A: missing at 0..5 -> non-null = {5..20} = 15
        let missing_a = Bitmap::from_range(0..5);
        let mut cases_a = Bitmap::new();
        cases_a.add(5);
        cases_a.add(6);
        builder.add_phenotype(PhenotypeNonNullInfo::from_binary(
            "pheno_a",
            genotype_count,
            &missing_a,
            &cases_a,
        ));

        // Phenotype B: missing at 15..20 -> non-null = {0..15} = 15
        let missing_b = Bitmap::from_range(15..20);
        let mut cases_b = Bitmap::new();
        cases_b.add(0);
        builder.add_phenotype(PhenotypeNonNullInfo::from_binary(
            "pheno_b",
            genotype_count,
            &missing_b,
            &cases_b,
        ));

        // No covariate filter (all samples)
        let result = builder.build();
        let gsi = result.global_intersection();

        // Union: A_non_null ∪ B_non_null = {0..15} ∪ {5..20} = {0..20} = all 20
        assert_eq!(gsi.intersected_count, 20);

        // Per-phenotype global counts (before intersection)
        let count_a = gsi
            .per_phenotype
            .iter()
            .find(|p| p.phenotype_id == "pheno_a")
            .unwrap();
        let count_b = gsi
            .per_phenotype
            .iter()
            .find(|p| p.phenotype_id == "pheno_b")
            .unwrap();
        assert_eq!(count_a.non_null_count, 15);
        assert_eq!(count_b.non_null_count, 15);

        // Post-intersection default counts: within intersected (= all 20), each phenotype
        // only has its own non-null subset
        let (_, default_counts) = result.compute_default_counts();
        let dc_a = default_counts
            .iter()
            .find(|p| p.phenotype_id == "pheno_a")
            .unwrap();
        let dc_b = default_counts
            .iter()
            .find(|p| p.phenotype_id == "pheno_b")
            .unwrap();
        assert_eq!(dc_a.non_null_count, 15);
        assert_eq!(dc_b.non_null_count, 15);

        // Each phenotype's count <= intersected_count
        assert!(dc_a.non_null_count <= gsi.intersected_count);
        assert!(dc_b.non_null_count <= gsi.intersected_count);
    }

    // -----------------------------------------------------------------
    // Empty / degenerate builds
    // -----------------------------------------------------------------

    #[test]
    fn build_with_no_phenotypes_yields_empty_intersection() {
        // No phenotypes added and no covariate set: the union of non-null
        // bitmaps is empty, so the intersection is empty regardless of the
        // (default full-range) covariate bitmap.
        let builder = SampleIntersectionBuilder::new(10);
        let result = builder.build();

        assert_eq!(result.intersected_count(), 0);
        let gsi = result.global_intersection();
        assert!(gsi.per_phenotype.is_empty());
        assert_eq!(gsi.before_intersection.genotype, 10);
        assert_eq!(gsi.before_intersection.covariate, 10);

        let (count, counts) = result.compute_default_counts();
        assert_eq!(count, 0);
        assert!(counts.is_empty());
        assert!(result.intersected_sample_ids(&[]).is_empty());
    }

    #[test]
    fn build_with_covariates_excluding_all_yields_empty_intersection() {
        // One phenotype with non-null samples, but the covariate bitmap is
        // empty -> intersection collapses to zero.
        let mut builder = builder_with_binary_phenotype(10, &[], &[1, 3]);
        builder.set_covariate_bitmap(Bitmap::new(), 0);
        let result = builder.build();

        assert_eq!(result.intersected_count(), 0);
        assert_eq!(
            result.global_intersection().before_intersection.covariate,
            0
        );

        let (count, counts) = result.compute_default_counts();
        assert_eq!(count, 0);
        assert_eq!(counts.len(), 1);
        assert_eq!(counts[0].non_null_count, 0);
        assert_eq!(counts[0].n_cases, Some(0));
        assert_eq!(counts[0].n_controls, Some(0));
    }

    #[test]
    fn build_with_zero_genotype_count_does_not_panic() {
        let mut builder = SampleIntersectionBuilder::new(0);
        builder.add_phenotype(PhenotypeNonNullInfo::from_binary(
            "p",
            0,
            &Bitmap::new(),
            &Bitmap::new(),
        ));
        let result = builder.build();
        assert_eq!(result.intersected_count(), 0);
        let (count, counts) = result.compute_default_counts();
        assert_eq!(count, 0);
        assert_eq!(counts.len(), 1);
        assert_eq!(counts[0].non_null_count, 0);
    }

    // -----------------------------------------------------------------
    // populate_from_phenotype_repo — error propagation from the repo
    // -----------------------------------------------------------------

    /// Repository whose every load method fails, to exercise the three `?`
    /// propagation points in `populate_from_phenotype_repo`.
    struct FailingPhenotypeRepo {
        sample_ids: Vec<String>,
    }

    impl crate::phenotype_repo::PhenotypeRepository for FailingPhenotypeRepo {
        fn get_binary_phenotypes(
            &self,
        ) -> Result<Vec<empiroar_core::phenotype::PhenotypeBitmap>, Box<dyn std::error::Error>>
        {
            // `populate_from_phenotype_repo` never calls the no-arg loader; only
            // the `_by_ids`, quantitative, and detect paths are exercised below.
            unreachable!("get_binary_phenotypes is not on any populate path")
        }

        fn get_binary_phenotypes_by_ids(
            &self,
            _ids: &[String],
        ) -> Result<Vec<empiroar_core::phenotype::PhenotypeBitmap>, Box<dyn std::error::Error>>
        {
            Err("boom-binary".into())
        }

        fn get_quantitative_phenotypes(
            &self,
            _ids: &[String],
        ) -> Result<
            std::collections::HashMap<String, (ndarray::Array1<f64>, Vec<bool>)>,
            Box<dyn std::error::Error>,
        > {
            Err("boom-quant".into())
        }

        fn supports_quantitative_traits(&self) -> bool {
            true
        }

        fn get_original_sample_ids(&self) -> &[String] {
            &self.sample_ids
        }

        fn detect_and_load_phenotypes(
            &self,
            _ids: &[String],
        ) -> Result<PhenotypeLoadResult, Box<dyn std::error::Error>> {
            Err("boom-detect".into())
        }
    }

    #[test]
    fn populate_propagates_binary_path_error() {
        let repo = FailingPhenotypeRepo {
            sample_ids: vec!["s0".to_string()],
        };
        let mut builder = SampleIntersectionBuilder::new(1);
        let err = builder
            .populate_from_phenotype_repo(&repo, &["p".to_string()], Some(PhenotypeType::Binary))
            .expect_err("explicit Binary path must propagate repo error");
        assert!(err.to_string().contains("boom-binary"));
    }

    #[test]
    fn populate_propagates_quantitative_path_error() {
        let repo = FailingPhenotypeRepo {
            sample_ids: vec!["s0".to_string()],
        };
        let mut builder = SampleIntersectionBuilder::new(1);
        let err = builder
            .populate_from_phenotype_repo(
                &repo,
                &["p".to_string()],
                Some(PhenotypeType::Quantitative),
            )
            .expect_err("explicit Quantitative path must propagate repo error");
        assert!(err.to_string().contains("boom-quant"));
    }

    #[test]
    fn populate_propagates_auto_detect_path_error() {
        let repo = FailingPhenotypeRepo {
            sample_ids: vec!["s0".to_string()],
        };
        let mut builder = SampleIntersectionBuilder::new(1);
        let err = builder
            .populate_from_phenotype_repo(&repo, &["p".to_string()], None)
            .expect_err("auto-detect path must propagate repo error");
        assert!(err.to_string().contains("boom-detect"));
    }
}
