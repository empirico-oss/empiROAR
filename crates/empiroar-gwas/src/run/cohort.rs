//! Analysis cohort, covariate completeness, and sample-set member union.

use std::error::Error;

use croaring::Bitmap;

use empiroar_identity::sample_set_config::{
    resolve_sample_set_configs, MultiAncestrySampleSetConfig,
};
use empiroar_identity::sample_utils::{SampleIndex, SampleSet};
use empiroar_repos::covariate_repo::{
    CompleteCovariateCohort, CovariateMissingnessMetadata, CovariateRepository,
    CovariateSampleCompleteness, CovariateUniverse, MissingCovariatePolicy,
};

use super::GwasConfig;

/// Analysis cohort for covariate completeness: genotype ∩ phenotype-available
/// ∩ (sample-set members, when configured).
///
/// Samples that cannot enter any model even with complete covariates (no
/// phenotype, or outside every active sample set) are out of scope and must
/// not trigger the default incomplete-covariate error.
pub(crate) fn analysis_cohort(
    genotype_sample_ids: &[String],
    phenotype_available: &Bitmap,
    sample_set_members: Option<&Bitmap>,
) -> CovariateUniverse {
    ids_within(
        genotype_sample_ids,
        Some(phenotype_available),
        sample_set_members,
    )
}

/// Genotype ids, in genotype order, inside each given master-index mask.
fn ids_within(
    genotype_sample_ids: &[String],
    phenotype_available: Option<&Bitmap>,
    sample_set_members: Option<&Bitmap>,
) -> CovariateUniverse {
    let inside = |mask: Option<&Bitmap>, idx: usize| mask.is_none_or(|m| m.contains(idx as u32));
    let ids: Vec<String> = genotype_sample_ids
        .iter()
        .enumerate()
        .filter(|(idx, _)| inside(sample_set_members, *idx) && inside(phenotype_available, *idx))
        .map(|(_, id)| id.clone())
        .collect();
    CovariateUniverse::from_analysis_cohort(ids)
}

/// Covariate completeness of every sample-set member, scanned before
/// phenotype availability is known.
///
/// Completeness is a per-sample fact, so restricting this scan to the
/// analysis cohort later equals scanning that cohort. Its complete samples
/// restrict the phenotype counts the availability stream takes, which then
/// equal counts over the analysis cohort's complete samples.
pub(crate) struct CandidateCovariateCohort<'a> {
    completeness: CovariateSampleCompleteness,
    complete_mask: Bitmap,
    genotype_sample_ids: &'a [String],
    sample_sets: &'a [SampleSet],
    sample_set_members: Option<Bitmap>,
}

impl<'a> CandidateCovariateCohort<'a> {
    /// Scan every genotype sample in some sample set; every genotype sample
    /// when `sample_sets` is empty.
    pub(crate) fn scan(
        cov_repo: &dyn CovariateRepository,
        used_columns: &[String],
        genotype_sample_ids: &'a [String],
        sample_sets: &'a [SampleSet],
        index: &SampleIndex,
    ) -> Result<Self, Box<dyn Error>> {
        let sample_set_members =
            (!sample_sets.is_empty()).then(|| sample_set_member_union(sample_sets));
        let candidates = ids_within(genotype_sample_ids, None, sample_set_members.as_ref());
        let completeness = cov_repo.sample_completeness(candidates.as_slice(), used_columns)?;
        let complete_mask = master_index_mask(completeness.complete_ids(), index)?;
        Ok(Self {
            completeness,
            complete_mask,
            genotype_sample_ids,
            sample_sets,
            sample_set_members,
        })
    }

    /// Candidates with complete used covariates, in master-index space.
    pub(crate) fn complete_mask(&self) -> &Bitmap {
        &self.complete_mask
    }

    /// Resolve the analysis cohort's completeness under `policy`.
    pub(crate) fn resolve(
        self,
        phenotype_available: &Bitmap,
        policy: MissingCovariatePolicy,
    ) -> Result<ResolvedCovariateCohort, Box<dyn Error>> {
        let universe = analysis_cohort(
            self.genotype_sample_ids,
            phenotype_available,
            self.sample_set_members.as_ref(),
        );
        resolve_complete_covariate_cohort(
            self.completeness.restrict_to(universe.as_slice()),
            policy,
            self.genotype_sample_ids,
            self.sample_sets,
        )
    }
}

/// Resolve `--sample-set-config` / `--sample-set` into configs, or `None` when
/// the run has neither.
pub(crate) fn resolve_configured_sample_sets(
    config: &GwasConfig,
) -> Result<Option<Vec<MultiAncestrySampleSetConfig>>, Box<dyn Error>> {
    if config.sample_set_config_file.is_none() && config.cli_sample_sets.is_empty() {
        return Ok(None);
    }
    let configs = resolve_sample_set_configs(
        config.sample_set_config_file.as_deref(),
        &config.cli_sample_sets,
    )?;
    if configs.is_empty() {
        return Err("No sample sets configured. Use --sample-set-config or --sample-set".into());
    }
    Ok(Some(configs))
}

/// Master indices belonging to at least one sample set.
fn sample_set_member_union(sample_sets: &[SampleSet]) -> Bitmap {
    let mut union = Bitmap::new();
    for sample_set in sample_sets {
        union |= &sample_set.samples;
    }
    union
}

/// `sample_ids` as a bitmap in master-index space.
pub(crate) fn master_index_mask(
    sample_ids: &[String],
    index: &SampleIndex,
) -> Result<Bitmap, Box<dyn Error>> {
    let indices = sample_ids
        .iter()
        .map(|id| {
            index
                .get_index(id)
                .ok_or_else(|| format!("Sample '{id}' is not in the genotype sample index"))
        })
        .collect::<Result<Vec<u32>, _>>()?;
    let mut mask = Bitmap::new();
    mask.add_many(&indices);
    Ok(mask)
}

/// The run's complete-covariate cohort and each sample set's missingness.
pub(crate) struct ResolvedCovariateCohort {
    pub(crate) cohort: CompleteCovariateCohort,
    /// Parallel to the sample sets, or one entry for the implicit `all_samples` set.
    pub(crate) missingness: Vec<CovariateMissingnessMetadata>,
}

/// Resolve the analysis cohort's covariate completeness under `policy`.
///
/// Each sample set's restriction of the scan is its sidecar metadata and
/// decides whether the error or drop warning names it. Every analysis-cohort
/// sample belongs to some set, so the scan is incomplete exactly when some set
/// is. Without sample sets the run is the implicit `all_samples` set.
pub(crate) fn resolve_complete_covariate_cohort(
    completeness: CovariateSampleCompleteness,
    policy: MissingCovariatePolicy,
    genotype_sample_ids: &[String],
    sample_sets: &[SampleSet],
) -> Result<ResolvedCovariateCohort, Box<dyn Error>> {
    if sample_sets.is_empty() {
        let cohort = policy.resolve_for(&["all_samples"], completeness)?;
        let missingness = vec![CovariateMissingnessMetadata::from(&cohort)];
        return Ok(ResolvedCovariateCohort {
            cohort,
            missingness,
        });
    }
    let mut missingness = Vec::with_capacity(sample_sets.len());
    let mut incomplete_sets = Vec::new();
    for ss in sample_sets {
        let member_ids: Vec<String> = ss
            .samples
            .iter()
            .filter_map(|idx| genotype_sample_ids.get(idx as usize).cloned())
            .collect();
        let restricted = completeness.restrict_to(&member_ids);
        if !restricted.is_complete() {
            incomplete_sets.push(ss.sample_set_id.as_str());
        }
        missingness.push(CovariateMissingnessMetadata::from(&restricted));
    }
    let cohort = policy.resolve_for(&incomplete_sets, completeness)?;
    Ok(ResolvedCovariateCohort {
        cohort,
        missingness,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_repos::covariate_repo::ParquetCovariateRepository;
    use polars::prelude::*;

    fn ids(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("s{i}")).collect()
    }

    /// Eight genotype samples. s1 has a null `age`, s5 has no row, s7 has a
    /// null `pc` and no phenotype.
    fn covariates(dir: &std::path::Path) -> ParquetCovariateRepository {
        let mut frame = df!(
            "person_id" => ["s0", "s1", "s2", "s3", "s4", "s6", "s7"],
            "age" => [Some(1.0), None, Some(3.0), Some(4.0), Some(5.0), Some(7.0), Some(8.0)],
            "pc" => [Some(0.1), Some(0.2), Some(0.3), Some(0.4), Some(0.5), Some(0.7), None],
        )
        .unwrap();
        let path = dir.join("cov.parquet");
        ParquetWriter::new(std::fs::File::create(&path).unwrap())
            .finish(&mut frame)
            .unwrap();
        ParquetCovariateRepository::new_with_covariates(
            &path,
            ids(8),
            Some("person_id".to_string()),
            Some(vec!["age".to_string(), "pc".to_string()]),
        )
    }

    /// Scanning every member and restricting to the analysis cohort later
    /// gives the cohort, missingness and policy outcome that scanning the
    /// analysis cohort directly gives.
    #[test]
    fn candidate_scan_resolves_like_a_scan_of_the_analysis_cohort() {
        let temp = tempfile::tempdir().unwrap();
        let repo = covariates(temp.path());
        let genotype = ids(8);
        let index = SampleIndex::from_borrowed(&genotype);
        let used = ["age".to_string(), "pc".to_string()];
        let sample_sets = [
            SampleSet::from_indices(&[0, 1, 2, 3], "A".to_string()),
            SampleSet::from_indices(&[4, 5, 6, 7], "B".to_string()),
        ];
        let members = sample_set_member_union(&sample_sets);
        let phenotype_available = Bitmap::of(&[0, 1, 2, 4, 5, 6]);

        for policy in [
            MissingCovariatePolicy::DropIncomplete,
            MissingCovariatePolicy::ErrorOnIncomplete,
        ] {
            let candidates =
                CandidateCovariateCohort::scan(&repo, &used, &genotype, &sample_sets, &index)
                    .unwrap();
            assert_eq!(
                candidates.complete_mask(),
                &Bitmap::of(&[0, 2, 3, 4, 6]),
                "s1, s5 and s7 are incomplete candidates"
            );
            let via_candidates = candidates.resolve(&phenotype_available, policy);

            let universe = analysis_cohort(&genotype, &phenotype_available, Some(&members));
            let direct = resolve_complete_covariate_cohort(
                repo.sample_completeness(universe.as_slice(), &used)
                    .unwrap(),
                policy,
                &genotype,
                &sample_sets,
            );
            match (via_candidates, direct) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(a.cohort.sample_ids(), b.cohort.sample_ids());
                    assert_eq!(a.cohort.sample_ids(), ["s0", "s2", "s4", "s6"]);
                    assert_eq!(a.missingness, b.missingness);
                }
                (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
                (a, b) => panic!(
                    "policy {policy:?} diverged: {:?} vs {:?}",
                    a.map(|r| r.missingness),
                    b.map(|r| r.missingness)
                ),
            }
        }
    }
}
