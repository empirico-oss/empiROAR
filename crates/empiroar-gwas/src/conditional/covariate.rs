//! Conditioning covariate model and covariate-repository decorator.
//!
//! Stepwise conditional analysis conditions each round of GWAS on the lead
//! variants selected in prior rounds by treating their per-sample dosages as
//! additional covariate columns. Rather than modifying every statistical
//! method, we append these dosage columns to the covariate design matrix at
//! the single seam where covariates enter the runner: the
//! [`CovariateRepository`]. The [`ConditioningCovariateRepository`] wraps an
//! inner repository and appends one numeric column per conditioning variant to
//! the aligned covariate DataFrame; `dataframe_to_design_matrix` then picks
//! them up automatically as ordinary numeric covariates.

use std::error::Error;

use polars::prelude::*;

use empiroar_repos::covariate_repo::{
    CovariateRepository, CovariateSampleCompleteness, CovariateValidationResult,
};

/// A single lead variant used to condition subsequent rounds of analysis.
///
/// The dosage vector is aligned to the genotype dataset's master sample order
/// (the same order the runner uses for `master_sample_ids`). Missing genotypes
/// are mean-imputed at extraction time so every sample carries a finite value
/// and no samples are dropped across rounds.
#[derive(Debug, Clone)]
pub struct ConditioningCovariate {
    /// Variant id (`chr:pos:ref:alt`) of the conditioning lead.
    pub variant_id: String,
    /// Per-sample dosage (`0..=2`, mean-imputed for missing), aligned to the
    /// dataset master sample order.
    pub dosage: Vec<f64>,
}

impl ConditioningCovariate {
    /// Design-matrix column name for this conditioning variant. Prefixed to
    /// avoid collisions with user covariate names.
    pub fn column_name(&self) -> String {
        format!("cond::{}", self.variant_id)
    }
}

/// Covariate repository decorator that appends conditioning dosage columns.
///
/// Delegates every trait method to the inner repository, then splices the
/// conditioning columns onto the aligned DataFrames. The appended columns are
/// aligned to `master_sample_ids` by re-ordering through the runner-owned
/// `sample_id_column`, mirroring how `dataframe_to_design_matrix` maps rows.
pub struct ConditioningCovariateRepository {
    inner: Box<dyn CovariateRepository>,
    /// Master sample order the dosage vectors are aligned to. This is the
    /// genotype dataset sample order captured at conditioning-covariate
    /// extraction time.
    dataset_sample_ids: Vec<String>,
    sample_id_column: String,
    conditioning: Vec<ConditioningCovariate>,
}

impl ConditioningCovariateRepository {
    /// Wrap `inner`, appending the given conditioning columns. `dataset_sample_ids`
    /// must match the order the dosage vectors were extracted in.
    pub fn new(
        inner: Box<dyn CovariateRepository>,
        dataset_sample_ids: Vec<String>,
        sample_id_column: String,
        conditioning: Vec<ConditioningCovariate>,
    ) -> Self {
        Self {
            inner,
            dataset_sample_ids,
            sample_id_column,
            conditioning,
        }
    }

    /// Append conditioning columns to `df`, reindexing each column so its
    /// values line up with the sample ids present in `df`'s `sample_id_column`.
    fn append_conditioning(&self, mut df: DataFrame) -> Result<DataFrame, Box<dyn Error>> {
        if self.conditioning.is_empty() {
            return Ok(df);
        }

        // Map dataset sample id -> index into the dosage vectors.
        let dataset_index: std::collections::HashMap<&str, usize> = self
            .dataset_sample_ids
            .iter()
            .enumerate()
            .map(|(idx, id)| (id.as_str(), idx))
            .collect();

        let id_column = df.column(&self.sample_id_column)?;
        let df_sample_ids = empiroar_identity::sample_utils::extract_sample_ids(id_column)?;

        for cond in &self.conditioning {
            let mut values: Vec<f64> = Vec::with_capacity(df_sample_ids.len());
            for sample_id in &df_sample_ids {
                // A covariate-frame sample must be present in the dataset sample
                // order the dosage vector was aligned to; otherwise there is no
                // dosage for it. In intersection-aligned runs this never happens.
                // Rather than fall back to NaN — which silently poisons the whole
                // design matrix column — fail loudly with the offending sample id.
                let value = dataset_index
                    .get(sample_id.as_str())
                    .and_then(|&idx| cond.dosage.get(idx).copied())
                    .ok_or_else(|| -> Box<dyn Error> {
                        format!(
                            "conditioning variant {}: no aligned dosage for covariate-frame sample '{}' \
                             (absent from the dataset sample order). Covariate and genotype samples must \
                             be intersection-aligned.",
                            cond.variant_id, sample_id
                        )
                        .into()
                    })?;
                if !value.is_finite() {
                    return Err(format!(
                        "conditioning variant {}: non-finite aligned dosage for sample '{}'; \
                         dosages must be finite (missing genotypes are mean-imputed at extraction).",
                        cond.variant_id, sample_id
                    )
                    .into());
                }
                values.push(value);
            }
            let series = Series::new(cond.column_name().into(), values);
            df.with_column(series.into())?;
        }

        Ok(df)
    }
}

impl CovariateRepository for ConditioningCovariateRepository {
    fn get_covariates(&self) -> Result<DataFrame, Box<dyn Error>> {
        let df = self.inner.get_covariates()?;
        self.append_conditioning(df)
    }

    fn get_aligned_covariates(
        &self,
        master_sample_ids: &[String],
    ) -> Result<DataFrame, Box<dyn Error>> {
        let df = self.inner.get_aligned_covariates(master_sample_ids)?;
        self.append_conditioning(df)
    }

    fn get_original_sample_ids(&self) -> &[String] {
        self.inner.get_original_sample_ids()
    }

    fn get_available_sample_ids(&self) -> Result<Vec<String>, Box<dyn Error>> {
        self.inner.get_available_sample_ids()
    }

    fn validate_covariates(&self) -> Result<CovariateValidationResult, Box<dyn Error>> {
        let mut validation = self.inner.validate_covariates()?;
        for cond in &self.conditioning {
            validation.found.push(cond.column_name());
        }
        Ok(validation)
    }

    fn sample_id_column(&self) -> &str {
        &self.sample_id_column
    }

    /// Conditioning dosages are finite by construction, so completeness is a
    /// property of the user covariates alone.
    fn sample_completeness(
        &self,
        universe: &[String],
        used_columns: &[String],
    ) -> Result<CovariateSampleCompleteness, Box<dyn Error>> {
        self.inner.sample_completeness(universe, used_columns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_repos::covariate_repo::NullCovariateRepository;

    fn ids(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("s{i}")).collect()
    }

    #[test]
    fn appends_conditioning_column_aligned_to_sample_ids() {
        let sample_ids = ids(3);
        let inner = Box::new(NullCovariateRepository::new(
            sample_ids.clone(),
            "person_id",
        ));
        let cond = ConditioningCovariate {
            variant_id: "chr1:100:A:G".to_string(),
            dosage: vec![0.0, 1.0, 2.0],
        };
        let repo = ConditioningCovariateRepository::new(
            inner,
            sample_ids.clone(),
            "person_id".to_string(),
            vec![cond.clone()],
        );

        let df = repo.get_aligned_covariates(&sample_ids).expect("aligned");
        let col = df.column(&cond.column_name()).expect("cond column");
        let values: Vec<f64> = col.f64().expect("f64").no_null_iter().collect::<Vec<_>>();
        assert_eq!(values, vec![0.0, 1.0, 2.0]);
    }

    #[test]
    fn missing_dataset_sample_is_a_hard_error() {
        // Covariate frame carries a sample ('s2') that is absent from the
        // dataset sample order the dosage was aligned to, so no dosage exists
        // for it. This must error rather than silently inject NaN.
        let dataset_sample_ids = vec!["s0".to_string(), "s1".to_string()];
        let cov_sample_ids = ids(3);
        let inner = Box::new(NullCovariateRepository::new(
            cov_sample_ids.clone(),
            "person_id",
        ));
        let cond = ConditioningCovariate {
            variant_id: "chr1:100:A:G".to_string(),
            dosage: vec![0.0, 1.0],
        };
        let repo = ConditioningCovariateRepository::new(
            inner,
            dataset_sample_ids,
            "person_id".to_string(),
            vec![cond],
        );

        let err = repo
            .get_aligned_covariates(&cov_sample_ids)
            .expect_err("missing dataset sample must be an error");
        let msg = err.to_string();
        assert!(
            msg.contains("s2"),
            "error should name the offending sample: {msg}"
        );
        assert!(msg.contains("no aligned dosage"), "unexpected error: {msg}");
    }

    #[test]
    fn non_finite_dosage_is_a_hard_error() {
        let sample_ids = ids(2);
        let inner = Box::new(NullCovariateRepository::new(
            sample_ids.clone(),
            "person_id",
        ));
        let cond = ConditioningCovariate {
            variant_id: "chr1:100:A:G".to_string(),
            dosage: vec![0.0, f64::NAN],
        };
        let repo = ConditioningCovariateRepository::new(
            inner,
            sample_ids.clone(),
            "person_id".to_string(),
            vec![cond],
        );

        let err = repo
            .get_aligned_covariates(&sample_ids)
            .expect_err("non-finite dosage must be an error");
        assert!(
            err.to_string().contains("non-finite"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn sample_completeness_delegates_without_splicing_dosages() {
        // 's2' has no aligned dosage, so splicing conditioning columns would
        // error; delegation must answer from the inner repository alone.
        let universe = ids(3);
        let inner = Box::new(NullCovariateRepository::new(universe.clone(), "person_id"));
        let cond = ConditioningCovariate {
            variant_id: "chr1:100:A:G".to_string(),
            dosage: vec![0.0, 1.0],
        };
        let repo = ConditioningCovariateRepository::new(
            inner,
            ids(2),
            "person_id".to_string(),
            vec![cond],
        );

        let completeness = repo
            .sample_completeness(&universe, &["age".to_string()])
            .expect("completeness");
        assert!(completeness.is_complete());
    }

    #[test]
    fn validate_reports_conditioning_columns_as_found() {
        let sample_ids = ids(2);
        let inner = Box::new(NullCovariateRepository::new(
            sample_ids.clone(),
            "person_id",
        ));
        let cond = ConditioningCovariate {
            variant_id: "chr1:100:A:G".to_string(),
            dosage: vec![0.0, 1.0],
        };
        let repo = ConditioningCovariateRepository::new(
            inner,
            sample_ids,
            "person_id".to_string(),
            vec![cond.clone()],
        );
        let validation = repo.validate_covariates().expect("validate");
        assert!(validation.found.contains(&cond.column_name()));
    }
}
