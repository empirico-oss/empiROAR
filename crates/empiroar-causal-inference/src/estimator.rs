//! The estimator seams.
//!
//! Two traits rather than one, because single-dataset and multi-dataset MR take
//! genuinely different inputs. [`MrEstimator`] sees one harmonized instrument
//! set; [`MultiEnvMrEstimator`] sees an [`EnvironmentSet`] and can exploit the
//! *disagreement* between datasets, which is the whole basis of invariance-based
//! estimation. Forcing both through one signature would mean every ordinary
//! estimator taking a collection it must assert has length one.
//!
//! The bridge between them is an adapter that lifts an [`MrEstimator`] to
//! multiple environments by pooling (either pool the statistics then estimate,
//! or estimate per dataset then pool). That makes the conventional multi-dataset
//! strategies peers of the invariance-based ones rather than special cases.
//!
//! What the two traits *do* share — an identifier and whether they need LD — is
//! [`MethodIdentity`], not restated here. Both declared it independently until
//! that trait existed, along with the network seam and the selectors, which meant
//! four copies of the same `requires_ld` default and no single type
//! [`MethodHandle`](crate::registry::MethodHandle) could ask.

use std::sync::Arc;

#[cfg(test)]
use crate::data::{ExposureAssociations, OutcomeAssociations};
use crate::data::{HarmonizedInstruments, MrDataset};
use crate::error::{CausalError, CausalErrorKind};
use crate::estimate::MrEstimate;
use crate::ld_source::LdMatrix;
use crate::method::MethodIdentity;

/// One heterogeneous dataset: an instrument set plus the study size behind it.
#[derive(Debug, Clone, PartialEq)]
pub struct Environment {
    id: Arc<str>,
    instruments: HarmonizedInstruments,
    ld: Option<LdMatrix>,
}

impl Environment {
    pub fn new(id: Arc<str>, instruments: HarmonizedInstruments, ld: Option<LdMatrix>) -> Self {
        Environment {
            id,
            instruments,
            ld,
        }
    }

    pub fn id(&self) -> &Arc<str> {
        &self.id
    }

    pub fn instruments(&self) -> &HarmonizedInstruments {
        &self.instruments
    }

    pub fn dataset(&self) -> MrDataset<'_> {
        self.instruments.dataset(self.ld.as_ref())
    }

    /// Study size for this dataset, taken as the largest outcome sample size
    /// across its instruments.
    ///
    /// The maximum rather than the mean: per-variant sample sizes vary with
    /// missingness, and the study's size is what the between-dataset weight
    /// `w = N_e / N` is meant to express.
    pub fn n_total(&self) -> f64 {
        self.instruments
            .dataset(None)
            .n_outcome()
            .iter()
            .copied()
            .fold(0.0, f64::max)
    }
}

/// Several heterogeneous datasets over a **shared** instrument set.
///
/// # Why the instrument set must be shared
///
/// Invariance-based estimation asks whether one causal effect explains every
/// dataset at once. Its objective sums a per-instrument residual across
/// datasets, and its instrument filter admits or rejects an instrument on the
/// evidence from all of them together. Both require that index `j` mean the same
/// variant in every dataset. Alignment is therefore a construction-time
/// invariant here, not something each estimator re-checks — an unaligned set
/// would produce a confident number computed from mismatched rows.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvironmentSet {
    environments: Vec<Environment>,
}

impl EnvironmentSet {
    /// Assemble, validating that every dataset covers the same instruments,
    /// exposures, and outcome in the same order.
    pub fn new(environments: Vec<Environment>) -> Result<Self, CausalError> {
        let first = environments.first().ok_or_else(|| {
            CausalError::analysis(
                CausalErrorKind::IncompatibleMatrixDimensions,
                "an environment set needs at least one dataset",
            )
        })?;

        let reference = first.instruments();
        for environment in &environments[1..] {
            let candidate = environment.instruments();
            if candidate.variants() != reference.variants() {
                return Err(CausalError::analysis(
                    CausalErrorKind::IncompatibleMatrixDimensions,
                    format!(
                        "dataset '{}' covers {} instruments against '{}''s {}, or in a \
                         different order; invariance estimation requires one shared, \
                         identically ordered instrument set",
                        environment.id(),
                        candidate.n_instruments(),
                        first.id(),
                        reference.n_instruments()
                    ),
                ));
            }
            if candidate.exposure_ids() != reference.exposure_ids() {
                return Err(CausalError::analysis(
                    CausalErrorKind::IncompatibleMatrixDimensions,
                    format!(
                        "dataset '{}' exposes {:?} against '{}''s {:?}",
                        environment.id(),
                        candidate.exposure_ids(),
                        first.id(),
                        reference.exposure_ids()
                    ),
                ));
            }
            if candidate.outcome_id() != reference.outcome_id() {
                return Err(CausalError::analysis(
                    CausalErrorKind::IncompatibleMatrixDimensions,
                    format!(
                        "dataset '{}' targets outcome '{}' against '{}''s '{}'",
                        environment.id(),
                        candidate.outcome_id(),
                        first.id(),
                        reference.outcome_id()
                    ),
                ));
            }
        }

        Ok(EnvironmentSet { environments })
    }

    pub fn n_environments(&self) -> usize {
        self.environments.len()
    }

    pub fn environments(&self) -> &[Environment] {
        &self.environments
    }

    /// Instruments per dataset, shared by construction.
    pub fn n_instruments(&self) -> usize {
        self.environments
            .first()
            .map(|e| e.instruments().n_instruments())
            .unwrap_or(0)
    }

    pub fn n_exposures(&self) -> usize {
        self.environments
            .first()
            .map(|e| e.instruments().n_exposures())
            .unwrap_or(0)
    }

    /// Between-dataset weights `w_e = N_e / sum(N)`, summing to 1.
    ///
    /// Falls back to equal weights when no dataset reports a positive size,
    /// which is the only sane reading of "sizes unknown" and keeps the weights a
    /// valid distribution rather than producing NaNs downstream.
    pub fn weights(&self) -> Vec<f64> {
        let sizes: Vec<f64> = self.environments.iter().map(Environment::n_total).collect();
        let total: f64 = sizes.iter().sum();
        if total > 0.0 {
            sizes.iter().map(|n| n / total).collect()
        } else {
            let equal = 1.0 / self.environments.len() as f64;
            vec![equal; self.environments.len()]
        }
    }

    /// Reject sets too small for a method that needs several datasets.
    ///
    /// Invariance across a single dataset is vacuous: with one environment there
    /// is nothing for the penalty to disagree with, so a method requiring
    /// heterogeneity must refuse rather than silently degrade to ordinary
    /// weighted regression.
    pub fn require_at_least(
        &self,
        minimum: usize,
        method_id: &'static str,
    ) -> Result<(), CausalError> {
        if self.n_environments() < minimum {
            return Err(CausalError::InvalidParameter {
                method_id,
                parameter: "environments",
                detail: format!(
                    "needs at least {minimum} heterogeneous datasets, got {}",
                    self.n_environments()
                ),
            });
        }
        Ok(())
    }
}

/// Estimates a causal effect from one harmonized instrument set.
///
/// Implementations are pure value-in / value-out and carry no per-call state;
/// parameters live on the implementor, which is what lets the registry build a
/// configured estimator once and share it across pairs.
pub trait MrEstimator: MethodIdentity {
    fn fit(&self, data: &MrDataset<'_>) -> Result<MrEstimate, CausalError>;
}

/// Estimates a causal effect from several heterogeneous datasets at once.
pub trait MultiEnvMrEstimator: MethodIdentity {
    /// Smallest number of datasets this method is meaningful for.
    fn minimum_environments(&self) -> usize {
        2
    }

    fn fit(&self, environments: &EnvironmentSet) -> Result<MrEstimate, CausalError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::{array, Array2};

    fn ids(names: &[&str]) -> Vec<Arc<str>> {
        names.iter().map(|n| Arc::from(*n)).collect()
    }

    fn instruments(variants: &[&str], outcome: &str, n_outcome: f64) -> HarmonizedInstruments {
        let j = variants.len();
        HarmonizedInstruments::new(
            ids(variants),
            ids(&["exposure"]),
            Arc::from(outcome),
            ExposureAssociations::new(
                Array2::from_shape_vec((j, 1), vec![0.2; j]).expect("shape"),
                Array2::from_shape_vec((j, 1), vec![0.02; j]).expect("shape"),
                Array2::from_shape_vec((j, 1), vec![10_000.0; j]).expect("shape"),
            )
            .expect("exposure shapes agree"),
            OutcomeAssociations::new(
                ndarray::Array1::from_vec(vec![0.1; j]),
                ndarray::Array1::from_vec(vec![0.01; j]),
                ndarray::Array1::from_vec(vec![n_outcome; j]),
            )
            .expect("outcome shapes agree"),
        )
        .expect("valid instruments")
    }

    fn environment(id: &str, variants: &[&str], n_outcome: f64) -> Environment {
        Environment::new(Arc::from(id), instruments(variants, "cad", n_outcome), None)
    }

    #[test]
    fn a_set_reports_its_shared_dimensions() {
        let set = EnvironmentSet::new(vec![
            environment("eur", &["1:100:A:G", "1:200:C:T"], 100_000.0),
            environment("eas", &["1:100:A:G", "1:200:C:T"], 50_000.0),
        ])
        .expect("aligned set");

        assert_eq!(set.n_environments(), 2);
        assert_eq!(set.n_instruments(), 2);
        assert_eq!(set.n_exposures(), 1);
    }

    #[test]
    fn an_empty_set_is_rejected() {
        let err = EnvironmentSet::new(vec![]).expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
    }

    /// Different instrument counts across datasets means index `j` does not
    /// refer to the same variant everywhere, which silently corrupts the
    /// per-instrument residual the objective sums.
    #[test]
    fn datasets_covering_different_instruments_are_rejected() {
        let err = EnvironmentSet::new(vec![
            environment("eur", &["1:100:A:G", "1:200:C:T"], 100_000.0),
            environment("eas", &["1:100:A:G"], 50_000.0),
        ])
        .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("eas"), "{err}");
    }

    /// Same variants, different order is just as wrong as a different set, and
    /// much harder to spot by eye.
    #[test]
    fn datasets_with_reordered_instruments_are_rejected() {
        let err = EnvironmentSet::new(vec![
            environment("eur", &["1:100:A:G", "1:200:C:T"], 100_000.0),
            environment("eas", &["1:200:C:T", "1:100:A:G"], 50_000.0),
        ])
        .expect_err("must reject");
        assert!(err.to_string().contains("different order"), "{err}");
    }

    #[test]
    fn datasets_targeting_different_outcomes_are_rejected() {
        let err = EnvironmentSet::new(vec![
            Environment::new(
                Arc::from("eur"),
                instruments(&["1:100:A:G"], "cad", 100_000.0),
                None,
            ),
            Environment::new(
                Arc::from("eas"),
                instruments(&["1:100:A:G"], "stroke", 50_000.0),
                None,
            ),
        ])
        .expect_err("must reject");
        assert!(err.to_string().contains("stroke"), "{err}");
    }

    #[test]
    fn weights_are_proportional_to_study_size_and_sum_to_one() {
        let set = EnvironmentSet::new(vec![
            environment("eur", &["1:100:A:G"], 150_000.0),
            environment("eas", &["1:100:A:G"], 50_000.0),
        ])
        .expect("aligned set");

        let weights = set.weights();
        assert_abs_diff_eq!(weights[0], 0.75, epsilon = 1e-12);
        assert_abs_diff_eq!(weights[1], 0.25, epsilon = 1e-12);
        assert_abs_diff_eq!(weights.iter().sum::<f64>(), 1.0, epsilon = 1e-12);
    }

    /// Unknown sizes must yield a valid distribution, not NaNs.
    #[test]
    fn unknown_study_sizes_fall_back_to_equal_weights() {
        let set = EnvironmentSet::new(vec![
            environment("a", &["1:100:A:G"], 0.0),
            environment("b", &["1:100:A:G"], 0.0),
        ])
        .expect("aligned set");

        let weights = set.weights();
        assert_abs_diff_eq!(weights[0], 0.5, epsilon = 1e-12);
        assert_abs_diff_eq!(weights.iter().sum::<f64>(), 1.0, epsilon = 1e-12);
    }

    /// Invariance across one dataset is vacuous, so a method needing
    /// heterogeneity must refuse rather than degrade to weighted regression.
    #[test]
    fn a_single_dataset_is_refused_by_methods_that_need_heterogeneity() {
        let set = EnvironmentSet::new(vec![environment("eur", &["1:100:A:G"], 100_000.0)])
            .expect("aligned set");

        let err = set.require_at_least(2, "eills").expect_err("must reject");
        assert!(matches!(
            err,
            CausalError::InvalidParameter {
                method_id: "eills",
                parameter: "environments",
                ..
            }
        ));
        assert!(err.to_string().contains("at least 2"), "{err}");

        set.require_at_least(1, "eills").expect("one is enough");
    }

    /// Study size is the maximum per-variant outcome N, not the mean: per-variant
    /// sizes vary with missingness and the study's size is what the weight means.
    #[test]
    fn study_size_is_the_largest_per_variant_sample_size() {
        let uneven = HarmonizedInstruments::new(
            ids(&["a", "b"]),
            ids(&["exposure"]),
            Arc::from("cad"),
            ExposureAssociations::new(
                Array2::from_shape_vec((2, 1), vec![0.2, 0.2]).expect("shape"),
                Array2::from_shape_vec((2, 1), vec![0.02, 0.02]).expect("shape"),
                Array2::from_shape_vec((2, 1), vec![1.0, 1.0]).expect("shape"),
            )
            .expect("exposure shapes agree"),
            OutcomeAssociations::new(
                array![0.1, 0.1],
                array![0.01, 0.01],
                array![90_000.0, 100_000.0],
            )
            .expect("outcome shapes agree"),
        )
        .expect("valid instruments");

        let environment = Environment::new(Arc::from("eur"), uneven, None);
        assert_abs_diff_eq!(environment.n_total(), 100_000.0, epsilon = 1e-12);
    }
}
