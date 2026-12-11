//! Covariate-sample completeness facts, policy, and sidecar metadata.
//!
//! Completeness answers which universe samples have a row and finite values
//! in every used covariate column. `get_available_sample_ids` keeps its
//! current meaning (has a row). Per-sample classification is retained so
//! [`CovariateSampleCompleteness::restrict_to`] can recompute counts for a
//! subset without rescanning parquet.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt;

/// Sample IDs completeness is evaluated against.
///
/// Construct this from the analysis cohort: samples that would enter the model
/// if their used covariates were complete. Callers compute it after intersecting
/// the command's other inputs (genotype or predictor, phenotype or response, and
/// any sample-set membership).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CovariateUniverse {
    sample_ids: Vec<String>,
}

impl CovariateUniverse {
    pub fn from_analysis_cohort(sample_ids: Vec<String>) -> Self {
        Self { sample_ids }
    }

    pub fn as_slice(&self) -> &[String] {
        &self.sample_ids
    }

    pub fn is_empty(&self) -> bool {
        self.sample_ids.is_empty()
    }

    pub fn len(&self) -> usize {
        self.sample_ids.len()
    }
}

/// Per-column null count for used covariates.
///
/// A missing row counts as null in every used column. `n_null` is serialized
/// even when zero.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CovariateColumnNullCount {
    pub name: String,
    pub n_null: usize,
}

/// Classification of one universe sample against used covariate columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SampleCompletenessKind {
    Complete,
    MissingRow,
    NonFiniteValue,
}

/// Per-sample facts needed to recompute completeness for a subset.
#[derive(Debug, Clone)]
pub(crate) struct SampleCompletenessEntry {
    pub id: String,
    pub kind: SampleCompletenessKind,
    /// Parallel to used columns: true if this sample counted as null in that column.
    pub column_null: Vec<bool>,
}

/// Immutable completeness facts for a sample universe against used covariate columns.
///
/// Counts are derived once from `samples` at construction.
#[derive(Debug, Clone)]
pub struct CovariateSampleCompleteness {
    /// Universe ∩ has_row ∩ all-finite used columns, preserving universe order.
    complete_ids: Vec<String>,
    n_missing_row: usize,
    /// Has a row and at least one non-finite used cell. Disjoint from `n_missing_row`.
    n_nonfinite_value: usize,
    /// `n_missing_row + n_nonfinite_value`.
    n_incomplete: usize,
    /// Used columns in input order. A missing row counts as null in every used column.
    column_null_counts: Vec<CovariateColumnNullCount>,
    samples: Vec<SampleCompletenessEntry>,
}

impl CovariateSampleCompleteness {
    pub(crate) fn from_classified(
        samples: Vec<SampleCompletenessEntry>,
        column_names: &[String],
    ) -> Self {
        let mut complete_ids = Vec::new();
        let mut n_missing_row = 0;
        let mut n_nonfinite_value = 0;
        let mut col_nulls = vec![0usize; column_names.len()];

        for sample in &samples {
            match sample.kind {
                SampleCompletenessKind::Complete => complete_ids.push(sample.id.clone()),
                SampleCompletenessKind::MissingRow => n_missing_row += 1,
                SampleCompletenessKind::NonFiniteValue => n_nonfinite_value += 1,
            }
            for (idx, &is_null) in sample.column_null.iter().enumerate() {
                if is_null {
                    col_nulls[idx] += 1;
                }
            }
        }

        Self {
            complete_ids,
            n_missing_row,
            n_nonfinite_value,
            n_incomplete: n_missing_row + n_nonfinite_value,
            column_null_counts: column_names
                .iter()
                .zip(col_nulls)
                .map(|(name, n_null)| CovariateColumnNullCount {
                    name: name.clone(),
                    n_null,
                })
                .collect(),
            samples,
        }
    }

    /// Every universe ID is complete; used columns (if any) have `n_null = 0`.
    pub(crate) fn all_complete(universe: &[String], used_columns: &[String]) -> Self {
        let n_cols = used_columns.len();
        let samples = universe
            .iter()
            .map(|id| SampleCompletenessEntry {
                id: id.clone(),
                kind: SampleCompletenessKind::Complete,
                column_null: vec![false; n_cols],
            })
            .collect();
        Self::from_classified(samples, used_columns)
    }

    /// Every universe ID is a missing row; each used column counts every sample as null.
    pub(crate) fn all_missing_row(universe: &[String], used_columns: &[String]) -> Self {
        let n_cols = used_columns.len();
        let samples = universe
            .iter()
            .map(|id| SampleCompletenessEntry {
                id: id.clone(),
                kind: SampleCompletenessKind::MissingRow,
                column_null: vec![true; n_cols],
            })
            .collect();
        Self::from_classified(samples, used_columns)
    }

    /// Recompute counts for `subset_ids` without rescanning parquet.
    ///
    /// Incomplete IDs not in the subset are ignored. IDs not in the original
    /// universe are ignored. `complete_ids` preserves subset order.
    pub fn restrict_to(&self, subset_ids: &[String]) -> Self {
        let by_id: HashMap<&str, &SampleCompletenessEntry> = self
            .samples
            .iter()
            .map(|entry| (entry.id.as_str(), entry))
            .collect();
        let column_names: Vec<String> = self
            .column_null_counts
            .iter()
            .map(|c| c.name.clone())
            .collect();

        let mut seen: HashSet<&str> = HashSet::new();
        let mut samples = Vec::new();
        for id in subset_ids {
            if !seen.insert(id.as_str()) {
                continue;
            }
            let Some(entry) = by_id.get(id.as_str()) else {
                continue;
            };
            samples.push((*entry).clone());
        }

        Self::from_classified(samples, &column_names)
    }

    /// Universe samples with complete used covariates, in universe order.
    pub fn complete_ids(&self) -> &[String] {
        &self.complete_ids
    }

    pub fn is_complete(&self) -> bool {
        self.n_incomplete == 0
    }

    /// Incomplete-sample breakdown shared by the error and the drop warning.
    /// Does not include sample IDs.
    fn breakdown(&self) -> String {
        format!(
            "({} missing covariate row, {} non-finite covariate values). Per-column null counts: {}. Remaining complete samples: {}.",
            self.n_missing_row,
            self.n_nonfinite_value,
            format_column_null_counts(&self.column_null_counts),
            self.complete_ids.len(),
        )
    }
}

fn format_column_null_counts(counts: &[CovariateColumnNullCount]) -> String {
    if counts.is_empty() {
        return "none".to_string();
    }
    counts
        .iter()
        .map(|c| format!("{}={}", c.name, c.n_null))
        .collect::<Vec<_>>()
        .join(", ")
}

/// `sample set 'A'`, or `sample sets 'A', 'B'`.
fn sample_set_scope<S: AsRef<str>>(sample_set_ids: &[S]) -> String {
    let noun = if sample_set_ids.len() == 1 {
        "sample set"
    } else {
        "sample sets"
    };
    let quoted = sample_set_ids
        .iter()
        .map(|id| format!("'{}'", id.as_ref()))
        .collect::<Vec<_>>()
        .join(", ");
    format!("{noun} {quoted}")
}

/// Sidecar metadata for a sample set. Zeros are recorded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CovariateMissingnessMetadata {
    pub n_samples_dropped_missing_covariates: usize,
    pub n_samples_missing_covariate_row: usize,
    pub n_samples_nonfinite_covariate_values: usize,
    pub covariate_column_null_counts: Vec<CovariateColumnNullCount>,
}

impl From<&CovariateSampleCompleteness> for CovariateMissingnessMetadata {
    fn from(completeness: &CovariateSampleCompleteness) -> Self {
        Self {
            n_samples_dropped_missing_covariates: completeness.n_incomplete,
            n_samples_missing_covariate_row: completeness.n_missing_row,
            n_samples_nonfinite_covariate_values: completeness.n_nonfinite_value,
            covariate_column_null_counts: completeness.column_null_counts.clone(),
        }
    }
}

impl From<&CompleteCovariateCohort> for CovariateMissingnessMetadata {
    fn from(cohort: &CompleteCovariateCohort) -> Self {
        Self::from(&cohort.report)
    }
}

/// Policy for samples with incomplete covariates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingCovariatePolicy {
    ErrorOnIncomplete,
    DropIncomplete,
}

impl MissingCovariatePolicy {
    pub fn from_allow_missing(allow: bool) -> Self {
        if allow {
            Self::DropIncomplete
        } else {
            Self::ErrorOnIncomplete
        }
    }

    /// Resolve `completeness` under this policy.
    ///
    /// `sample_set_ids` are the sample sets holding its incomplete samples, and
    /// are what the error and the drop warning name. The warning is logged
    /// only when a sample is dropped.
    pub fn resolve_for(
        self,
        sample_set_ids: &[&str],
        completeness: CovariateSampleCompleteness,
    ) -> Result<CompleteCovariateCohort, IncompleteCovariatesError> {
        if !completeness.is_complete() {
            debug_assert!(
                !sample_set_ids.is_empty(),
                "incomplete covariates must be attributed to a sample set"
            );
            match self {
                Self::ErrorOnIncomplete => {
                    return Err(IncompleteCovariatesError {
                        sample_set_ids: sample_set_ids.iter().map(|id| id.to_string()).collect(),
                        completeness,
                    });
                }
                Self::DropIncomplete => log::warn!(
                    "Dropped {} samples with incomplete covariates from {} {}",
                    completeness.n_incomplete,
                    sample_set_scope(sample_set_ids),
                    completeness.breakdown(),
                ),
            }
        }
        Ok(CompleteCovariateCohort {
            report: completeness,
        })
    }
}

/// Samples with complete used covariates, held by the report they come from.
#[derive(Debug)]
pub struct CompleteCovariateCohort {
    report: CovariateSampleCompleteness,
}

impl CompleteCovariateCohort {
    /// Complete samples in universe order.
    pub fn sample_ids(&self) -> &[String] {
        self.report.complete_ids()
    }

    pub fn into_sample_ids(self) -> Vec<String> {
        self.report.complete_ids
    }
}

/// Incomplete covariates under [`MissingCovariatePolicy::ErrorOnIncomplete`].
#[derive(Debug)]
pub struct IncompleteCovariatesError {
    sample_set_ids: Vec<String>,
    completeness: CovariateSampleCompleteness,
}

impl fmt::Display for IncompleteCovariatesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Incomplete covariates for {}: {} incomplete samples {} Set --allow-missing-covariates to drop incomplete samples.",
            sample_set_scope(&self.sample_set_ids),
            self.completeness.n_incomplete,
            self.completeness.breakdown(),
        )
    }
}

impl std::error::Error for IncompleteCovariatesError {}
