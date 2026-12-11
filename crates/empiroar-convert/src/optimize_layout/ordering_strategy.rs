//! Pluggable strategies for ordering samples within a primary group.
//!
//! Primary grouping (the sample-set block boundaries) is decided by the
//! converter at the CLI boundary. *Within* a group, the chosen
//! [`OrderingStrategy`] decides the secondary order — typically by some
//! notion of covariate similarity that lets a downstream cohort filter
//! collapse to a `run` container instead of a sparse bitmap.
//!
//! The trait deliberately depends on a plain `CovariateView` rather than on
//! Polars `DataFrame` so concrete strategies don't pull in unrelated
//! dataframe machinery; conversion happens once at the runner boundary.

use std::error::Error;
use std::fmt;

use crate::optimize_layout::hilbert::{hilbert_index, quantize};
use crate::optimize_layout::OptimizeError;

/// Per-strategy errors that don't fit the more specific
/// [`OptimizeError`] vocabulary.
#[derive(Debug)]
pub enum OrderingError {
    /// Sample count mismatch between `sample_ids` and the covariate view.
    LengthMismatch { ids: usize, covariates: usize },
    /// A named covariate is not present in the supplied view.
    UnknownCovariate(String),
    /// Underlying error from validation downstream of ordering (e.g.
    /// permutation construction).
    Optimize(OptimizeError),
}

impl fmt::Display for OrderingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { ids, covariates } => write!(
                f,
                "sample_ids and covariate rows must have the same length: {ids} vs {covariates}"
            ),
            Self::UnknownCovariate(name) => {
                write!(f, "covariate '{name}' is not present in the supplied view")
            }
            Self::Optimize(e) => write!(f, "{e}"),
        }
    }
}

impl Error for OrderingError {}

impl From<OptimizeError> for OrderingError {
    fn from(e: OptimizeError) -> Self {
        Self::Optimize(e)
    }
}

/// Row-major view of per-sample covariate values. Lightweight enough that
/// the runner converts a Polars `DataFrame` slice to this once per group
/// and hands it to whichever strategy is configured.
///
/// `data.len() == sample_count * covariate_names.len()`; the value for
/// sample `i`, covariate `j` is at `data[i * covariate_names.len() + j]`.
#[derive(Debug, Clone)]
pub struct CovariateView {
    pub covariate_names: Vec<String>,
    pub data: Vec<f64>,
}

impl CovariateView {
    pub fn new(covariate_names: Vec<String>, data: Vec<f64>) -> Self {
        Self {
            covariate_names,
            data,
        }
    }

    pub fn n_covariates(&self) -> usize {
        self.covariate_names.len()
    }

    pub fn n_samples(&self) -> usize {
        if self.covariate_names.is_empty() {
            0
        } else {
            self.data.len() / self.covariate_names.len()
        }
    }

    /// Borrow the covariate row for sample `i`.
    pub fn row(&self, i: usize) -> &[f64] {
        let k = self.n_covariates();
        let start = i * k;
        &self.data[start..start + k]
    }

    /// Index of a named covariate, or `None` if not present.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.covariate_names.iter().position(|n| n == name)
    }
}

/// Strategy for ordering samples within a single primary group.
///
/// Implementations MUST be deterministic given the same `sample_ids` and
/// `covariates`. The returned `Vec<String>` is a permutation of
/// `sample_ids` (same set, same length, possibly different order); callers
/// rely on this to build a [`SamplePermutation`].
///
/// [`SamplePermutation`]: super::SamplePermutation
pub trait OrderingStrategy: Sync + Send {
    fn order_within_group(
        &self,
        sample_ids: &[String],
        covariates: &CovariateView,
    ) -> Result<Vec<String>, OrderingError>;

    fn name(&self) -> &str;
}

/// Sort samples by a single named covariate. Trivial baseline; useful when
/// a multi-dimensional similarity ordering is not warranted (e.g. only one
/// PC is informative for the cohort).
pub struct SingleCovariateStrategy {
    covariate: String,
    ascending: bool,
}

impl SingleCovariateStrategy {
    pub fn new(covariate: impl Into<String>, ascending: bool) -> Self {
        Self {
            covariate: covariate.into(),
            ascending,
        }
    }
}

impl OrderingStrategy for SingleCovariateStrategy {
    fn order_within_group(
        &self,
        sample_ids: &[String],
        covariates: &CovariateView,
    ) -> Result<Vec<String>, OrderingError> {
        if sample_ids.len() != covariates.n_samples() {
            return Err(OrderingError::LengthMismatch {
                ids: sample_ids.len(),
                covariates: covariates.n_samples(),
            });
        }
        let col = covariates
            .column_index(&self.covariate)
            .ok_or_else(|| OrderingError::UnknownCovariate(self.covariate.clone()))?;

        let mut indices: Vec<usize> = (0..sample_ids.len()).collect();
        indices.sort_by(|&a, &b| {
            let va = covariates.row(a)[col];
            let vb = covariates.row(b)[col];
            // NaN-tolerant compare: push NaNs to the end of the ordering
            // regardless of direction.
            match (va.is_nan(), vb.is_nan()) {
                (true, true) => std::cmp::Ordering::Equal,
                (true, false) => std::cmp::Ordering::Greater,
                (false, true) => std::cmp::Ordering::Less,
                _ => {
                    let raw = va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal);
                    if self.ascending {
                        raw
                    } else {
                        raw.reverse()
                    }
                }
            }
        });
        Ok(indices.into_iter().map(|i| sample_ids[i].clone()).collect())
    }

    fn name(&self) -> &str {
        "single-covariate"
    }
}

/// Order samples by their Hilbert-curve index over K covariates. The K
/// covariates are quantized to `bits`-bit integers using the within-group
/// min/max, then mapped to a 1-D index via `hilbert_index`. Samples are
/// sorted by that index, preserving multi-dimensional locality.
///
/// Default-of-defaults for the layout optimizer: deterministic, no new
/// crate deps, and meaningfully better than a single-PC sort at packing
/// similar samples next to each other.
pub struct HilbertCurveStrategy {
    covariates: Vec<String>,
    bits: u32,
}

impl HilbertCurveStrategy {
    /// Construct with the covariates to order by and the per-dimension
    /// quantization resolution. `bits = 16` is the sweet spot for K ≤ 4
    /// (fits in `u64` headroom, well below floating-point covariate
    /// precision at biobank scale).
    pub fn new(covariates: Vec<String>, bits: u32) -> Self {
        assert!(bits > 0 && bits <= 32, "bits must be in 1..=32");
        Self { covariates, bits }
    }
}

impl OrderingStrategy for HilbertCurveStrategy {
    fn order_within_group(
        &self,
        sample_ids: &[String],
        covariates: &CovariateView,
    ) -> Result<Vec<String>, OrderingError> {
        if sample_ids.len() != covariates.n_samples() {
            return Err(OrderingError::LengthMismatch {
                ids: sample_ids.len(),
                covariates: covariates.n_samples(),
            });
        }
        if self.covariates.is_empty() || sample_ids.is_empty() {
            return Ok(sample_ids.to_vec());
        }

        // Resolve covariate column indices once.
        let cols: Vec<usize> = self
            .covariates
            .iter()
            .map(|name| {
                covariates
                    .column_index(name)
                    .ok_or_else(|| OrderingError::UnknownCovariate(name.clone()))
            })
            .collect::<Result<_, _>>()?;

        // Compute per-column min/max for normalization.
        let k = cols.len();
        let mut mins = vec![f64::INFINITY; k];
        let mut maxs = vec![f64::NEG_INFINITY; k];
        for i in 0..sample_ids.len() {
            let row = covariates.row(i);
            for (jdx, &col) in cols.iter().enumerate() {
                let v = row[col];
                if v.is_finite() {
                    if v < mins[jdx] {
                        mins[jdx] = v;
                    }
                    if v > maxs[jdx] {
                        maxs[jdx] = v;
                    }
                }
            }
        }

        // Compute Hilbert index per sample.
        let mut indexed: Vec<(u128, usize)> = (0..sample_ids.len())
            .map(|i| {
                let row = covariates.row(i);
                let coords: Vec<f64> = cols.iter().map(|&c| row[c]).collect();
                let q = quantize(&coords, &mins, &maxs, self.bits);
                (hilbert_index(&q, self.bits), i)
            })
            .collect();

        // Stable sort by Hilbert index then by original position for
        // determinism when two samples land on the same index.
        indexed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        Ok(indexed
            .into_iter()
            .map(|(_, i)| sample_ids[i].clone())
            .collect())
    }

    fn name(&self) -> &str {
        "hilbert"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("s{i}")).collect()
    }

    #[test]
    fn single_covariate_sorts_ascending() {
        let s = SingleCovariateStrategy::new("PC1", true);
        let cov = CovariateView::new(vec!["PC1".to_string()], vec![3.0, 1.0, 2.0]);
        let ordered = s.order_within_group(&ids(3), &cov).unwrap();
        assert_eq!(
            ordered,
            vec!["s1".to_string(), "s2".to_string(), "s0".to_string()]
        );
    }

    #[test]
    fn single_covariate_sorts_descending() {
        let s = SingleCovariateStrategy::new("PC1", false);
        let cov = CovariateView::new(vec!["PC1".to_string()], vec![3.0, 1.0, 2.0]);
        let ordered = s.order_within_group(&ids(3), &cov).unwrap();
        assert_eq!(
            ordered,
            vec!["s0".to_string(), "s2".to_string(), "s1".to_string()]
        );
    }

    #[test]
    fn single_covariate_rejects_unknown_column() {
        let s = SingleCovariateStrategy::new("PC9", true);
        let cov = CovariateView::new(vec!["PC1".to_string()], vec![1.0, 2.0]);
        let err = s.order_within_group(&ids(2), &cov).unwrap_err();
        assert!(matches!(err, OrderingError::UnknownCovariate(_)));
    }

    #[test]
    fn hilbert_strategy_is_deterministic_and_permutes() {
        let s = HilbertCurveStrategy::new(vec!["PC1".to_string(), "PC2".to_string()], 4);
        let cov = CovariateView::new(
            vec!["PC1".to_string(), "PC2".to_string()],
            vec![
                0.0, 0.0, // s0
                1.0, 0.0, // s1
                0.5, 0.5, // s2
                1.0, 1.0, // s3
                0.0, 1.0, // s4
            ],
        );
        let a = s.order_within_group(&ids(5), &cov).unwrap();
        let b = s.order_within_group(&ids(5), &cov).unwrap();
        assert_eq!(a, b, "deterministic");
        let mut sorted = a.clone();
        sorted.sort();
        let mut expected = ids(5);
        expected.sort();
        assert_eq!(sorted, expected, "must be a permutation");
    }

    #[test]
    fn hilbert_strategy_rejects_length_mismatch() {
        let s = HilbertCurveStrategy::new(vec!["PC1".to_string()], 4);
        let cov = CovariateView::new(vec!["PC1".to_string()], vec![1.0, 2.0]);
        let err = s.order_within_group(&ids(3), &cov).unwrap_err();
        assert!(matches!(err, OrderingError::LengthMismatch { .. }));
    }

    #[test]
    fn hilbert_strategy_empty_inputs_round_trip() {
        let s = HilbertCurveStrategy::new(vec![], 4);
        let cov = CovariateView::new(vec![], vec![]);
        let out = s.order_within_group(&[], &cov).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn ordering_error_display_covers_each_variant() {
        assert_eq!(
            OrderingError::LengthMismatch {
                ids: 3,
                covariates: 2
            }
            .to_string(),
            "sample_ids and covariate rows must have the same length: 3 vs 2"
        );
        assert_eq!(
            OrderingError::UnknownCovariate("PC7".into()).to_string(),
            "covariate 'PC7' is not present in the supplied view"
        );
        // The Optimize arm forwards the inner error's Display verbatim.
        let inner = OptimizeError::UnknownSampleId("zz".into());
        let inner_msg = inner.to_string();
        assert_eq!(OrderingError::Optimize(inner).to_string(), inner_msg);
    }

    #[test]
    fn ordering_error_from_optimize_wraps_in_optimize_variant() {
        let err: OrderingError = OptimizeError::SizeMismatch {
            supplied: 1,
            expected: 2,
        }
        .into();
        assert!(
            matches!(
                err,
                OrderingError::Optimize(OptimizeError::SizeMismatch { .. })
            ),
            "From<OptimizeError> must wrap into the Optimize variant"
        );
    }
}
