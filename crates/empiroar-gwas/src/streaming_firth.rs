//! Streaming-optimized Firth regression for efficient batch processing
//!
//! This module provides an optimized Firth regression implementation designed for
//! high-throughput streaming GWAS analysis. It integrates the high-performance
//! FirthSolver with streaming optimizations.

use super::firth::sparse_carrier::{fit_sparse_firth, SparseFirthInputs};
use super::firth::{FirthConfig, FirthSolver, FirthStatistics};

/// Result of streaming Firth regression
#[derive(Debug, Clone)]
pub struct StreamingFirthResult {
    pub beta: f64,
    pub standard_error: f64,
    pub p_value: f64,
    pub odds_ratio: f64,
    /// Likelihood-ratio chi-square. `NaN` when the fit did not converge.
    pub chi_square: f64,
    pub converged: bool,
}

impl From<FirthStatistics> for StreamingFirthResult {
    fn from(stats: FirthStatistics) -> Self {
        let odds_ratio = stats.effect.exp();

        Self {
            beta: stats.effect,
            standard_error: stats.standard_error,
            p_value: stats.p_value,
            odds_ratio,
            chi_square: stats.chi_square,
            converged: true, // FirthStatistics only returned on successful convergence
        }
    }
}

/// Streaming-optimized Firth regression processor
///
/// This processor provides efficient Firth regression for large-scale GWAS analysis
/// by integrating the optimized FirthSolver with caching and batch processing.
pub struct StreamingFirthProcessor {
    pub(crate) solver: FirthSolver,
    pub(crate) config: FirthConfig,
}

impl StreamingFirthProcessor {
    /// Create a new streaming Firth processor with custom configuration
    pub fn new(config: FirthConfig) -> Self {
        Self {
            solver: FirthSolver::new(),
            config,
        }
    }

    /// Create with default configuration
    pub fn with_defaults() -> Self {
        Self::new(FirthConfig::default())
    }

    /// Fit Firth for a low-MAC variant via the residualized O(carriers) sparse
    /// solver. The genotype is residualized against the covariates (logistic-null
    /// weights) and centered, matching the dense path; the non-carrier residual
    /// mass is recovered from the precomputed Firth-null moments rather than an
    /// O(N) loop.
    ///
    /// The caller passes rare-allele carriers: hets and, when stored ALT is
    /// major, rare REF homozygotes at dosage 2. Dosage 0 is the common
    /// background the O(carriers) linearization assumes. The returned `beta`
    /// and `odds_ratio` are on that rare allele. This function does not
    /// negate; the dispatcher restores stored-ALT orientation when the walk
    /// used the complement.
    pub(crate) fn fit_variant_sparse_carrier(
        &self,
        inputs: &SparseFirthInputs<'_>,
    ) -> StreamingFirthResult {
        match fit_sparse_firth(inputs, &self.config) {
            Some(stats) => StreamingFirthResult::from(stats),
            None => StreamingFirthResult {
                beta: 0.0,
                standard_error: f64::NAN,
                p_value: f64::NAN,
                odds_ratio: 1.0,
                chi_square: f64::NAN,
                converged: false,
            },
        }
    }
}

impl Default for StreamingFirthProcessor {
    fn default() -> Self {
        Self::with_defaults()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_streaming_firth_processor_creation() {
        let processor = StreamingFirthProcessor::with_defaults();
        // Should create successfully with default config
        assert_eq!(processor.config.max_iterations, 250); // FirthConfig default
    }

    #[test]
    fn test_firth_statistics_conversion() {
        use super::super::firth::FirthStatistics;

        let stats = FirthStatistics {
            effect: 0.5,
            standard_error: 0.2,
            chi_square: 6.25,
            p_value: 0.012,
        };

        let result = StreamingFirthResult::from(stats);
        assert_eq!(result.beta, 0.5);
        assert_eq!(result.standard_error, 0.2);
        assert_eq!(result.p_value, 0.012);
        assert_eq!(result.chi_square, 6.25);
        assert!((result.odds_ratio - 0.5_f64.exp()).abs() < 1e-10);
        assert!(result.converged);
    }

    #[test]
    fn non_converged_sentinel_does_not_claim_a_finite_chi_square() {
        let sentinel = StreamingFirthResult {
            beta: 0.0,
            standard_error: f64::NAN,
            p_value: f64::NAN,
            odds_ratio: 1.0,
            chi_square: f64::NAN,
            converged: false,
        };
        assert!(!sentinel.converged);
        assert!(!sentinel.chi_square.is_finite());
    }
}
