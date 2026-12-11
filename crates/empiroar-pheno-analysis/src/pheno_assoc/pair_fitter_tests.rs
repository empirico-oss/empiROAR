use super::*;
use crate::pheno_assoc::results::{Estimator, TestType};
use empiroar_regression::pearson;
use empiroar_runtime::run_errors::ErrorKind;
use ndarray::{Array1, Array2, ArrayView1};

/// Existing fixtures assert exact estimates, so they run unfloored unless a
/// test opts into a floor explicitly.
const NO_FLOOR: PValueFloor = PValueFloor::none();

/// Pin BLAS/LAPACK to a single thread for this test module's fixtures
/// only. These fixtures pin exact (or near-machine-epsilon)
/// floating-point results from the Cholesky solve in
/// `covariate_residualize`; a multi-threaded BLAS can reduce dot
/// products in a different order across runs, which is invisible on a
/// well-conditioned fit but shifts the noise floor of a degenerate one
/// enough to flip a `> 0.99` assertion. Runtime mutation of these vars
/// is not honoured once a BLAS runtime has initialized, so this must
/// run before the module's first fit. It is deliberately kept as a `#[cfg(test)]`-only determinism fixture: production pheno
/// runs at the backend-aware policy the run funnels apply
/// (`empiroar::blas`), never through an environment write.
fn ensure_serial_blas() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: called once, before any other thread in the test binary
        // has been spawned by these tests, and before any BLAS call.
        unsafe {
            std::env::set_var("MKL_NUM_THREADS", "1");
            std::env::set_var("MKL_DYNAMIC", "FALSE");
            std::env::set_var("OPENBLAS_NUM_THREADS", "1");
            std::env::set_var("BLIS_NUM_THREADS", "1");
            std::env::set_var("OMP_NUM_THREADS", "1");
            std::env::set_var("VECLIB_MAXIMUM_THREADS", "1");
        }
    });
}

/// Owns the arrays a `PairFitter` borrows, so tests can state only the axes
/// they care about instead of repeating the full struct literal (and the
/// borrowed buffers outlive the fitter).
struct Pair {
    predictor: Array1<f64>,
    response: Array1<f64>,
    predictor_kind: ColumnKind,
    response_kind: ColumnKind,
    /// Master-level moments of the two columns. `None` by default so a fixture
    /// that does not care about these columns does not implicitly assert a
    /// value; the tests that pin the master-vs-cohort scoping set them
    /// explicitly.
    predictor_mean: Option<f64>,
    predictor_sd: Option<f64>,
    response_mean: Option<f64>,
    response_sd: Option<f64>,
    covariates: Array2<f64>,
    predictor_missing: Vec<bool>,
    response_missing: Vec<bool>,
    covariate_valid: Vec<bool>,
    kept_covariate_indices: Option<Vec<usize>>,
    /// Master covariate column the predictor axis *is*, if any.
    self_predictor_column: Option<usize>,
    /// Master covariate column the response axis *is*, if any.
    self_response_column: Option<usize>,
    min_samples: usize,
    logistic_ols_fallback: bool,
    p_value_floor: PValueFloor,
    /// The preflight gate; disabled in every fixture unless a test asks for a
    /// term, so an existing test cannot silently start exercising the gate.
    correlation_gate: CorrelationGate,
}

impl Pair {
    /// Quantitative predictor against a quantitative response, no
    /// covariates, no missingness.
    fn linear(predictor: Vec<f64>, response: Vec<f64>) -> Self {
        let n = predictor.len();
        assert_eq!(n, response.len());
        Self {
            predictor: Array1::from(predictor),
            response: Array1::from(response),
            predictor_kind: ColumnKind::Quantitative,
            response_kind: ColumnKind::Quantitative,
            predictor_mean: None,
            predictor_sd: None,
            response_mean: None,
            response_sd: None,
            covariates: Array2::<f64>::zeros((n, 0)),
            predictor_missing: vec![false; n],
            response_missing: vec![false; n],
            covariate_valid: vec![true; n],
            kept_covariate_indices: None,
            self_predictor_column: None,
            self_response_column: None,
            min_samples: 3,
            logistic_ols_fallback: true,
            p_value_floor: NO_FLOOR,
            correlation_gate: CorrelationGate::disabled(),
        }
    }

    /// Opt this pair into a reporting floor.
    fn with_p_value_floor(mut self, floor: PValueFloor) -> Self {
        self.p_value_floor = floor;
        self
    }

    /// Gate this pair on an explicit combination of terms.
    fn with_gate(mut self, gate: CorrelationGate) -> Self {
        self.correlation_gate = gate;
        self
    }

    /// Gate on all three terms at one threshold — the broadest gate, and the
    /// one whose declines are hardest to earn, since every available term must
    /// agree.
    fn with_three_way_gate(self, threshold: f64) -> Self {
        self.with_gate(CorrelationGate::new(
            Some(threshold),
            Some(threshold),
            Some(threshold),
        ))
    }

    /// Gate on Fisher's exact p alone, reproducing the statistic the superseded
    /// screen gated on. Used to demonstrate what that gate lost.
    fn with_fisher_only_gate(self, threshold: f64) -> Self {
        self.with_gate(CorrelationGate::new(None, None, Some(threshold)))
    }

    /// Quantitative predictor against a 0/1 response (logistic).
    fn logistic(predictor: Vec<f64>, response: Vec<f64>) -> Self {
        Self {
            response_kind: ColumnKind::Binary,
            ..Self::linear(predictor, response)
        }
    }

    /// Declare the predictor axis binary (a 0/1 indicator column).
    fn with_binary_predictor(mut self) -> Self {
        self.predictor_kind = ColumnKind::Binary;
        self
    }

    /// Declare the master-level moments of the predictor column, as the loader
    /// computes them before z-scoring.
    fn with_predictor_moments(mut self, mean: f64, sd: f64) -> Self {
        self.predictor_mean = Some(mean);
        self.predictor_sd = Some(sd);
        self
    }

    /// Declare the master-level moments of the response column.
    fn with_response_moments(mut self, mean: f64, sd: f64) -> Self {
        self.response_mean = Some(mean);
        self.response_sd = Some(sd);
        self
    }

    fn with_min_samples(mut self, min_samples: usize) -> Self {
        self.min_samples = min_samples;
        self
    }

    fn with_logistic_ols_fallback(mut self, enabled: bool) -> Self {
        self.logistic_ols_fallback = enabled;
        self
    }

    /// Attach a covariate design (rows = samples, columns = covariates,
    /// without the intercept). Row count must match the pair.
    fn with_covariates(mut self, covariates: Array2<f64>) -> Self {
        assert_eq!(
            covariates.nrows(),
            self.predictor.len(),
            "covariate rows must match sample count"
        );
        self.covariates = covariates;
        self
    }

    /// Mark a master-order sample as covariate-invalid so it drops out of
    /// the complete-case cohort.
    fn with_covariate_invalid(mut self, idx: usize) -> Self {
        self.covariate_valid[idx] = false;
        self
    }

    /// Restrict the fit to a subset of covariate columns, as covariate
    /// screening does.
    fn with_kept_covariates(mut self, kept: Vec<usize>) -> Self {
        self.kept_covariate_indices = Some(kept);
        self
    }

    /// Declare that the predictor axis *is* the covariate at `column`, as
    /// name resolution would for a predictor that is also a covariate.
    fn with_self_covariate_predictor(mut self, column: usize) -> Self {
        self.self_predictor_column = Some(column);
        self
    }

    /// Declare that the response axis *is* the covariate at `column`.
    fn with_self_covariate_response(mut self, column: usize) -> Self {
        self.self_response_column = Some(column);
        self
    }

    fn self_exclusion(&self) -> PairSelfExclusion {
        PairSelfExclusion::from_columns(self.self_predictor_column, self.self_response_column)
    }

    fn fitter(&self) -> PairFitter<'_> {
        PairFitter {
            predictor_id: "p",
            response_id: "r",
            sample_set_id: "all",
            response_kind: self.response_kind,
            predictor: &self.predictor,
            predictor_missing: &self.predictor_missing,
            predictor_kind: self.predictor_kind,
            predictor_mean: self.predictor_mean,
            predictor_sd: self.predictor_sd,
            response: &self.response,
            response_missing: &self.response_missing,
            response_mean: self.response_mean,
            response_sd: self.response_sd,
            covariates: &self.covariates,
            covariate_valid: &self.covariate_valid,
            kept_covariate_indices: self.kept_covariate_indices.as_deref(),
            self_excluded_covariates: self.self_exclusion(),
            min_samples: self.min_samples,
            logistic_ols_fallback: self.logistic_ols_fallback,
            p_value_floor: self.p_value_floor,
            correlation_gate: self.correlation_gate,
        }
    }

    fn fit(&self) -> PhenoAssocResult {
        ensure_serial_blas();
        self.fitter().fit()
    }

    /// Fit through caller-owned buffers, exercising the reuse path
    /// (`fit_with_buffers`) rather than the fresh-allocation `fit`.
    fn fit_with(&self, buffers: &mut PairFitBuffers) -> PhenoAssocResult {
        ensure_serial_blas();
        self.fitter().fit_with_buffers(buffers)
    }

    /// IRLS iterations this pair's regression actually consumed.
    ///
    /// Read from the regression estimate rather than from the profiling
    /// surface, whose counters are compiled out in a default build: these
    /// assertions must hold in the build CI runs, not only under
    /// `pheno-assoc-profiling`.
    ///
    /// `None` when no estimate was produced (a failure row), which is itself a
    /// meaningful outcome for the separation cases below.
    fn irls_iterations(&self) -> Option<u32> {
        ensure_serial_blas();
        let fitter = self.fitter();
        let mut buffers = PairFitBuffers::new(self.covariates.nrows(), self.covariates.ncols());
        buffers.rebuild_cohort(
            fitter.predictor_missing,
            fitter.response_missing,
            fitter.covariate_valid,
        );
        let counts = fitter.case_control_counts(&buffers.complete_case);
        let (cov_design, predictor, y) = buffers.fill_cohort(
            fitter.predictor,
            fitter.response,
            fitter.covariates,
            CovariateSelection::new(
                fitter.kept_covariate_indices,
                fitter.self_excluded_covariates,
            ),
        );
        let _ = (cov_design, predictor, y);
        let residualization = covariate_residualize(
            buffers.cohort.cov_view(),
            buffers.cohort.predictor_view(),
            buffers.cohort.y_view(),
        )
        .expect("fixture residualizes");
        let mut phases: PairPhaseNanos = Default::default();
        // The bundle must be the same one the real fit path computes. Passing a
        // stub would let the gate see statistics the production path never
        // produces, so a gate test driven through this helper would pass while
        // testing nothing.
        let corr = correlation_bundle(
            buffers.cohort.predictor_view(),
            buffers.cohort.y_view(),
            Some(&residualization),
            fitter.p_value_floor,
        );
        let prefit = fitter.prefit_verdicts(counts.contingency, corr.as_ref(), &mut phases);
        match fitter.dispatch_regression(&residualization, prefit, &mut buffers) {
            Ok(ModelOutcome::Fitted(est)) => Some(est.irls_iterations),
            // A screened pair consumed no iterations, but reporting `Some(0)`
            // would make it indistinguishable from a converged trivial fit.
            // `None` means "no estimate was produced", which is true of both a
            // failure row and a declined pair.
            Ok(ModelOutcome::Screened(_)) | Err(_) => None,
        }
    }
}

/// Build a covariate design (columns only, no intercept) from per-column
/// value vectors.
fn covariate_design(columns: &[Vec<f64>]) -> Array2<f64> {
    let n = columns[0].len();
    let mut cov = Array2::<f64>::zeros((n, columns.len()));
    for (c, col) in columns.iter().enumerate() {
        assert_eq!(col.len(), n, "covariate columns must be equal length");
        for (i, &v) in col.iter().enumerate() {
            cov[[i, c]] = v;
        }
    }
    cov
}

/// The threshold used by every gate test below, so a change to what is
/// recommended does not silently change what these assert.
const GATE_T: f64 = 0.10;

/// A binary-on-binary pair with no marginal association: the 2x2 is
/// `5/5/5/5`, whose two-sided Fisher p is exactly 1.0 (verified against
/// scipy). Every threshold screens it.
fn independent_binary_pair() -> Pair {
    // Predictor alternates in blocks; response alternates within each block, so
    // the cross-tab is balanced on both margins.
    let predictor = vec![
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0,
    ];
    let response = vec![
        1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0,
        0.0, 0.0,
    ];
    Pair::logistic(predictor, response).with_binary_predictor()
}

/// A binary-on-binary pair with a strong marginal association: the 2x2 is
/// `9/1/1/9`, Fisher p = 0.00109 (verified against scipy), so it passes any
/// threshold at or below 0.001. Every cell is populated, so it is neither
/// separated nor degenerate.
fn associated_binary_pair() -> Pair {
    let predictor = vec![
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0,
    ];
    let response = vec![
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0,
    ];
    Pair::logistic(predictor, response).with_binary_predictor()
}

include!("pair_fitter_tests/separation.rs");
include!("pair_fitter_tests/row_reporting.rs");
include!("pair_fitter_tests/covariate_adjustment.rs");
include!("pair_fitter_tests/self_exclusion.rs");
include!("pair_fitter_tests/p_value_floor.rs");
include!("pair_fitter_tests/correlation_gate.rs");
