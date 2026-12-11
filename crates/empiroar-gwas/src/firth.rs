use log::{debug, warn};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use ndarray_linalg::{Inverse, QR};

pub(crate) mod sparse_carrier;

/// Per-sample binomial deviance contribution `-2[y ln pi + (1-y) ln(1-pi)]`,
/// with `pi` clamped away from 0/1 for numerical stability. Shared by every
/// Firth code path so the unpenalized-deviance accumulation cannot diverge
/// between the dense full-model fit, the compact-carrier fit, and the sparse
/// carrier solver.
#[inline(always)]
pub(crate) fn sample_deviance(y: f64, pi: f64) -> f64 {
    let p = pi.clamp(1e-15, 1.0 - 1e-15);
    -2.0 * (y * p.ln() + (1.0 - y) * (1.0 - p).ln())
}

/// P-value of the Firth likelihood-ratio statistic against a chi-square with
/// 1 degree of freedom, evaluated via `erfc`. Single source of truth for
/// converting a Firth LRT chi-square into a p-value across the compact and
/// sparse SNP fits.
///
/// The former asymptotic branch (missing `ln 2`) was dead: `erfc` stays
/// nonzero until the `1e-323` floor has already won, measured bit-identical
/// at chi-square 1450, 1460, 1470, 1480, 1500, and 2000.
pub(crate) fn lrt_pvalue_one_df(chi_square: f64) -> f64 {
    if chi_square < 0.0 {
        return 1.0;
    }
    let sqrt_half_chi = (chi_square * 0.5).sqrt();
    libm::erfc(sqrt_half_chi).clamp(0.0, 1.0).max(1e-323)
}

/// Standard error of the genotype effect from its (covariate-adjusted)
/// information value `I_gg|x`, i.e. the inverse of the genotype diagonal of
/// the inverse full information. Returns NaN when the information is
/// numerically degenerate.
pub(crate) fn genotype_standard_error(genotype_information: f64) -> f64 {
    if genotype_information > 1e-6 {
        (1.0 / genotype_information).sqrt()
    } else {
        f64::NAN
    }
}

/// Represents the log-likelihood calculation results for Firth regression
#[derive(Debug, Clone)]
pub struct LogLikelihood {
    /// Fisher information matrix
    pub fisher_info: Array2<f64>,
    /// Deviance (-2 * penalized log likelihood)
    pub deviance: f64,
}

/// Results from a Firth regression fit
#[derive(Debug, Clone)]
pub struct FirthFit {
    /// Fitted coefficients
    pub beta: Array1<f64>,
    /// Log likelihood information
    pub log_likelihood: LogLikelihood,
    /// Whether the fit converged
    pub converged: bool,
}

/// Statistical results from Firth regression
#[derive(Debug, Clone)]
pub struct FirthStatistics {
    /// Effect size (beta coefficient)
    pub effect: f64,
    /// Standard error
    pub standard_error: f64,
    /// Likelihood-ratio chi-square. The statistic behind `p_value`, carried
    /// onto the result row. A stronger parity check than `p_value`, which is
    /// clamped in the extreme tail.
    pub chi_square: f64,
    /// P-value from likelihood ratio test
    pub p_value: f64,
}

/// Configuration parameters for Firth regression
#[derive(Debug, Clone)]
pub struct FirthConfig {
    /// Convergence criterion on the penalized score for SNP testing
    pub snp_convergence_limit: f64,
    /// Convergence criterion for null model fitting
    pub null_convergence_limit: f64,
    /// Tolerance for deviance improvement during step halving
    pub deviance_tolerance: f64,
    /// Maximum number of Newton-Raphson iterations (for variant testing)
    pub max_iterations: usize,
    /// Maximum step size for any coefficient update (for variant testing)
    pub max_step_size: f64,
    /// Maximum number of line-search halvings per Newton step.
    /// Applies to both the compact-carrier SNP fit and the full-model null fit.
    pub max_line_search_iterations: usize,
}

impl Default for FirthConfig {
    fn default() -> Self {
        Self {
            snp_convergence_limit: 2.5e-4,
            null_convergence_limit: 1e-7,
            deviance_tolerance: 2.5e-4,
            max_iterations: 250,
            max_step_size: 5.0,
            max_line_search_iterations: 25,
        }
    }
}

/// Trait for performing Firth logistic regression with bias correction
///
/// Firth regression requires TWO separate null model fits:
/// 1. Standard logistic null model (for score tests and regular logistic regression)
/// 2. Firth-corrected null model (for Firth regression with penalized likelihood)
///
/// The Firth correction cannot reuse the standard null model because it uses:
/// - Penalized likelihood optimization (not standard likelihood)
/// - Bias correction terms from Fisher information matrix
/// - Different iterative reweighted least squares process
/// - Different offsets for variant testing
pub trait FirthRegression {
    /// Perform Firth-corrected null model fit for covariate effects
    ///
    /// This creates a separate null model using penalized likelihood with Firth's
    /// bias correction. It cannot reuse the standard logistic null model because
    /// the optimization problem is fundamentally different.
    ///
    /// # Arguments
    /// * `y` - Binary phenotype values (0/1)
    /// * `covariates` - Covariate matrix including intercept
    /// * `mask` - Sample inclusion mask
    /// * `offset` - Optional phenotype offset
    /// * `includes_intercept` - Whether first column is intercept
    /// * `config` - Firth regression configuration
    ///
    /// # Returns
    /// * `Some(Array1<f64>)` - Firth-corrected offsets for variant testing
    /// * `None` - If convergence failed
    fn fit_null_model(
        &self,
        y: ArrayView1<f64>,
        covariates: ArrayView2<f64>,
        mask: ArrayView1<bool>,
        offset: Option<ArrayView1<f64>>,
        includes_intercept: bool,
        config: &FirthConfig,
    ) -> Option<Array1<f64>>;

    /// Perform Firth regression for a single SNP using Firth-corrected null model
    ///
    /// This uses the penalized likelihood offsets from fit_null_model() to test
    /// individual variants with Firth's bias correction.
    ///
    /// # Arguments
    /// * `carrier_g` - Carrier genotype values (non-zero entries only)
    /// * `carrier_y` - Carrier phenotype values
    /// * `carrier_offset` - Carrier offsets from fit_null_model()
    /// * `dev_non_carriers` - Precomputed non-carrier deviance at beta=0
    /// * `config` - Firth regression configuration
    ///
    /// # Returns
    /// * `Some(FirthStatistics)` - Test statistics if convergence successful
    /// * `None` - If convergence failed or insufficient data
    fn fit_snp(
        &self,
        carrier_g: &[f64],
        carrier_y: &[f64],
        carrier_offset: &[f64],
        dev_non_carriers: f64,
        config: &FirthConfig,
    ) -> Option<FirthStatistics>;

    /// Convenience wrapper that extracts carrier slices from raw genotype arrays.
    ///
    /// Production dense fits call [`FirthSolver::fit_snp_from_carriers`] after
    /// residualization. This method stays as the bit-identical reference the
    /// carrier-extract test compares against.
    #[cfg_attr(not(test), allow(dead_code))]
    fn fit_snp_from_genotype(
        &self,
        genotype: ArrayView1<f64>,
        y: ArrayView1<f64>,
        firth_offset: ArrayView1<f64>,
        mask: ArrayView1<bool>,
        config: &FirthConfig,
    ) -> Option<FirthStatistics>;
}

/// Standard implementation of Firth logistic regression with bias correction
pub struct FirthSolver;

impl FirthSolver {
    pub fn new() -> Self {
        Self
    }

    #[inline]
    fn nanos_to_ms(nanos: u128) -> f64 {
        nanos as f64 / 1_000_000.0
    }

    #[inline]
    fn saturating_u128_to_i64(value: u128) -> i64 {
        value.min(i64::MAX as u128) as i64
    }

    #[inline]
    fn set_span_attr_f64(key: &str, value: f64) {
        let _ = (key, value);
    }

    #[inline]
    fn set_span_attr_i64(key: &str, value: i64) {
        let _ = (key, value);
    }

    /// Compact-carrier single-parameter Firth regression.
    ///
    /// All per-iteration work is O(c) on compact contiguous carrier arrays.
    /// `dev_non_carriers` is the precomputed constant deviance from non-carriers.
    fn fit_firth_compact(
        carrier_g: &[f64],
        carrier_y: &[f64],
        carrier_offset: &[f64],
        dev_non_carriers: f64,
        config: &FirthConfig,
    ) -> Option<FirthFit> {
        use std::time::Instant;
        let start_time = Instant::now();
        let mut carrier_state_ns = 0_u128;
        let mut penalized_deviance_ns = 0_u128;
        let mut fisher_loop_ns = 0_u128;
        let mut score_loop_ns = 0_u128;
        let mut line_search_ns = 0_u128;
        let mut final_fisher_ns = 0_u128;
        let mut line_search_calls = 0_u64;

        let nc = carrier_g.len();
        if nc == 0 {
            return None;
        }

        let mut beta = 0.0;
        let mut iterations = 0;
        let mut converged = false;

        let mut carrier_pi = vec![0.0_f64; nc];
        let mut carrier_w = vec![0.0_f64; nc];

        let compute_carrier_state = |beta: f64, pi: &mut [f64], w: &mut [f64]| {
            for j in 0..nc {
                let eta = carrier_offset[j] + beta * carrier_g[j];
                pi[j] = 1.0 / (1.0 + (-eta).exp());
                w[j] = pi[j] * (1.0 - pi[j]);
            }
        };

        let compute_penalized_deviance = |pi: &[f64], w: &[f64]| -> Option<f64> {
            let mut carrier_dev = 0.0;
            let mut fisher = 0.0;
            for j in 0..nc {
                carrier_dev += sample_deviance(carrier_y[j], pi[j]);
                fisher += carrier_g[j] * carrier_g[j] * w[j];
            }
            if fisher > 1e-6 {
                Some(dev_non_carriers + carrier_dev - fisher.ln())
            } else {
                None
            }
        };

        let carrier_state_start = Instant::now();
        compute_carrier_state(beta, &mut carrier_pi, &mut carrier_w);
        carrier_state_ns += carrier_state_start.elapsed().as_nanos();
        let penalized_start = Instant::now();
        let mut current_deviance = compute_penalized_deviance(&carrier_pi, &carrier_w)?;
        penalized_deviance_ns += penalized_start.elapsed().as_nanos();

        let mut temp_pi = vec![0.0_f64; nc];
        let mut temp_w = vec![0.0_f64; nc];

        while iterations < config.max_iterations {
            let fisher_start = Instant::now();
            let mut fisher = 0.0;
            for j in 0..nc {
                fisher += carrier_g[j] * carrier_g[j] * carrier_w[j];
            }
            fisher_loop_ns += fisher_start.elapsed().as_nanos();
            if fisher < 1e-12 {
                return None;
            }

            let score_start = Instant::now();
            let mut score = 0.0;
            for j in 0..nc {
                let h_j = (carrier_g[j] * carrier_g[j] * carrier_w[j]) / fisher;
                score +=
                    carrier_g[j] * (carrier_y[j] - carrier_pi[j] + h_j * (0.5 - carrier_pi[j]));
            }
            score_loop_ns += score_start.elapsed().as_nanos();

            if score.abs() < config.snp_convergence_limit && iterations >= 1 {
                converged = true;
                break;
            }

            let mut step = score / fisher;
            if step.abs() > config.max_step_size {
                step = step.signum() * config.max_step_size;
            }

            let mut step_accepted = false;
            let line_search_start = Instant::now();
            line_search_calls += 1;
            for _ in 0..config.max_line_search_iterations {
                let new_beta = beta + step;
                let carrier_state_start = Instant::now();
                compute_carrier_state(new_beta, &mut temp_pi, &mut temp_w);
                carrier_state_ns += carrier_state_start.elapsed().as_nanos();
                let penalized_start = Instant::now();
                if let Some(new_dev) = compute_penalized_deviance(&temp_pi, &temp_w) {
                    penalized_deviance_ns += penalized_start.elapsed().as_nanos();
                    if new_dev < current_deviance + config.deviance_tolerance {
                        beta = new_beta;
                        current_deviance = new_dev;
                        carrier_pi.copy_from_slice(&temp_pi);
                        carrier_w.copy_from_slice(&temp_w);
                        step_accepted = true;
                        break;
                    }
                } else {
                    penalized_deviance_ns += penalized_start.elapsed().as_nanos();
                }
                step *= 0.5;
            }
            line_search_ns += line_search_start.elapsed().as_nanos();

            if !step_accepted {
                beta += 1e-6;
                let carrier_state_start = Instant::now();
                compute_carrier_state(beta, &mut carrier_pi, &mut carrier_w);
                carrier_state_ns += carrier_state_start.elapsed().as_nanos();
                let penalized_start = Instant::now();
                if let Some(dev) = compute_penalized_deviance(&carrier_pi, &carrier_w) {
                    current_deviance = dev;
                }
                penalized_deviance_ns += penalized_start.elapsed().as_nanos();
            }

            iterations += 1;
        }

        // Final Fisher information for SE
        let final_fisher_start = Instant::now();
        let mut final_fisher = 0.0;
        for j in 0..nc {
            final_fisher += carrier_g[j] * carrier_g[j] * carrier_w[j];
        }
        final_fisher_ns += final_fisher_start.elapsed().as_nanos();

        let hot_loop_total_ns = carrier_state_ns
            + penalized_deviance_ns
            + fisher_loop_ns
            + score_loop_ns
            + line_search_ns
            + final_fisher_ns;
        Self::set_span_attr_i64(
            "firth.compact.iterations",
            Self::saturating_u128_to_i64(iterations as u128),
        );
        Self::set_span_attr_i64(
            "firth.compact.line_search_calls",
            Self::saturating_u128_to_i64(line_search_calls as u128),
        );
        Self::set_span_attr_f64(
            "firth.compact.loop.carrier_state.total_ms",
            Self::nanos_to_ms(carrier_state_ns),
        );
        Self::set_span_attr_f64(
            "firth.compact.loop.penalized_deviance.total_ms",
            Self::nanos_to_ms(penalized_deviance_ns),
        );
        Self::set_span_attr_f64(
            "firth.compact.loop.fisher.total_ms",
            Self::nanos_to_ms(fisher_loop_ns),
        );
        Self::set_span_attr_f64(
            "firth.compact.loop.score.total_ms",
            Self::nanos_to_ms(score_loop_ns),
        );
        Self::set_span_attr_f64(
            "firth.compact.loop.line_search.total_ms",
            Self::nanos_to_ms(line_search_ns),
        );
        Self::set_span_attr_f64(
            "firth.compact.loop.final_fisher.total_ms",
            Self::nanos_to_ms(final_fisher_ns),
        );
        Self::set_span_attr_f64(
            "firth.compact.hot_loops.total_ms",
            Self::nanos_to_ms(hot_loop_total_ns),
        );
        Self::set_span_attr_f64(
            "firth.compact.elapsed.total_ms",
            start_time.elapsed().as_secs_f64() * 1000.0,
        );

        Some(FirthFit {
            beta: Array1::from_elem(1, beta),
            log_likelihood: LogLikelihood {
                fisher_info: Array2::from_elem((1, 1), final_fisher),
                deviance: current_deviance,
            },
            converged,
        })
    }

    /// OPTIMIZED: Pre-allocated arrays for efficient Firth regression for null model with multiple covariates
    fn fit_firth_full_model(
        beta_init: Array1<f64>,
        design_matrix: ArrayView2<f64>,
        y: ArrayView1<f64>,
        offset: ArrayView1<f64>,
        config: &FirthConfig,
    ) -> Option<FirthFit> {
        use std::time::Instant;
        let start_time = Instant::now();
        let mut state_eval_ns = 0_u128;
        let mut fisher_assembly_ns = 0_u128;
        let mut matrix_factorization_and_inverse_ns = 0_u128;
        let mut hat_diag_ns = 0_u128;
        let mut score_assembly_ns = 0_u128;
        let mut line_search_ns = 0_u128;
        let mut final_eval_ns = 0_u128;
        let mut line_search_steps = 0_u64;

        // Add diagnostic logging for the matrix
        // Fitting Firth null model

        let mut beta = beta_init;
        let mut iterations = 0;
        let mut converged = false;

        let n_samples = design_matrix.nrows();
        let n_params = design_matrix.ncols();

        let mut linear_pred = Array1::<f64>::zeros(n_samples);
        let mut pi = Array1::<f64>::zeros(n_samples);
        let mut weights = Array1::<f64>::zeros(n_samples);
        let mut sqrt_weights = Array1::<f64>::zeros(n_samples);
        let mut weighted_x = Array2::<f64>::zeros((n_samples, n_params));
        let mut fisher_info = Array2::<f64>::zeros((n_params, n_params));
        let mut h = Array1::<f64>::zeros(n_samples);
        let mut bias_correction = Array1::<f64>::zeros(n_samples);
        let mut residuals = Array1::<f64>::zeros(n_samples);
        let mut score = Array1::<f64>::zeros(n_params);
        // Hat-diag scratch: row i holds `design_matrix[i,:] · inv_fisher`. Sized
        // (n_samples, n_params) so the per-sample dot below reads contiguous
        // memory; equivalent to the (n_params, n_samples) formulation because
        // inv_fisher is symmetric.
        let mut h_buf = Array2::<f64>::zeros((n_samples, n_params));

        let mut new_beta = Array1::<f64>::zeros(n_params);
        let mut new_linear_pred = Array1::<f64>::zeros(n_samples);
        let mut new_pi = Array1::<f64>::zeros(n_samples);

        while iterations < config.max_iterations {
            let state_eval_start = Instant::now();
            linear_pred.assign(&offset);
            crate::glm::matrix_vector_mul_add_inplace(
                &design_matrix.view(),
                &beta.view(),
                &mut linear_pred,
            );

            // OPTIMIZED: Calculate fitted probabilities in-place
            // pi = 1.0 / (1.0 + exp(-linear_pred))
            pi.zip_mut_with(&linear_pred, |pi_val, &eta| {
                *pi_val = 1.0 / (1.0 + (-eta).exp());
            });

            // OPTIMIZED: Calculate weights in-place
            // weights = pi * (1 - pi)
            weights.zip_mut_with(&pi, |w, &p| {
                *w = p * (1.0 - p);
            });

            // OPTIMIZED: Calculate sqrt_weights in-place
            sqrt_weights.zip_mut_with(&weights, |sw, &w| {
                *sw = if w > 1e-10 { w.sqrt() } else { 0.0 };
            });
            state_eval_ns += state_eval_start.elapsed().as_nanos();

            let fisher_assembly_start = Instant::now();
            for i in 0..n_samples {
                let sw = sqrt_weights[i];
                for j in 0..n_params {
                    weighted_x[[i, j]] = design_matrix[[i, j]] * sw;
                }
            }
            ndarray::linalg::general_mat_mul(
                1.0,
                &weighted_x.t(),
                &weighted_x,
                0.0,
                &mut fisher_info,
            );
            fisher_assembly_ns += fisher_assembly_start.elapsed().as_nanos();

            // Add small regularization to diagonal for numerical stability
            let regularization = 1e-6;
            for i in 0..fisher_info.nrows().min(fisher_info.ncols()) {
                fisher_info[[i, i]] += regularization;
            }

            // Log determinant via QR with more robust threshold
            let factorization_start = Instant::now();
            let (_, r) = match fisher_info.qr() {
                Ok(qr) => qr,
                Err(_) => {
                    // QR decomposition failed
                    return None;
                }
            };

            let mut _log_det = 0.0;
            for i in 0..r.nrows().min(r.ncols()) {
                let diag_elem = r[[i, i]];
                if diag_elem.abs() < 1e-8 {
                    // More lenient threshold
                    // Singular Fisher matrix
                    return None;
                }
                _log_det += diag_elem.abs().ln();
            }

            // Fisher inverse with better error handling
            let inv_fisher = match fisher_info.inv() {
                Ok(inv) => inv,
                Err(_) => {
                    // Fisher matrix inversion failed
                    return None;
                }
            };
            matrix_factorization_and_inverse_ns += factorization_start.elapsed().as_nanos();

            let hat_diag_start = Instant::now();
            ndarray::linalg::general_mat_mul(1.0, &design_matrix, &inv_fisher, 0.0, &mut h_buf);
            for i in 0..n_samples {
                if weights[i] > 1e-10 {
                    let mut dot_product = 0.0;
                    for j in 0..n_params {
                        dot_product += design_matrix[[i, j]] * h_buf[[i, j]];
                    }
                    h[i] = weights[i] * dot_product;
                } else {
                    h[i] = 0.0;
                }
            }
            hat_diag_ns += hat_diag_start.elapsed().as_nanos();

            let score_assembly_start = Instant::now();
            for i in 0..n_samples {
                bias_correction[i] = h[i] * (0.5 - pi[i]);
                residuals[i] = y[i] - pi[i] + bias_correction[i];
            }
            ndarray::linalg::general_mat_vec_mul(
                1.0,
                &design_matrix.t(),
                &residuals,
                0.0,
                &mut score,
            );
            score_assembly_ns += score_assembly_start.elapsed().as_nanos();

            // Check convergence (null model tolerance - 10x looser than SNP testing)
            let max_score = score.iter().map(|&x| x.abs()).fold(0.0_f64, f64::max);
            if max_score < config.null_convergence_limit && iterations >= 1 {
                converged = true;
                debug!(
                    "Firth full-model converged in {} iterations (max_score={:.2e}, tol={:.2e})",
                    iterations, max_score, config.null_convergence_limit
                );
                break;
            }

            // OPTIMIZED: Newton step with in-place line search
            let mut delta = inv_fisher.dot(&score);
            let max_delta = delta.iter().map(|&x| x.abs()).fold(0.0_f64, f64::max);
            if max_delta > config.max_step_size {
                delta *= config.max_step_size / max_delta;
            }

            // OPTIMIZED: Simple line search using pre-allocated arrays
            let mut step_size = 1.0;
            let line_search_start = Instant::now();
            for _line_iter in 0..config.max_line_search_iterations {
                line_search_steps += 1;
                // new_beta = beta + step_size * delta (in-place)
                for i in 0..n_params {
                    new_beta[i] = beta[i] + step_size * delta[i];
                }

                // new_linear_pred = offset + design_matrix * new_beta (in-place)
                new_linear_pred.assign(&offset);
                crate::glm::matrix_vector_mul_add_inplace(
                    &design_matrix.view(),
                    &new_beta.view(),
                    &mut new_linear_pred,
                );

                // new_pi = 1.0 / (1.0 + exp(-new_linear_pred)) (in-place)
                for i in 0..n_samples {
                    new_pi[i] = 1.0 / (1.0 + (-new_linear_pred[i]).exp());
                }

                let new_deviance = Self::calculate_simple_deviance(y, new_pi.view());
                let current_deviance = Self::calculate_simple_deviance(y, pi.view());

                if new_deviance < current_deviance + config.deviance_tolerance {
                    beta.assign(&new_beta);
                    break;
                } else {
                    step_size *= 0.5;
                }
            }
            line_search_ns += line_search_start.elapsed().as_nanos();

            iterations += 1;
        }

        // OPTIMIZED: Final calculations using pre-allocated arrays
        // Reuse the arrays we already have
        let final_eval_start = Instant::now();
        linear_pred.assign(&offset);
        crate::glm::matrix_vector_mul_add_inplace(
            &design_matrix.view(),
            &beta.view(),
            &mut linear_pred,
        );

        for i in 0..n_samples {
            pi[i] = 1.0 / (1.0 + (-linear_pred[i]).exp());
        }

        for i in 0..n_samples {
            weights[i] = pi[i] * (1.0 - pi[i]);
        }

        for i in 0..n_samples {
            sqrt_weights[i] = if weights[i] > 1e-10 {
                weights[i].sqrt()
            } else {
                0.0
            };
        }

        for i in 0..n_samples {
            let sw = sqrt_weights[i];
            for j in 0..n_params {
                weighted_x[[i, j]] = design_matrix[[i, j]] * sw;
            }
        }
        ndarray::linalg::general_mat_mul(1.0, &weighted_x.t(), &weighted_x, 0.0, &mut fisher_info);

        // Calculate log determinant WITHOUT regularization for proper Firth penalty
        // (Regularization would bias the penalty term)
        let (_, r) = match fisher_info.qr() {
            Ok(qr) => qr,
            Err(_) => return None,
        };
        let mut log_det = 0.0;
        for i in 0..r.nrows().min(r.ncols()) {
            let diag_elem = r[[i, i]];
            if diag_elem.abs() < 1e-8 {
                return None; // Fisher information is singular
            }
            log_det += diag_elem.abs().ln();
        }
        let deviance = Self::calculate_firth_deviance(y, pi.view(), log_det);

        // Add regularization AFTER penalty calculation for numerical inversion only
        let regularization = 1e-6;
        for i in 0..fisher_info.nrows().min(fisher_info.ncols()) {
            fisher_info[[i, i]] += regularization;
        }
        final_eval_ns += final_eval_start.elapsed().as_nanos();

        let hot_loop_total_ns = state_eval_ns
            + fisher_assembly_ns
            + matrix_factorization_and_inverse_ns
            + hat_diag_ns
            + score_assembly_ns
            + line_search_ns
            + final_eval_ns;
        Self::set_span_attr_i64(
            "firth.full_model.iterations",
            Self::saturating_u128_to_i64(iterations as u128),
        );
        Self::set_span_attr_i64(
            "firth.full_model.line_search_steps",
            Self::saturating_u128_to_i64(line_search_steps as u128),
        );
        Self::set_span_attr_f64(
            "firth.full_model.loop.state_eval.total_ms",
            Self::nanos_to_ms(state_eval_ns),
        );
        Self::set_span_attr_f64(
            "firth.full_model.loop.fisher_assembly.total_ms",
            Self::nanos_to_ms(fisher_assembly_ns),
        );
        Self::set_span_attr_f64(
            "firth.full_model.loop.factorization_and_inverse.total_ms",
            Self::nanos_to_ms(matrix_factorization_and_inverse_ns),
        );
        Self::set_span_attr_f64(
            "firth.full_model.loop.hat_diag.total_ms",
            Self::nanos_to_ms(hat_diag_ns),
        );
        Self::set_span_attr_f64(
            "firth.full_model.loop.score_assembly.total_ms",
            Self::nanos_to_ms(score_assembly_ns),
        );
        Self::set_span_attr_f64(
            "firth.full_model.loop.line_search.total_ms",
            Self::nanos_to_ms(line_search_ns),
        );
        Self::set_span_attr_f64(
            "firth.full_model.loop.final_eval.total_ms",
            Self::nanos_to_ms(final_eval_ns),
        );
        Self::set_span_attr_f64(
            "firth.full_model.hot_loops.total_ms",
            Self::nanos_to_ms(hot_loop_total_ns),
        );
        Self::set_span_attr_f64(
            "firth.full_model.elapsed.total_ms",
            start_time.elapsed().as_secs_f64() * 1000.0,
        );

        Some(FirthFit {
            beta,
            log_likelihood: LogLikelihood {
                fisher_info,
                deviance,
            },
            converged,
        })
    }

    /// Calculate Firth penalized deviance
    fn calculate_firth_deviance(y: ArrayView1<f64>, pi: ArrayView1<f64>, log_det: f64) -> f64 {
        let mut unpenalized_deviance = 0.0;
        for i in 0..y.len() {
            let pi_clamped = pi[i].clamp(1e-15, 1.0 - 1e-15);
            unpenalized_deviance -=
                2.0 * (y[i] * pi_clamped.ln() + (1.0 - y[i]) * (1.0 - pi_clamped).ln());
        }
        unpenalized_deviance - log_det // Firth penalty
    }

    /// Calculate simple deviance without Firth penalty (for line search)
    fn calculate_simple_deviance(y: ArrayView1<f64>, pi: ArrayView1<f64>) -> f64 {
        let mut deviance = 0.0;
        for i in 0..y.len() {
            let pi_clamped = pi[i].clamp(1e-15, 1.0 - 1e-15);
            deviance -= 2.0 * (y[i] * pi_clamped.ln() + (1.0 - y[i]) * (1.0 - pi_clamped).ln());
        }
        deviance
    }
}

impl FirthRegression for FirthSolver {
    fn fit_null_model(
        &self,
        y: ArrayView1<f64>,
        covariates: ArrayView2<f64>,
        mask: ArrayView1<bool>,
        offset: Option<ArrayView1<f64>>,
        includes_intercept: bool,
        config: &FirthConfig,
    ) -> Option<Array1<f64>> {
        let n_samples = y.len();
        let mut firth_offset = Array1::zeros(n_samples);

        // Handle offset
        let offset_array = match offset {
            Some(o) => o.to_owned(),
            None => Array1::zeros(n_samples),
        };
        let offset = offset_array.view();

        // Extract masked data (simplified approach)
        let masked_indices: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &m)| if m { Some(i) } else { None })
            .collect();

        let n_masked = masked_indices.len();
        let n_covs = covariates.ncols();

        let mut masked_y = Array1::zeros(n_masked);
        let mut masked_offset = Array1::zeros(n_masked);
        let mut masked_covs = Array2::zeros((n_masked, n_covs));

        for (idx, &orig_idx) in masked_indices.iter().enumerate() {
            masked_y[idx] = y[orig_idx];
            masked_offset[idx] = offset[orig_idx];
            for j in 0..n_covs {
                masked_covs[[idx, j]] = covariates[[orig_idx, j]];
            }
        }

        // Simple initialization
        let mut beta_init = Array1::zeros(n_covs);
        if includes_intercept && n_covs > 0 {
            let case_count = masked_y.sum();
            let total_count = n_masked as f64;
            let case_rate = (0.5 + case_count) / (total_count + 1.0);
            let mean_offset = masked_offset.mean().unwrap_or(0.0);
            beta_init[0] = (case_rate / (1.0 - case_rate)).ln() - mean_offset;
        }

        // Fit the null model
        let firth_fit = Self::fit_firth_full_model(
            beta_init,
            masked_covs.view(),
            masked_y.view(),
            masked_offset.view(),
            config,
        )?;

        if !firth_fit.converged {
            warn!("Firth null model failed to converge");
            return None;
        }

        // Calculate offsets for all samples
        for (idx, &orig_idx) in masked_indices.iter().enumerate() {
            let covariate_effect = masked_covs.row(idx).dot(&firth_fit.beta);
            firth_offset[orig_idx] = masked_offset[idx] + covariate_effect;
        }

        Some(firth_offset)
    }

    fn fit_snp(
        &self,
        carrier_g: &[f64],
        carrier_y: &[f64],
        carrier_offset: &[f64],
        dev_non_carriers: f64,
        config: &FirthConfig,
    ) -> Option<FirthStatistics> {
        if carrier_g.is_empty()
            || carrier_g.len() != carrier_y.len()
            || carrier_g.len() != carrier_offset.len()
        {
            return None;
        }

        let mut dev_carriers_at_zero = 0.0;
        let mut fisher_at_zero = 0.0;
        for j in 0..carrier_g.len() {
            let pi = 1.0 / (1.0 + (-carrier_offset[j]).exp());
            dev_carriers_at_zero += sample_deviance(carrier_y[j], pi);
            let w = pi * (1.0 - pi);
            fisher_at_zero += carrier_g[j] * carrier_g[j] * w;
        }

        let dev_total = dev_non_carriers + dev_carriers_at_zero;
        let null_deviance = if fisher_at_zero > 1e-6 {
            dev_total - fisher_at_zero.ln()
        } else {
            return None;
        };

        // Fit using compact-carrier Newton-Raphson
        let firth_fit = Self::fit_firth_compact(
            carrier_g,
            carrier_y,
            carrier_offset,
            dev_non_carriers,
            config,
        )?;

        if !firth_fit.converged {
            return None;
        }

        let effect = firth_fit.beta[0];
        let chi_square = null_deviance - firth_fit.log_likelihood.deviance;
        let p_value = lrt_pvalue_one_df(chi_square);
        let standard_error = genotype_standard_error(firth_fit.log_likelihood.fisher_info[[0, 0]]);

        Some(FirthStatistics {
            effect,
            standard_error,
            chi_square,
            p_value,
        })
    }

    fn fit_snp_from_genotype(
        &self,
        genotype: ArrayView1<f64>,
        y: ArrayView1<f64>,
        firth_offset: ArrayView1<f64>,
        mask: ArrayView1<bool>,
        config: &FirthConfig,
    ) -> Option<FirthStatistics> {
        if genotype.len() != y.len() || y.len() != firth_offset.len() || y.len() != mask.len() {
            return None;
        }

        let mut carrier_g = Vec::new();
        let mut carrier_y = Vec::new();
        let mut carrier_offset = Vec::new();
        let mut dev_total_at_zero = 0.0;
        let mut carrier_dev_at_zero = 0.0;

        for i in 0..genotype.len() {
            if !mask[i] {
                continue;
            }

            let y_i = y[i];
            let offset_i = firth_offset[i];
            let pi0 = 1.0 / (1.0 + (-offset_i).exp());
            let dev_i = sample_deviance(y_i, pi0);
            dev_total_at_zero += dev_i;

            let g_i = genotype[i];
            if g_i.abs() > 1e-12 {
                carrier_g.push(g_i);
                carrier_y.push(y_i);
                carrier_offset.push(offset_i);
                carrier_dev_at_zero += dev_i;
            }
        }

        if carrier_g.is_empty() {
            return None;
        }

        let dev_non_carriers = dev_total_at_zero - carrier_dev_at_zero;
        self.fit_snp(
            &carrier_g,
            &carrier_y,
            &carrier_offset,
            dev_non_carriers,
            config,
        )
    }
}

impl FirthSolver {
    /// Same statistic as [`FirthRegression::fit_snp_from_genotype`] when the
    /// caller has already split the masked cohort into carriers and the
    /// non-carrier deviance at beta = 0. Skips the second full-cohort scan
    /// that wrapper performs after residualization.
    pub(crate) fn fit_snp_from_carriers(
        &self,
        carrier_g: &[f64],
        carrier_y: &[f64],
        carrier_offset: &[f64],
        dev_non_carriers: f64,
        config: &FirthConfig,
    ) -> Option<FirthStatistics> {
        self.fit_snp(
            carrier_g,
            carrier_y,
            carrier_offset,
            dev_non_carriers,
            config,
        )
    }
}

impl Default for FirthSolver {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod lrt_underflow_tests {
    use super::lrt_pvalue_one_df;

    /// Pins the deleted asymptotic branch. `erfc` is still nonzero at 1450
    /// and has reached 0 by 1480, where the floor is the only remaining value.
    /// A restored asymptotic would have to match these bits, including the
    /// subnormal at 1450 that the old missing-`ln 2` form happened to share
    /// with `erfc`.
    #[test]
    fn lrt_pvalue_is_erfc_until_the_floor() {
        let at_1450 = lrt_pvalue_one_df(1450.0);
        assert_eq!(at_1450.to_bits(), 0x588d09);
        assert!(at_1450 > 1e-323);
        for chi2 in [1480.0, 1500.0, 2000.0] {
            assert_eq!(lrt_pvalue_one_df(chi2), 1e-323, "chi2 {chi2}");
        }
        assert_eq!(lrt_pvalue_one_df(-1.0), 1.0);
    }
}
