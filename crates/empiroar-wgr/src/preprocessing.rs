//! WGR preprocessing module for standardization and residualization
//!
//!
//! ## Key Functions:
//! - Phenotype residualization (remove covariate effects)
//! - Genotype residualization (remove covariate effects)
//! - Standardization (G'G = N-K scaling)
//! - Binary trait linear approximation for Step 1
//! - Orthonormal covariate basis (eigendecomposition of X'X) for numerical stability

use crate::entities::WgrError;
use empiroar_repos::phenotype_repo::PhenotypeType;
use log::{debug, info, warn};
use ndarray::{s, Array1, Array2, Axis};
use ndarray_linalg::Solve;

/// Configuration for WGR preprocessing
#[derive(Debug, Clone)]
pub struct WgrPreprocessingConfig {
    /// Whether to residualize phenotypes for covariates
    pub residualize_phenotypes: bool,
    /// Whether to residualize genotypes for covariates  
    pub residualize_genotypes: bool,
    /// Numerical tolerance for computations
    pub numerical_tolerance: f64,
    /// Whether to add intercept to covariates
    pub add_intercept: bool,
    /// Minimum variance threshold for standardization
    pub min_variance_threshold: f64,
    /// Covariate processing: `true` = orthonormal basis, `false` = simple standardization
    pub use_orthonormal_basis: bool,
    /// Relative tolerance for discarding small eigenvalues in the orthonormal basis
    pub eigen_val_rel_tol: f64,
}

impl Default for WgrPreprocessingConfig {
    fn default() -> Self {
        Self {
            residualize_phenotypes: true,
            residualize_genotypes: true,
            numerical_tolerance: 1e-8,
            add_intercept: true,
            min_variance_threshold: 1e-8,
            use_orthonormal_basis: true,
            eigen_val_rel_tol: 1e-15,
        }
    }
}

/// WGR preprocessing results
#[derive(Debug, Clone)]
pub struct PreprocessingResult {
    /// Preprocessed phenotype vector
    pub phenotype: Array1<f64>,
    /// Preprocessed genotype matrix (samples × variants)
    pub genotypes: Array2<f64>,
    /// Preprocessed covariate matrix (samples × covariates)
    pub covariates: Array2<f64>,
    /// Phenotype preprocessing metadata
    pub phenotype_metadata: PhenotypePreprocessingMetadata,
    /// Genotype preprocessing metadata
    pub genotype_metadata: GenotypePreprocessingMetadata,
}

/// Metadata from phenotype preprocessing
#[derive(Debug, Clone)]
pub struct PhenotypePreprocessingMetadata {
    /// Original phenotype mean (before residualization)
    pub original_mean: f64,
    /// Original phenotype variance (before residualization)
    pub original_variance: f64,
    /// Residual variance after covariate adjustment
    pub residual_variance: f64,
    /// Whether phenotype was residualized
    pub was_residualized: bool,
    /// Effective sample size (N - num_covariates)
    pub effective_sample_size: f64,
    /// Phenotype type used for processing
    pub phenotype_type: PhenotypeType,
    /// Null model offsets for binary traits (empty for quantitative)
    pub null_model_offsets: Option<Array1<f64>>,
    /// Null model coefficients for binary traits (empty for quantitative)
    pub null_model_coefficients: Option<Array1<f64>>,
}

/// Metadata from genotype preprocessing  
#[derive(Debug, Clone)]
pub struct GenotypePreprocessingMetadata {
    /// Number of variants processed
    pub n_variants: usize,
    /// Number of variants with low variance (excluded)
    pub n_low_variance_variants: usize,
    /// Whether genotypes were residualized
    pub was_residualized: bool,
    /// Scaling factor applied to genotypes (typically sqrt(N-K))
    pub scaling_factor: f64,
    /// Variant-wise means before standardization
    pub variant_means: Vec<f64>,
    /// Variant-wise standard deviations before standardization  
    pub variant_std_devs: Vec<f64>,
}

/// Main WGR preprocessing implementation
pub struct WgrPreprocessor {
    pub config: WgrPreprocessingConfig,
}

impl WgrPreprocessor {
    /// Create new WGR preprocessor with default config
    pub fn new() -> Self {
        Self {
            config: WgrPreprocessingConfig::default(),
        }
    }

    /// Create preprocessor with custom configuration
    pub fn with_config(config: WgrPreprocessingConfig) -> Self {
        Self { config }
    }

    /// Complete WGR preprocessing pipeline
    ///
    /// Full WGR Step 1 preprocessing:
    /// 1. **Covariate processing**: orthonormal basis by default, or per-column
    ///    standardization (N-1 sample variance, mean-centered, unit variance)
    /// 2. **Phenotype residualization**: least squares against the processed covariates
    /// 3. **Phenotype scaling**: residuals divided by `||Y_resid|| / sqrt(N - K)`,
    ///    so their sum of squares is N - K; skipped when residualization is off
    ///    or there are no covariates
    /// 4. **Genotype processing**: residualize and scale so that G'G = N-K
    pub fn preprocess_for_regenie(
        &self,
        phenotype: &Array1<f64>,
        genotypes: &Array2<f64>,
        covariates: Option<&Array2<f64>>,
        phenotype_type: &PhenotypeType,
    ) -> Result<PreprocessingResult, WgrError> {
        debug!("Starting WGR preprocessing pipeline");
        debug!("   Phenotype type: {:?}", phenotype_type);
        debug!(
            "   Samples: {}, Variants: {}",
            genotypes.nrows(),
            genotypes.ncols()
        );

        if let Some(cov) = covariates {
            debug!("   Covariates: {}", cov.ncols());
        } else {
            debug!("   No covariates provided");
        }

        // Input data analysis
        let pheno_input_stats = (
            phenotype.iter().cloned().fold(f64::INFINITY, f64::min),
            phenotype.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            phenotype.mean().unwrap_or(0.0),
            phenotype.std(1.0),
        );
        debug!("Input phenotype analysis");
        debug!(
            "   Input phenotype: min={:.6}, max={:.6}, mean={:.6}, std={:.6}",
            pheno_input_stats.0, pheno_input_stats.1, pheno_input_stats.2, pheno_input_stats.3
        );
        debug!("   Phenotype type: {:?}", phenotype_type);

        // Input genotype analysis (per-SNP logging removed for performance)

        // Validate inputs
        self.validate_inputs(phenotype, genotypes, covariates)?;

        // Step 1: covariate processing (orthonormal basis or per-column standardization)
        debug!("PREPROCESSING DEBUG: Step 1 - Standardizing covariates");
        let prepared_covariates =
            self.regenie_standardize_covariates(covariates, phenotype.len())?;
        debug!(
            "   Prepared & standardized covariates shape: {}x{}",
            prepared_covariates.nrows(),
            prepared_covariates.ncols()
        );

        // Debug covariate processing
        if prepared_covariates.ncols() > 0 {
            let cov_means: Vec<f64> = (0..prepared_covariates.ncols())
                .map(|j| prepared_covariates.column(j).mean().unwrap_or(0.0))
                .collect();
            let cov_stds: Vec<f64> = (0..prepared_covariates.ncols())
                .map(|j| prepared_covariates.column(j).std(1.0))
                .collect();

            debug!(
                "   Standardized covariates: {} columns",
                prepared_covariates.ncols()
            );
            for (j, (&mean, &std)) in cov_means.iter().zip(cov_stds.iter()).enumerate() {
                debug!("     Covariate[{}]: mean={:.6}, std={:.6}", j, mean, std);
            }

            // Check orthonormality if using the orthonormal basis
            if self.config.use_orthonormal_basis {
                let is_orthonormal = self.is_matrix_orthonormal(&prepared_covariates);
                debug!(
                    "   Orthonormal basis check: {}",
                    if is_orthonormal { "PASSED" } else { "FAILED" }
                );
            }
        }

        // Step 2: WGR phenotype residualization and scaling
        debug!("PREPROCESSING DEBUG: Step 2 - Processing phenotype");
        let (processed_phenotype, phenotype_metadata) = self
            .regenie_residualize_and_scale_phenotype(
                phenotype,
                &prepared_covariates,
                phenotype_type,
            )?;

        // Debug phenotype processing results
        let pheno_output_stats = (
            processed_phenotype
                .iter()
                .cloned()
                .fold(f64::INFINITY, f64::min),
            processed_phenotype
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max),
            processed_phenotype.mean().unwrap_or(0.0),
            processed_phenotype.std(1.0),
        );
        debug!(
            "   Output phenotype: min={:.6}, max={:.6}, mean={:.6}, std={:.6}",
            pheno_output_stats.0, pheno_output_stats.1, pheno_output_stats.2, pheno_output_stats.3
        );
        debug!(
            "   Phenotype scaling: input_std={:.6} → output_std={:.6} (factor={:.6}x)",
            pheno_input_stats.3,
            pheno_output_stats.3,
            pheno_output_stats.3 / pheno_input_stats.3
        );
        debug!(
            "   Residual variance: {:.6}",
            phenotype_metadata.residual_variance
        );
        debug!(
            "   Effective sample size: {:.1}",
            phenotype_metadata.effective_sample_size
        );

        // Step 3: WGR genotype processing (residualize and scale: G'G = N-K)
        debug!("PREPROCESSING DEBUG: Step 3 - Processing genotypes");
        let mut genotypes_copy = genotypes.clone(); // Single clone needed since we take immutable reference
        let genotype_metadata =
            self.preprocess_genotypes_inplace(&mut genotypes_copy, &prepared_covariates)?;

        // Debug genotype processing results
        let n_variants_processed = genotype_metadata.n_variants;
        let n_variants_excluded = genotype_metadata.n_low_variance_variants;
        debug!(
            "   Genotype processing: {} variants → {} kept ({} excluded)",
            genotypes.ncols(),
            n_variants_processed,
            n_variants_excluded
        );
        debug!(
            "   WGR scaling factor: {:.6}",
            genotype_metadata.scaling_factor
        );
        debug!(
            "   Expected WGR scaling: sqrt({} - {}) = {:.6}",
            phenotype.len(),
            prepared_covariates.ncols(),
            ((phenotype.len() - prepared_covariates.ncols()) as f64).sqrt()
        );

        // Sample output genotype statistics
        for j in 0..std::cmp::min(3, genotypes_copy.ncols()) {
            let snp_column = genotypes_copy.column(j);
            let snp_stats = (
                snp_column.iter().cloned().fold(f64::INFINITY, f64::min),
                snp_column.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                snp_column.mean().unwrap_or(0.0),
                snp_column.std(1.0),
            );
            debug!(
                "   Output SNP[{}]: min={:.6}, max={:.6}, mean={:.6}, std={:.6}",
                j, snp_stats.0, snp_stats.1, snp_stats.2, snp_stats.3
            );
        }

        // Check WGR genotype expectation: should have mean ≈ 0, specific variance properties
        let overall_geno_mean = genotypes_copy.mean().unwrap_or(0.0);
        let overall_geno_std = genotypes_copy.std(1.0);
        debug!(
            "   Overall genotype stats: mean={:.6}, std={:.6}",
            overall_geno_mean, overall_geno_std
        );

        if overall_geno_mean.abs() > 0.01 {
            warn!(
                "   Genotypes not well-centered (mean={:.6}). WGR expects mean ≈ 0",
                overall_geno_mean
            );
        }

        // Check if genotype scaling matches WGR expectation
        let expected_wgr_scaling = ((phenotype.len() - prepared_covariates.ncols()) as f64).sqrt()
            / phenotype.len() as f64;
        let scaling_ratio = genotype_metadata.scaling_factor / expected_wgr_scaling;
        debug!(
            "   Scaling check: applied={:.6}, expected={:.6}, ratio={:.6}",
            genotype_metadata.scaling_factor, expected_wgr_scaling, scaling_ratio
        );

        if (scaling_ratio - 1.0).abs() > 0.1 {
            warn!(
                "   Genotype scaling may not match WGR (ratio={:.2}x)",
                scaling_ratio
            );
            warn!("      This could contribute to scaling differences in final predictions");
        }

        debug!("WGR preprocessing completed successfully");
        debug!(
            "   Processed phenotype: mean={:.6}, var={:.6}",
            processed_phenotype.mean().unwrap_or(0.0),
            processed_phenotype.var(1.0)
        );
        debug!(
            "   Processed genotypes: {}x{}",
            genotypes_copy.nrows(),
            genotypes_copy.ncols()
        );

        Ok(PreprocessingResult {
            phenotype: processed_phenotype,
            genotypes: genotypes_copy,
            covariates: prepared_covariates,
            phenotype_metadata,
            genotype_metadata,
        })
    }

    /// Prepare covariates: prepend an intercept when configured, then either
    /// build an orthonormal basis (default) or standardize each column.
    ///
    /// Column standardization:
    /// 1. Compute sample variance using N-1 denominator
    /// 2. Mean-center all covariates
    /// 3. Scale by sample standard deviation
    /// 4. Special handling: intercept column SD set to 1 if originally 0
    pub fn regenie_standardize_covariates(
        &self,
        covariates: Option<&Array2<f64>>,
        n_samples: usize,
    ) -> Result<Array2<f64>, WgrError> {
        match covariates {
            Some(cov) => {
                if cov.nrows() != n_samples {
                    return Err(WgrError::InvalidInput(format!(
                        "Covariate matrix has {} rows but need {} samples",
                        cov.nrows(),
                        n_samples
                    )));
                }

                // MEMORY OPTIMIZATION: Avoid cloning when intercept is not needed
                let mut prepared_cov = if self.config.add_intercept {
                    // Need to add intercept column - must create new matrix
                    let mut new_cov = Array2::ones((n_samples, cov.ncols() + 1));
                    new_cov.slice_mut(s![.., 1..]).assign(cov);
                    new_cov
                } else {
                    // No intercept needed - work with owned copy for in-place operations
                    // This is still necessary because we need to modify the matrix
                    cov.to_owned()
                };

                // **CRITICAL FIX**: Choose processing approach based on configuration
                if self.config.use_orthonormal_basis {
                    info!("Using an orthonormal covariate basis");
                    let orthonormal_covariates = self.regenie_get_basis(&mut prepared_cov)?;
                    Ok(orthonormal_covariates)
                } else {
                    info!("Using simple standardization for covariate processing (legacy mode)");
                    self.apply_simple_standardization(&mut prepared_cov, n_samples)?;
                    Ok(prepared_cov)
                }
            }
            None => {
                if self.config.add_intercept {
                    // Create intercept-only matrix (already orthonormal - all 1s)
                    Ok(Array2::ones((n_samples, 1)))
                } else {
                    // No covariates
                    Ok(Array2::zeros((n_samples, 0)))
                }
            }
        }
    }

    /// Orthonormal covariate basis:
    /// 1. Eigendecompose X'X matrix
    /// 2. Keep eigenvalues above relative tolerance threshold  
    /// 3. Transform X to orthonormal basis: X_new = X * V * D^(-1/2)
    /// 4. Result has property: X_new' * X_new = I (identity matrix)
    ///
    /// **Critical advantage**: Enables simplified regression β = Y' * X (instead of expensive (X'X)^(-1) * X'Y)
    pub fn regenie_get_basis(
        &self,
        covariates_matrix: &mut Array2<f64>,
    ) -> Result<Array2<f64>, WgrError> {
        use ndarray_linalg::Eigh;

        let (n_samples, n_covariates) = covariates_matrix.dim();
        debug!(
            "   Orthonormal basis: processing {}×{} covariate matrix",
            n_samples, n_covariates
        );

        if n_covariates == 0 {
            return Ok(Array2::zeros((n_samples, 0)));
        }

        // Step 1: Compute X'X (covariance matrix)
        let xtx = covariates_matrix.t().dot(covariates_matrix);
        debug!(
            "   Computing eigendecomposition of {}×{} covariance matrix",
            xtx.nrows(),
            xtx.ncols()
        );

        // Step 2: Eigendecompose X'X (eigenvalues sorted in increasing order)
        let (eigenvalues, eigenvectors) = match xtx.eigh(ndarray_linalg::UPLO::Upper) {
            Ok((evals, evecs)) => (evals, evecs),
            Err(e) => {
                return Err(WgrError::ComputationError(format!(
                    "Eigendecomposition of X'X failed while building the orthonormal covariate basis: {}",
                    e
                )));
            }
        };

        // Step 3: Keep eigenvalues above a tolerance relative to the largest
        let max_eigenval = eigenvalues[eigenvalues.len() - 1]; // Largest eigenvalue (sorted increasing)
        let threshold = max_eigenval * self.config.eigen_val_rel_tol;
        let non_zero_count = eigenvalues.iter().filter(|&&d| d > threshold).count();

        debug!(
            "   Eigenvalues: max={:.2e}, threshold={:.2e}, keeping {} of {} dimensions",
            max_eigenval, threshold, non_zero_count, n_covariates
        );

        if non_zero_count == 0 {
            warn!("   No eigenvalues above threshold - returning zero matrix");
            return Ok(Array2::zeros((n_samples, 0)));
        }

        // Step 4: Extract non-zero eigencomponents (rightmost columns, largest eigenvalues)
        let start_idx = eigenvalues.len() - non_zero_count;
        let selected_eigenvals = eigenvalues.slice(s![start_idx..]);
        let selected_eigenvecs = eigenvectors.slice(s![.., start_idx..]);

        // Step 5: Create orthonormal transformation: X_new = X * V * D^(-1/2)
        let sqrt_inv_eigenvals: Array1<f64> = selected_eigenvals.mapv(|d| {
            if d > self.config.numerical_tolerance {
                1.0 / d.sqrt()
            } else {
                0.0 // Handle near-zero eigenvalues gracefully
            }
        });

        // MEMORY OPTIMIZATION: Apply transformation efficiently using in-place operations
        // Step 5a: First compute X * V (reuse covariates_matrix space when possible)
        let x_times_v = covariates_matrix.dot(&selected_eigenvecs);

        debug!(
            "   Transformation dimensions: X_times_v={}×{}, sqrt_inv_eigenvals={}",
            x_times_v.nrows(),
            x_times_v.ncols(),
            sqrt_inv_eigenvals.len()
        );

        // Step 5b: Apply scaling using efficient vectorized operations
        // Instead of creating a new matrix, transform x_times_v in-place
        let mut x_orthonormal = x_times_v; // Take ownership to avoid extra allocation

        // Apply scaling column-wise using ndarray's efficient operations
        for (j, &scale_factor) in sqrt_inv_eigenvals.iter().enumerate() {
            if j < x_orthonormal.ncols() {
                x_orthonormal
                    .column_mut(j)
                    .mapv_inplace(|x| x * scale_factor);
            }
        }

        // Verification: Check orthonormality property (X'X ≈ I)
        if n_covariates <= 10 {
            // Only for small matrices to avoid computation overhead
            let xtx_result = x_orthonormal.t().dot(&x_orthonormal);
            let identity_error = &xtx_result - &Array2::<f64>::eye(x_orthonormal.ncols());
            let max_error = identity_error.iter().map(|&x| x.abs()).fold(0.0, f64::max);
            debug!("   Orthonormality check: max |X'X - I| = {:.2e}", max_error);

            if max_error > 1e-10 {
                warn!(
                    "   Large orthonormality error: {:.2e} (may indicate numerical issues)",
                    max_error
                );
            }
        }

        debug!(
            "   Orthonormal basis built: {}×{} → {}×{} orthonormal matrix",
            n_samples,
            n_covariates,
            x_orthonormal.nrows(),
            x_orthonormal.ncols()
        );

        Ok(x_orthonormal)
    }

    /// Apply per-column standardization (legacy covariate mode)
    ///
    /// Used when use_orthonormal_basis = false or for comparison purposes
    fn apply_simple_standardization(
        &self,
        covariates_matrix: &mut Array2<f64>,
        n_samples: usize,
    ) -> Result<(), WgrError> {
        let n_covariates = covariates_matrix.ncols();
        debug!(
            "   Applying simple standardization to {} covariates",
            n_covariates
        );

        for col_idx in 0..n_covariates {
            let mut column = covariates_matrix.column_mut(col_idx);

            // Compute mean
            let mean = column.mean().unwrap_or(0.0);

            // Mean-center first
            column.mapv_inplace(|x| x - mean);

            // Compute sample standard deviation (N-1 denominator)
            let n_analyzed = n_samples as f64 - 1.0;
            let variance = column.mapv(|x| x * x).sum() / n_analyzed;
            let std_dev = variance.sqrt();

            // SD=0 is expected only for the intercept column (set to 1)
            let final_std_dev = if std_dev < self.config.numerical_tolerance {
                if col_idx == 0 && self.config.add_intercept {
                    // Intercept column with SD=0 is normal, set to 1
                    1.0
                } else {
                    // Non-intercept column with SD=0 is problematic but handle gracefully
                    warn!(
                        "Covariate column {} has SD=0, setting to 1 to avoid division by zero",
                        col_idx
                    );
                    1.0
                }
            } else {
                std_dev
            };

            // Scale by standard deviation
            column.mapv_inplace(|x| x / final_std_dev);

            debug!(
                "     Column {}: mean={:.6}, std_dev={:.6}",
                col_idx, mean, final_std_dev
            );
        }

        Ok(())
    }

    /// Residualize the phenotype on the covariates and scale the residuals.
    ///
    /// The covariate coefficients come from one of two formulas:
    /// 1. General least squares: β = (X'X)^(-1) * X'Y
    /// 2. Orthonormal covariates (X'X = I): β = X'Y
    ///
    /// The second applies when the orthonormal basis is configured or the
    /// covariates are detected to be orthonormal. With the basis configured,
    /// the caller must pass covariates with X'X = I on the rows where the
    /// phenotype is finite; the formula is not re-checked on that subset.
    pub fn regenie_residualize_and_scale_phenotype(
        &self,
        phenotype: &Array1<f64>,
        standardized_covariates: &Array2<f64>,
        phenotype_type: &PhenotypeType,
    ) -> Result<(Array1<f64>, PhenotypePreprocessingMetadata), WgrError> {
        // If the phenotype has NaN values (missing samples from union intersection),
        // filter to finite samples, run preprocessing on the compact data, and map back.
        let has_nan = phenotype.iter().any(|v| !v.is_finite());
        if has_nan {
            let valid_indices: Vec<usize> = phenotype
                .iter()
                .enumerate()
                .filter(|(_, &v)| v.is_finite())
                .map(|(i, _)| i)
                .collect();

            if valid_indices.is_empty() {
                return Err(WgrError::InvalidInput(
                    "Phenotype has no finite values -- cannot preprocess".to_string(),
                ));
            }

            let compact_phenotype = phenotype.select(Axis(0), &valid_indices);
            let compact_covariates = standardized_covariates.select(Axis(0), &valid_indices);

            let (compact_result, mut metadata) = self.regenie_residualize_and_scale_phenotype(
                &compact_phenotype,
                &compact_covariates,
                phenotype_type,
            )?;

            // Map preprocessed values back to the full array; NaN positions stay NaN.
            let n_full = phenotype.len();
            let mut full_result = Array1::from_elem(n_full, f64::NAN);
            for (compact_idx, &full_idx) in valid_indices.iter().enumerate() {
                full_result[full_idx] = compact_result[compact_idx];
            }

            // Map null_model_offsets back to full size if present.
            if let Some(ref compact_offsets) = metadata.null_model_offsets {
                let mut full_offsets = Array1::from_elem(n_full, f64::NAN);
                for (compact_idx, &full_idx) in valid_indices.iter().enumerate() {
                    full_offsets[full_idx] = compact_offsets[compact_idx];
                }
                metadata.null_model_offsets = Some(full_offsets);
            }

            // Adjust effective_sample_size to reflect the full sample count
            // (downstream code expects it based on n_total - n_covariates).
            metadata.effective_sample_size = (n_full - standardized_covariates.ncols()) as f64;

            return Ok((full_result, metadata));
        }

        debug!("PHENOTYPE DEBUG: WGR phenotype residualization and scaling");

        let n_samples = phenotype.len();
        let n_covariates = standardized_covariates.ncols();
        let effective_sample_size = (n_samples - n_covariates) as f64;

        // Calculate original statistics
        let original_mean = phenotype.mean().unwrap_or(0.0);
        let original_variance = phenotype.var(1.0);
        let original_std = original_variance.sqrt();
        let original_sum_sq = phenotype.mapv(|x| x * x).sum();

        debug!(
            "   Original phenotype: mean={:.6}, var={:.6}, std={:.6}",
            original_mean, original_variance, original_std
        );
        debug!("   Original sum of squares: {:.6}", original_sum_sq);
        debug!(
            "   Effective sample size (N - K): {:.1}",
            effective_sample_size
        );
        debug!(
            "   Residualization enabled: {}",
            self.config.residualize_phenotypes
        );
        debug!("   Phenotype type: {:?}", phenotype_type);

        // Binary traits also need covariate logistic null-model offsets for Level 1
        let (null_model_offsets, null_model_coefficients) = match phenotype_type {
            PhenotypeType::Binary if n_covariates > 0 => {
                info!("   BINARY TRAIT: Fitting covariate-only logistic null model");
                match self.fit_logistic_null_model(phenotype, standardized_covariates) {
                    Ok((offsets, coeffs)) => {
                        info!("   Logistic null model fitted successfully");
                        info!(
                            "      Null model offsets: mean={:.6}, std={:.6}, min={:.6}, max={:.6}",
                            offsets.mean().unwrap_or(0.0),
                            offsets.std(1.0),
                            offsets.iter().fold(f64::INFINITY, |a, &b| a.min(b)),
                            offsets.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b))
                        );
                        info!("      CRITICAL: These null model offsets are ESSENTIAL for correct binary LOCO predictions!");
                        (Some(offsets), Some(coeffs))
                    }
                    Err(e) => {
                        warn!("   Failed to fit logistic null model: {}", e);
                        warn!("   Using fallback null model (intercept only)");
                        // Fallback to simple intercept model
                        let case_proportion = phenotype.mean().unwrap_or(0.5);
                        let logit_offset = (case_proportion / (1.0 - case_proportion)).ln();
                        let offsets = Array1::from_elem(n_samples, logit_offset);
                        let coeffs = Array1::from_vec(vec![logit_offset]);
                        info!(
                            "   Fallback offsets: constant={:.6} (case proportion: {:.3})",
                            logit_offset, case_proportion
                        );
                        (Some(offsets), Some(coeffs))
                    }
                }
            }
            PhenotypeType::Binary => {
                info!("   BINARY TRAIT: No covariates present - using intercept-only null model");
                let case_proportion = phenotype.mean().unwrap_or(0.5);
                let logit_offset = (case_proportion / (1.0 - case_proportion)).ln();
                let offsets = Array1::from_elem(n_samples, logit_offset);
                let coeffs = Array1::from_vec(vec![logit_offset]);
                info!(
                    "      Intercept-only offsets: constant={:.6} (case proportion: {:.3})",
                    logit_offset, case_proportion
                );
                (Some(offsets), Some(coeffs))
            }
            _ => {
                // Quantitative traits - no null model needed
                info!("   QUANTITATIVE TRAIT: No null model offsets needed");
                (None, None)
            }
        };

        let (processed_phenotype, residual_variance, was_residualized) = if self
            .config
            .residualize_phenotypes
            && n_covariates > 0
        {
            debug!(
                "   Applying WGR residualization against {} covariates",
                n_covariates
            );

            // **CRITICAL OPTIMIZATION**: Detect orthonormal covariates and use appropriate formula
            let is_orthonormal = self.config.use_orthonormal_basis
                || self.is_matrix_orthonormal(standardized_covariates);

            let beta = if is_orthonormal {
                // Orthonormal covariates: β = X'Y (X'X = I)
                debug!("   Using simplified formula β = Y' * X (orthonormal covariates)");
                standardized_covariates.t().dot(phenotype)
            } else {
                // Standard least squares: β = (X'X)^(-1) * X'Y (when X'X ≠ I)
                debug!(
                    "   Using full least squares β = (X'X)^(-1) * X'Y (non-orthonormal covariates)"
                );
                match self.solve_least_squares_robust(standardized_covariates, phenotype) {
                    Ok(b) => b,
                    Err(e) => {
                        warn!("   Failed to solve least squares system: {}", e);
                        warn!("   Skipping residualization - using raw phenotype");
                        return Ok((
                            phenotype.clone(),
                            PhenotypePreprocessingMetadata {
                                original_mean,
                                original_variance,
                                residual_variance: original_variance,
                                was_residualized: false,
                                effective_sample_size,
                                phenotype_type: phenotype_type.clone(),
                                null_model_offsets,
                                null_model_coefficients,
                            },
                        ));
                    }
                }
            };

            debug!(
                "   Computed covariate effects: beta shape = {}x1",
                beta.len()
            );

            // Step 3: Residualize phenotype: Y_resid = Y - X * β
            let fitted_values = standardized_covariates.dot(&beta); // N × 1
            let residuals = phenotype - &fitted_values;
            let residual_var = residuals.var(1.0);
            debug!("   Residuals computed: residual_var={:.6}", residual_var);

            // Step 4: Level 0 phenotype scale, shared by both trait types.
            // scale_Y = ||Y_resid|| / sqrt(n_samples - K). K is
            // `standardized_covariates.ncols()`, the column count passed in,
            // including a column the orthonormal basis kept. Rank is not recomputed here.
            // `effective_sample_size` is already n_samples - K, so subtracting
            // K again would restore the old N - 2K scale. On the compact
            // recursive call, `n_samples` is the finite count.
            // Missing phenotypes are excluded from the norm: a NaN sum would
            // skip the scale and leave the finite mean uncentered.
            let denominator = effective_sample_size.max(1.0);
            let residual_norm = residuals
                .iter()
                .filter(|value| value.is_finite())
                .map(|value| value * value)
                .sum::<f64>()
                .sqrt();
            let scale_y = residual_norm / denominator.sqrt();
            let scaled_residuals = if scale_y > 1e-8 {
                residuals.mapv(|x| if x.is_finite() { x / scale_y } else { x })
            } else {
                residuals.clone()
            };
            let residual_sum_sq = scaled_residuals.mapv(|x| x * x).sum();
            debug!(
                "   Level 0 scale_Y={:.6} (||Y||={:.6}, denom={:.1}); scaled sum of squares={:.6}",
                scale_y, residual_norm, denominator, residual_sum_sq
            );

            // Final statistics
            let final_mean = scaled_residuals.mean().unwrap_or(0.0);
            let final_var = scaled_residuals.var(1.0);

            debug!(
                "   Final phenotype: mean={:.6}, var={:.6}, std={:.6}, sum_sq={:.6}",
                final_mean,
                final_var,
                final_var.sqrt(),
                scaled_residuals.mapv(|x| x * x).sum()
            );

            match phenotype_type {
                PhenotypeType::Quantitative => {
                    debug!(
                        "   QT Level 0: scaled residual variance = {:.6} (scale_Y={:.6})",
                        final_var, scale_y
                    );
                }
                PhenotypeType::Binary => {
                    debug!(
                        "   BT Level 0: scaled residual variance = {:.6} (scale_Y={:.6})",
                        final_var, scale_y
                    );
                }
                PhenotypeType::Detect => {
                    warn!("   PhenotypeType::Detect should have been resolved by now");
                }
            }

            // Overall preprocessing transformation summary (now identical for QT and BT)
            let input_to_output_scaling = scaled_residuals.std(1.0) / original_std;
            debug!(
                "   Consistent preprocessing: input_std={:.6} → output_std={:.6} (factor={:.6}x)",
                original_std,
                scaled_residuals.std(1.0),
                input_to_output_scaling
            );
            debug!(
                "   Preprocessing complete: both QT and BT use Level 0 scale_Y on residualized phenotypes"
            );

            (scaled_residuals, residual_var, true)
        } else {
            // No residualization - use raw phenotype
            debug!("   No residualization applied (no covariates or disabled)");
            (phenotype.clone(), original_variance, false)
        };

        let phenotype_metadata = PhenotypePreprocessingMetadata {
            original_mean,
            original_variance,
            residual_variance,
            was_residualized,
            effective_sample_size,
            phenotype_type: phenotype_type.clone(),
            null_model_offsets,
            null_model_coefficients,
        };

        debug!(
            "   Final phenotype: mean={:.6}, var={:.6}",
            processed_phenotype.mean().unwrap_or(0.0),
            processed_phenotype.var(1.0)
        );

        Ok((processed_phenotype, phenotype_metadata))
    }

    /// Check if a matrix is orthonormal (X'X ≈ I)
    ///
    /// Used to detect when the coefficients reduce to β = X'Y
    fn is_matrix_orthonormal(&self, matrix: &Array2<f64>) -> bool {
        let n_cols = matrix.ncols();
        if n_cols == 0 || n_cols > 20 {
            // Skip check for very large matrices (performance)
            return false;
        }

        let xtx = matrix.t().dot(matrix);
        let identity = Array2::<f64>::eye(n_cols);
        let diff = &xtx - &identity;
        let max_error = diff.iter().map(|&x| x.abs()).fold(0.0, f64::max);

        let is_orthonormal = max_error < 1e-10;
        if is_orthonormal {
            debug!(
                "   Matrix is orthonormal (max |X'X - I| = {:.2e})",
                max_error
            );
        }

        is_orthonormal
    }

    /// Preprocess genotypes in place
    ///
    /// Residualize and scale genotypes so G'G uses N-K diagonal scaling.
    /// This means:
    /// 1. Residualize each variant against covariates  
    /// 2. Scale so that G'G = N-K (where N = samples, K = covariates)
    ///
    /// MEMORY OPTIMIZATION: Works in-place to avoid copying large genotype matrices
    pub fn preprocess_genotypes_inplace(
        &self,
        genotypes: &mut Array2<f64>,
        covariates: &Array2<f64>,
    ) -> Result<GenotypePreprocessingMetadata, WgrError> {
        debug!("Processing genotypes with WGR scaling (in-place)");

        let (n_samples, n_variants) = genotypes.dim();
        let n_covariates = covariates.ncols();
        let effective_sample_size = (n_samples - n_covariates) as f64;

        debug!(
            "   Genotype matrix: {}x{}, covariates: {}",
            n_samples, n_variants, n_covariates
        );
        debug!("   Effective sample size (N-K): {}", effective_sample_size);

        let mut variant_means = Vec::with_capacity(n_variants);
        let mut variant_std_devs = Vec::with_capacity(n_variants);
        let mut n_low_variance_variants = 0;

        // Calculate original variant statistics using batch operations

        let batch_size = 64; // Process variants in SIMD-friendly batches

        for batch_start in (0..n_variants).step_by(batch_size) {
            let batch_end = (batch_start + batch_size).min(n_variants);

            // CRITICAL SIMD OPTIMIZATION: Batch extract and compute statistics
            // Instead of column-by-column access, use efficient batch operations
            for variant_idx in batch_start..batch_end {
                let original_variant = genotypes.column(variant_idx);

                // SIMD-optimized statistical computations
                // These operations use ndarray's optimized SIMD implementations
                let n = original_variant.len() as f64;
                let sum: f64 = original_variant.sum();
                let sum_sq: f64 = original_variant.mapv(|x| x * x).sum();

                let mean = sum / n;
                let variance = (sum_sq - sum * sum / n) / (n - 1.0);
                let std_dev = variance.sqrt();

                variant_means.push(mean);
                variant_std_devs.push(std_dev);
            }
        }

        // Step 1: Batch residualization (if enabled and covariates present)
        if self.config.residualize_genotypes && n_covariates > 0 {
            debug!("   Computing projection matrix for batch residualization");

            // Compute X'X once (instead of 1000 times!)
            let xtx = covariates.t().dot(covariates);

            // Add small regularization for numerical stability
            let mut xtx_reg = xtx;
            for i in 0..n_covariates {
                xtx_reg[[i, i]] += self.config.numerical_tolerance;
            }

            // Compute (X'X)^(-1) once - this is only 26x26, very fast
            let xtx_inv = match self.solve_linear_system_matrix(&xtx_reg) {
                Ok(inv) => inv,
                Err(_) => {
                    warn!(
                        "Failed to compute covariate projection matrix, skipping residualization"
                    );
                    // Fall back to mean-centering only
                    for (variant_idx, mean) in variant_means.iter().enumerate().take(n_variants) {
                        let mut variant_column = genotypes.column_mut(variant_idx);
                        variant_column.mapv_inplace(|x| x - mean);
                    }
                    // Skip to scaling step - work directly on input matrix
                    return self.apply_regenie_scaling_inplace(
                        genotypes,
                        effective_sample_size,
                        variant_means,
                        variant_std_devs,
                    );
                }
            };

            debug!(
                "   Applying batch residualization to all {} variants",
                n_variants
            );

            // PARALLEL OPTIMIZATION: Process variant batches in parallel
            // This eliminates sequential DGEMM operations that were taking ~2 seconds each
            let batch_size = 100; // Process 100 variants at a time

            // Create batch ranges for parallel processing
            let batch_ranges: Vec<(usize, usize)> = (0..n_variants)
                .step_by(batch_size)
                .map(|batch_start| {
                    let batch_end = (batch_start + batch_size).min(n_variants);
                    (batch_start, batch_end)
                })
                .collect();

            // Process batches in parallel using Rayon
            use rayon::prelude::*;
            let batch_results: Result<Vec<_>, WgrError> = batch_ranges
                .par_iter()
                .map(|&(batch_start, batch_end)| {
                    // Extract batch of variants (n_samples × batch_size matrix)
                    let batch_slice = s![.., batch_start..batch_end];
                    let variant_batch = genotypes.slice(batch_slice).to_owned();

                    // Compute X'G_batch (K × batch_size matrix)
                    let xtg_batch = covariates.t().dot(&variant_batch);

                    // Compute coefficients for entire batch: (X'X)^(-1) * (X'G_batch) (K × batch_size matrix)
                    let coefficients_batch = xtx_inv.dot(&xtg_batch);

                    // Compute fitted values for batch: X * coefficients_batch (n_samples × batch_size matrix)
                    let fitted_batch = covariates.dot(&coefficients_batch);

                    Ok((batch_start, batch_end, fitted_batch))
                })
                .collect();

            // Apply results back to the original matrix
            for (batch_start, batch_end, fitted_batch) in batch_results? {
                let batch_slice = s![.., batch_start..batch_end];
                let mut batch_mut = genotypes.slice_mut(batch_slice);
                batch_mut -= &fitted_batch;
            }

            debug!("   Batch residualization completed");
        } else {
            // Mean-center variants (no residualization)

            // Process variants in SIMD-friendly batches for better cache performance
            let batch_size = 32; // Optimized batch size for SIMD operations

            for batch_start in (0..n_variants).step_by(batch_size) {
                let batch_end = (batch_start + batch_size).min(n_variants);

                // CRITICAL SIMD: Process multiple variants simultaneously
                for (variant_idx, mean) in variant_means
                    .iter()
                    .enumerate()
                    .take(batch_end)
                    .skip(batch_start)
                {
                    let mut variant_column = genotypes.column_mut(variant_idx);
                    // SIMD-optimized mean centering using ndarray's vectorized operations
                    variant_column.mapv_inplace(|x| x - mean);
                }
            }
        }

        // Apply WGR scaling to variants

        // Process variants in SIMD-friendly batches for optimal performance
        let scaling_batch_size = 16; // Smaller batches for memory-intensive scaling operations

        for batch_start in (0..n_variants).step_by(scaling_batch_size) {
            let batch_end = (batch_start + scaling_batch_size).min(n_variants);

            // CRITICAL SIMD: Process scaling operations in batches
            for (variant_idx, std_dev) in variant_std_devs
                .iter()
                .enumerate()
                .take(batch_end)
                .skip(batch_start)
            {
                let mut variant_column = genotypes.column_mut(variant_idx);
                let original_variance = std_dev.powi(2);

                if original_variance < self.config.min_variance_threshold {
                    // SIMD-optimized zero fill for low variance variants
                    variant_column.fill(0.0);
                    n_low_variance_variants += 1;
                    continue;
                }

                // SIMD-optimized sum of squares computation
                // Scale for WGR: so that sum(residual^2) = N-K
                // This ensures G'G has the correct scaling
                let current_sum_sq: f64 = variant_column.mapv(|x| x * x).sum();

                if current_sum_sq > self.config.min_variance_threshold {
                    let scale_factor = (effective_sample_size / current_sum_sq).sqrt();

                    // SIMD-optimized scaling operation
                    variant_column.mapv_inplace(|x| x * scale_factor);
                } else {
                    // Very low variance after residualization
                    variant_column.fill(0.0);
                    n_low_variance_variants += 1;
                }
            }
        }

        // Verify G'G scaling (approximate check on a subset)
        if n_variants > 0 && n_samples > 0 {
            let sample_gg_norm = if n_variants <= 100 {
                // Check full G'G for small matrices
                let gg = genotypes.t().dot(genotypes);
                gg.diag().sum() / n_variants as f64
            } else {
                // Sample-based check for large matrices
                let sample_variants = (n_variants / 10).clamp(10, 100);
                let step = n_variants / sample_variants;
                let mut sum_diag = 0.0;
                for i in (0..n_variants).step_by(step).take(sample_variants) {
                    let col = genotypes.column(i);
                    sum_diag += col.dot(&col);
                }
                sum_diag / sample_variants as f64
            };

            if n_variants <= 100 || n_low_variance_variants > 0 {
                debug!(
                    "   G'G diagonal check: avg={:.6}, target={:.6}",
                    sample_gg_norm, effective_sample_size
                );
            }
        }

        let genotype_metadata = GenotypePreprocessingMetadata {
            n_variants,
            n_low_variance_variants,
            was_residualized: self.config.residualize_genotypes && n_covariates > 0,
            scaling_factor: effective_sample_size.sqrt(),
            variant_means,
            variant_std_devs,
        };

        debug!(
            "   Processed {} variants ({} low variance removed)",
            n_variants - n_low_variance_variants,
            n_low_variance_variants
        );

        Ok(genotype_metadata)
    }

    /// Helper method to apply WGR scaling in-place (extracted for code reuse)
    fn apply_regenie_scaling_inplace(
        &self,
        genotypes: &mut Array2<f64>,
        effective_sample_size: f64,
        variant_means: Vec<f64>,
        variant_std_devs: Vec<f64>,
    ) -> Result<GenotypePreprocessingMetadata, WgrError> {
        debug!("SCALING DEBUG: Applying WGR scaling to genotypes");
        debug!(
            "   Input genotype matrix: {} samples × {} variants",
            genotypes.nrows(),
            genotypes.ncols()
        );
        debug!("   Effective sample size: {:.1}", effective_sample_size);
        debug!(
            "   WGR scaling formula: sqrt({:.1}) = {:.6}",
            effective_sample_size,
            effective_sample_size.sqrt()
        );
        let (_, n_variants) = genotypes.dim();
        let mut n_low_variance_variants = 0;

        debug!("   Applying WGR scaling to variants (in-place)");
        for (variant_idx, std_dev) in variant_std_devs.iter().enumerate().take(n_variants) {
            let mut variant_column = genotypes.column_mut(variant_idx);
            let original_variance = std_dev.powi(2);

            if original_variance < self.config.min_variance_threshold {
                variant_column.fill(0.0);
                n_low_variance_variants += 1;
                continue;
            }

            let current_sum_sq: f64 = variant_column.mapv(|x| x * x).sum();

            if current_sum_sq > self.config.min_variance_threshold {
                let scale_factor = (effective_sample_size / current_sum_sq).sqrt();
                variant_column.mapv_inplace(|x| x * scale_factor);
            } else {
                variant_column.fill(0.0);
                n_low_variance_variants += 1;
            }
        }

        let genotype_metadata = GenotypePreprocessingMetadata {
            n_variants,
            n_low_variance_variants,
            was_residualized: false, // This path doesn't do residualization
            scaling_factor: effective_sample_size.sqrt(),
            variant_means,
            variant_std_devs,
        };

        Ok(genotype_metadata)
    }

    /// Residualize a vector against covariates using linear regression
    ///
    /// Solves: residuals = y - X(X'X)^(-1)X'y
    /// Returns the residual vector after removing covariate effects
    pub fn residualize_vector(
        &self,
        y: &Array1<f64>,
        x: &Array2<f64>,
    ) -> Result<Array1<f64>, WgrError> {
        let n_samples = y.len();
        let n_covariates = x.ncols();

        if n_covariates == 0 {
            return Ok(y.clone());
        }

        if x.nrows() != n_samples {
            return Err(WgrError::InvalidInput(format!(
                "Covariate matrix has {} rows but vector has {} elements",
                x.nrows(),
                n_samples
            )));
        }

        // Compute X'X
        let xtx = x.t().dot(x);

        // Add small regularization for numerical stability
        let mut xtx_reg = xtx;
        for i in 0..n_covariates {
            xtx_reg[[i, i]] += self.config.numerical_tolerance;
        }

        // Compute X'y
        let xty = x.t().dot(y);

        // Solve (X'X)β = X'y for regression coefficients
        let coefficients = match self.solve_linear_system(&xtx_reg, &xty) {
            Ok(beta) => beta,
            Err(_) => {
                warn!("Failed to solve linear system for residualization, using original vector");
                return Ok(y.clone());
            }
        };

        // Compute residuals: y - Xβ
        let fitted = x.dot(&coefficients);
        let residuals = y - &fitted;

        Ok(residuals)
    }

    /// Solve least squares problem X β = y using robust QR decomposition
    ///
    /// This avoids computing X'X explicitly which can be numerically unstable
    /// when X is poorly conditioned.
    fn solve_least_squares_robust(
        &self,
        x: &Array2<f64>,
        y: &Array1<f64>,
    ) -> Result<Array1<f64>, WgrError> {
        use ndarray_linalg::LeastSquaresSvd;

        // Use SVD-based least squares solver for maximum numerical stability
        x.least_squares(y)
            .map_err(|e| {
                WgrError::ComputationError(format!("Robust least squares solve failed: {}", e))
            })
            .map(|solution| solution.solution)
    }

    /// Solve linear system Ax = b using optimized LAPACK-backed solvers
    ///
    /// This leverages ndarray-linalg with LAPACK bindings for superior
    /// numerical stability and performance compared to manual Gaussian elimination.
    fn solve_linear_system(
        &self,
        a: &Array2<f64>,
        b: &Array1<f64>,
    ) -> Result<Array1<f64>, WgrError> {
        a.solve_into(b.clone())
            .map_err(|e| WgrError::ComputationError(format!("Linear system solve failed: {}", e)))
    }

    /// Solve linear system to get matrix inverse: A^(-1)
    ///
    /// Used for computing (X'X)^(-1) in batch residualization
    fn solve_linear_system_matrix(&self, a: &Array2<f64>) -> Result<Array2<f64>, WgrError> {
        use ndarray_linalg::Inverse;
        a.inv()
            .map_err(|e| WgrError::ComputationError(format!("Matrix inversion failed: {}", e)))
    }

    /// Fit the covariate-only logistic null model for a binary trait.
    ///
    /// Logistic null on the intercept and covariates (binary traits):
    /// 1. Initialize with intercept based on case proportion
    /// 2. Iterative reweighted least squares (Newton-Raphson)
    /// 3. Return linear predictors (offsets) and coefficients
    fn fit_logistic_null_model(
        &self,
        phenotype: &Array1<f64>,
        covariates: &Array2<f64>,
    ) -> Result<(Array1<f64>, Array1<f64>), WgrError> {
        let n_samples = phenotype.len();
        let n_covariates = covariates.ncols();

        debug!(
            "   Fitting logistic null model: {} samples, {} covariates",
            n_samples, n_covariates
        );

        // IRLS parameters for the null logistic fit
        // Note: Using shared constants from LocoGenerator for consistency
        let max_iter = 50;
        let max_line_search = 25;
        let convergence_tol = crate::loco_generator::WGR_NULL_TOL;
        let dev_tol = crate::loco_generator::WGR_DEV_TOL;

        // Initialize coefficients
        let mut beta = Array1::zeros(n_covariates);

        // Initialize intercept based on case proportion
        if n_covariates > 0 {
            let case_proportion = phenotype.mean().unwrap_or(0.5);
            let safe_proportion = case_proportion.clamp(0.001, 0.999); // Avoid log(0)
            beta[0] = (safe_proportion / (1.0 - safe_proportion)).ln();
        }

        // Working vectors
        let mut eta = Array1::zeros(n_samples); // Linear predictor
        let mut p = Array1::zeros(n_samples); // Probabilities
        let mut w = Array1::zeros(n_samples); // Weights
        let mut score = Array1::zeros(n_covariates); // Score vector

        for iter in 0..max_iter {
            // Compute linear predictor: η = X*β
            eta.assign(&covariates.dot(&beta));

            // Compute probabilities: p = 1 / (1 + exp(-η)) with numerical stability
            ndarray::Zip::from(&mut p)
                .and(&eta)
                .for_each(|p_i, &eta_val| {
                    *p_i = if eta_val > crate::loco_generator::WGR_ETA_MAX {
                        crate::loco_generator::WGR_PROB_MAX
                    } else if eta_val < crate::loco_generator::WGR_ETA_MIN {
                        crate::loco_generator::WGR_PROB_MIN
                    } else {
                        1.0 / (1.0 + (-eta_val).exp())
                    };
                });

            // Compute weights: w = p(1-p)
            ndarray::Zip::from(&mut w).and(&p).for_each(|w_i, &p_val| {
                *w_i = (p_val * (1.0 - p_val)).max(1e-8); // Avoid zero weights
            });

            // Check for zero weights
            if w.iter().any(|&w_i| w_i == 0.0) {
                return Err(WgrError::ComputationError(
                    "Zero weights occurred during logistic regression".to_string(),
                ));
            }

            // Compute score: S = X'(Y - p)
            let residual = phenotype - &p;
            score.assign(&covariates.t().dot(&residual));

            // Check convergence on score
            let max_score = score.iter().map(|x| x.abs()).fold(0.0, f64::max);
            if max_score < convergence_tol {
                debug!(
                    "     Logistic null model converged after {} iterations (score: {:.2e})",
                    iter + 1,
                    max_score
                );
                break;
            }

            // Compute Hessian approximation: H = X'WX where W = diag(w)
            let mut hessian = Array2::zeros((n_covariates, n_covariates));

            // Use chunked computation for memory efficiency
            let chunk_size = 1000.min(n_samples);
            for chunk_start in (0..n_samples).step_by(chunk_size) {
                let chunk_end = (chunk_start + chunk_size).min(n_samples);
                let x_chunk = covariates.slice(ndarray::s![chunk_start..chunk_end, ..]);
                let w_chunk = w.slice(ndarray::s![chunk_start..chunk_end]);

                // Weighted X: W^(1/2) * X - BLAS-optimized approach
                let mut wx_chunk = Array2::zeros((chunk_end - chunk_start, n_covariates));
                ndarray::Zip::from(wx_chunk.rows_mut())
                    .and(x_chunk.rows())
                    .and(&w_chunk)
                    .for_each(|mut wx_row, x_row, &w_val| {
                        // Use BLAS SCAL operation instead of mapv()
                        wx_row.assign(&x_row);
                        wx_row *= w_val;
                    });

                // Accumulate X'WX
                hessian += &x_chunk.t().dot(&wx_chunk);
            }

            // Solve for Newton step: Δβ = H^(-1) * S
            let step = match self.solve_linear_system(&hessian, &score) {
                Ok(s) => s,
                Err(_) => {
                    // Add regularization and retry
                    for i in 0..n_covariates {
                        hessian[[i, i]] += 1e-6;
                    }
                    self.solve_linear_system(&hessian, &score)
                        .unwrap_or_else(|_| Array1::zeros(n_covariates))
                }
            };

            // Line search with step halving
            let mut beta_new = &beta + &step;
            let mut step_size = 1.0;

            // Compute initial deviance
            let dev_start = self.compute_logistic_deviance_null(phenotype, &p);

            for _line_search_iter in 0..max_line_search {
                // Compute new probabilities
                let eta_new = covariates.dot(&beta_new);
                let mut p_new = Array1::zeros(n_samples);

                ndarray::Zip::from(&mut p_new)
                    .and(&eta_new)
                    .for_each(|p_i, &eta_val| {
                        *p_i = if eta_val > crate::loco_generator::WGR_ETA_MAX {
                            crate::loco_generator::WGR_PROB_MAX
                        } else if eta_val < crate::loco_generator::WGR_ETA_MIN {
                            crate::loco_generator::WGR_PROB_MIN
                        } else {
                            1.0 / (1.0 + (-eta_val).exp())
                        };
                    });

                // Check validity
                let valid = p_new.iter().all(|&p| p.is_finite() && p > 0.0 && p < 1.0);

                if valid {
                    let dev_new = self.compute_logistic_deviance_null(phenotype, &p_new);
                    if dev_new < dev_start + dev_tol {
                        beta = beta_new;
                        break;
                    }
                }

                // Halve step size
                step_size *= 0.5;
                beta_new = &beta + &(&step * step_size);

                if step_size < crate::loco_generator::WGR_MIN_STEP_SIZE {
                    debug!("     Line search failed in logistic null model");
                    break;
                }
            }

            if iter % 5 == 0 {
                debug!(
                    "     Iteration {}: score_max={:.2e}, step_size={:.3}",
                    iter + 1,
                    max_score,
                    step_size
                );
            }
        }

        // Compute final linear predictors (the null model offsets)
        let null_offsets = covariates.dot(&beta);

        debug!(
            "   Final null model: mean_offset={:.6}, std_offset={:.6}",
            null_offsets.mean().unwrap_or(0.0),
            null_offsets.std(1.0)
        );

        Ok((null_offsets, beta))
    }

    /// Compute logistic deviance for null model (simpler version)
    fn compute_logistic_deviance_null(&self, y: &Array1<f64>, p: &Array1<f64>) -> f64 {
        let mut deviance = 0.0;
        ndarray::Zip::from(y).and(p).for_each(|&y_i, &p_i| {
            let p_clamped = p_i.clamp(1e-15, 1.0 - 1e-15);
            if y_i > 0.5 {
                deviance -= 2.0 * p_clamped.ln();
            } else {
                deviance -= 2.0 * (1.0 - p_clamped).ln();
            }
        });
        deviance
    }

    /// Validate inputs for preprocessing
    fn validate_inputs(
        &self,
        phenotype: &Array1<f64>,
        genotypes: &Array2<f64>,
        covariates: Option<&Array2<f64>>,
    ) -> Result<(), WgrError> {
        let n_samples = phenotype.len();

        if n_samples == 0 {
            return Err(WgrError::InvalidInput("Empty phenotype vector".to_string()));
        }

        if genotypes.nrows() != n_samples {
            return Err(WgrError::InvalidInput(format!(
                "Genotype matrix has {} rows but phenotype has {} samples",
                genotypes.nrows(),
                n_samples
            )));
        }

        if genotypes.ncols() == 0 {
            return Err(WgrError::InvalidInput(
                "No variants in genotype matrix".to_string(),
            ));
        }

        if let Some(cov) = covariates {
            if cov.nrows() != n_samples {
                return Err(WgrError::InvalidInput(format!(
                    "Covariate matrix has {} rows but need {} samples",
                    cov.nrows(),
                    n_samples
                )));
            }
        }

        // Check for NaN/infinite values
        if phenotype.iter().any(|&x| !x.is_finite()) {
            return Err(WgrError::InvalidInput(
                "Phenotype vector contains NaN or infinite values".to_string(),
            ));
        }

        if genotypes.iter().any(|&x| !x.is_finite()) {
            return Err(WgrError::InvalidInput(
                "Genotype matrix contains NaN or infinite values".to_string(),
            ));
        }

        if let Some(cov) = covariates {
            if cov.iter().any(|&x| !x.is_finite()) {
                return Err(WgrError::InvalidInput(
                    "Covariate matrix contains NaN or infinite values".to_string(),
                ));
            }
        }

        Ok(())
    }

    /// This method applies genotype preprocessing WITHOUT redundant projection matrix computation.
    /// The expensive (X'X)^(-1) computation is done once and reused for all blocks.
    pub fn preprocess_genotypes_with_precomputed_matrix<S>(
        &self,
        genotypes: &mut ndarray::ArrayBase<S, ndarray::Ix2>,
        projection_matrix: &PrecomputedProjectionMatrix,
    ) -> Result<GenotypePreprocessingMetadata, WgrError>
    where
        S: ndarray::DataMut<Elem = f64>,
    {
        let (n_samples, n_variants) = genotypes.dim();
        let effective_sample_size = projection_matrix.effective_sample_size;
        // A short residualizing `xt` would panic inside `xt.dot`. Reject it
        // here so the one-thread fallthrough has the same error as the panel
        // path.
        reject_short_residualizing_projection(projection_matrix, n_samples)?;

        // Vectorized axis operations: two sequential passes over the row-major matrix
        // with full cache-line utilization, replacing the column-by-column loop.
        let variant_means_arr = genotypes
            .mean_axis(Axis(0))
            .unwrap_or_else(|| Array1::zeros(n_variants));
        let variant_vars = genotypes.var_axis(Axis(0), 1.0);
        let variant_std_devs_arr = variant_vars.mapv(f64::sqrt);
        let variant_means: Vec<f64> = variant_means_arr.to_vec();
        let variant_std_devs: Vec<f64> = variant_std_devs_arr.to_vec();

        let mut n_low_variance_variants = 0;

        // Apply fast residualization using pre-computed projection matrix.
        projection_matrix.apply_fast_residualization_inplace(genotypes)?;

        // for each variant, scale so that sum(residual^2) = N-K.
        for (variant_idx, std_dev) in variant_std_devs.iter().enumerate().take(n_variants) {
            let mut variant_column = genotypes.column_mut(variant_idx);
            let original_variance = std_dev.powi(2);

            if original_variance < self.config.min_variance_threshold {
                variant_column.fill(0.0);
                n_low_variance_variants += 1;
                continue;
            }

            // BLAS DDOT: zero-allocation sum-of-squares.
            let current_sum_sq: f64 = variant_column.dot(&variant_column);

            if current_sum_sq > self.config.min_variance_threshold {
                let scale_factor = (effective_sample_size / current_sum_sq).sqrt();
                variant_column.mapv_inplace(|x| x * scale_factor);
            } else {
                variant_column.fill(0.0);
                n_low_variance_variants += 1;
            }
        }

        let genotype_metadata = GenotypePreprocessingMetadata {
            n_variants,
            n_low_variance_variants,
            was_residualized: projection_matrix.residualize_enabled,
            scaling_factor: effective_sample_size.sqrt(),
            variant_means,
            variant_std_devs,
        };

        debug!(
            "Fast preprocessing completed: {} variants ({} low variance removed)",
            n_variants - n_low_variance_variants,
            n_low_variance_variants
        );

        Ok(genotype_metadata)
    }

    /// Same residualize and scale as the sequential walk, on column panels.
    ///
    /// Production path for `compute_block_ridge_shared_corrected`.
    ///
    /// Each panel is a non-overlapping column view of `genotypes` and writes
    /// only that view. Means, variance, and the K×panel products do not cross
    /// panels, so the panels run on the caller's Rayon pool. The release link
    /// is sequential MKL, so the parallelism is the panel count. No second
    /// genotype matrix is allocated. One thread, or a single variant, uses
    /// the sequential walk.
    pub fn preprocess_genotypes_column_panels(
        &self,
        genotypes: &mut Array2<f64>,
        projection_matrix: &PrecomputedProjectionMatrix,
    ) -> Result<GenotypePreprocessingMetadata, WgrError> {
        use rayon::prelude::*;

        let (n_samples, n_variants) = genotypes.dim();
        reject_short_residualizing_projection(projection_matrix, n_samples)?;
        let threads = rayon::current_num_threads().max(1);
        if threads == 1 || n_variants < 2 || n_samples == 0 {
            return self.preprocess_genotypes_with_precomputed_matrix(genotypes, projection_matrix);
        }

        let panel = n_variants.div_ceil(threads).max(1);
        let mut panels: Vec<_> = genotypes.axis_chunks_iter_mut(Axis(1), panel).collect();
        let panel_results: Vec<Result<GenotypePreprocessingMetadata, WgrError>> = panels
            .par_iter_mut()
            .map(|panel_view| {
                self.preprocess_genotypes_with_precomputed_matrix(panel_view, projection_matrix)
            })
            .collect();
        let mut panel_meta = Vec::with_capacity(panel_results.len());
        for result in panel_results {
            panel_meta.push(result?);
        }

        let mut variant_means = Vec::with_capacity(n_variants);
        let mut variant_std_devs = Vec::with_capacity(n_variants);
        let mut n_low_variance_variants = 0usize;
        for meta in &panel_meta {
            variant_means.extend_from_slice(&meta.variant_means);
            variant_std_devs.extend_from_slice(&meta.variant_std_devs);
            n_low_variance_variants += meta.n_low_variance_variants;
        }
        Ok(GenotypePreprocessingMetadata {
            n_variants,
            n_low_variance_variants,
            was_residualized: projection_matrix.residualize_enabled,
            scaling_factor: projection_matrix.effective_sample_size.sqrt(),
            variant_means,
            variant_std_devs,
        })
    }

    /// Residualize and scale one column of compact rows.
    ///
    /// `column` is already mean-imputed and ordered as the projection's
    /// samples. `projection_slots[i]` is the column of `projection.xt` for
    /// `column[i]`. A compact projection uses `0..n_valid` in that same
    /// order. A union-width projection uses the union sample id. The result
    /// matches `preprocess_genotypes_with_precomputed_matrix` on a matrix
    /// whose rows are those samples in that order.
    pub fn residualize_column_rows(
        &self,
        column: &mut [f64],
        projection_slots: &[usize],
        projection: &PrecomputedProjectionMatrix,
    ) -> Result<(), WgrError> {
        let n = column.len();
        if projection_slots.len() != n {
            return Err(WgrError::InvalidInput(format!(
                "residualize_column_rows: {} projection slots for a column of {n}",
                projection_slots.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        let mean = column.iter().sum::<f64>() / n as f64;
        let variance = column
            .iter()
            .map(|value| {
                let delta = value - mean;
                delta * delta
            })
            .sum::<f64>()
            / n as f64;
        if !projection.residualize_enabled || projection.n_covariates == 0 {
            if variance < self.config.min_variance_threshold {
                column.fill(0.0);
                return Ok(());
            }
            for value in column.iter_mut() {
                *value -= mean;
            }
        } else {
            let k = projection.n_covariates;
            if projection.xt.ncols() < projection_slots.iter().copied().max().unwrap_or(0) + 1 {
                return Err(WgrError::InvalidInput(
                    "residualize_column_rows: projection does not cover a named row".to_string(),
                ));
            }
            let mut xtg = vec![0.0f64; k];
            for (slot, &proj_col) in projection_slots.iter().enumerate() {
                let value = column[slot];
                for cov in 0..k {
                    xtg[cov] += projection.xt[[cov, proj_col]] * value;
                }
            }
            let mut coeff = vec![0.0f64; k];
            for cov in 0..k {
                let mut acc = 0.0;
                for other in 0..k {
                    acc += projection.xtx_inv[[cov, other]] * xtg[other];
                }
                coeff[cov] = acc;
            }
            for (slot, &proj_col) in projection_slots.iter().enumerate() {
                let mut fitted = 0.0;
                for cov in 0..k {
                    fitted += projection.xt[[cov, proj_col]] * coeff[cov];
                }
                column[slot] -= fitted;
            }
        }
        let sum_sq = column.iter().map(|value| value * value).sum::<f64>();
        if sum_sq > self.config.min_variance_threshold {
            let scale = (projection.effective_sample_size / sum_sq).sqrt();
            for value in column.iter_mut() {
                *value *= scale;
            }
        } else {
            column.fill(0.0);
        }
        Ok(())
    }
}

impl Default for WgrPreprocessor {
    fn default() -> Self {
        Self::new()
    }
}

/// Pre-computed projection matrix for fast batch residualization.
///
/// This struct holds the expensive-to-compute projection matrix components that can be
/// reused across all genotype blocks, eliminating the need to recompute (X'X)^(-1)
/// for every single 1000-variant block.
pub struct PrecomputedProjectionMatrix {
    /// Pre-computed (X'X)^(-1) matrix (K × K where K = number of covariates)
    pub xtx_inv: Array2<f64>,
    /// Pre-computed X^T (K × N where N = number of samples)
    pub xt: Array2<f64>,
    /// Effective sample size (N - K)
    pub effective_sample_size: f64,
    /// Number of covariates
    pub n_covariates: usize,
    /// Whether residualization is enabled
    pub residualize_enabled: bool,
}

impl PrecomputedProjectionMatrix {
    /// Create a new pre-computed projection matrix from covariates
    ///
    /// This does the expensive computation ONCE:
    /// - Computes X'X (K × K matrix)
    /// - Inverts it to get (X'X)^(-1)
    /// - Pre-computes X^T for fast matrix multiplication
    pub fn new(
        covariates: &Array2<f64>,
        config: &WgrPreprocessingConfig,
    ) -> Result<Self, WgrError> {
        let (n_samples, n_covariates) = covariates.dim();
        let effective_sample_size = (n_samples - n_covariates) as f64;

        if !config.residualize_genotypes || n_covariates == 0 {
            // No residualization needed - return dummy matrix
            return Ok(Self {
                xtx_inv: Array2::zeros((0, 0)),
                xt: Array2::zeros((0, 0)),
                effective_sample_size,
                n_covariates: 0,
                residualize_enabled: false,
            });
        }

        info!(
            "COMPUTING PROJECTION MATRIX ONCE ({}x{} covariates)",
            n_covariates, n_covariates
        );
        let compute_start = std::time::Instant::now();

        // Step 1: Compute X'X (K × K matrix) - expensive but done only once
        let xtx = covariates.t().dot(covariates);

        // Step 2: Add regularization for numerical stability
        let mut xtx_reg = xtx;
        for i in 0..n_covariates {
            xtx_reg[[i, i]] += config.numerical_tolerance;
        }

        // Step 3: Compute (X'X)^(-1) - very expensive but done only once
        let xtx_inv = {
            use ndarray_linalg::Inverse;
            xtx_reg.inv().map_err(|e| {
                WgrError::ComputationError(format!("Failed to invert covariate matrix: {}", e))
            })?
        };

        // Step 4: Pre-compute X^T for fast matrix multiplication
        let xt = covariates.t().to_owned();

        let compute_time = compute_start.elapsed().as_secs_f64();
        info!(
            "Projection matrix computed in {:.3}s - will reuse for ALL blocks",
            compute_time
        );

        Ok(Self {
            xtx_inv,
            xt,
            effective_sample_size,
            n_covariates,
            residualize_enabled: true,
        })
    }

    /// Create a no-residualization projection matrix for a given sample count.
    /// Preprocessing will still apply mean-centering and scaling,
    /// but no covariate residualization.
    pub fn identity(n_samples: usize) -> Self {
        Self {
            xtx_inv: Array2::zeros((0, 0)),
            xt: Array2::zeros((0, 0)),
            effective_sample_size: n_samples as f64,
            n_covariates: 0,
            residualize_enabled: false,
        }
    }

    /// Apply residualization using pre-computed projection matrix.
    ///
    /// Processes columns in chunks to avoid allocating a full N x V fitted
    /// matrix (~3.4 GB at biobank scale). Each chunk allocates only N x chunk_size,
    /// keeping the temporary within L3 cache for the subtract pass.
    pub fn apply_fast_residualization_inplace<S>(
        &self,
        genotypes: &mut ndarray::ArrayBase<S, ndarray::Ix2>,
    ) -> Result<(), WgrError>
    where
        S: ndarray::DataMut<Elem = f64>,
    {
        use ndarray::s;

        if !self.residualize_enabled {
            let (_, n_variants) = genotypes.dim();
            for variant_idx in 0..n_variants {
                let mut variant_column = genotypes.column_mut(variant_idx);
                let mean = variant_column.mean().unwrap_or(0.0);
                variant_column.mapv_inplace(|x| x - mean);
            }
            return Ok(());
        }

        // G_residual = G - X * (X'X)^{-1} * X' G
        // Process in column chunks to bound the fitted temporary to N x CHUNK_SIZE.
        let (_, n_variants) = genotypes.dim();
        const CHUNK_SIZE: usize = 128;

        for chunk_start in (0..n_variants).step_by(CHUNK_SIZE) {
            let chunk_end = (chunk_start + CHUNK_SIZE).min(n_variants);

            // X'G_chunk: (K x N) . (N x chunk) = K x chunk  — tiny
            let g_chunk = genotypes.slice(s![.., chunk_start..chunk_end]);
            let xtg_chunk = self.xt.dot(&g_chunk);

            // (X'X)^{-1} (X'G_chunk): (K x K) . (K x chunk) = K x chunk — tiny
            let coeff_chunk = self.xtx_inv.dot(&xtg_chunk);

            // X * coeff_chunk: (N x K) . (K x chunk) = N x chunk — bounded
            let fitted_chunk = self.xt.t().dot(&coeff_chunk);

            // In-place subtract on the same chunk slice.
            let mut g_chunk_mut = genotypes.slice_mut(s![.., chunk_start..chunk_end]);
            g_chunk_mut -= &fitted_chunk;
        }

        debug!(
            "   Chunked residualization completed ({} chunks of {})",
            n_variants.div_ceil(CHUNK_SIZE),
            CHUNK_SIZE
        );
        Ok(())
    }
}

/// A residualizing projection whose `xt` is narrower than the block panics
/// inside `xt.dot`. Name both widths and return `InvalidInput` instead.
fn reject_short_residualizing_projection(
    projection: &PrecomputedProjectionMatrix,
    n_samples: usize,
) -> Result<(), WgrError> {
    if projection.residualize_enabled && projection.xt.ncols() != n_samples {
        return Err(WgrError::InvalidInput(format!(
            "shared projection xt width {} != block width {n_samples}",
            projection.xt.ncols()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod preprocessing_helper_tests {
    use super::*;

    fn column_and_matrix_variance(column: &[f64]) -> (f64, f64) {
        let n = column.len();
        let mean = column.iter().sum::<f64>() / n as f64;
        let population = column
            .iter()
            .map(|value| {
                let delta = value - mean;
                delta * delta
            })
            .sum::<f64>()
            / n as f64;
        let matrix = Array2::from_shape_fn((n, 1), |(row, _)| column[row]);
        let sample = matrix.var_axis(Axis(0), 1.0)[0];
        (population, sample)
    }

    /// After WGR scaling, each qualifying variant column's sum of squares must
    /// equal the effective sample size (the G'G = N normalization), and the
    /// reported scaling_factor must be sqrt(effective_sample_size).
    #[test]
    fn apply_regenie_scaling_normalizes_column_sum_of_squares() {
        let pre = WgrPreprocessor::new();
        // Two variants, 5 samples, both with real variance.
        let mut genotypes = Array2::from_shape_vec(
            (5, 2),
            vec![0.0, 2.0, 1.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0],
        )
        .unwrap();
        let eff = 4.0_f64; // N - K
        let means = vec![0.8, 1.2];
        let std_devs = vec![0.75, 0.75]; // variance 0.5625 >> threshold

        let meta = pre
            .apply_regenie_scaling_inplace(&mut genotypes, eff, means, std_devs)
            .expect("scaling succeeds");

        assert_eq!(meta.n_variants, 2);
        assert_eq!(meta.n_low_variance_variants, 0);
        assert!((meta.scaling_factor - eff.sqrt()).abs() < 1e-12);
        for v in 0..2 {
            let sum_sq: f64 = genotypes.column(v).mapv(|x| x * x).sum();
            assert!(
                (sum_sq - eff).abs() < 1e-9,
                "variant {v} sum-of-squares {sum_sq} != effective N {eff}"
            );
        }
    }

    /// Column panels of the live block must match the sequential chunk walk.
    ///
    /// The panel path is the low-mem schedule: each panel owns a column range
    /// of the same matrix, residualizes it, and scales it. No second genotype
    /// matrix is allocated. A low-variance column is zeroed on both paths.
    #[test]
    fn column_panel_residualize_matches_sequential_chunk_walk() {
        let n = 40usize;
        let p = 17usize;
        let covariates = Array2::from_shape_fn((n, 3), |(row, col)| {
            let sample = row as f64;
            match col {
                0 => 1.0,
                1 => (sample * 0.17).sin(),
                _ => sample * 0.03 - 0.4,
            }
        });
        let projection =
            PrecomputedProjectionMatrix::new(&covariates, &WgrPreprocessingConfig::default())
                .expect("projection");
        let raw = Array2::from_shape_fn((n, p), |(row, col)| {
            let base = ((row * 3 + col * 5) % 7) as f64 * 0.5;
            if col == 4 {
                1.25
            } else {
                base + (col as f64) * 0.01
            }
        });
        let mut sequential = raw.clone();
        let mut paneled = raw.clone();
        let preprocessor = WgrPreprocessor::new();
        let sequential_meta = preprocessor
            .preprocess_genotypes_with_precomputed_matrix(&mut sequential, &projection)
            .expect("sequential");
        let paneled_meta = preprocessor
            .preprocess_genotypes_column_panels(&mut paneled, &projection)
            .expect("column panels");
        assert_eq!(
            paneled_meta.n_low_variance_variants,
            sequential_meta.n_low_variance_variants
        );
        assert!(paneled.column(4).iter().all(|value| *value == 0.0));
        for (left, right) in paneled.iter().zip(sequential.iter()) {
            let tol = 1e-8 * (1.0 + right.abs());
            assert!(
                (left - right).abs() <= tol,
                "panel {left} vs sequential {right}"
            );
        }
        let _ = raw;
    }

    /// Column residualize divides variance by `n`. The matrix path uses
    /// `var_axis(..., 1.0)` (ddof=1). Those differ by `n / (n - 1)`.
    ///
    /// At n = 200 the relative gap is 1/199. A one-spike column whose
    /// population variance is `1e-4` times the threshold, and one whose
    /// population variance is `1e3` times the threshold, sit outside that
    /// gap, so both paths zero or both keep the column.
    #[test]
    fn residualize_column_and_matrix_agree_on_near_constant_variance() {
        let n = 200usize;
        let threshold = WgrPreprocessingConfig::default().min_variance_threshold;
        let projection = PrecomputedProjectionMatrix::identity(n);
        let preprocessor = WgrPreprocessor::new();
        let slots = vec![0usize; n];

        let spike_for_population_variance = |population: f64| -> f64 {
            (population * (n as f64) * (n as f64) / (n as f64 - 1.0)).sqrt()
        };
        let cases = [
            (
                "well below threshold",
                spike_for_population_variance(threshold * 1e-4),
                true,
            ),
            (
                "well above threshold",
                spike_for_population_variance(threshold * 1e3),
                false,
            ),
        ];
        for (label, spike, expect_zero) in cases {
            let mut column = vec![0.0f64; n];
            column[n / 3] = spike;
            let (population, sample) = column_and_matrix_variance(&column);
            let relative = (sample - population).abs() / sample;
            assert!(
                relative < 0.01,
                "{label}: relative ddof gap {relative} is not the documented 1/(n-1) window"
            );
            let below = population < threshold;
            let sample_below = sample < threshold;
            assert_eq!(
                below, sample_below,
                "{label}: population {population:.6e} and sample {sample:.6e} straddle {threshold:.6e}"
            );

            let mut column_path = column.clone();
            preprocessor
                .residualize_column_rows(&mut column_path, &slots, &projection)
                .expect("column residualize");
            let mut matrix = Array2::from_shape_fn((n, 1), |(row, _)| column[row]);
            preprocessor
                .preprocess_genotypes_with_precomputed_matrix(&mut matrix, &projection)
                .expect("matrix residualize");
            let column_zero = column_path.iter().all(|value| *value == 0.0);
            let matrix_zero = matrix.iter().all(|value| *value == 0.0);
            assert_eq!(
                column_zero, matrix_zero,
                "{label}: column zero={column_zero} matrix zero={matrix_zero} population={population:.6e} sample={sample:.6e}"
            );
            assert_eq!(column_zero, expect_zero, "{label}");
            if !expect_zero {
                for (left, right) in column_path.iter().zip(matrix.column(0).iter()) {
                    let tol = 1e-8 * (1.0 + right.abs());
                    assert!(
                        (left - right).abs() <= tol,
                        "{label}: column {left} vs matrix {right}"
                    );
                }
            }
        }
    }

    /// A variant whose reported std-dev is below the variance threshold must be
    /// zeroed out and counted as low-variance, not scaled.
    #[test]
    fn apply_regenie_scaling_zeros_low_variance_variant() {
        let pre = WgrPreprocessor::new();
        let mut genotypes =
            Array2::from_shape_vec((4, 2), vec![1.0, 5.0, 1.0, 6.0, 1.0, 7.0, 1.0, 8.0]).unwrap();
        let eff = 3.0_f64;
        let means = vec![1.0, 6.5];
        // Variant 0 is constant -> std_dev below sqrt(min_variance_threshold).
        let std_devs = vec![1e-6, 1.29];

        let meta = pre
            .apply_regenie_scaling_inplace(&mut genotypes, eff, means, std_devs)
            .expect("scaling succeeds");

        assert_eq!(meta.n_low_variance_variants, 1);
        for i in 0..4 {
            assert_eq!(genotypes[[i, 0]], 0.0, "low-variance column must be zeroed");
        }
        // The second variant keeps real signal (sum of squares normalized to eff).
        let sum_sq: f64 = genotypes.column(1).mapv(|x| x * x).sum();
        assert!((sum_sq - eff).abs() < 1e-9);
    }

    /// SVD least squares must recover the exact coefficients of an
    /// overdetermined but consistent system y = X beta.
    #[test]
    fn solve_least_squares_robust_recovers_exact_solution() {
        let pre = WgrPreprocessor::new();
        // X is 5x2 full column rank; true beta = [2, -3].
        let x = Array2::from_shape_vec(
            (5, 2),
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, -1.0],
        )
        .unwrap();
        let beta_true = Array1::from_vec(vec![2.0, -3.0]);
        let y = x.dot(&beta_true);

        let beta_hat = pre
            .solve_least_squares_robust(&x, &y)
            .expect("least squares solve succeeds");

        assert_eq!(beta_hat.len(), 2);
        assert!(
            (beta_hat[0] - 2.0).abs() < 1e-9 && (beta_hat[1] - (-3.0)).abs() < 1e-9,
            "recovered beta {beta_hat:?} != true [2, -3]"
        );
    }
}

/// Each scaled column's sum of squares equals the effective sample size.
///
/// The pipeline test averages the diagonal and allows 20% relative error.
/// This pins the production helper column by column at 1e-8, including a
/// column the variance gate zeros.
#[cfg(test)]
mod column_scaling_oracle {
    use super::*;

    #[test]
    fn each_scaled_column_sums_of_squares_matches_effective_n() {
        let pre = WgrPreprocessor::new();
        let mut genotypes = Array2::from_shape_vec(
            (6, 3),
            vec![
                0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 0.0, 2.0,
                0.0, 0.0,
            ],
        )
        .unwrap();
        let effective_n = 5.0;
        let means = vec![1.0, 0.8, 0.0];
        let std_devs = vec![0.8, 0.7, 1e-6];

        let meta = pre
            .apply_regenie_scaling_inplace(&mut genotypes, effective_n, means, std_devs)
            .expect("scaling succeeds");

        assert_eq!(meta.n_low_variance_variants, 1);
        for variant in 0..2 {
            let sum_sq: f64 = genotypes.column(variant).mapv(|x| x * x).sum();
            assert!(
                (sum_sq - effective_n).abs() < 1e-8,
                "variant {variant} sum-of-squares {sum_sq} != {effective_n}"
            );
        }
        assert_eq!(genotypes.column(2).mapv(|x| x * x).sum(), 0.0);
    }
}
