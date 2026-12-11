//! LOCO (Leave-One-Chromosome-Out) generator
//!
//! Whole-genome regression: Level 0 and Level 1 ridge regression and LOCO
//! prediction generation.
//!
//! - **Level 0**: each block of consecutive variants within a chromosome
//!   (`--block-size`) yields one ridge predictor per Level 0 lambda.
//! - **Level 1**: K-fold ridge regression over every Level 0 predictor from
//!   every chromosome; tau is selected by cross-validation and the per-fold
//!   coefficients at that tau are kept.
//! - **LOCO**: for each chromosome, each sample's out-of-fold Level 1
//!   prediction (its held-out fold's coefficients) with that chromosome's
//!   Level 0 contribution subtracted.

use crate::entities::*;
use log::{debug, warn};
use ndarray::{s, Array1, Array2, Axis};

// WGR numerical / IRLS constants
pub const WGR_ETA_MIN: f64 = -15.0;
pub const WGR_ETA_MAX: f64 = 15.0;
pub const WGR_PROB_MIN: f64 = 3.7e-7;
pub const WGR_PROB_MAX: f64 = 1.0 - 3.7e-7;
pub const WGR_RIDGE_WEIGHT_EPS: f64 = 1e-7;
pub const WGR_NULL_TOL: f64 = 1e-5;
pub const WGR_DEV_TOL: f64 = 1e-4;
pub const WGR_MIN_STEP_SIZE: f64 = 1e-4;
pub const WGR_MAX_ITER_RIDGE: i32 = 100;
pub const WGR_RIDGE_TOL: f64 = 1e-4;
pub const WGR_MAX_LINE_SEARCH_NULL: i32 = 100;

// Type definitions (previously in loco_generator module)
mod types;
pub use types::{
    CompactPredictionBlock, CompactRowIter, FoldGram, Level0Block, Level0BlockResult,
    Level0BlockSummary, Level1DiagContext, Level1Metadata, Level1Result, LocoConfig, LocoMetadata,
    LocoResult, PhenotypeBatchEntry, PhenotypeFoldMetadata, PhenotypeValidSamples,
    SharedCVFoldAssignment, TraitType, ValidationLevel,
};

/// Whether `xt` is absent, union-width, or compact-width.
///
/// `None` does not index `xt`, so a complete trait may residualize the live
/// block in place. `Union` is the only width that indexes that block.
/// `Compact` is K×n_valid and stays on the column walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProjectionIndex {
    None,
    Union,
    Compact,
}

impl ProjectionIndex {
    fn allows_inplace(self) -> bool {
        matches!(self, Self::Union | Self::None)
    }
}

/// Per-phenotype Gram matrices for cross-validated ridge regression.
/// Each phenotype computes its own Gram matrices on its valid-sample subset.
/// The full G'G is derived by summing per-fold contributions (no redundant computation).
#[derive(Debug)]
pub struct PrecomputedGramMatrices {
    pub n_samples: usize,
    pub n_folds: usize,
    /// Total G'G matrix (sum of all fold matrices)
    pub ggt: Array2<f64>,
    /// Per-fold G'G matrices (for leave-one-fold-out: training = total - fold)
    pub g_folds: Vec<Array2<f64>>,
}

/// Complete CV matrices for a single phenotype: Gram matrices and RHS vectors.
#[derive(Debug)]
pub struct PrecomputedCVMatrices {
    pub gram: PrecomputedGramMatrices,
    /// Total G'y vector (sum of all fold vectors) -- phenotype-dependent
    pub gty: Array1<f64>,
    /// Per-fold G'y vectors (for leave-one-fold-out) -- phenotype-dependent
    pub gty_folds: Vec<Array1<f64>>,
}

/// Result for a single phenotype from multi-phenotype block ridge regression.
#[derive(Debug)]
pub struct MultiPhenotypeBlockResult {
    pub phenotype_id: String,
    /// Compact predictions aligned to `prediction_row_indices`.
    pub predictions: Array2<f64>,
    /// Union-space sample index per prediction row.
    pub prediction_row_indices: Vec<u32>,
    /// Number of samples in union space.
    pub n_union_samples: usize,
    /// Number of non-missing samples used for this phenotype's computation.
    pub n_valid_samples: usize,
    /// Wall-clock time in ms for this phenotype's ridge computation.
    pub phenotype_time_ms: u128,
    /// Wall-clock time in ms for this phenotype's gram matrix + RHS computation
    /// (DSYRK + G'y vectors). Does NOT include preprocessing or ridge solve.
    pub gram_time_ms: u128,
    /// Wall-clock time in ms for per-phenotype genotype preprocessing
    /// (covariate residualization + WGR scaling). For Independent strategy
    /// this is per-phenotype; for SharedCorrected this is zero (shared preprocessing
    /// is tracked separately via shared_preprocess_time_ms).
    pub preprocess_time_ms: u128,
    /// Wall-clock time in ms for shared preprocessing (genotype clone + impute + residualize).
    /// Same value for all phenotypes in a block; zero for Independent strategy.
    pub shared_preprocess_time_ms: u128,
    /// Wall-clock time in ms for shared gram matrix DSYRK computation.
    /// Same value for all phenotypes in a block; zero for Independent strategy.
    pub shared_gram_time_ms: u128,
}

/// Pre-allocated workspace for ridge regression with cross-validation.
/// Dimensions depend on n_features (SNPs) and n_lambdas, not n_samples,
/// so a single workspace can be reused across phenotypes within a block.
#[derive(Debug)]
pub struct RidgeComputationWorkspace {
    pub training_gram: Array2<f64>,
    pub training_rhs: Array1<f64>,
    pub regularized_gram: Array2<f64>,
    pub rhs_buffer: Array1<f64>,
    pub solutions: Array2<f64>,
    pub lambda_sums: Array1<f64>,
    pub lambda_sums_squared: Array1<f64>,
}

/// Full-column missingness for the live-block Independent walk.
///
/// `means[col]` is defined only when `missing_slots[col]` is non-empty and
/// shorter than the valid row count. An empty slot list means the column
/// loop skips imputation (no missing rows, or every valid row is missing).
struct ColumnImputation {
    means: Vec<f64>,
    missing_slots: Vec<Vec<usize>>,
}

/// Cache-aware chunking configuration, dynamically calculated from CPU cache hierarchy.
#[derive(Debug, Clone)]
pub struct MemoryChunkConfig {
    pub matrix_chunk_size: usize,
    pub enable_chunking: bool,
}

/// WGR LOCO generator
pub struct LocoGenerator {
    /// Configuration for LOCO generation
    pub(super) config: LocoConfig,
}

mod fold_assignment;
mod gram;
mod live_block;
mod monomorphic;
mod prediction_assembly;
mod shared_corrected;

pub(crate) use monomorphic::called_sum_of_squares_is_zero_variance;

impl LocoGenerator {
    // WGR-style memory-efficient computation of X^T * (w .* z) uses vectorized operations
    // (computes X^T * diag(w) * z without full intermediate matrices; chunked for cache efficiency).

    /// Create new WGR LOCO generator
    pub fn new() -> Self {
        Self {
            config: LocoConfig::default(),
        }
    }

    /// Create WGR LOCO generator with custom configuration
    pub fn with_config(config: LocoConfig) -> Self {
        Self { config }
    }

    /// Fixed Level 0 ridge grid; it is not a CLI input.
    ///
    /// Two steps:
    /// 1. Five base values evenly spaced in [0, 1], with endpoints set to 0.01 and 0.99
    /// 2. `lambda = n_variants * (1 - lambda_base) / lambda_base` for each base value
    ///
    /// Static, thread-safe; used for parallel grid setup.
    pub fn generate_regenie_lambda_grid_l0_static(n_variants: usize) -> Vec<f64> {
        let n = 5;
        let step = 1.0 / (n - 1) as f64;
        let mut base_grid: Vec<f64> = (0..n).map(|i| i as f64 * step).collect();

        base_grid[0] = 0.01;
        base_grid[n - 1] = 0.99;

        let transformed_grid: Vec<f64> = base_grid
            .iter()
            .map(|&lambda_base| {
                let n_var = n_variants as f64;
                n_var * (1.0 - lambda_base) / lambda_base
            })
            .collect();

        transformed_grid
    }

    /// Static threadsafe ridge regression with workspace reuse.
    ///
    /// This implements the memory-optimized static version that eliminates bottlenecks:
    /// 1. K-fold CV accumulation (vectorized lambda processing)
    /// 2. Single-pass statistics accumulation (optimal memory access)
    /// 3. Enhanced BLAS integration (Intel MKL/OpenBLAS optimization)
    /// 4. Cache-friendly memory patterns (eliminates CPU valleys)
    pub fn compute_block_ridge_all_lambdas_threadsafe(
        block_genotype: &ndarray::ArrayView2<f64>,
        phenotype: &Array1<f64>,
        lambda_grid: &[f64],
        _trait_type: TraitType,
    ) -> Result<Array2<f64>, WgrError> {
        let n_samples = phenotype.len();
        let n_snps = block_genotype.ncols();
        let n_lambdas = lambda_grid.len();

        if n_samples == 0 || n_snps == 0 || n_lambdas == 0 {
            return Ok(Array2::zeros((n_samples, n_lambdas)));
        }

        let cv_folds = 5;
        let k_folds = cv_folds.min(n_samples);

        let cv_sizes = fold_assignment::regenie_set_folds_static(
            n_samples,
            k_folds,
            Some(phenotype),
            Some(_trait_type),
            ValidationLevel::Lenient,
        )?;

        let cv_matrices =
            gram::regenie_calc_cv_matrices_static(block_genotype, phenotype, &cv_sizes)?;

        let mut workspace = Self::create_ridge_workspace(n_snps, n_lambdas);

        Self::compute_block_ridge_with_workspace(
            block_genotype,
            phenotype,
            lambda_grid,
            &cv_matrices,
            &cv_sizes,
            &mut workspace,
            None,
        )
    }

    /// Process multiple phenotypes for a single genotype block using the Independent
    /// gram strategy. Each phenotype is computed independently on its own valid
    /// (non-NaN) samples with per-phenotype preprocessing, fold assignment, and
    /// exact gram matrices.
    ///
    /// Genotype I/O is shared (the caller loads raw genotypes once). `Select`
    /// copies the valid rows into a compact matrix. `Tiled` is the low-mem
    /// schedule: it imputes, residualizes, and solves through row indices on
    /// the live block, and does not allocate a second N×p matrix.
    ///
    /// Phenotype vectors are expected to be aligned to the union sample space, with
    /// `f64::NAN` marking samples that are missing for that phenotype.
    pub fn compute_block_ridge_multi_phenotype_static(
        raw_block_genotype: &ndarray::ArrayView2<f64>,
        phenotypes: &[(
            &str,
            &Array1<f64>,
            &crate::preprocessing::PrecomputedProjectionMatrix,
            &PhenotypeValidSamples,
        )],
        lambda_grid: &[f64],
        variant_missingness: &[croaring::Bitmap],
        fold_overrides: &[Option<&PhenotypeFoldMetadata>],
        block_label: &str,
        fold_gram: FoldGram,
    ) -> Result<Vec<MultiPhenotypeBlockResult>, WgrError> {
        Self::compute_block_ridge_multi_phenotype(
            raw_block_genotype,
            phenotypes,
            lambda_grid,
            variant_missingness,
            fold_overrides,
            block_label,
            fold_gram,
        )
    }

    /// Independent Level-0 ridge.
    ///
    /// Called-monomorphic sites are excluded by Level 0 planning before the
    /// block cut. This fit does not drop columns again.
    pub(crate) fn compute_block_ridge_multi_phenotype(
        raw_block_genotype: &ndarray::ArrayView2<f64>,
        phenotypes: &[(
            &str,
            &Array1<f64>,
            &crate::preprocessing::PrecomputedProjectionMatrix,
            &PhenotypeValidSamples,
        )],
        lambda_grid: &[f64],
        variant_missingness: &[croaring::Bitmap],
        fold_overrides: &[Option<&PhenotypeFoldMetadata>],
        block_label: &str,
        fold_gram: FoldGram,
    ) -> Result<Vec<MultiPhenotypeBlockResult>, WgrError> {
        if phenotypes.is_empty() {
            return Ok(Vec::new());
        }

        let n_union = raw_block_genotype.nrows();
        let n_snps = raw_block_genotype.ncols();
        let n_lambdas = lambda_grid.len();

        if n_union == 0 || n_snps == 0 || n_lambdas == 0 {
            return Ok(phenotypes
                .iter()
                .map(|(id, _, _, _)| MultiPhenotypeBlockResult {
                    phenotype_id: id.to_string(),
                    predictions: Array2::zeros((0, n_lambdas)),
                    prediction_row_indices: Vec::new(),
                    n_union_samples: n_union,
                    n_valid_samples: 0,
                    phenotype_time_ms: 0,
                    gram_time_ms: 0,
                    preprocess_time_ms: 0,
                    shared_preprocess_time_ms: 0,
                    shared_gram_time_ms: 0,
                })
                .collect());
        }

        // Allocate workspace once for the block (sized by n_snps and n_lambdas,
        let mut workspace = Self::create_ridge_workspace(n_snps, n_lambdas);

        let preprocessor = crate::preprocessing::WgrPreprocessor::new();
        let mut results = Vec::with_capacity(phenotypes.len());

        for (pheno_idx, &(id, phenotype, projection, valid_samples)) in
            phenotypes.iter().enumerate()
        {
            empiroar_core::cancel::check_cancelled()?;
            let pheno_start = std::time::Instant::now();

            let valid_indices = &valid_samples.valid_indices;
            let n_valid = valid_samples.n_valid;

            if n_valid == 0 {
                results.push(MultiPhenotypeBlockResult {
                    phenotype_id: id.to_string(),
                    predictions: Array2::zeros((0, n_lambdas)),
                    prediction_row_indices: Vec::new(),
                    n_union_samples: n_union,
                    n_valid_samples: 0,
                    phenotype_time_ms: pheno_start.elapsed().as_millis(),
                    gram_time_ms: 0,
                    preprocess_time_ms: 0,
                    shared_preprocess_time_ms: 0,
                    shared_gram_time_ms: 0,
                });
                continue;
            }

            let fold_override = fold_overrides.get(pheno_idx).and_then(|o| *o);
            let (cv_sizes, back_to_union, work_order) = match fold_override {
                Some(fm) => {
                    let fc_union: Vec<usize> =
                        fm.valid_per_fold.iter().flatten().copied().collect();
                    let back: Vec<u32> = fc_union.iter().map(|&v| v as u32).collect();
                    (fm.valid_cv_sizes.clone(), back, fc_union)
                }
                None => fold_assignment::independent_level0_folds(n_valid, &valid_indices)?,
            };

            let n_missing_for_pheno = n_union.saturating_sub(n_valid);
            let l0_log_ctx = if block_label.is_empty() {
                None
            } else {
                Some((id, block_label, n_missing_for_pheno))
            };

            let (compact_predictions, preprocess_time_ms, gram_time_ms) = match fold_gram {
                FoldGram::Select => {
                    let fitted = live_block::fit_independent_select(
                        &raw_block_genotype,
                        phenotype,
                        projection,
                        valid_samples,
                        &variant_missingness,
                        &work_order,
                        &cv_sizes,
                        lambda_grid,
                        &mut workspace,
                        l0_log_ctx,
                        &preprocessor,
                    )?;
                    (fitted.0, fitted.1, fitted.2)
                }
                FoldGram::Tiled { .. } => {
                    let fitted = live_block::fit_independent_on_live_block(
                        &raw_block_genotype,
                        phenotype,
                        projection,
                        valid_samples,
                        &variant_missingness,
                        &work_order,
                        &cv_sizes,
                        lambda_grid,
                        &mut workspace,
                        l0_log_ctx,
                        &preprocessor,
                    )?;
                    (fitted.0, fitted.1, fitted.2)
                }
            };
            let pheno_time_ms = pheno_start.elapsed().as_millis();

            results.push(MultiPhenotypeBlockResult {
                phenotype_id: id.to_string(),
                predictions: compact_predictions,
                prediction_row_indices: back_to_union,
                n_union_samples: n_union,
                n_valid_samples: n_valid,
                phenotype_time_ms: pheno_time_ms,
                gram_time_ms,
                preprocess_time_ms,
                shared_preprocess_time_ms: 0,
                shared_gram_time_ms: 0,
            });
        }

        Ok(results)
    }

    /// Fit one Independent trait on the caller's live block.
    ///
    /// A complete trait whose projection covers every union row is residualized
    /// in place, which mutates the block. The runner's compact covariate
    /// projection does not cover those rows, so that trait walks columns
    /// without writing them back. After an in-place residualize, the caller
    /// zeros the block and re-densifies before the next Independent trait.
    /// `dosages_imputed` is true when densify already wrote the non-missing
    /// mean into every missing slot. The complete in-place path then skips
    /// the strided re-impute. A fixture that left a sentinel passes false.
    pub fn fit_trait_on_live_block(
        live_block: &mut Array2<f64>,
        phenotype_id: &str,
        phenotype: &Array1<f64>,
        projection: &crate::preprocessing::PrecomputedProjectionMatrix,
        valid_samples: &PhenotypeValidSamples,
        variant_missingness: &[croaring::Bitmap],
        fold_override: Option<&PhenotypeFoldMetadata>,
        lambda_grid: &[f64],
        block_label: &str,
        dosages_imputed: bool,
    ) -> Result<MultiPhenotypeBlockResult, WgrError> {
        live_block::fit_trait_on_live_block(
            live_block,
            phenotype_id,
            phenotype,
            projection,
            valid_samples,
            variant_missingness,
            fold_override,
            lambda_grid,
            block_label,
            dosages_imputed,
        )
    }

    fn create_ridge_workspace(n_features: usize, n_lambdas: usize) -> RidgeComputationWorkspace {
        RidgeComputationWorkspace {
            training_gram: Array2::zeros((n_features, n_features)),
            training_rhs: Array1::zeros(n_features),
            regularized_gram: Array2::zeros((n_features, n_features)),
            rhs_buffer: Array1::zeros(n_features),
            solutions: Array2::zeros((n_features, n_lambdas)),
            lambda_sums: Array1::zeros(n_lambdas),
            lambda_sums_squared: Array1::zeros(n_lambdas),
        }
    }

    /// Dynamic cache detection and optimal chunk size calculation.
    ///
    /// Automatically detects CPU cache hierarchy and calculates optimal chunk sizes
    /// for maximum cache utilization and memory bandwidth.
    ///
    /// **Algorithm**:
    /// 1. **Cache Detection**: Detects L3 cache size (Intel Xeon: typically 8-32MB)
    /// 2. **Chunk Sizing**: Calculates matrix chunk size to fit 80% of L3 cache
    /// 3. **Threshold Logic**: Disables chunking for small matrices (overhead > benefit)
    /// 4. **Memory Safety**: Ensures chunks don't exceed available memory
    fn detect_and_configure_memory_chunking(
        n_features: usize,
        _n_lambdas: usize,
    ) -> MemoryChunkConfig {
        let l3_cache_size = Self::detect_l3_cache_size();

        // chunk^2 * 8 bytes <= 80% of L3 cache
        let available_cache = (l3_cache_size as f64 * 0.8) as usize;
        let max_elements_in_chunk = available_cache / std::mem::size_of::<f64>();
        let matrix_chunk_size = (max_elements_in_chunk as f64).sqrt() as usize;
        let matrix_chunk_size = matrix_chunk_size.max(64).min(n_features);

        // Chunking overhead exceeds benefit for small matrices (crossover ~512 features).
        let enable_chunking = n_features > 512;

        MemoryChunkConfig {
            matrix_chunk_size,
            enable_chunking,
        }
    }

    /// L3 cache size detection for optimal chunk sizing.
    /// Falls back to conservative estimates if detection fails.
    fn detect_l3_cache_size() -> usize {
        // Try multiple detection methods for robustness

        // Method 1: Parse /sys/devices/system/cpu/cpu0/cache/index3/size (Linux)
        #[cfg(target_os = "linux")]
        if let Ok(cache_info) =
            std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cache/index3/size")
        {
            if let Some(size_kb) = cache_info.trim().strip_suffix('K') {
                if let Ok(kb) = size_kb.parse::<usize>() {
                    let cache_size = kb * 1024;

                    return cache_size;
                }
            }
        }

        // Method 2: Platform-specific conservative estimates
        // Intel Xeon Platinum 8259CL: 36MB L3 cache
        // AWS r5d instances typically have 8-32MB L3 cache
        let _default_cache_sizes = [
            ("Intel", 16 * 1024 * 1024), // 16MB conservative estimate
            ("AMD", 32 * 1024 * 1024),   // 32MB for EPYC
        ];
        // Method 3: Conservative fallback (8MB - fits most processors)
        8 * 1024 * 1024
    }

    /// Cache-aware chunked matrix-vector multiplication: computes G'y by processing
    /// samples in cache-friendly chunks.
    fn compute_chunked_matrix_vector(
        genotype: &ndarray::ArrayView2<f64>,
        phenotype: &Array1<f64>,
        chunk_size: usize,
    ) -> Array1<f64> {
        let (n_samples, n_features) = genotype.dim();
        let mut result = Array1::zeros(n_features);

        for sample_start in (0..n_samples).step_by(chunk_size) {
            let sample_end = (sample_start + chunk_size).min(n_samples);

            // Extract chunk data (fits in cache)
            let genotype_chunk = genotype.slice(s![sample_start..sample_end, ..]);
            let phenotype_chunk = phenotype.slice(s![sample_start..sample_end]);

            result += &genotype_chunk.t().dot(&phenotype_chunk);
        }

        result
    }

    /// Ridge regression with cross-validation using a pre-allocated workspace.
    /// The workspace buffers are overwritten each call, so the caller may reuse
    /// the same workspace across phenotypes.
    fn compute_block_ridge_with_workspace(
        block_genotype: &ndarray::ArrayView2<f64>,
        phenotype: &Array1<f64>,
        lambda_grid: &[f64],
        cv_matrices: &PrecomputedCVMatrices,
        cv_sizes: &[usize],
        workspace: &mut RidgeComputationWorkspace,
        l0_log: Option<(&str, &str, usize)>,
    ) -> Result<Array2<f64>, WgrError> {
        let n_samples = phenotype.len();
        let n_lambdas = lambda_grid.len();
        let mut predictions = Array2::zeros((n_samples, n_lambdas));

        // Reset statistical accumulators
        workspace.lambda_sums.fill(0.0);
        workspace.lambda_sums_squared.fill(0.0);

        let mut cum_size_folds = 0;
        for (fold, &fold_size) in cv_sizes.iter().enumerate().take(cv_matrices.gram.n_folds) {
            if fold_size == 0 {
                continue;
            }

            let fold_start = cum_size_folds;
            let fold_end = cum_size_folds + fold_size;

            // Training matrices: total minus held-out fold.
            workspace.training_gram.assign(&cv_matrices.gram.ggt);
            workspace.training_gram -= &cv_matrices.gram.g_folds[fold];

            workspace.training_rhs.assign(&cv_matrices.gty);
            workspace.training_rhs -= &cv_matrices.gty_folds[fold];

            Self::solve_ridge_cholesky_workspace(
                &workspace.training_gram,
                &workspace.training_rhs,
                lambda_grid,
                &mut workspace.regularized_gram,
                &mut workspace.rhs_buffer,
                &mut workspace.solutions,
            )?;

            // Predict on the held-out fold.
            let test_genotype = block_genotype.slice(s![fold_start..fold_end, ..]);
            let fold_predictions = test_genotype.dot(&workspace.solutions);

            predictions
                .slice_mut(s![fold_start..fold_end, ..])
                .assign(&fold_predictions);

            Self::accumulate_fold_statistics_vectorized(
                &fold_predictions,
                &mut workspace.lambda_sums,
                &mut workspace.lambda_sums_squared,
            );

            cum_size_folds += fold_size;
        }

        if let Some((pheno_id, block_label, n_missing)) = l0_log {
            Self::log_l0_block_stats(
                pheno_id,
                block_label,
                &predictions,
                &workspace.lambda_sums,
                &workspace.lambda_sums_squared,
                n_samples,
                n_missing,
            );
        }

        Self::standardize_predictions_vectorized(
            &mut predictions,
            &workspace.lambda_sums,
            &workspace.lambda_sums_squared,
            n_samples as f64,
        )?;

        Ok(predictions)
    }

    /// Solve ridge regression for all lambdas via in-place Cholesky (DPOTRF + DPOTRS).
    ///
    /// Zero heap allocation in the hot loop. Each iteration copies the
    /// training gram into the workspace buffer with exact symmetry enforcement
    /// and diagonal regularization in a single cache-friendly O(n^2) pass.
    /// Gram subtraction and correction can introduce ULP-level asymmetry
    /// across BLAS versions; averaging upper/lower triangles restores the
    /// exact symmetry that Cholesky requires without changing the analytical
    /// result. Lambdas that fail factorization are zero-filled and skipped.
    fn solve_ridge_cholesky_workspace(
        training_gram: &Array2<f64>,
        training_rhs: &Array1<f64>,
        lambdas: &[f64],
        regularized_gram: &mut Array2<f64>,
        rhs_buffer: &mut Array1<f64>,
        solutions: &mut Array2<f64>,
    ) -> Result<(), WgrError> {
        use ndarray_linalg::cholesky::{CholeskyFactorized, CholeskyInplace, SolveC, UPLO};

        let n = training_gram.nrows();
        let mut n_succeeded = 0usize;

        for (j, &lambda) in lambdas.iter().enumerate() {
            for i in 0..n {
                regularized_gram[[i, i]] = training_gram[[i, i]] + lambda;
                for k in (i + 1)..n {
                    let avg = 0.5 * (training_gram[[i, k]] + training_gram[[k, i]]);
                    regularized_gram[[i, k]] = avg;
                    regularized_gram[[k, i]] = avg;
                }
            }

            if regularized_gram.cholesky_inplace(UPLO::Lower).is_err() {
                warn!(
                    "Cholesky factorize failed for lambda[{}]={:.6e}; skipping",
                    j, lambda
                );
                solutions.column_mut(j).fill(0.0);
                continue;
            }

            let factorized = CholeskyFactorized {
                factor: regularized_gram.view(),
                uplo: UPLO::Lower,
            };

            rhs_buffer.assign(training_rhs);
            if let Err(e) = factorized.solvec_inplace(rhs_buffer) {
                warn!(
                    "Cholesky solve failed for lambda[{}]={:.6e}: {}; skipping",
                    j, lambda, e
                );
                solutions.column_mut(j).fill(0.0);
                continue;
            }

            solutions.column_mut(j).assign(rhs_buffer);
            n_succeeded += 1;
        }

        if n_succeeded == 0 {
            return Err(WgrError::ComputationError(format!(
                "All {} lambdas failed Cholesky factorization",
                lambdas.len()
            )));
        }

        Ok(())
    }

    /// Standardize predictions to zero mean and unit variance per lambda column.
    fn standardize_predictions_vectorized(
        predictions: &mut Array2<f64>,
        lambda_sums: &Array1<f64>,
        lambda_sums_squared: &Array1<f64>,
        n_eff: f64,
    ) -> Result<(), WgrError> {
        let means = lambda_sums / n_eff;
        let variance_numerators = lambda_sums_squared - n_eff * &means * &means;
        let inv_stds = variance_numerators.mapv(|var_num| {
            if var_num > 1e-12 {
                ((n_eff - 1.0) / var_num).sqrt()
            } else {
                1.0
            }
        });

        let means_broadcast = means.view().insert_axis(Axis(0));
        let inv_stds_broadcast = inv_stds.view().insert_axis(Axis(0));
        *predictions = (&predictions.view() - &means_broadcast) * inv_stds_broadcast;

        Ok(())
    }

    /// Accumulate per-fold prediction sums and squared sums for standardization.
    #[inline]
    fn accumulate_fold_statistics_vectorized(
        fold_predictions: &Array2<f64>,
        lambda_sums: &mut Array1<f64>,
        lambda_sums_squared: &mut Array1<f64>,
    ) {
        let fold_sums = fold_predictions.sum_axis(ndarray::Axis(0));
        *lambda_sums += &fold_sums;

        // Column-wise dot products: zero-allocation sum-of-squares.
        let fold_sums_squared: Array1<f64> = fold_predictions
            .axis_iter(ndarray::Axis(1))
            .map(|col| col.dot(&col))
            .collect();
        *lambda_sums_squared += &fold_sums_squared;
    }

    /// Emit a `WGR_L0_BLOCK` debug line summarizing per-lambda stats from the
    /// raw (pre-standardization) prediction matrix for a single phenotype block.
    ///
    /// Reuses already-accumulated `lambda_sums` / `lambda_sums_squared` for
    /// mean/std (free) and runs a single O(n_valid * n_lambdas) min/max scan
    /// over `predictions`. No-op when `block_label` is empty (test callers)
    /// or when debug logging is disabled.
    fn log_l0_block_stats(
        pheno_id: &str,
        block_label: &str,
        predictions: &Array2<f64>,
        lambda_sums: &Array1<f64>,
        lambda_sums_squared: &Array1<f64>,
        n_valid: usize,
        n_missing: usize,
    ) {
        if block_label.is_empty() || !log::log_enabled!(log::Level::Debug) {
            return;
        }
        let n_lambdas = predictions.ncols();
        if n_lambdas == 0 || n_valid == 0 {
            return;
        }
        let n = n_valid as f64;
        let mut lambda_mean = vec![0.0f64; n_lambdas];
        let mut lambda_std = vec![0.0f64; n_lambdas];
        let mut lambda_min = vec![f64::INFINITY; n_lambdas];
        let mut lambda_max = vec![f64::NEG_INFINITY; n_lambdas];

        for l in 0..n_lambdas {
            let mean = lambda_sums[l] / n;
            let var_num = lambda_sums_squared[l] - n * mean * mean;
            let denom = (n - 1.0).max(1.0);
            let std = if var_num > 1e-12 {
                (var_num / denom).sqrt()
            } else {
                0.0
            };
            lambda_mean[l] = mean;
            lambda_std[l] = std;
        }

        for row in predictions.rows() {
            for (l, &v) in row.iter().enumerate() {
                if v < lambda_min[l] {
                    lambda_min[l] = v;
                }
                if v > lambda_max[l] {
                    lambda_max[l] = v;
                }
            }
        }

        debug!(
            "WGR_L0_BLOCK pheno={} block={} n_valid={} n_missing={} \
             lambda_pred_mean={:?} lambda_pred_std={:?} \
             lambda_pred_min={:?} lambda_pred_max={:?}",
            pheno_id,
            block_label,
            n_valid,
            n_missing,
            lambda_mean,
            lambda_std,
            lambda_min,
            lambda_max,
        );
    }

    /// Consecutive fold-size assignment with optional binary validation.
    pub(crate) fn regenie_set_folds_static(
        n_samples: usize,
        cv_folds: usize,
        phenotype: Option<&Array1<f64>>,
        trait_type: Option<TraitType>,
        validation_level: ValidationLevel,
    ) -> Result<Vec<usize>, WgrError> {
        fold_assignment::regenie_set_folds_static(
            n_samples,
            cv_folds,
            phenotype,
            trait_type,
            validation_level,
        )
    }
}

impl Default for LocoGenerator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[path = "loco_generator/block_ridge_tests.rs"]
mod block_ridge_tests;
