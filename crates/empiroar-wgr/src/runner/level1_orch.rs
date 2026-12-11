//! Level 1 and LOCO orchestration for one cohort.
//!
//! Owns the order of decline, preprocess, Level 0, Level 1, and result
//! assembly. The Level 0 scan and the cache I/O stay in their own modules.

use super::gates::{
    cohort_sample_counts, degenerate_phenotypes, resolve_gated_phenotypes,
    resolve_quantitative_floor_skips,
};
use super::level0_cache::{Level0CacheDir, Level0CacheLookup, Level0Inputs, Level0PhenotypeInputs};
use super::level0_spill::{
    level0_spill_run_dir, level1_spill_path, local_level0_spill_dir, log_level0_spill_retained,
};
use super::matrix_pool::{matrix_bytes, matrix_pool_cached_bytes, matrix_pool_in_use_bytes};
#[cfg(feature = "otel")]
use super::matrix_pool::{matrix_pool_hit_count, matrix_pool_miss_count};
use crate::entities::*;
use crate::level0_spill::combine_level0_spill;
use crate::loco_generator::{
    Level0BlockResult, Level1DiagContext, LocoGenerator, PhenotypeBatchEntry,
    PhenotypeFoldMetadata, PhenotypeValidSamples, TraitType,
};
use crate::preprocessing::WgrPreprocessor;
use crate::traits::*;
use empiroar_repos::sample_intersection::PhenotypeSampleCounts;
use empiroar_runtime::allocator::release_freed_pages;
use log::{debug, info, warn};
use ndarray::Array1;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use super::DefaultWgrRunner;

/// Results for a cohort that produced no offsets because every phenotype was
/// declined before Level 0 or failed after it.
pub(super) fn results_without_offsets(
    per_phenotype_counts: HashMap<String, PhenotypeSampleCounts>,
    failed_phenotypes: Vec<WgrFailedPhenotype>,
    gated_phenotypes: Vec<GatedPhenotype>,
    quantitative_floor_skips: Vec<QuantitativeFloorSkip>,
    data_loading_time: f64,
    total_elapsed: f64,
    loco_time: f64,
) -> WgrResults {
    let n_phenotypes_failed = failed_phenotypes.len();
    WgrResults {
        loco_offsets: LocoOffsets::empty(),
        timing: WgrTiming {
            total_time_seconds: total_elapsed,
            loco_time_seconds: loco_time,
            data_loading_time_seconds: data_loading_time,
            duration_level_0_seconds: 0.0,
            duration_level_1_seconds: 0.0,
            level0_block_duration_seconds_min: 0.0,
            level0_block_duration_seconds_max: 0.0,
            level0_block_duration_seconds_avg: 0.0,
            per_phenotype_cpu_time_level0_seconds: HashMap::new(),
            per_phenotype_cpu_time_gram_matrix_seconds: HashMap::new(),
            per_phenotype_cpu_time_preprocess_seconds: HashMap::new(),
            per_phenotype_level1_seconds: HashMap::new(),
            shared_preprocess_time_seconds: 0.0,
            shared_gram_time_seconds: 0.0,
            n_blocks: 0,
            per_phenotype_fold_info: HashMap::new(),
            per_phenotype_fold_sample_ids: HashMap::new(),
        },
        processing_metadata: WgrProcessingMetadata {
            data_loading_time_seconds: data_loading_time,
            loco_generation_time_seconds: loco_time,
            total_time_seconds: total_elapsed,
            n_chromosomes_processed: 0,
            n_phenotypes_processed: 0,
            n_phenotypes_failed,
            target_chromosomes: Vec::new(),
        },
        failed_phenotypes,
        per_phenotype_counts,
        per_phenotype_convergence: HashMap::new(),
        gated_phenotypes,
        quantitative_floor_skips,
    }
}

impl DefaultWgrRunner {
    #[cfg_attr(
        feature = "otel",
        tracing::instrument(skip_all, name = "wgr.run_loco_generation")
    )]
    pub(crate) fn run_loco_generation_inner(
        &mut self,
        config: &WgrConfig,
        output_path: Option<&str>,
    ) -> Result<WgrResults, WgrError> {
        info!("Running WGR LOCO generation with parallel streaming");

        // BLAS threading is not derived from the Rayon pool here: the run
        // funnels apply the resolved `blas.threads` policy through the
        // checked owner (`empiroar::blas::configure_blas_policy_checked`)
        // before any work, including this generation. The old
        // `(pool/2).max(2)` environment write was redundant on sequential
        // MKL, absent for Accelerate, and honored by OpenBLAS only before its
        // one-time initialization. Default `auto` is one inner BLAS thread
        // for every BLAS-capable operation, including this one, so a later
        // GWAS in the same process agrees. Rayon owns the analysis pool.
        // No environment write or once-per-process lock is involved.

        let total_start = Instant::now();

        // STEP 1: Perform sample intersection across all repositories
        info!("Step 1: Sample intersection across data sources...");
        let intersected_samples = self.master_sample_ids.clone();
        info!(
            "   Using {} intersected samples for analysis",
            intersected_samples.len()
        );

        // STEP 2: Load analysis data using intersected samples
        let data_start = Instant::now();
        let analysis_data = self.load_analysis_data(config)?;
        let data_loading_time = data_start.elapsed().as_secs_f64();

        // Counted once, before variant planning, on the loader's trait type.
        // A binary phenotype with one class in this cohort, or one below the
        // case-count gate, is declined here so it never reaches
        // standardization, residualization, or Level 0. The phenotype loop
        // consults `declined_ids` rather than re-deciding, so the early return
        // and the loop cannot disagree and each skip is logged exactly once.
        let per_phenotype_counts = cohort_sample_counts(&analysis_data);
        let gated_phenotypes = resolve_gated_phenotypes(
            &config.case_count_gate,
            &config.sample_set_id,
            &per_phenotype_counts,
        );
        let quantitative_floor_skips = resolve_quantitative_floor_skips(
            config.quantitative_sample_floor,
            &analysis_data,
            &per_phenotype_counts,
        );
        let mut failed_phenotypes = degenerate_phenotypes(
            &per_phenotype_counts,
            &config.sample_set_id,
            &gated_phenotypes,
        );
        let declined_ids: HashSet<String> = failed_phenotypes
            .iter()
            .map(|failed| failed.phenotype_id.clone())
            .chain(
                gated_phenotypes
                    .iter()
                    .map(|gated| gated.phenotype_id.clone()),
            )
            .chain(
                quantitative_floor_skips
                    .iter()
                    .map(|skipped| skipped.phenotype_id.clone()),
            )
            .collect();

        // Precompute covariate validation (Tell-Don't-Ask: no repo call during export)
        self.covariate_validation = if let Some(covariate_repo) = &self.covariate_repository {
            let validation = covariate_repo.validate_covariates().map_err(|e| {
                WgrError::IntegrationError(format!("Failed to validate covariates: {}", e))
            })?;
            let count = validation.found.len();
            (Some(validation.found), count, validation.missing)
        } else {
            (Some(vec!["intercept".to_string()]), 1, Vec::new())
        };

        // Every loaded phenotype is declined: nothing will be fit, so return
        // before variant planning. `filtered_variant_ids` stays `None` and the
        // extra panel pass a filtered cohort would make does not run. Placed
        // after covariate validation so a cohort with nothing to fit stamps
        // the same covariate metadata as one that ran, and so a broken
        // covariate repository still fails the run rather than being masked.
        if !declined_ids.is_empty() && declined_ids.len() == analysis_data.phenotype_matrices.len()
        {
            info!(
                "Every phenotype in sample set '{}' was declined before Level 0 ({} degenerate, {} below the case-count gate, {} below the quantitative sample floor)",
                config.sample_set_id,
                failed_phenotypes.len(),
                gated_phenotypes.len(),
                quantitative_floor_skips.len()
            );
            return Ok(results_without_offsets(
                per_phenotype_counts,
                failed_phenotypes,
                gated_phenotypes,
                quantitative_floor_skips,
                data_loading_time,
                total_start.elapsed().as_secs_f64(),
                0.0,
            ));
        }

        // Get target chromosomes from CLI config
        let target_chromosomes = if !config.chromosomes.is_empty() {
            Some(config.chromosomes.clone())
        } else {
            None
        };

        // Initialize WGR LOCO generator with proper configuration
        let loco_config = crate::loco_generator::LocoConfig {
            block_size: config.variants_per_block,
            n_ridge_l0: 5,      // WGR default
            n_ridge_l1: 5,      // WGR default
            cv_folds: 5,        // WGR default
            alpha_level0: 0.01, // WGR default
            target_chromosomes: target_chromosomes.clone(),
        };
        let loco_generator = LocoGenerator::with_config(loco_config);

        // Log the target chromosome configuration
        match &target_chromosomes {
            Some(target_chrs) if target_chrs.len() == 1 => {
                info!("Target chromosome specified: {}", target_chrs[0]);
            }
            Some(target_chrs) if target_chrs.len() > 1 => {
                info!("Target chromosomes specified: {:?}", target_chrs);
            }
            _ => {
                info!("No target chromosomes specified - will process all available chromosomes");
            }
        }

        // STEP 3: Generate LOCO predictions using multi-phenotype parallel architecture
        let start_time = Instant::now();
        let mut all_loco_results = HashMap::new();

        let preprocessor = WgrPreprocessor::new();
        let block_size = config.variants_per_block;

        let level0_cache = config
            .level0_cache_dir
            .as_deref()
            .filter(|_| config.enable_level0_caching)
            .and_then(|root| {
                let cache = Level0CacheDir::for_universe(
                    std::path::Path::new(root),
                    &self.master_sample_ids,
                );
                if cache.is_none() {
                    warn!(
                        "Level 0 caching is disabled for sample set '{}': this build does not \
                         know its git commit (set GIT_COMMIT_HASH when building)",
                        config.sample_set_id
                    );
                }
                cache
            });
        let readable_level0_cache = level0_cache
            .as_ref()
            .filter(|_| !config.force_recompute_level0);

        // STEP 3a: Preprocess ALL phenotypes first (standardize covariates, residualize phenotype)
        info!(
            "Step 3a: Preprocessing all {} phenotypes...",
            analysis_data.phenotype_matrices.len()
        );

        // Get a representative covariate matrix (shared across all phenotypes)
        let first_phenotype_id = analysis_data
            .phenotype_matrices
            .keys()
            .next()
            .ok_or_else(|| WgrError::InvalidInput("No phenotypes to process".to_string()))?;
        let covariates = analysis_data
            .covariate_matrices
            .get(first_phenotype_id)
            .ok_or_else(|| WgrError::InvalidInput("No covariate matrix found".to_string()))?;
        let n_samples = analysis_data
            .phenotype_matrices
            .values()
            .next()
            .unwrap()
            .len();

        // Keep raw covariates for per-phenotype standardization.
        // Each phenotype needs covariates standardized on its own valid-sample subset
        // to match what an independent per-phenotype run would produce.
        let raw_covariates = covariates;

        use crate::preprocessing::PrecomputedProjectionMatrix;

        // Variant count that scales the Level 0 lambda grid.
        // One planning pass drops a called-monomorphic site from the variant
        // list before `--block-size` is cut, and this count is what remains.
        // A panel with no such site and no cohort filter keeps the repository
        // total. `--target-chromosomes` is a LOCO emission filter, not a
        // Level 0 prune, so it is not on this plan.
        let num_threads = config.num_threads;
        let total_variants =
            self.plan_filtered_variant_ids(block_size, config.prefetch_depth, num_threads)?;
        info!(
            "   Level 0 variant count for lambda grid: {}",
            total_variants
        );
        let level0_lambda_count =
            LocoGenerator::generate_regenie_lambda_grid_l0_static(total_variants).len();
        let level0_run_inputs = match level0_cache {
            Some(_) => Some(self.level0_run_inputs(
                raw_covariates.view(),
                block_size,
                total_variants,
                config.gram_strategy,
            )?),
            None => None,
        };

        // Per-phenotype preprocessing: detect trait type, residualize phenotype, handle null model offsets
        struct PhenotypePreprocessed {
            phenotype_id: String,
            trait_type: TraitType,
            preprocessed_phenotype: Array1<f64>,
            final_null_model_offsets: Option<Array1<f64>>,
        }

        let mut preprocessed_phenotypes = Vec::new();
        // Cache per-phenotype compact standardized covariates so we can reuse them
        // when building projection matrices (avoids duplicate standardize_covariates work).
        let mut cached_compact_std_covariates: HashMap<String, ndarray::Array2<f64>> =
            HashMap::new();

        for (phenotype_id, phenotype_vector) in &analysis_data.phenotype_matrices {
            empiroar_core::cancel::check_cancelled()?;
            if declined_ids.contains(phenotype_id) {
                continue;
            }
            let trait_type = analysis_data.trait_type(phenotype_id);

            info!("   Phenotype {}: fitted as {:?}", phenotype_id, trait_type);

            let phenotype_type = match trait_type {
                TraitType::Binary => empiroar_repos::phenotype_repo::PhenotypeType::Binary,
                TraitType::Quantitative => {
                    empiroar_repos::phenotype_repo::PhenotypeType::Quantitative
                }
            };

            // Standardize covariates on this phenotype's valid-sample subset so that
            // covariate means/stds match what an independent per-phenotype run would use.
            // The NaN-aware compact filtering inside residualize_and_scale_phenotype
            // will further select valid rows, but the covariates it sees must already be
            // standardized on the correct sample set.
            let valid_indices_for_cov: Vec<usize> = phenotype_vector
                .iter()
                .enumerate()
                .filter(|(_, &v)| v.is_finite())
                .map(|(i, _)| i)
                .collect();
            let (per_pheno_covariates, compact_std_cov) = if valid_indices_for_cov.len() < n_samples
            {
                let compact_raw = raw_covariates
                    .as_ref()
                    .select(ndarray::Axis(0), &valid_indices_for_cov);
                let compact_std = preprocessor.regenie_standardize_covariates(
                    Some(&compact_raw),
                    valid_indices_for_cov.len(),
                )?;
                // Map back to union space with zeros for missing rows (the NaN-aware
                // compact filter in residualize will select exactly these valid rows).
                let mut full = ndarray::Array2::zeros((n_samples, compact_std.ncols()));
                for (compact_idx, &union_idx) in valid_indices_for_cov.iter().enumerate() {
                    full.row_mut(union_idx)
                        .assign(&compact_std.row(compact_idx));
                }
                (full, compact_std)
            } else {
                let std_cov = preprocessor
                    .regenie_standardize_covariates(Some(raw_covariates.as_ref()), n_samples)?;
                (std_cov.clone(), std_cov)
            };
            // Cache the compact standardized covariates for reuse when building
            // per-phenotype projection matrices (avoids a redundant eigendecomposition).
            cached_compact_std_covariates.insert(phenotype_id.clone(), compact_std_cov);

            let (preprocessed_phenotype, preprocessing_metadata) = match preprocessor
                .regenie_residualize_and_scale_phenotype(
                    phenotype_vector,
                    &per_pheno_covariates,
                    &phenotype_type,
                ) {
                Ok(result) => result,
                Err(e) => {
                    warn!(
                        "Phenotype '{}' failed preprocessing: {} -- skipping",
                        phenotype_id, e
                    );
                    failed_phenotypes.push(WgrFailedPhenotype {
                        phenotype_id: phenotype_id.clone(),
                        stage: WgrStage::Preprocessing,
                        error: WgrError::ComputationError(e.to_string()),
                    });
                    continue;
                }
            };

            // Compute finite-only stats for logging (the preprocessed vector may
            // contain NaN for missing samples in the union intersection).
            let (finite_sum, finite_sq_sum, finite_count) =
                preprocessed_phenotype
                    .iter()
                    .fold((0.0f64, 0.0f64, 0usize), |(s, sq, n), &v| {
                        if v.is_finite() {
                            (s + v, sq + v * v, n + 1)
                        } else {
                            (s, sq, n)
                        }
                    });
            let finite_mean = if finite_count > 0 {
                finite_sum / finite_count as f64
            } else {
                0.0
            };
            let finite_var = if finite_count > 1 {
                (finite_sq_sum - finite_sum * finite_sum / finite_count as f64)
                    / (finite_count as f64 - 1.0)
            } else {
                0.0
            };
            info!(
                "      Preprocessed: mean={:.6}, var={:.6}, residualized={} (n_finite={})",
                finite_mean, finite_var, preprocessing_metadata.was_residualized, finite_count
            );

            let final_null_model_offsets = preprocessing_metadata.null_model_offsets;

            if trait_type == TraitType::Binary && final_null_model_offsets.is_none() {
                warn!(
                    "   No null model offsets found for binary trait {}!",
                    phenotype_id
                );
            }

            preprocessed_phenotypes.push(PhenotypePreprocessed {
                phenotype_id: phenotype_id.clone(),
                trait_type,
                preprocessed_phenotype,
                final_null_model_offsets,
            });
        }

        if preprocessed_phenotypes.is_empty() && gated_phenotypes.is_empty() {
            return Err(WgrError::InvalidInput(
                "All phenotypes failed preprocessing -- no phenotypes to process".to_string(),
            ));
        }

        // STEP 3b: Compute Level 0 predictions for ALL phenotypes
        info!(
            "Step 3b: Computing Level 0 predictions for all {} phenotypes ({} failed preprocessing)...",
            preprocessed_phenotypes.len(),
            failed_phenotypes.len()
        );

        // Build shared projection matrix for SharedCorrected strategy.
        // Uses all-sample standardized covariates (the approximation source).
        let shared_projection: Option<Arc<PrecomputedProjectionMatrix>> = if config.gram_strategy
            == GramStrategy::SharedCorrected
        {
            info!(
                "   Building shared projection matrix for SharedCorrected gram strategy (N={})...",
                n_samples
            );
            let all_sample_std_cov = preprocessor
                .regenie_standardize_covariates(Some(raw_covariates.as_ref()), n_samples)?;
            let proj = PrecomputedProjectionMatrix::new(&all_sample_std_cov, &preprocessor.config)?;
            Some(Arc::new(proj))
        } else {
            None
        };

        // `--low-mem` does not force a batch width. An omitted size keeps every
        // trait in one genotype pass. Combining it with an explicit width is a
        // CLI error; this is a second guard before any repository work below.
        if matches!(config.level0_schedule, Level0Schedule::LowMem)
            && config.phenotype_batch_size.is_some()
        {
            return Err(WgrError::ConfigError(
                "--low-mem cannot be combined with --phenotype-batch-size".to_string(),
            ));
        }
        if matches!(config.level0_schedule, Level0Schedule::LowMem) && config.enable_level0_caching
        {
            return Err(WgrError::ConfigError(
                "--low-mem cannot be combined with --enable-level0-caching".to_string(),
            ));
        }
        let level0_batch_plan = empiroar_core::PhenotypeBatchPlan::resolve(
            preprocessed_phenotypes.len(),
            config.phenotype_batch_size,
        );
        info!(
            "   Level 0/L1 phenotype batches: batch_size={}, passes={} ({} phenotypes total{})",
            level0_batch_plan.batch_size(),
            level0_batch_plan.pass_count(preprocessed_phenotypes.len()),
            preprocessed_phenotypes.len(),
            if config.phenotype_batch_size.is_none() {
                ", default single pass"
            } else {
                ""
            }
        );
        // Parent of `{run_id}/{sample_set}/`. The cohort directory is recorded
        // only after Level 0 creates it, and only that directory is removed
        // on success.
        let low_mem_spill_parent = if matches!(config.level0_schedule, Level0Schedule::LowMem) {
            let output = output_path.ok_or_else(|| {
                WgrError::ConfigError(
                    "--low-mem spill requires a local output directory".to_string(),
                )
            })?;
            Some(local_level0_spill_dir(output)?)
        } else {
            None
        };
        let mut low_mem_spill_run_dir: Option<std::path::PathBuf> = None;

        // STEP 3c: Build fold metadata for Level 1 + LOCO generation.
        info!("Step 3c: Preparing fold metadata for Level 1 + LOCO...");

        let has_loaded_folds = self.loaded_per_phenotype_folds.is_some();
        let shared_fold_assignment =
            if config.gram_strategy != GramStrategy::Independent && !has_loaded_folds {
                Some(self.build_fold_assignment(n_samples)?)
            } else {
                None
            };
        let mut per_phenotype_fold_info_map: HashMap<String, (Vec<usize>, Vec<usize>)> =
            HashMap::new();
        let mut per_phenotype_fold_metadata: HashMap<String, PhenotypeFoldMetadata> =
            HashMap::new();
        let mut per_phenotype_fold_sample_ids: HashMap<String, Vec<Vec<String>>> = HashMap::new();
        let mut level0_inputs: HashMap<String, Level0Inputs> = HashMap::new();
        for pp in &preprocessed_phenotypes {
            let valid_samples = PhenotypeValidSamples::from_phenotype(&pp.preprocessed_phenotype);

            let fold_meta = match self
                .loaded_per_phenotype_folds
                .as_ref()
                .and_then(|folds| folds.get(&pp.phenotype_id))
            {
                Some(loaded) => PhenotypeFoldMetadata::from_loaded_fold_data(
                    &pp.phenotype_id,
                    &loaded.valid_indices_per_fold,
                    &loaded.cv_sizes,
                    &valid_samples,
                    n_samples,
                )?,
                None => {
                    if config.gram_strategy == GramStrategy::Independent {
                        PhenotypeFoldMetadata::from_balanced_folds(&valid_samples, n_samples, 5)?
                    } else {
                        PhenotypeFoldMetadata::new(&valid_samples, shared_fold_assignment.as_ref().expect(
                        "SharedCorrected without loaded folds requires a shared fold assignment"
                    ))
                    }
                }
            };
            if let Some(run_inputs) = &level0_run_inputs {
                let phenotype_inputs = Level0PhenotypeInputs::new(
                    pp.trait_type,
                    analysis_data.phenotype_matrices[&pp.phenotype_id].view(),
                    &fold_meta,
                );
                level0_inputs.insert(
                    pp.phenotype_id.clone(),
                    Level0Inputs::new(run_inputs.clone(), phenotype_inputs),
                );
            }

            per_phenotype_fold_info_map.insert(
                pp.phenotype_id.clone(),
                (
                    fold_meta.valid_cv_sizes.clone(),
                    fold_meta.missing_per_fold.iter().map(|v| v.len()).collect(),
                ),
            );
            if config.emit_fold_assignments {
                let fold_ids: Vec<Vec<String>> = fold_meta
                    .valid_per_fold
                    .iter()
                    .map(|indices| {
                        indices
                            .iter()
                            .map(|&idx| self.master_sample_ids[idx].clone())
                            .collect()
                    })
                    .collect();
                per_phenotype_fold_sample_ids.insert(pp.phenotype_id.clone(), fold_ids);
            }
            // Propagate fold metadata to Level 1 when:
            //  - loaded folds: for cross-strategy comparison (per-phenotype balanced folds)
            //  - SharedCorrected: Level 0 uses union-level folds, so Level 1 must too
            //    (otherwise Level 1 recomputes from n_valid, creating an L0/L1 mismatch)
            if has_loaded_folds || config.gram_strategy == GramStrategy::SharedCorrected {
                per_phenotype_fold_metadata.insert(pp.phenotype_id.clone(), fold_meta);
            }
        }

        // Execute bounded phenotype batches: L0 (cache/load/compute) -> L1/LOCO -> drop.
        let mut level0_wall_clock_seconds = 0.0f64;
        let mut level1_wall_clock_seconds = 0.0f64;
        let mut level0_retained_predictions_bytes: u64 = 0;
        let mut level0_retained_block_count: u64 = 0;
        let mut level1_slot_bytes: u64 = 0;
        let mut genotype_checkout_high_water_bytes: u64 = 0;

        for (batch_idx, phenotype_batch) in level0_batch_plan
            .batches(&preprocessed_phenotypes)
            .enumerate()
        {
            empiroar_core::cancel::check_cancelled()?;
            let level0_batch_start = std::time::Instant::now();
            let mut batch_level0: HashMap<String, Vec<Level0BlockResult>> = HashMap::new();
            let mut phenotypes_needing_computation: Vec<(
                &str,
                Arc<Array1<f64>>,
                Arc<PrecomputedProjectionMatrix>,
                Arc<PhenotypeValidSamples>,
            )> = Vec::new();

            for pp in phenotype_batch {
                let valid_samples = Arc::new(PhenotypeValidSamples::from_phenotype(
                    &pp.preprocessed_phenotype,
                ));
                let cacheable = Level0CacheDir::admits(&pp.phenotype_id);
                if level0_cache.is_some() && !cacheable {
                    warn!(
                        "Phenotype id {} is too long to cache ({} bytes, limit {}); \
                         Level 0 will be recomputed",
                        pp.phenotype_id,
                        pp.phenotype_id.len(),
                        Level0CacheDir::MAX_PHENOTYPE_ID_BYTES
                    );
                }
                let mut loaded_from_cache = false;
                if let Some((cache, inputs)) = readable_level0_cache
                    .filter(|_| cacheable)
                    .zip(level0_inputs.get(&pp.phenotype_id))
                {
                    // Falling back to recompute on a cache read failure is
                    // correct; being silent about it is not. Without this
                    // warning a cache-schema mismatch is indistinguishable
                    // from a cold cache, and the only symptom is unexplained
                    // runtime.
                    match self.load_level0_cache(
                        &pp.phenotype_id,
                        inputs,
                        level0_lambda_count,
                        cache,
                    ) {
                        Ok(Level0CacheLookup::Hit(blocks)) => {
                            info!(
                                "   batch {}: {} loaded {} cached Level 0 blocks",
                                batch_idx + 1,
                                pp.phenotype_id,
                                blocks.len()
                            );
                            batch_level0.insert(pp.phenotype_id.clone(), blocks);
                            loaded_from_cache = true;
                        }
                        Ok(Level0CacheLookup::Miss(reason)) => info!(
                            "   batch {}: {} Level 0 cache miss ({}), computing",
                            batch_idx + 1,
                            pp.phenotype_id,
                            reason
                        ),
                        Err(e) => warn!(
                            "Level 0 cache for phenotype {} could not be read from {}, \
                             recomputing: {}",
                            pp.phenotype_id,
                            cache.path().display(),
                            e
                        ),
                    }
                }

                if !loaded_from_cache {
                    let compact_std_cov = cached_compact_std_covariates
                    .remove(&pp.phenotype_id)
                    .expect(
                        "compact standardized covariates must exist for every preprocessed phenotype",
                    );
                    let projection = Arc::new(PrecomputedProjectionMatrix::new(
                        &compact_std_cov,
                        &preprocessor.config,
                    )?);
                    let pheno_arc = Arc::new(pp.preprocessed_phenotype.clone());
                    phenotypes_needing_computation.push((
                        &pp.phenotype_id,
                        pheno_arc,
                        projection,
                        valid_samples,
                    ));
                }
            }

            let low_mem_pass = if matches!(config.level0_schedule, Level0Schedule::LowMem)
                && !phenotypes_needing_computation.is_empty()
            {
                let spill_dir = low_mem_spill_parent.as_ref().ok_or_else(|| {
                    WgrError::ConfigError(
                        "--low-mem spill requires a local output directory".to_string(),
                    )
                })?;
                let run_id = config.annotations.resolve_run_id().to_string();
                let run_dir = level0_spill_run_dir(spill_dir, &run_id, &config.sample_set_id);
                // Record before the call so a cancel, empty block, or append
                // error still logs this path. A failed run keeps the directory.
                low_mem_spill_run_dir = Some(run_dir);
                let spilled = match self.stream_level0_low_mem(
                    &config.sample_set_id,
                    block_size,
                    &phenotypes_needing_computation,
                    total_variants,
                    config.gram_strategy,
                    shared_projection.clone(),
                    spill_dir,
                    &run_id,
                ) {
                    Ok(spilled) => spilled,
                    Err(error) => {
                        log_level0_spill_retained(low_mem_spill_run_dir.as_deref());
                        return Err(error);
                    }
                };
                Some(spilled)
            } else {
                None
            };

            if !phenotypes_needing_computation.is_empty() && low_mem_pass.is_none() {
                info!(
                    "   batch {}: computing fresh Level 0 for {} phenotypes",
                    batch_idx + 1,
                    phenotypes_needing_computation.len()
                );
                let fresh_results = self.stream_and_process_level0_blocks_all_phenotypes(
                    &config.sample_set_id,
                    block_size,
                    &phenotypes_needing_computation,
                    total_variants,
                    config.gram_strategy,
                    shared_projection.clone(),
                    config.prefetch_depth,
                    num_threads,
                )?;

                if let Some(cache) = level0_cache.as_ref() {
                    let cacheable = phenotypes_needing_computation
                        .iter()
                        .filter(|(pheno_id, _, _, _)| Level0CacheDir::admits(pheno_id));
                    for (pheno_id, _, _, _) in cacheable {
                        let (Some(results), Some(inputs)) =
                            (fresh_results.get(*pheno_id), level0_inputs.get(*pheno_id))
                        else {
                            continue;
                        };
                        if let Err(e) = self.write_level0_cache(pheno_id, results, inputs, cache) {
                            warn!(
                                "Level 0 cache for phenotype {} could not be written to {}; \
                                 the next run recomputes it: {}",
                                pheno_id,
                                cache.path().display(),
                                e
                            );
                        }
                    }
                }

                batch_level0.extend(fresh_results);
            }

            if let Some(ref spilled) = low_mem_pass {
                genotype_checkout_high_water_bytes =
                    genotype_checkout_high_water_bytes.max(spilled.live_block_high_water_bytes);
                level0_retained_block_count = level0_retained_block_count.max(spilled.block_count);
                for (pheno_id, _, _, _) in &phenotypes_needing_computation {
                    batch_level0.entry((*pheno_id).to_string()).or_default();
                }
            }

            let mut batch_retained_predictions_bytes: u64 = 0;
            let mut batch_retained_block_count: u64 = 0;
            for block_results in batch_level0.values() {
                batch_retained_block_count =
                    batch_retained_block_count.saturating_add(block_results.len() as u64);
                for block_result in block_results {
                    batch_retained_predictions_bytes = batch_retained_predictions_bytes
                        .saturating_add(matrix_bytes(
                            block_result.predictions.values.nrows(),
                            block_result.predictions.values.ncols(),
                        ));
                }
            }
            // Flag-off retained predictions. Low-mem Level 1 reads one spill
            // at a time, so the slot is that one trait, not the batch sum.
            if low_mem_pass.is_none() {
                level1_slot_bytes = level1_slot_bytes.max(batch_retained_predictions_bytes);
            }
            level0_retained_predictions_bytes =
                level0_retained_predictions_bytes.max(batch_retained_predictions_bytes);
            level0_retained_block_count =
                level0_retained_block_count.max(batch_retained_block_count);
            level0_wall_clock_seconds += level0_batch_start.elapsed().as_secs_f64();
            info!(
                "WGR_PHASE level0_end batch={} phenotypes={}",
                batch_idx + 1,
                phenotype_batch.len()
            );

            let mut entries: Vec<PhenotypeBatchEntry> = Vec::new();
            for pp in phenotype_batch {
                if !batch_level0.contains_key(&pp.phenotype_id) {
                    warn!(
                        "Phenotype '{}' has no Level 0 results -- skipping",
                        pp.phenotype_id
                    );
                    failed_phenotypes.push(WgrFailedPhenotype {
                        phenotype_id: pp.phenotype_id.clone(),
                        stage: WgrStage::LocoGeneration,
                        error: WgrError::NoLevel0Results {
                            phenotype_id: pp.phenotype_id.clone(),
                        },
                    });
                    continue;
                }

                let phenotype_vector = &analysis_data.phenotype_matrices[&pp.phenotype_id];
                let level1_phenotype = match pp.trait_type {
                    TraitType::Binary => phenotype_vector.clone(),
                    TraitType::Quantitative => pp.preprocessed_phenotype.clone(),
                };

                entries.push(PhenotypeBatchEntry {
                    phenotype_id: pp.phenotype_id.clone(),
                    trait_type: pp.trait_type,
                    level0_phenotype: pp.preprocessed_phenotype.clone(),
                    level1_phenotype,
                    null_model_offsets: pp.final_null_model_offsets.clone(),
                    fold_metadata: per_phenotype_fold_metadata.get(&pp.phenotype_id).cloned(),
                });
            }

            if entries.is_empty() {
                continue;
            }

            let phenotype_ids: Vec<String> =
                entries.iter().map(|e| e.phenotype_id.clone()).collect();
            let mut level0_for_l1: HashMap<String, Vec<Level0BlockResult>> = HashMap::new();
            for pheno_id in &phenotype_ids {
                if let Some(level0) = batch_level0.remove(pheno_id) {
                    level0_for_l1.insert(pheno_id.clone(), level0);
                }
            }

            let level1_batch_start = std::time::Instant::now();
            let strategy_label = match config.gram_strategy {
                GramStrategy::Independent => "independent",
                GramStrategy::SharedCorrected => "shared_corrected",
            };
            let matrix_pool_in_use_bytes = matrix_pool_in_use_bytes();
            let matrix_pool_cached_bytes = matrix_pool_cached_bytes();
            // Level 1 slot is the resident trait matrix (low-mem) or the
            // retained prediction bytes (flag off). Checkout high-water is 0
            // when the budget lock was not taken. Do not add the slot twice.
            let peak_estimated_working_set_bytes = level1_slot_bytes
                .saturating_add(genotype_checkout_high_water_bytes)
                .saturating_add(matrix_pool_in_use_bytes)
                .saturating_add(matrix_pool_cached_bytes);
            info!(
                "peak_estimated_working_set_bytes={peak_estimated_working_set_bytes} level1_slot_bytes={level1_slot_bytes} genotype_checkout_high_water_bytes={genotype_checkout_high_water_bytes}"
            );
            info!(
                "WGR_PHASE level1_start batch={} phenotypes={}",
                batch_idx + 1,
                phenotype_ids.len()
            );
            let l1_outcome = if let Some(spilled) = low_mem_pass {
                // One trait at a time, looked up by phenotype id. A positional
                // zip would attach another trait's blocks if a skipped id
                // shortened `entries`. A missing spill aborts the run rather
                // than recording completed_with_failures and continuing.
                let mut loco_results = HashMap::new();
                for entry in entries {
                    let path = level1_spill_path(&spilled.spill_paths, &entry.phenotype_id)?;
                    // Stream the spill into the combined matrix. Holding the
                    // spill and the combined matrix together is about 2x one
                    // trait.
                    let extraction_order: Vec<usize> = entry
                        .fold_metadata
                        .as_ref()
                        .map(|meta| meta.valid_per_fold.iter().flatten().copied().collect())
                        .unwrap_or_else(|| {
                            entry
                                .level0_phenotype
                                .iter()
                                .enumerate()
                                .filter(|(_, value)| value.is_finite())
                                .map(|(index, _)| index)
                                .collect()
                        });
                    let (features, summaries) = combine_level0_spill(path, &extraction_order)?;
                    level1_slot_bytes =
                        level1_slot_bytes.max(matrix_bytes(features.nrows(), features.ncols()));
                    // The scatter allocates one block at a time into this
                    // matrix. Return those pages before the fold buffers
                    // allocate, or they stay in the high-water mark.
                    release_freed_pages();
                    let pheno_id = entry.phenotype_id.clone();
                    let cv_sizes = entry
                        .fold_metadata
                        .as_ref()
                        .map(|meta| meta.valid_cv_sizes.clone());
                    let result = loco_generator.generate_loco_predictions_from_features(
                        &features,
                        &summaries,
                        &entry.level0_phenotype,
                        entry.trait_type,
                        match entry.trait_type {
                            TraitType::Binary => Some(&entry.level1_phenotype),
                            TraitType::Quantitative => None,
                        },
                        entry.null_model_offsets.as_ref(),
                        &extraction_order,
                        cv_sizes.as_deref(),
                        &Level1DiagContext {
                            pheno_id: pheno_id.clone(),
                            gram_strategy_label: strategy_label.to_string(),
                            n_blocks: spilled.block_count as usize,
                            missingness_rate: if entry.level0_phenotype.is_empty() {
                                0.0
                            } else {
                                let n_valid = entry
                                    .level0_phenotype
                                    .iter()
                                    .filter(|value| value.is_finite())
                                    .count();
                                (entry.level0_phenotype.len() - n_valid) as f64
                                    / entry.level0_phenotype.len() as f64
                            },
                        },
                    )?;
                    loco_results.insert(pheno_id, result);
                }
                Ok(loco_results)
            } else {
                loco_generator.generate_loco_predictions_multi_phenotype(
                    level0_for_l1,
                    entries,
                    strategy_label,
                )
            };
            match l1_outcome {
                Ok(mut loco_results) => {
                    for pheno_id in &phenotype_ids {
                        if let Some(mut loco_result) = loco_results.remove(pheno_id) {
                            if let Some((vf, mf)) = per_phenotype_fold_info_map.get(pheno_id) {
                                loco_result.valid_per_fold = vf.clone();
                                loco_result.missing_per_fold = mf.clone();
                            }
                            all_loco_results.insert(pheno_id.clone(), loco_result);
                        } else {
                            failed_phenotypes.push(WgrFailedPhenotype {
                                phenotype_id: pheno_id.clone(),
                                stage: WgrStage::LocoGeneration,
                                error: WgrError::ComputationError(
                                    "L1+LOCO produced no result for this phenotype".to_string(),
                                ),
                            });
                        }
                    }
                }
                Err(e) => {
                    if matches!(config.level0_schedule, Level0Schedule::LowMem) {
                        log_level0_spill_retained(low_mem_spill_run_dir.as_deref());
                        return Err(e);
                    }
                    if matches!(e, WgrError::Cancelled) {
                        return Err(WgrError::Cancelled);
                    }
                    warn!("L1+LOCO failed for batch {}: {}", batch_idx + 1, e);
                    for pheno_id in &phenotype_ids {
                        failed_phenotypes.push(WgrFailedPhenotype {
                            phenotype_id: pheno_id.clone(),
                            stage: WgrStage::LocoGeneration,
                            error: WgrError::ComputationError(e.to_string()),
                        });
                    }
                }
            }
            level1_wall_clock_seconds += level1_batch_start.elapsed().as_secs_f64();
        }

        if let Some(spill_dir) = low_mem_spill_run_dir.as_ref() {
            if failed_phenotypes.is_empty() {
                match std::fs::remove_dir_all(spill_dir) {
                    Ok(()) => info!("level0_spill removed {}", spill_dir.display()),
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => {
                        warn!(
                            "level0_spill left at {}: failed to remove after success: {error}",
                            spill_dir.display()
                        );
                    }
                }
            } else {
                log_level0_spill_retained(Some(spill_dir));
            }
        }

        if all_loco_results.is_empty()
            && gated_phenotypes.is_empty()
            && quantitative_floor_skips.is_empty()
        {
            let details = failed_phenotypes
                .iter()
                .map(|fp| format!("{} ({}): {}", fp.phenotype_id, fp.stage, fp.error_message()))
                .collect::<Vec<_>>()
                .join("; ");
            return Err(WgrError::InvalidInput(format!(
                "All phenotypes failed LOCO generation -- no results produced. {details}"
            )));
        }
        if all_loco_results.is_empty() {
            return Ok(results_without_offsets(
                per_phenotype_counts,
                failed_phenotypes,
                gated_phenotypes,
                quantitative_floor_skips,
                data_loading_time,
                total_start.elapsed().as_secs_f64(),
                start_time.elapsed().as_secs_f64(),
            ));
        }

        // STEP 4: WGR LOCO OFFSET PROCESSING
        info!("Step 4: Processing LOCO offsets for trait-specific outputs...");
        let mut loco_offset_values: HashMap<String, HashMap<String, Array1<f64>>> = HashMap::new();
        let mut binary_offset_ids = HashSet::new();
        for (phenotype_id, loco_result) in &all_loco_results {
            empiroar_core::cancel::check_cancelled()?;
            let mut chromosome_offsets: HashMap<String, Array1<f64>> = HashMap::new();
            let is_binary_trait = analysis_data.trait_type(phenotype_id) == TraitType::Binary;
            if is_binary_trait {
                binary_offset_ids.insert(phenotype_id.to_string());
            }

            for (chromosome, predictions) in &loco_result.loco_predictions {
                empiroar_core::cancel::check_cancelled()?;
                let pred_mean = predictions.mean().unwrap_or(0.0);
                let pred_std = predictions.std(1.0);

                if is_binary_trait {
                    // Binary LOCO offsets are only the other chromosomes' polygenic
                    // log-odds, η_full − η_c. The covariate null-model offset is refit
                    // in GWAS and is not added here.
                    debug!(
                        "      {}: BINARY trait - using linear predictors as LOCO offsets",
                        chromosome
                    );
                    debug!(
                        "        Linear predictors: mean={:.6}, std={:.6}",
                        pred_mean, pred_std
                    );

                    chromosome_offsets.insert(chromosome.clone(), predictions.clone());
                } else {
                    // QUANTITATIVE TRAITS: Use polygenic predictions directly as LOCO offsets
                    // These represent the polygenic contribution from all chromosomes EXCEPT target
                    debug!(
                        "      {}: QUANTITATIVE trait - using polygenic predictions as LOCO offsets",
                        chromosome
                    );
                    debug!(
                        "        Polygenic predictions: mean={:.6}, std={:.6}",
                        pred_mean, pred_std
                    );

                    // For QT, LOCO offsets are the polygenic predictions themselves
                    chromosome_offsets.insert(chromosome.clone(), predictions.clone());
                }
            }

            loco_offset_values.insert(phenotype_id.to_string(), chromosome_offsets);
        }

        let loco_time = start_time.elapsed().as_secs_f64();
        info!("LOCO generation completed in {:.2} seconds", loco_time);

        let total_elapsed = total_start.elapsed();
        info!("WGR LOCO generation completed successfully!");
        info!("   Total time: {:.2} seconds", total_elapsed.as_secs_f64());
        info!("   Data loading: {:.2} seconds", data_loading_time);
        info!("   LOCO processing: {:.2} seconds", loco_time);

        // Aggregate Level 1 timings and Level 0 block timings from all phenotypes.
        // duration_level_1_seconds uses the wall-clock time of the parallel batch
        // (not the sum of per-phenotype times, which would overcount shared CPU time).
        let total_level1_time = level1_wall_clock_seconds;
        let mut all_block_durations = Vec::new();
        let mut per_phenotype_cpu_time_level0_seconds = HashMap::new();
        let mut per_phenotype_cpu_time_gram_matrix_seconds = HashMap::new();
        let mut per_phenotype_cpu_time_preprocess_seconds = HashMap::new();
        let mut per_phenotype_level1_seconds = HashMap::new();
        let mut per_phenotype_fold_info: HashMap<String, (Vec<usize>, Vec<usize>)> = HashMap::new();

        for (phenotype_id, loco_result) in &all_loco_results {
            empiroar_core::cancel::check_cancelled()?;
            let l1_time = loco_result.level1_result.level1_total_time_seconds;

            if !loco_result.valid_per_fold.is_empty() {
                per_phenotype_fold_info.insert(
                    phenotype_id.clone(),
                    (
                        loco_result.valid_per_fold.clone(),
                        loco_result.missing_per_fold.clone(),
                    ),
                );
            }

            per_phenotype_cpu_time_level0_seconds.insert(
                phenotype_id.clone(),
                loco_result.phenotype_level0_time_ms as f64 / 1000.0,
            );
            per_phenotype_cpu_time_gram_matrix_seconds.insert(
                phenotype_id.clone(),
                loco_result.gram_matrix_time_ms as f64 / 1000.0,
            );
            per_phenotype_cpu_time_preprocess_seconds.insert(
                phenotype_id.clone(),
                loco_result.preprocess_time_ms as f64 / 1000.0,
            );
            per_phenotype_level1_seconds.insert(phenotype_id.clone(), l1_time);
        }

        // Block durations and shared timings are the same across all phenotypes in a block --
        // collect from first phenotype only to avoid N-fold duplication.
        let (shared_preprocess_time_seconds, shared_gram_time_seconds) =
            if let Some((_, first_result)) = all_loco_results.iter().next() {
                for &duration_ms in &first_result.level0_block_durations_ms {
                    if duration_ms > 0 {
                        all_block_durations.push(duration_ms as f64 / 1000.0);
                    }
                }
                (
                    first_result.shared_preprocess_time_ms as f64 / 1000.0,
                    first_result.shared_gram_time_ms as f64 / 1000.0,
                )
            } else {
                (0.0, 0.0)
            };

        // Compute block timing statistics
        let (block_min, block_max, block_avg) = if !all_block_durations.is_empty() {
            let min = all_block_durations
                .iter()
                .cloned()
                .fold(f64::INFINITY, f64::min);
            let max = all_block_durations
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max);
            let avg = all_block_durations.iter().sum::<f64>() / all_block_durations.len() as f64;
            (min, max, avg)
        } else {
            (0.0, 0.0, 0.0)
        };

        // Create results structure
        let timing = WgrTiming {
            total_time_seconds: total_elapsed.as_secs_f64(),
            loco_time_seconds: loco_time,
            data_loading_time_seconds: data_loading_time,
            duration_level_0_seconds: level0_wall_clock_seconds,
            duration_level_1_seconds: total_level1_time,
            level0_block_duration_seconds_min: block_min,
            level0_block_duration_seconds_max: block_max,
            level0_block_duration_seconds_avg: block_avg,
            per_phenotype_cpu_time_level0_seconds,
            per_phenotype_cpu_time_gram_matrix_seconds,
            per_phenotype_cpu_time_preprocess_seconds,
            per_phenotype_level1_seconds,
            shared_preprocess_time_seconds,
            shared_gram_time_seconds,
            n_blocks: all_block_durations.len(),
            per_phenotype_fold_info,
            per_phenotype_fold_sample_ids,
        };

        #[cfg(feature = "otel")]
        {
            let sample_set_id = config.sample_set_id.as_str();
            let gram_strategy = match config.gram_strategy {
                GramStrategy::Independent => "independent",
                GramStrategy::SharedCorrected => "shared_corrected",
            };

            // Top-level WGR phase timings.
            empiroar_runtime::telemetry::record_wgr_phase_duration(
                sample_set_id,
                gram_strategy,
                "total",
                timing.total_time_seconds,
            );
            empiroar_runtime::telemetry::record_wgr_phase_duration(
                sample_set_id,
                gram_strategy,
                "data_loading",
                timing.data_loading_time_seconds,
            );
            empiroar_runtime::telemetry::record_wgr_phase_duration(
                sample_set_id,
                gram_strategy,
                "loco",
                timing.loco_time_seconds,
            );
            empiroar_runtime::telemetry::record_wgr_phase_duration(
                sample_set_id,
                gram_strategy,
                "level0_wall",
                timing.duration_level_0_seconds,
            );
            empiroar_runtime::telemetry::record_wgr_phase_duration(
                sample_set_id,
                gram_strategy,
                "level1_wall",
                timing.duration_level_1_seconds,
            );

            // Aggregate hot-loop timings (no spans in inner loops).
            for seconds in timing.per_phenotype_cpu_time_level0_seconds.values() {
                empiroar_runtime::telemetry::record_wgr_hotloop_duration(
                    sample_set_id,
                    gram_strategy,
                    "level0",
                    "cpu_total",
                    *seconds,
                );
            }
            for seconds in timing.per_phenotype_cpu_time_gram_matrix_seconds.values() {
                empiroar_runtime::telemetry::record_wgr_hotloop_duration(
                    sample_set_id,
                    gram_strategy,
                    "level0",
                    "gram_matrix",
                    *seconds,
                );
            }
            for seconds in timing.per_phenotype_cpu_time_preprocess_seconds.values() {
                empiroar_runtime::telemetry::record_wgr_hotloop_duration(
                    sample_set_id,
                    gram_strategy,
                    "level0",
                    "preprocess",
                    *seconds,
                );
            }
            for seconds in timing.per_phenotype_level1_seconds.values() {
                empiroar_runtime::telemetry::record_wgr_hotloop_duration(
                    sample_set_id,
                    gram_strategy,
                    "level1",
                    "cpu_total",
                    *seconds,
                );
            }

            // Level 0 retained object/memory snapshots (aggregate-only).
            let matrix_pool_in_use_bytes = matrix_pool_in_use_bytes();
            let matrix_pool_cached_bytes = matrix_pool_cached_bytes();
            let matrix_pool_hit_count = matrix_pool_hit_count();
            let matrix_pool_miss_count = matrix_pool_miss_count();
            // Same composition logged at Level 1 start: slot bytes plus the
            // genotype checkout high-water, plus the pool. The slot already
            // covers retained predictions on the flag-off path.
            let peak_estimated_working_set_bytes = level1_slot_bytes
                .saturating_add(genotype_checkout_high_water_bytes)
                .saturating_add(matrix_pool_in_use_bytes)
                .saturating_add(matrix_pool_cached_bytes);

            empiroar_runtime::telemetry::record_wgr_level0_memory_bytes(
                sample_set_id,
                gram_strategy,
                "retained_predictions_bytes",
                level0_retained_predictions_bytes as f64,
            );
            empiroar_runtime::telemetry::record_wgr_level0_memory_bytes(
                sample_set_id,
                gram_strategy,
                "matrix_pool_in_use_bytes",
                matrix_pool_in_use_bytes as f64,
            );
            empiroar_runtime::telemetry::record_wgr_level0_memory_bytes(
                sample_set_id,
                gram_strategy,
                "matrix_pool_cached_bytes",
                matrix_pool_cached_bytes as f64,
            );
            empiroar_runtime::telemetry::record_wgr_level0_memory_bytes(
                sample_set_id,
                gram_strategy,
                "peak_estimated_working_set_bytes",
                peak_estimated_working_set_bytes as f64,
            );
            empiroar_runtime::telemetry::record_wgr_level0_object_count(
                sample_set_id,
                gram_strategy,
                "retained_block_count",
                level0_retained_block_count as f64,
            );
            empiroar_runtime::telemetry::increment_wgr_level0_counter(
                sample_set_id,
                gram_strategy,
                "matrix_pool_hit_count",
                matrix_pool_hit_count,
            );
            empiroar_runtime::telemetry::increment_wgr_level0_counter(
                sample_set_id,
                gram_strategy,
                "matrix_pool_miss_count",
                matrix_pool_miss_count,
            );
        }

        let n_phenotypes_failed = failed_phenotypes.len();
        let processing_metadata = WgrProcessingMetadata {
            data_loading_time_seconds: data_loading_time,
            loco_generation_time_seconds: loco_time,
            total_time_seconds: total_elapsed.as_secs_f64(),
            n_chromosomes_processed: loco_offset_values
                .values()
                .flat_map(|chr_map| chr_map.keys())
                .collect::<std::collections::HashSet<_>>()
                .len(),
            n_phenotypes_processed: loco_offset_values.len(),
            n_phenotypes_failed,
            target_chromosomes: loco_offset_values
                .values()
                .flat_map(|chr_map| chr_map.keys())
                .cloned()
                .collect::<std::collections::HashSet<_>>()
                .into_iter()
                .collect(),
        };

        if !failed_phenotypes.is_empty() {
            warn!(
                "{} phenotype(s) failed during processing:",
                failed_phenotypes.len()
            );
            for fp in &failed_phenotypes {
                warn!(
                    "   {} (stage: {}): {}",
                    fp.phenotype_id,
                    fp.stage,
                    fp.error_message()
                );
            }
        }

        // Extract per-phenotype L1 convergence diagnostics. Single pass over
        // already-collected results; no compute on the IRLS hot path.
        let mut per_phenotype_convergence: HashMap<String, L1ConvergenceMetadata> = HashMap::new();
        for (pheno_id, loco_result) in &all_loco_results {
            let conv = &loco_result.level1_result.convergence;
            // Skip QT (no IRLS) where everything is zero by construction.
            let is_default = conv.non_converged_cells.is_empty()
                && conv.step_halving_exhausted_cells.is_empty()
                && conv.total_irls_iters == 0;
            if is_default {
                continue;
            }
            per_phenotype_convergence.insert(
                pheno_id.clone(),
                L1ConvergenceMetadata {
                    n_non_converged_cells: conv.non_converged_cells.len() as u32,
                    n_step_halving_exhausted_cells: conv.step_halving_exhausted_cells.len() as u32,
                    total_irls_iters: conv.total_irls_iters,
                },
            );
        }

        Ok(WgrResults {
            loco_offsets: LocoOffsets::new(loco_offset_values, binary_offset_ids),
            timing,
            processing_metadata,
            failed_phenotypes,
            per_phenotype_counts,
            per_phenotype_convergence,
            gated_phenotypes,
            quantitative_floor_skips,
        })
    }
}
