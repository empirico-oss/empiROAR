//! Level 1 tau selection and LOCO prediction assembly.
//!
//! Inherent methods of `LocoGenerator`, split out of the parent file.
//! Block ridge, projection, and gram generation stay in the parent module.

use super::types::{
    Level0BlockResult, Level0BlockSummary, Level1DiagContext, Level1Metadata, Level1Result,
    LocoMetadata, LocoResult, PhenotypeBatchEntry, PhenotypeFoldMetadata, TraitType,
    ValidationLevel,
};
use super::LocoGenerator;
use crate::entities::WgrError;
use log::{debug, info, warn};
use ndarray::{s, Array1, Array2, Axis};
use std::collections::HashMap;

impl LocoGenerator {
    fn select_tau_cv(
        &self,
        features: &Array2<f64>,
        phenotype: &Array1<f64>,
        tau_grid: &[f64],
        trait_type: TraitType,
        null_model_offsets: Option<&Array1<f64>>,
        cv_sizes_override: Option<&[usize]>,
        pheno_id: &str,
    ) -> Result<crate::level1::L1CvSelection, WgrError> {
        let n_samples = features.nrows();
        let n_features = features.ncols();

        if n_samples == 0 || n_features == 0 || tau_grid.is_empty() {
            return Ok(crate::level1::L1CvSelection {
                best_tau: 1.0,
                cv_scores: vec![0.0; tau_grid.len()],
                fold_coefficients: Array2::zeros((1, 1)),
                cv_sizes: vec![0],
                convergence: crate::level1::BtConvergence::default(),
            });
        }

        let cv_sizes = match cv_sizes_override {
            Some(sizes) => {
                debug!(
                    "   Level 1 using loaded fold sizes: {:?} (total={})",
                    sizes,
                    sizes.iter().sum::<usize>()
                );
                sizes.to_vec()
            }
            None => {
                let cv_folds = 5;
                let k_folds = cv_folds.min(n_samples);
                Self::regenie_set_folds_static(
                    n_samples,
                    k_folds,
                    Some(phenotype),
                    Some(trait_type),
                    ValidationLevel::Strict,
                )?
            }
        };

        debug!(
            "   Level 1 fold assignment: sizes={:?} (total={})",
            cv_sizes,
            cv_sizes.iter().sum::<usize>()
        );

        match trait_type {
            TraitType::Quantitative => {
                let gram = crate::level1::QTGramData::from_features(features, phenotype, &cv_sizes);
                crate::level1::select_tau_cv_qt(&gram, tau_grid, pheno_id)
            }
            TraitType::Binary => {
                let offsets = null_model_offsets.ok_or_else(|| {
                    WgrError::InvalidInput(
                        "Binary trait Level 1 CV requires null model offsets".to_string(),
                    )
                })?;
                crate::level1::select_tau_cv_bt(
                    features, phenotype, tau_grid, &cv_sizes, offsets, pheno_id,
                )
            }
        }
    }

    /// Generate LOCO predictions from Level 0 block results.
    ///
    /// Takes ownership of the L0 results so that each block's prediction matrix
    /// is freed immediately after its columns are copied into the combined
    /// feature matrix, avoiding ~9 GB of dead resident memory during L1/LOCO.
    pub fn generate_loco_predictions_from_level0(
        &self,
        level0_results: Vec<Level0BlockResult>,
        level0_phenotype: &Array1<f64>,
        trait_type: TraitType,
        original_binary_traits: Option<&Array1<f64>>,
        null_model_offsets: Option<&Array1<f64>>,
        fold_metadata: Option<&PhenotypeFoldMetadata>,
        diag: &Level1DiagContext,
    ) -> Result<LocoResult, WgrError> {
        info!(
            "Starting WGR LOCO generation from Level 0 predictors (pheno={}, strategy={})",
            diag.pheno_id, diag.gram_strategy_label
        );
        debug!(
            "Level 0 blocks: {}, trait type: {:?}",
            level0_results.len(),
            trait_type
        );

        if level0_results.is_empty() {
            return Err(WgrError::InvalidInput(
                "No Level 0 results provided".to_string(),
            ));
        }
        if level0_phenotype.is_empty() {
            return Err(WgrError::InvalidInput("Empty phenotype vector".to_string()));
        }

        if trait_type == TraitType::Binary {
            match original_binary_traits {
                Some(bt) if bt.len() != level0_phenotype.len() => {
                    return Err(WgrError::InvalidInput(format!(
                        "Sample size mismatch: level0_phenotype={}, original_binary_traits={}",
                        level0_phenotype.len(),
                        bt.len()
                    )));
                }
                None => {
                    return Err(WgrError::InvalidInput(
                        "Binary trait specified but original_binary_traits not provided"
                            .to_string(),
                    ));
                }
                _ => {}
            }
        }

        let n_union = level0_phenotype.len();

        let valid_indices: Vec<usize> = level0_phenotype
            .iter()
            .enumerate()
            .filter(|(_, &v)| v.is_finite())
            .map(|(i, _)| i)
            .collect();

        let (extraction_order, cv_sizes_override): (Vec<usize>, Option<Vec<usize>>) =
            match fold_metadata {
                Some(fm) => {
                    let order: Vec<usize> = fm.valid_per_fold.iter().flatten().copied().collect();
                    (order, Some(fm.valid_cv_sizes.clone()))
                }
                None => (valid_indices.clone(), None),
            };

        let combine_start = std::time::Instant::now();
        let (filtered_features, block_summaries) =
            self.combine_and_filter_level0(level0_results, &extraction_order)?;
        let combine_ms = combine_start.elapsed().as_millis();
        info!(
            "  L1 combine+filter: {} -> {} samples, {} features in {:.1}s",
            n_union,
            filtered_features.nrows(),
            filtered_features.ncols(),
            combine_ms as f64 / 1000.0
        );

        self.generate_loco_predictions_from_features(
            &filtered_features,
            &block_summaries,
            level0_phenotype,
            trait_type,
            original_binary_traits,
            null_model_offsets,
            &extraction_order,
            cv_sizes_override.as_deref(),
            diag,
        )
    }

    /// Level 1 + LOCO from an already-combined extraction-order feature matrix.
    ///
    /// Both the in-memory combine path and the low-mem writer call this so the
    /// ridge, tau, and LOCO math stay in one place.
    pub fn generate_loco_predictions_from_features(
        &self,
        filtered_features: &Array2<f64>,
        block_summaries: &[Level0BlockSummary],
        level0_phenotype: &Array1<f64>,
        trait_type: TraitType,
        original_binary_traits: Option<&Array1<f64>>,
        null_model_offsets: Option<&Array1<f64>>,
        extraction_order: &[usize],
        cv_sizes_override: Option<&[usize]>,
        diag: &Level1DiagContext,
    ) -> Result<LocoResult, WgrError> {
        let total_start = std::time::Instant::now();
        let n_union = level0_phenotype.len();
        let level1_phenotype_full: &Array1<f64> = match trait_type {
            TraitType::Binary => original_binary_traits.ok_or_else(|| {
                WgrError::InvalidInput(
                    "Binary trait specified but original_binary_traits not provided".to_string(),
                )
            })?,
            TraitType::Quantitative => level0_phenotype,
        };

        let filtered_phenotype = level1_phenotype_full.select(Axis(0), extraction_order);
        let filtered_offsets = null_model_offsets.map(|o| o.select(Axis(0), extraction_order));

        let level1_start = std::time::Instant::now();
        let n_blocks = block_summaries.len();
        let n_extracted = extraction_order.len();
        let missingness_rate = if n_union > 0 {
            (n_union - n_extracted) as f64 / n_union as f64
        } else {
            0.0
        };
        let local_diag = Level1DiagContext {
            pheno_id: diag.pheno_id.clone(),
            gram_strategy_label: diag.gram_strategy_label.clone(),
            n_blocks,
            missingness_rate,
        };
        let level1_result = self.process_level1_ridge_from_level0(
            filtered_features,
            &filtered_phenotype,
            trait_type,
            filtered_offsets.as_ref(),
            cv_sizes_override,
            &local_diag,
        )?;
        let level1_time_ms = level1_start.elapsed().as_millis() as f64;

        let loco_start = std::time::Instant::now();
        let block_ranges = crate::level1::build_block_column_ranges(block_summaries);
        let target_chromosomes: Vec<String> =
            if let Some(ref config_chrs) = self.config.target_chromosomes {
                config_chrs.clone()
            } else {
                let mut chrs: Vec<String> = block_summaries
                    .iter()
                    .map(|s| s.chromosome.clone())
                    .collect::<std::collections::HashSet<_>>()
                    .into_iter()
                    .collect();
                chrs.sort();
                chrs
            };
        let intercept_offset = match trait_type {
            TraitType::Quantitative => 1usize,
            TraitType::Binary => 0,
        };
        let fold_coefficients = &level1_result.fold_coefficients[0];
        let loco_valid = crate::level1::compute_loco_by_subtraction(
            filtered_features,
            fold_coefficients,
            &level1_result.cv_fold_sizes,
            &block_ranges,
            &target_chromosomes,
            intercept_offset,
        )?;
        let loco_predictions: HashMap<String, Array1<f64>> = loco_valid
            .into_iter()
            .map(|(chr, pred)| {
                let mut full_pred = Array1::from_elem(n_union, f64::NAN);
                for (compact_idx, &union_idx) in extraction_order.iter().enumerate() {
                    full_pred[union_idx] = pred[compact_idx];
                }
                (chr, full_pred)
            })
            .collect();
        let loco_time_ms = loco_start.elapsed().as_millis() as f64;

        let total_time_ms = total_start.elapsed().as_millis() as f64;

        let total_features_used: usize = block_summaries.iter().map(|s| s.n_features).sum();
        let metadata = LocoMetadata {
            n_samples: level0_phenotype.len(),
            n_chromosomes: loco_predictions.len(),
            trait_type,
            validation_level: ValidationLevel::Basic,
            total_time_ms,
            level0_time_ms: 0.0,
            level1_time_ms,
            loco_time_ms,
            n_blocks_processed: block_summaries.len(),
            n_level0_features: total_features_used,
            n_level0_features_kept: level1_result.n_features_used,
            total_snps: block_summaries.iter().map(|s| s.n_snps).sum(),
        };

        info!("Level 1 + LOCO complete: tau={:.6}, {} features, {} chromosomes, Level1 {:.1}s, LOCO {:.1}s",
          level1_result.selected_tau, level1_result.n_features_used,
          loco_predictions.len(), level1_time_ms / 1000.0, loco_time_ms / 1000.0);

        let level0_block_durations_ms: Vec<u128> = block_summaries
            .iter()
            .map(|s| s.block_duration_ms)
            .collect();
        let phenotype_level0_time_ms: u128 = block_summaries
            .iter()
            .map(|s| s.phenotype_level0_time_ms)
            .sum();
        let gram_matrix_time_ms: u128 = block_summaries.iter().map(|s| s.gram_matrix_time_ms).sum();
        let preprocess_time_ms: u128 = block_summaries.iter().map(|s| s.preprocess_time_ms).sum();
        let shared_preprocess_time_ms: u128 = block_summaries
            .iter()
            .map(|s| s.shared_preprocess_time_ms)
            .sum();
        let shared_gram_time_ms: u128 = block_summaries.iter().map(|s| s.shared_gram_time_ms).sum();

        Ok(LocoResult {
            loco_predictions,
            level0_block_durations_ms,
            phenotype_level0_time_ms,
            gram_matrix_time_ms,
            preprocess_time_ms,
            shared_preprocess_time_ms,
            shared_gram_time_ms,
            level1_result,
            metadata,
            valid_per_fold: Vec::new(),
            missing_per_fold: Vec::new(),
        })
    }

    /// Level 1 + LOCO for multiple phenotypes, processed in parallel via rayon.
    ///
    /// Each phenotype is processed independently with its own Level 0 features,
    /// valid-sample set, and L1 cross-validation. BLAS threads per phenotype are
    /// reduced to avoid oversubscription when multiple phenotypes run concurrently.
    /// Individual phenotype failures are logged and skipped; the call only returns
    /// `Err` if all phenotypes fail.
    pub fn generate_loco_predictions_multi_phenotype(
        &self,
        mut per_phenotype_level0: HashMap<String, Vec<Level0BlockResult>>,
        entries: Vec<PhenotypeBatchEntry>,
        gram_strategy_label: &str,
    ) -> Result<HashMap<String, LocoResult>, WgrError> {
        if entries.is_empty() {
            return Err(WgrError::InvalidInput(
                "No phenotype batch entries provided".to_string(),
            ));
        }

        let work_items: Vec<(PhenotypeBatchEntry, Vec<Level0BlockResult>)> = entries
            .into_iter()
            .filter_map(
                |entry| match per_phenotype_level0.remove(&entry.phenotype_id) {
                    Some(l0) => Some((entry, l0)),
                    None => {
                        warn!(
                            "Phenotype '{}': no Level 0 results -- skipping",
                            entry.phenotype_id
                        );
                        None
                    }
                },
            )
            .collect();

        if work_items.is_empty() {
            return Err(WgrError::InvalidInput(
                "No phenotypes matched Level 0 results".to_string(),
            ));
        }

        let total_threads = rayon::current_num_threads();
        info!("L1+LOCO: processing {} phenotypes in parallel ({} rayon threads, BLAS=1 per call, parallelism via rayon folds)",
          work_items.len(), total_threads);

        use rayon::prelude::*;
        let strategy_label_owned = gram_strategy_label.to_string();
        let collected: Vec<(String, Result<LocoResult, WgrError>)> = work_items
            .into_par_iter()
            .map(|(entry, level0_results)| {
                let pheno_id = entry.phenotype_id.clone();

                let n_union = entry.level0_phenotype.len();
                let n_valid = entry
                    .level0_phenotype
                    .iter()
                    .filter(|&&v| v.is_finite())
                    .count();
                let n_missing = n_union.saturating_sub(n_valid);
                info!(
                    "   {}: strategy={} {} Level 0 blocks -> Level 1 + LOCO (n_union={}, \
                 n_valid={}, n_missing={})",
                    pheno_id,
                    strategy_label_owned,
                    level0_results.len(),
                    n_union,
                    n_valid,
                    n_missing,
                );

                let original_binary_traits = match entry.trait_type {
                    TraitType::Binary => Some(&entry.level1_phenotype),
                    TraitType::Quantitative => None,
                };

                let diag = Level1DiagContext {
                    pheno_id: pheno_id.clone(),
                    gram_strategy_label: strategy_label_owned.clone(),
                    n_blocks: 0,
                    missingness_rate: f64::NAN,
                };

                let result = self.generate_loco_predictions_from_level0(
                    level0_results,
                    &entry.level0_phenotype,
                    entry.trait_type,
                    original_binary_traits,
                    entry.null_model_offsets.as_ref(),
                    entry.fold_metadata.as_ref(),
                    &diag,
                );
                (pheno_id, result)
            })
            .collect();

        let mut results: HashMap<String, LocoResult> = HashMap::new();
        let mut failures: Vec<String> = Vec::new();
        for (pheno_id, result) in collected {
            match result {
                Ok(loco_result) => {
                    info!("   LOCO predictions generated for phenotype: {}", pheno_id);
                    results.insert(pheno_id, loco_result);
                }
                Err(e) => {
                    warn!("Phenotype '{}' failed L1+LOCO: {} -- skipping", pheno_id, e);
                    failures.push(format!("{pheno_id}: {e}"));
                }
            }
        }

        if results.is_empty() {
            return Err(WgrError::InvalidInput(format!(
                "All phenotypes failed L1+LOCO -- no results produced. {}",
                failures.join("; ")
            )));
        }

        Ok(results)
    }

    /// Emit a single structured `WGR_L1_ENTRY` debug line describing the
    /// per-phenotype context flowing into L1 CV: sample/feature/block counts,
    /// fold sizes, prevalence (BT), and the null-model-offset distribution.
    ///
    /// This runs once per phenotype and only when debug logging is enabled.
    /// Percentile computation uses `select_nth_unstable` on a single clone of
    /// the offsets array (one ~N*8B alloc, freed at end of call).
    fn log_l1_entry_diagnostics(
        level0_features: &Array2<f64>,
        level1_phenotype: &Array1<f64>,
        trait_type: TraitType,
        null_model_offsets: Option<&Array1<f64>>,
        cv_sizes_override: Option<&[usize]>,
        diag: &Level1DiagContext,
    ) {
        let n_samples = level0_features.nrows();
        let n_features = level0_features.ncols();

        let prevalence = match trait_type {
            TraitType::Binary => {
                if n_samples == 0 {
                    f64::NAN
                } else {
                    let n_cases = level1_phenotype.iter().filter(|&&v| v == 1.0).count();
                    n_cases as f64 / n_samples as f64
                }
            }
            TraitType::Quantitative => f64::NAN,
        };

        let cv_sizes_dbg: Vec<usize> = cv_sizes_override.map(|s| s.to_vec()).unwrap_or_default();
        let n_folds = cv_sizes_dbg.len();

        let (offset_mean, offset_std, offset_min, offset_max, p01, p50, p99) =
            match (trait_type, null_model_offsets) {
                (TraitType::Binary, Some(off)) if !off.is_empty() => {
                    let n = off.len() as f64;
                    let mean = off.iter().copied().sum::<f64>() / n;
                    let var = off
                        .iter()
                        .map(|&v| {
                            let d = v - mean;
                            d * d
                        })
                        .sum::<f64>()
                        / n;
                    let std = var.sqrt();
                    let mut min = f64::INFINITY;
                    let mut max = f64::NEG_INFINITY;
                    for &v in off.iter() {
                        if v < min {
                            min = v;
                        }
                        if v > max {
                            max = v;
                        }
                    }
                    let mut sorted: Vec<f64> = off.iter().copied().collect();
                    let n_clip = sorted.len();
                    let p01_idx = ((n_clip as f64 * 0.01) as usize).min(n_clip - 1);
                    let p50_idx = ((n_clip as f64 * 0.50) as usize).min(n_clip - 1);
                    let p99_idx = ((n_clip as f64 * 0.99) as usize).min(n_clip - 1);
                    sorted.select_nth_unstable_by(p01_idx, |a, b| {
                        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    let p01_v = sorted[p01_idx];
                    sorted.select_nth_unstable_by(p50_idx, |a, b| {
                        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    let p50_v = sorted[p50_idx];
                    sorted.select_nth_unstable_by(p99_idx, |a, b| {
                        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    let p99_v = sorted[p99_idx];
                    (mean, std, min, max, p01_v, p50_v, p99_v)
                }
                _ => (
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                ),
            };

        debug!(
            "WGR_L1_ENTRY pheno={} strategy={} trait={:?} n_samples={} n_features={} \
         n_blocks={} n_folds={} cv_sizes={:?} prevalence={:.6} missingness={:.6} \
         offset_mean={:.4} offset_std={:.4} offset_min={:.4} offset_max={:.4} \
         offset_p01={:.4} offset_p50={:.4} offset_p99={:.4}",
            diag.pheno_id,
            diag.gram_strategy_label,
            trait_type,
            n_samples,
            n_features,
            diag.n_blocks,
            n_folds,
            cv_sizes_dbg,
            prevalence,
            diag.missingness_rate,
            offset_mean,
            offset_std,
            offset_min,
            offset_max,
            p01,
            p50,
            p99,
        );
    }

    /// Process Level 1 ridge regression on pre-filtered Level 0 features.
    /// All inputs must already be filtered to valid samples by the caller.
    fn process_level1_ridge_from_level0(
        &self,
        level0_features: &Array2<f64>,
        level1_phenotype: &Array1<f64>,
        trait_type: TraitType,
        null_model_offsets: Option<&Array1<f64>>,
        cv_sizes_override: Option<&[usize]>,
        diag: &Level1DiagContext,
    ) -> Result<Level1Result, WgrError> {
        let level1_start = std::time::Instant::now();
        debug!(
            "Level 1 ridge: pheno={} {} samples x {} features",
            diag.pheno_id,
            level0_features.nrows(),
            level0_features.ncols()
        );

        if log::log_enabled!(log::Level::Debug) {
            Self::log_l1_entry_diagnostics(
                level0_features,
                level1_phenotype,
                trait_type,
                null_model_offsets,
                cv_sizes_override,
                diag,
            );
        }

        let n_kept = level0_features.ncols();
        let tau_grid = crate::level1::generate_tau_grid(n_kept, trait_type);
        let cv_start = std::time::Instant::now();
        let selection = self.select_tau_cv(
            level0_features,
            level1_phenotype,
            &tau_grid,
            trait_type,
            null_model_offsets,
            cv_sizes_override,
            &diag.pheno_id,
        )?;
        let cv_time = cv_start.elapsed().as_secs_f64();
        debug!(
            "L1 CV: pheno={} tau={:.6}, {} folds, {:.1}s",
            diag.pheno_id,
            selection.best_tau,
            selection.fold_coefficients.nrows(),
            cv_time
        );

        let level1_total_time = level1_start.elapsed().as_secs_f64();

        Ok(Level1Result {
            selected_tau: selection.best_tau,
            cv_scores: selection.cv_scores,
            fold_coefficients: vec![selection.fold_coefficients],
            cv_fold_sizes: selection.cv_sizes,
            n_features_used: n_kept,
            metadata: Level1Metadata {
                n_samples: 0, // Will be filled during LOCO prediction
                n_level0_features: n_kept,
                cv_folds: 5,
                trait_type,
            },
            cv_time_seconds: cv_time,
            level1_total_time_seconds: level1_total_time,
            convergence: selection.convergence,
        })
    }

    /// Combine Level 0 block predictions into a contiguous, row-filtered
    /// feature matrix and return lightweight per-block summaries.
    ///
    /// `extraction_order` specifies which union-space rows to keep and in what
    /// order (fold-contiguous for CV).  Each block's small prediction matrix
    /// (~9 MB, fits in L3 cache) is gathered via `select` and written into the
    /// output column slice, so only one feature matrix is ever allocated.
    pub(crate) fn combine_and_filter_level0(
        &self,
        level0_results: Vec<Level0BlockResult>,
        extraction_order: &[usize],
    ) -> Result<(Array2<f64>, Vec<Level0BlockSummary>), WgrError> {
        if level0_results.is_empty() {
            return Err(WgrError::InvalidInput(
                "No Level 0 results to combine".to_string(),
            ));
        }

        let lightweight_results = level0_results
            .iter()
            .all(|r| r.predictions.values.is_empty());
        if lightweight_results {
            return Err(WgrError::InvalidInput(
            "Level 0 results contain empty prediction matrices (lightweight cache mode). Need full predictions for LOCO generation.".to_string()
        ));
        }

        let n_output_rows = extraction_order.len();
        let total_features: usize = level0_results
            .iter()
            .map(|r| r.predictions.values.ncols())
            .sum();

        if total_features == 0 {
            return Err(WgrError::InvalidInput(
                "Total features is zero - cannot combine empty feature matrices".to_string(),
            ));
        }

        let n_blocks = level0_results.len();
        let mut combined = Array2::zeros((n_output_rows, total_features));
        let mut summaries = Vec::with_capacity(n_blocks);
        let mut col_offset = 0;
        let n_union = level0_results[0].predictions.n_union;
        let mut extraction_lookup = vec![usize::MAX; n_union];
        for (output_idx, &union_idx) in extraction_order.iter().enumerate() {
            if union_idx >= n_union {
                return Err(WgrError::InvalidInput(format!(
                    "Extraction index {} out of bounds for union sample size {}",
                    union_idx, n_union
                )));
            }
            extraction_lookup[union_idx] = output_idx;
        }

        for (block_idx, result) in level0_results.into_iter().enumerate() {
            let n_block_features = result.predictions.values.ncols();
            let summary = Level0BlockSummary::from(&result);

            if n_block_features > 0 {
                if let Some(ref ri) = result.predictions.row_indices {
                    if result.predictions.values.nrows() != ri.len() {
                        return Err(WgrError::InvalidInput(format!(
                            "Prediction row/values mismatch in block {}: rows={}, row_indices={}",
                            block_idx,
                            result.predictions.values.nrows(),
                            ri.len()
                        )));
                    }
                }
                if result.predictions.n_union != n_union {
                    return Err(WgrError::InvalidInput(format!(
                        "Inconsistent union sample size across Level 0 blocks: {} vs {}",
                        result.predictions.n_union, n_union
                    )));
                }

                let block_col_end = col_offset + n_block_features;
                for (compact_row, union_idx) in result.predictions.row_mapping() {
                    if union_idx >= n_union {
                        return Err(WgrError::InvalidInput(format!(
                            "Prediction row index {} out of bounds for union sample size {}",
                            union_idx, n_union
                        )));
                    }
                    let output_row = extraction_lookup[union_idx];
                    if output_row == usize::MAX {
                        continue;
                    }
                    combined
                        .slice_mut(s![output_row, col_offset..block_col_end])
                        .assign(&result.predictions.values.row(compact_row));
                }
                col_offset += n_block_features;
            }
            summaries.push(summary);

            if (block_idx + 1) % 100 == 0 || block_idx + 1 == n_blocks {
                debug!(
                    "   Processed {}/{} blocks ({}% complete)",
                    block_idx + 1,
                    n_blocks,
                    (block_idx + 1) * 100 / n_blocks
                );
            }
        }

        debug!(
            "Feature combination completed: {} blocks -> {} x {} matrix",
            n_blocks, n_output_rows, total_features
        );

        Ok((combined, summaries))
    }
}
