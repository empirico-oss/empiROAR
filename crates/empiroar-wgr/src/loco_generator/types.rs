//! LOCO prediction types, fold assignment, and per-phenotype fold metadata.
//!
//! Value types and the fold-metadata constructors that only those types need.
//! Numeric ridge, projection, and gram generation stay in the parent module.

use crate::entities::WgrError;
use ndarray::{Array1, Array2};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TraitType {
    Quantitative,
    Binary,
}

impl TraitType {
    /// The lowercase label the serde form and the offsets `trait_type` column share.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            TraitType::Quantitative => "quantitative",
            TraitType::Binary => "binary",
        }
    }
}

#[derive(Debug, Clone)]
pub enum ValidationLevel {
    None,
    Basic,
    Full,
    Lenient,
    Strict,
}

#[derive(Debug, Clone)]
pub struct Level0Block {
    pub chromosome: String,
    pub block_index: usize,
    pub start_snp: usize,
    pub end_snp: usize,
    pub n_snps: usize,
}

#[derive(Debug, Clone)]
pub struct Level0BlockResult {
    pub block_info: Level0Block,
    pub predictions: CompactPredictionBlock,
    pub block_duration_ms: u128,
    pub phenotype_level0_time_ms: u128,
    pub gram_matrix_time_ms: u128,
    pub preprocess_time_ms: u128,
    pub shared_preprocess_time_ms: u128,
    pub shared_gram_time_ms: u128,
}

#[derive(Debug, Clone)]
pub struct CompactPredictionBlock {
    /// Union-space sample indices for each row in `values`.
    /// `None` when the block is dense (rows == 0..n_union), avoiding
    /// an identity Vec allocation for zero-missingness phenotypes.
    pub row_indices: Option<Vec<u32>>,
    /// Compact prediction matrix (n_rows x n_lambdas).
    pub values: Array2<f64>,
    /// Number of samples in union space.
    pub n_union: usize,
}

impl CompactPredictionBlock {
    /// Iterate (compact_row, union_sample_index) pairs.
    #[inline]
    pub fn row_mapping(&self) -> CompactRowIter<'_> {
        CompactRowIter {
            inner: self.row_indices.as_deref(),
            pos: 0,
            len: self.values.nrows(),
        }
    }

    /// Number of stored prediction rows.
    #[inline]
    pub fn n_rows(&self) -> usize {
        self.values.nrows()
    }

    /// True when row_indices is the identity `[0..n_union)`.
    #[inline]
    pub fn is_dense(&self) -> bool {
        self.row_indices.is_none()
    }

    /// Build from components; collapses identity row_indices to None.
    pub fn new(row_indices: Vec<u32>, values: Array2<f64>, n_union: usize) -> Self {
        let n_rows = values.nrows();
        let is_identity = row_indices.len() == n_union
            && n_rows == n_union
            && row_indices
                .iter()
                .enumerate()
                .all(|(i, &v)| v as usize == i);
        Self {
            row_indices: if is_identity { None } else { Some(row_indices) },
            values,
            n_union,
        }
    }
}

pub struct CompactRowIter<'a> {
    inner: Option<&'a [u32]>,
    pos: usize,
    len: usize,
}

impl Iterator for CompactRowIter<'_> {
    type Item = (usize, usize);
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.len {
            return None;
        }
        let compact_row = self.pos;
        let union_idx = match self.inner {
            Some(indices) => indices[compact_row] as usize,
            None => compact_row,
        };
        self.pos += 1;
        Some((compact_row, union_idx))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.len - self.pos;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for CompactRowIter<'_> {}

/// Lightweight per-block metadata retained after L0 prediction matrices are
/// consumed by `combine_and_filter_level0`. Carries only what L1/LOCO and
/// result reporting need, allowing the ~18 MB per-block prediction matrix to
/// be dropped immediately after feature combination.
#[derive(Debug, Clone)]
pub struct Level0BlockSummary {
    pub chromosome: String,
    pub n_features: usize,
    pub n_snps: usize,
    pub block_duration_ms: u128,
    pub phenotype_level0_time_ms: u128,
    pub gram_matrix_time_ms: u128,
    pub preprocess_time_ms: u128,
    pub shared_preprocess_time_ms: u128,
    pub shared_gram_time_ms: u128,
}

impl From<&Level0BlockResult> for Level0BlockSummary {
    fn from(r: &Level0BlockResult) -> Self {
        Self {
            chromosome: r.block_info.chromosome.clone(),
            n_features: r.predictions.values.ncols(),
            n_snps: r.block_info.n_snps,
            block_duration_ms: r.block_duration_ms,
            phenotype_level0_time_ms: r.phenotype_level0_time_ms,
            gram_matrix_time_ms: r.gram_matrix_time_ms,
            preprocess_time_ms: r.preprocess_time_ms,
            shared_preprocess_time_ms: r.shared_preprocess_time_ms,
            shared_gram_time_ms: r.shared_gram_time_ms,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Level1Result {
    pub selected_tau: f64,
    pub cv_scores: Vec<f64>,
    pub fold_coefficients: Vec<Array2<f64>>,
    pub cv_fold_sizes: Vec<usize>,
    pub n_features_used: usize,
    pub metadata: Level1Metadata,
    pub cv_time_seconds: f64,
    pub level1_total_time_seconds: f64,
    /// BT IRLS convergence diagnostics from `select_tau_cv_bt`. Default for QT.
    pub convergence: crate::level1::BtConvergence,
}

#[derive(Debug, Clone)]
pub struct Level1Metadata {
    pub n_samples: usize,
    pub n_level0_features: usize,
    pub cv_folds: usize,
    pub trait_type: TraitType,
}

#[derive(Debug, Clone)]
pub struct LocoResult {
    pub loco_predictions: HashMap<String, Array1<f64>>, // chromosome -> predictions
    pub level0_block_durations_ms: Vec<u128>,
    /// Aggregate per-phenotype Level 0 time across blocks (ms)
    pub phenotype_level0_time_ms: u128,
    /// Aggregate gram matrix time across blocks (ms, excludes preprocessing and solve)
    pub gram_matrix_time_ms: u128,
    /// Aggregate genotype preprocessing time across blocks (ms, covariate residualization + scaling)
    pub preprocess_time_ms: u128,
    /// Aggregate shared preprocessing time across blocks (ms)
    pub shared_preprocess_time_ms: u128,
    /// Aggregate shared gram matrix DSYRK time across blocks (ms)
    pub shared_gram_time_ms: u128,
    pub level1_result: Level1Result,
    pub metadata: LocoMetadata,
    /// Number of valid (non-missing) samples per CV fold (empty if not available)
    pub valid_per_fold: Vec<usize>,
    /// Number of missing samples per CV fold (empty if not available)
    pub missing_per_fold: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct LocoMetadata {
    pub n_samples: usize,
    pub n_chromosomes: usize,
    pub trait_type: TraitType,
    pub validation_level: ValidationLevel,
    pub total_time_ms: f64,
    pub level0_time_ms: f64,
    pub level1_time_ms: f64,
    pub loco_time_ms: f64,
    pub n_blocks_processed: usize,
    pub n_level0_features: usize,
    pub n_level0_features_kept: usize,
    pub total_snps: usize,
}

#[derive(Debug, Clone)]
pub struct LocoConfig {
    pub block_size: usize,
    pub n_ridge_l0: usize,
    pub n_ridge_l1: usize,
    pub cv_folds: usize,
    pub alpha_level0: f64,
    pub target_chromosomes: Option<Vec<String>>,
}

impl Default for LocoConfig {
    fn default() -> Self {
        LocoConfig {
            block_size: 1000,
            n_ridge_l0: 5,
            n_ridge_l1: 5,
            cv_folds: 5,
            alpha_level0: 0.01,
            target_chromosomes: None,
        }
    }
}

/// Diagnostic context passed through the L1 / LOCO pipeline for structured
/// debug logging only. Carries no behavior; values are emitted as part of
/// `WGR_L1_ENTRY`, `WGR_L1_BT_CV_TAU`, and related debug log lines so that
/// flat-CV-surface flips are greppable from a single run.
///
/// Fields are owned here to avoid lifetime gymnastics on the call sites
/// (multi-phenotype dispatcher clones strings once per phenotype, negligible).
#[derive(Debug, Clone)]
pub struct Level1DiagContext {
    pub pheno_id: String,
    pub gram_strategy_label: String,
    pub n_blocks: usize,
    pub missingness_rate: f64,
}

impl Level1DiagContext {
    pub fn unknown() -> Self {
        Self {
            pheno_id: "unknown".to_string(),
            gram_strategy_label: "unknown".to_string(),
            n_blocks: 0,
            missingness_rate: f64::NAN,
        }
    }
}

/// Precomputed valid-sample information for a single phenotype.
/// Computed once per phenotype and reused across all blocks, avoiding
/// redundant per-block recomputation of valid_indices and compact-index
/// lookup tables.
#[derive(Clone)]
pub struct PhenotypeValidSamples {
    /// Indices of finite (non-NaN) samples in the union sample space.
    pub valid_indices: Vec<usize>,
    /// Number of valid samples.
    pub n_valid: usize,
    /// Roaring bitmap of valid sample indices for O(1) membership tests
    /// and efficient set operations (intersection, difference).
    pub valid_bitmap: croaring::Bitmap,
    /// Dense lookup: `union_to_compact[i]` gives the compact-space index for
    /// union-space sample i (only meaningful when sample i is valid).
    pub union_to_compact: Vec<usize>,
}

impl std::fmt::Debug for PhenotypeValidSamples {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhenotypeValidSamples")
            .field("n_valid", &self.n_valid)
            .field("valid_bitmap_cardinality", &self.valid_bitmap.cardinality())
            .finish()
    }
}

impl PhenotypeValidSamples {
    /// Build from a phenotype vector, treating non-finite values as missing.
    pub fn from_phenotype(phenotype: &Array1<f64>) -> Self {
        let n_union = phenotype.len();
        let valid_indices: Vec<usize> = phenotype
            .iter()
            .enumerate()
            .filter(|(_, &v)| v.is_finite())
            .map(|(i, _)| i)
            .collect();
        let n_valid = valid_indices.len();

        let mut valid_bitmap = croaring::Bitmap::new();
        for &idx in &valid_indices {
            valid_bitmap.add(idx as u32);
        }

        let mut union_to_compact = vec![0usize; n_union];
        for (compact_idx, &union_idx) in valid_indices.iter().enumerate() {
            union_to_compact[union_idx] = compact_idx;
        }

        Self {
            valid_indices,
            n_valid,
            valid_bitmap,
            union_to_compact,
        }
    }
}

/// Pre-computed CV fold assignment. Deterministic on (n_samples, k_folds).
/// Computed once globally and shared across all blocks to eliminate redundant
/// per-block recomputation.
pub struct SharedCVFoldAssignment {
    /// Number of samples per fold.
    pub cv_sizes: Vec<usize>,
    /// Cumulative fold start indices.
    pub fold_starts: Vec<usize>,
    /// Dense per-sample fold lookup: `sample_fold[union_idx]` = fold index.
    pub sample_fold: Vec<u16>,
    /// Number of folds.
    pub n_folds: usize,
    /// Total number of samples.
    pub n_samples: usize,
}

impl SharedCVFoldAssignment {
    /// Build fold assignment from explicit per-fold sizes.
    pub fn from_cv_sizes(cv_sizes: Vec<usize>) -> Self {
        let n_folds = cv_sizes.len();
        let n_samples: usize = cv_sizes.iter().sum();

        let mut fold_starts = Vec::with_capacity(n_folds);
        let mut cum = 0usize;
        for &sz in &cv_sizes {
            fold_starts.push(cum);
            cum += sz;
        }

        let mut sample_fold = vec![0u16; n_samples];
        for fold in 0..n_folds {
            let start = fold_starts[fold];
            let end = start + cv_sizes[fold];
            for slot in &mut sample_fold[start..end] {
                *slot = fold as u16;
            }
        }

        Self {
            cv_sizes,
            fold_starts,
            sample_fold,
            n_folds,
            n_samples,
        }
    }

    /// Build fold assignment for the given sample count and fold count.
    pub fn new(n_samples: usize, k_folds: usize) -> Result<Self, WgrError> {
        let k_folds = k_folds.min(n_samples);
        let cv_sizes = super::fold_assignment::regenie_set_folds_static(
            n_samples,
            k_folds,
            None,
            None,
            ValidationLevel::Lenient,
        )?;
        Ok(Self::from_cv_sizes(cv_sizes))
    }
}

/// How a fold gram is formed from the live genotype block.
///
/// `Select` copies the named rows, then calls `symmetric_gram`. `Tiled` is
/// the low-mem schedule. A contiguous fold slice uses `symmetric_gram` on
/// that slice. A non-contiguous index set gathers into one reused row tile.
/// The tile is not the shared-gram walk. `all_direct` uses `row_panel_dsyrk`.
/// The correction path sums fold grams from `compute_gram_matrices_parallel`
/// (`whole_block_shared_gram`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoldGram {
    Select,
    Tiled { tile_rows: usize },
}

/// Pre-computed per-phenotype fold metadata. Deterministic on
/// (valid_samples, fold_assignment). Computed once per phenotype
/// and reused across all blocks.
#[derive(Clone)]
pub struct PhenotypeFoldMetadata {
    /// Missing sample indices in union space.
    pub missing_indices: Vec<usize>,
    /// Number of missing samples.
    pub n_missing: usize,
    /// Missing samples partitioned by fold.
    pub missing_per_fold: Vec<Vec<usize>>,
    /// Valid samples partitioned by fold.
    pub valid_per_fold: Vec<Vec<usize>>,
    /// Number of valid samples per fold.
    pub valid_cv_sizes: Vec<usize>,
    /// When true, SharedCorrected computes per-phenotype fold grams directly
    /// from `valid_per_fold` instead of correcting shared union-level fold grams.
    /// Set by `from_balanced_folds` and `from_loaded_fold_data`.
    pub direct_fold_grams: bool,
    /// Dense per-sample fold lookup (N_union length): `sample_to_fold[union_idx]`
    /// gives the fold index for valid samples, `u16::MAX` for missing/unassigned.
    /// Always consistent with `valid_per_fold` -- the single source of truth for
    /// fold membership used by both gram and RHS accumulation.
    pub sample_to_fold: Vec<u16>,
}

/// Per-phenotype data for Level 1 + LOCO processing.
/// The caller (runner) assembles one entry per phenotype with all
/// data needed for independent L1 cross-validation and LOCO prediction.
pub struct PhenotypeBatchEntry {
    pub phenotype_id: String,
    pub trait_type: TraitType,
    /// Preprocessed phenotype vector used for valid-sample detection
    /// (finite values) and as the QT Level 1 target.
    pub level0_phenotype: Array1<f64>,
    /// Level 1 CV target: identical to `level0_phenotype` for QT,
    /// original 0/1 values for BT.
    pub level1_phenotype: Array1<f64>,
    /// Null-model offsets (required for BT, None for QT).
    pub null_model_offsets: Option<Array1<f64>>,
    /// Optional loaded fold metadata; when present, fold sizes and
    /// extraction order are derived from it instead of computed.
    pub fold_metadata: Option<PhenotypeFoldMetadata>,
}

impl PhenotypeFoldMetadata {
    /// Build fold metadata from precomputed valid samples and a shared
    /// union-level fold assignment. Fold grams are derived by correcting
    /// shared union-level fold grams (the default SharedCorrected path).
    pub fn new(
        valid_samples: &PhenotypeValidSamples,
        fold_assignment: &SharedCVFoldAssignment,
    ) -> Self {
        let n_folds = fold_assignment.n_folds;
        let n_union = fold_assignment.n_samples;

        let all_bitmap = croaring::Bitmap::from_range(0..n_union as u32);
        let missing_bitmap = all_bitmap.andnot(&valid_samples.valid_bitmap);
        let missing_indices: Vec<usize> = missing_bitmap.iter().map(|x| x as usize).collect();
        let n_missing = missing_indices.len();

        let mut missing_per_fold: Vec<Vec<usize>> = vec![Vec::new(); n_folds];
        for &mi in &missing_indices {
            missing_per_fold[fold_assignment.sample_fold[mi] as usize].push(mi);
        }

        let mut valid_per_fold: Vec<Vec<usize>> = vec![Vec::new(); n_folds];
        let mut valid_cv_sizes = vec![0usize; n_folds];
        for &union_idx in &valid_samples.valid_indices {
            let fold = fold_assignment.sample_fold[union_idx] as usize;
            valid_cv_sizes[fold] += 1;
            valid_per_fold[fold].push(union_idx);
        }

        let sample_to_fold = fold_assignment.sample_fold.clone();

        Self {
            missing_indices,
            n_missing,
            missing_per_fold,
            valid_per_fold,
            valid_cv_sizes,
            direct_fold_grams: false,
            sample_to_fold,
        }
    }

    /// Build per-phenotype fold metadata using balanced folds on valid samples
    /// only (same consecutive fold-size assignment for `n_valid`, `n_folds`). This matches what
    /// Independent actually computes, and sets `direct_fold_grams = true` so
    /// SharedCorrected computes fold grams directly instead of correcting
    /// shared union-level fold grams.
    pub fn from_balanced_folds(
        valid_samples: &PhenotypeValidSamples,
        n_union: usize,
        n_folds: usize,
    ) -> Result<Self, WgrError> {
        let n_valid = valid_samples.n_valid;
        let k_folds = n_folds.min(n_valid);
        let cv_sizes = super::fold_assignment::regenie_set_folds_static(
            n_valid,
            k_folds,
            None,
            None,
            ValidationLevel::Lenient,
        )?;

        let mut valid_per_fold = Vec::with_capacity(k_folds);
        let mut start = 0usize;
        for &size in &cv_sizes {
            valid_per_fold.push(valid_samples.valid_indices[start..start + size].to_vec());
            start += size;
        }

        let all_bitmap = croaring::Bitmap::from_range(0..n_union as u32);
        let missing_bitmap = all_bitmap.andnot(&valid_samples.valid_bitmap);
        let missing_indices: Vec<usize> = missing_bitmap.iter().map(|x| x as usize).collect();
        let n_missing = missing_indices.len();

        let sample_to_fold = Self::build_sample_to_fold(&valid_per_fold, n_union);

        Ok(Self {
            missing_indices,
            n_missing,
            missing_per_fold: vec![Vec::new(); k_folds],
            valid_per_fold,
            valid_cv_sizes: cv_sizes,
            direct_fold_grams: true,
            sample_to_fold,
        })
    }

    /// Build fold metadata from loaded per-phenotype fold data (union-space
    /// indices per fold). Sets `direct_fold_grams = true`.
    ///
    /// Strict membership: every index in `valid_indices_per_fold` must be
    /// present in `valid_samples.valid_bitmap` and within `0..n_union`.
    /// Returns `Err(WgrError::InvalidInput)` otherwise. This catches the
    /// silent failure mode where the loaded folds reference samples that the
    /// load run's freshly-computed per-phenotype validity mask does not
    /// considers valid (e.g. a NaN crept into a covariate column between
    /// runs), which would otherwise corrupt LOCO offsets without warning.
    pub fn from_loaded_fold_data(
        pheno_id: &str,
        valid_indices_per_fold: &[Vec<usize>],
        cv_sizes: &[usize],
        valid_samples: &PhenotypeValidSamples,
        n_union: usize,
    ) -> Result<Self, WgrError> {
        let n_folds = valid_indices_per_fold.len();

        let mut out_of_range_count = 0usize;
        let mut not_valid_count = 0usize;
        let mut example_offenders: Vec<(usize, usize)> = Vec::new();
        const MAX_EXAMPLES: usize = 5;
        for (fold_k, indices) in valid_indices_per_fold.iter().enumerate() {
            for &idx in indices {
                if idx >= n_union {
                    out_of_range_count += 1;
                    if example_offenders.len() < MAX_EXAMPLES {
                        example_offenders.push((fold_k, idx));
                    }
                    continue;
                }
                if !valid_samples.valid_bitmap.contains(idx as u32) {
                    not_valid_count += 1;
                    if example_offenders.len() < MAX_EXAMPLES {
                        example_offenders.push((fold_k, idx));
                    }
                }
            }
        }

        if out_of_range_count + not_valid_count > 0 {
            let examples = example_offenders
                .iter()
                .map(|(k, idx)| format!("(fold={}, union_idx={})", k, idx))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(WgrError::InvalidInput(format!(
                "Loaded fold assignments for phenotype '{}' reference {} sample(s) absent from this run's valid sample mask ({} not-valid, {} out-of-range, n_union={}). \
                 The phenotype's non-null sample set drifted between the emit run and the load run; loading would silently corrupt this phenotype's LOCO offsets. \
                 Example offenders: [{}].",
                pheno_id,
                out_of_range_count + not_valid_count,
                not_valid_count,
                out_of_range_count,
                n_union,
                examples
            )));
        }

        let all_bitmap = croaring::Bitmap::from_range(0..n_union as u32);
        let missing_bitmap = all_bitmap.andnot(&valid_samples.valid_bitmap);
        let missing_indices: Vec<usize> = missing_bitmap.iter().map(|x| x as usize).collect();
        let n_missing = missing_indices.len();

        let sample_to_fold = Self::build_sample_to_fold(valid_indices_per_fold, n_union);

        Ok(Self {
            missing_indices,
            n_missing,
            missing_per_fold: vec![Vec::new(); n_folds],
            valid_per_fold: valid_indices_per_fold.to_vec(),
            valid_cv_sizes: cv_sizes.to_vec(),
            direct_fold_grams: true,
            sample_to_fold,
        })
    }

    /// Build a dense union-index-to-fold lookup from `valid_per_fold`.
    /// Missing/unassigned positions get `u16::MAX`.
    fn build_sample_to_fold(valid_per_fold: &[Vec<usize>], n_union: usize) -> Vec<u16> {
        let mut lookup = vec![u16::MAX; n_union];
        for (fold, indices) in valid_per_fold.iter().enumerate() {
            for &idx in indices {
                lookup[idx] = fold as u16;
            }
        }
        lookup
    }
}

#[cfg(test)]
mod tests {
    use super::{PhenotypeFoldMetadata, PhenotypeValidSamples, TraitType};
    use ndarray::Array1;

    #[test]
    fn trait_type_label_matches_its_serde_form() {
        for trait_type in [TraitType::Binary, TraitType::Quantitative] {
            assert_eq!(
                serde_json::to_value(trait_type).unwrap(),
                trait_type.as_str()
            );
        }
    }

    // -----------------------------------------------------------------------
    // PhenotypeFoldMetadata::from_loaded_fold_data
    // -----------------------------------------------------------------------

    /// Build a `PhenotypeValidSamples` where sample indices in `missing` have
    /// NaN and all others are finite. `n_union` is the full union size.
    fn make_valid_samples(n_union: usize, missing: &[usize]) -> PhenotypeValidSamples {
        let mut values = vec![1.0f64; n_union];
        for &m in missing {
            values[m] = f64::NAN;
        }
        PhenotypeValidSamples::from_phenotype(&Array1::from_vec(values))
    }

    #[test]
    fn test_from_loaded_sets_direct_fold_grams() {
        let valid_per_fold = vec![vec![0usize, 1], vec![2, 3]];
        let cv_sizes = vec![2usize, 2];
        let vs = make_valid_samples(4, &[]);

        let meta =
            PhenotypeFoldMetadata::from_loaded_fold_data("P", &valid_per_fold, &cv_sizes, &vs, 4)
                .unwrap();
        assert!(meta.direct_fold_grams);
    }

    #[test]
    fn test_from_loaded_sample_to_fold_matches_valid_per_fold() {
        // n_union = 6, samples {1, 4} missing, valid {0, 2, 3, 5} split across 2 folds.
        let valid_per_fold = vec![vec![0usize, 3], vec![2, 5]];
        let cv_sizes = vec![2usize, 2];
        let vs = make_valid_samples(6, &[1, 4]);

        let meta =
            PhenotypeFoldMetadata::from_loaded_fold_data("P", &valid_per_fold, &cv_sizes, &vs, 6)
                .unwrap();

        assert_eq!(meta.sample_to_fold.len(), 6);
        assert_eq!(meta.sample_to_fold[0], 0);
        assert_eq!(meta.sample_to_fold[3], 0);
        assert_eq!(meta.sample_to_fold[2], 1);
        assert_eq!(meta.sample_to_fold[5], 1);
        assert_eq!(meta.sample_to_fold[1], u16::MAX);
        assert_eq!(meta.sample_to_fold[4], u16::MAX);

        // Missing indices are collected union-wide, independent of fold-shape.
        assert_eq!(meta.missing_indices, vec![1, 4]);
        assert_eq!(meta.n_missing, 2);
        assert_eq!(meta.valid_per_fold, valid_per_fold);
    }

    #[test]
    fn test_from_loaded_preserves_cv_sizes() {
        let valid_per_fold = vec![vec![0usize, 1, 2], vec![3, 4], vec![5]];
        let cv_sizes = vec![3usize, 2, 1];
        let vs = make_valid_samples(6, &[]);

        let meta =
            PhenotypeFoldMetadata::from_loaded_fold_data("P", &valid_per_fold, &cv_sizes, &vs, 6)
                .unwrap();
        assert_eq!(meta.valid_cv_sizes, cv_sizes);
    }

    #[test]
    fn test_from_loaded_hard_fails_when_index_not_in_valid_mask() {
        // n_union=6, sample 3 is missing in this run's valid mask,
        // but the loaded folds still place it in fold 0.
        let valid_per_fold = vec![vec![0usize, 3], vec![2, 5]];
        let cv_sizes = vec![2usize, 2];
        let vs = make_valid_samples(6, &[1, 3, 4]);

        let result = PhenotypeFoldMetadata::from_loaded_fold_data(
            "PHE_X",
            &valid_per_fold,
            &cv_sizes,
            &vs,
            6,
        );
        let err = match result {
            Ok(_) => panic!("expected error, got Ok"),
            Err(e) => e,
        };
        let msg = format!("{}", err);
        assert!(msg.contains("PHE_X"), "expected pheno id in msg: {}", msg);
        assert!(
            msg.contains("not-valid"),
            "expected not-valid in msg: {}",
            msg
        );
        assert!(
            msg.contains("union_idx=3"),
            "expected offender example in msg: {}",
            msg
        );
    }

    #[test]
    fn test_from_loaded_hard_fails_when_index_out_of_range() {
        // n_union=4, but loaded folds reference index 7.
        let valid_per_fold = vec![vec![0usize, 1], vec![2, 7]];
        let cv_sizes = vec![2usize, 2];
        let vs = make_valid_samples(4, &[]);

        let result = PhenotypeFoldMetadata::from_loaded_fold_data(
            "PHE_Y",
            &valid_per_fold,
            &cv_sizes,
            &vs,
            4,
        );
        let err = match result {
            Ok(_) => panic!("expected error, got Ok"),
            Err(e) => e,
        };
        let msg = format!("{}", err);
        assert!(
            msg.contains("out-of-range"),
            "expected out-of-range in msg: {}",
            msg
        );
        assert!(
            msg.contains("union_idx=7"),
            "expected offender example in msg: {}",
            msg
        );
    }
}
