//! Consecutive CV fold-size assignment and binary-trait fold validation.
//!
//! Level 0 and Level 1 both call this to partition samples. It does not
//! solve ridge or form gram matrices.

use super::types::{TraitType, ValidationLevel};
use crate::entities::WgrError;
use log::warn;
use ndarray::Array1;

/// Independent Level 0 fold assignment when no fold override is supplied.
///
/// Both the parent block walk and the live-block path call this so a
/// fold-rule change has one site. `k` is `min(5, n_valid)`. Validation
/// is lenient and the phenotype is not consulted.
pub(super) fn independent_level0_folds(
    n_valid: usize,
    valid_indices: &[usize],
) -> Result<(Vec<usize>, Vec<u32>, Vec<usize>), crate::entities::WgrError> {
    let k_folds = 5usize.min(n_valid);
    let cv_sizes =
        regenie_set_folds_static(n_valid, k_folds, None, None, ValidationLevel::Lenient)?;
    let back: Vec<u32> = valid_indices.iter().map(|&v| v as u32).collect();
    Ok((cv_sizes, back, valid_indices.to_vec()))
}

/// Fold sizes for consecutive rows of the caller's order, without shuffling:
/// each of the first `cv_folds - 1` folds holds `floor(n_samples / cv_folds)`
/// rows and the last fold takes all remaining rows.
///
/// Errors when `cv_folds` is zero or exceeds a nonzero `n_samples`. With a
/// binary `phenotype`, `ValidationLevel::Strict` errors when a fold lacks
/// cases or controls or the totals have fewer than 5 of either; other levels
/// warn.
pub(super) fn regenie_set_folds_static(
    n_samples: usize,
    cv_folds: usize,
    phenotype: Option<&Array1<f64>>,
    trait_type: Option<TraitType>,
    validation_level: ValidationLevel,
) -> Result<Vec<usize>, WgrError> {
    if cv_folds == 0 {
        return Err(WgrError::InvalidInput(
            "cv_folds cannot be zero".to_string(),
        ));
    }

    if n_samples == 0 {
        return Ok(vec![0; cv_folds]);
    }

    let target_size_folds = n_samples / cv_folds;

    if target_size_folds < 1 {
        return Err(WgrError::InvalidInput(
            "Not enough samples for K-fold CV".to_string(),
        ));
    }

    let mut cv_sizes = Vec::with_capacity(cv_folds);
    let mut n_non_miss = 0;
    let mut cum_size_folds = 0;
    let mut cur_fold = 0;

    for i in 0..n_samples {
        n_non_miss += 1;

        if n_non_miss == target_size_folds {
            let fold_size = i - cum_size_folds + 1;
            cv_sizes.push(fold_size);
            cum_size_folds += fold_size;
            n_non_miss = 0;
            cur_fold += 1;

            if cur_fold == cv_folds - 1 {
                break;
            }
        }
    }

    if cv_sizes.len() < cv_folds {
        let remaining_size = n_samples - cum_size_folds;
        cv_sizes.push(remaining_size);
    }

    // Validation: ensure we have the right number of folds
    while cv_sizes.len() < cv_folds {
        cv_sizes.push(0);
    }

    // Validation: ensure total size matches
    let total_assigned: usize = cv_sizes.iter().sum();
    if total_assigned != n_samples {
        return Err(WgrError::ComputationError(format!(
            "CV fold assignment error: assigned {} samples but have {} total",
            total_assigned, n_samples
        )));
    }

    // CONFIGURABLE BINARY TRAIT VALIDATION based on validation level
    if let (Some(pheno), Some(TraitType::Binary)) = (phenotype, trait_type) {
        let validation_name = match validation_level {
            ValidationLevel::Lenient => "Level 0 (lenient)",
            ValidationLevel::Strict => "Level 1 (strict)",
            ValidationLevel::None => "None",
            ValidationLevel::Basic => "Basic",
            ValidationLevel::Full => "Full",
        };
        // Checking binary trait CV fold balance (detailed logging reduced for performance)

        let mut cum_samples = 0;
        let mut total_cases = 0;
        let mut total_controls = 0;
        let mut problematic_folds = 0;

        for (fold_idx, &fold_size) in cv_sizes.iter().enumerate() {
            if fold_size == 0 {
                continue; // Skip empty folds
            }

            let fold_start = cum_samples;
            let fold_end = cum_samples + fold_size;

            // Count cases and controls in this fold
            let mut n_cases = 0;
            let mut n_controls = 0;

            for sample_idx in fold_start..fold_end {
                if sample_idx < pheno.len() {
                    let phenotype_val = pheno[sample_idx];
                    if phenotype_val.is_finite() {
                        if phenotype_val > 0.5 {
                            n_cases += 1;
                        } else {
                            n_controls += 1;
                        }
                    }
                }
            }

            total_cases += n_cases;
            total_controls += n_controls;

            // Fold {}: {} cases, {} controls (per-fold logging removed for performance)

            // Handle missing cases or controls based on validation level
            if n_cases < 1 || n_controls < 1 {
                problematic_folds += 1;

                match validation_level {
                    ValidationLevel::Lenient => {
                        // Level 0: Warn but don't fail
                        warn!(
                            "   {} Fold {} is imbalanced ({} cases, {} controls) - this is OK for Level 0 dimensionality reduction",
                            validation_name, fold_idx, n_cases, n_controls
                        );
                    }
                    ValidationLevel::Strict => {
                        // Level 1: Fail immediately
                        return Err(WgrError::InvalidInput(format!(
                            "Binary trait CV fold {} lacks cases ({} cases, {} controls). Try reducing number of CV folds.",
                            fold_idx, n_cases, n_controls
                        )));
                    }
                    ValidationLevel::None | ValidationLevel::Basic | ValidationLevel::Full => {
                        // Default behavior
                        warn!(
                            "   {} Fold {} is imbalanced ({} cases, {} controls)",
                            validation_name, fold_idx, n_cases, n_controls
                        );
                    }
                }
            }

            cum_samples += fold_size;
        }

        // Overall data validation (respect validation level)
        if total_cases < 5 || total_controls < 5 {
            match validation_level {
                ValidationLevel::Lenient => {
                    // Level 0: Warn but don't fail - may be processing subset of data
                    warn!(
                        "   {}: Insufficient total binary trait data ({} cases, {} controls)",
                        validation_name, total_cases, total_controls
                    );
                    warn!(
                        "   This is acceptable for Level 0 block processing but may indicate data ordering issues"
                    );
                    warn!("   Consider shuffling sample order if this persists across many blocks");
                }
                ValidationLevel::Strict => {
                    // Level 1: Fail - need sufficient data for reliable hyperparameter selection
                    return Err(WgrError::InvalidInput(format!(
                        "Insufficient binary trait data: {} total cases, {} total controls. Need at least 5 of each.",
                        total_cases, total_controls
                    )));
                }
                ValidationLevel::None | ValidationLevel::Basic | ValidationLevel::Full => {
                    // Default warning behavior
                    warn!(
                        "   {}: Insufficient total binary trait data ({} cases, {} controls)",
                        validation_name, total_cases, total_controls
                    );
                }
            }
        }

        // Summary based on validation level
        match validation_level {
            ValidationLevel::Lenient => {
                if problematic_folds > 0 {
                    warn!(
                        "   {}: {}/{} folds are imbalanced (cases or controls missing)",
                        validation_name,
                        problematic_folds,
                        cv_sizes.len()
                    );
                    warn!(
                        "   This is acceptable for Level 0 dimensionality reduction, but may indicate data ordering issues"
                    );
                    warn!(
                        "   Total dataset: {} cases, {} controls",
                        total_cases, total_controls
                    );
                } // Else: CV folds balanced (success logging removed for performance)
            }
            ValidationLevel::Strict => {
                // CV folds balanced (success logging removed for performance)
            }
            ValidationLevel::None | ValidationLevel::Basic | ValidationLevel::Full => {
                // Default behavior
                if problematic_folds > 0 {
                    warn!(
                        "   {}: {}/{} folds are imbalanced",
                        validation_name,
                        problematic_folds,
                        cv_sizes.len()
                    );
                }
            }
        }
    }

    Ok(cv_sizes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sizes(n_samples: usize, cv_folds: usize) -> Result<Vec<usize>, WgrError> {
        regenie_set_folds_static(n_samples, cv_folds, None, None, ValidationLevel::Lenient)
    }

    #[test]
    fn folds_are_floor_sized_with_the_rest_in_the_last_fold() {
        let cases: [(usize, usize, Vec<usize>); 5] = [
            (12, 5, vec![2, 2, 2, 2, 4]),
            (10, 5, vec![2, 2, 2, 2, 2]),
            (5, 5, vec![1, 1, 1, 1, 1]),
            (7, 1, vec![7]),
            (0, 3, vec![0, 0, 0]),
        ];
        for (n_samples, cv_folds, expected) in cases {
            assert_eq!(
                sizes(n_samples, cv_folds).expect("fold sizes"),
                expected,
                "n_samples={n_samples} cv_folds={cv_folds}"
            );
        }
    }

    #[test]
    fn zero_folds_or_fewer_samples_than_folds_is_an_error() {
        assert!(matches!(sizes(10, 0), Err(WgrError::InvalidInput(_))));
        assert!(matches!(sizes(4, 5), Err(WgrError::InvalidInput(_))));
    }

    fn binary_folds(cases: &[usize], level: ValidationLevel) -> Result<Vec<usize>, WgrError> {
        let phenotype = Array1::from_iter((0..10).map(|i| f64::from(u8::from(cases.contains(&i)))));
        regenie_set_folds_static(10, 2, Some(&phenotype), Some(TraitType::Binary), level)
    }

    #[test]
    fn strict_validation_rejects_unbalanced_folds_and_small_totals() {
        let cases: [(&[usize], &str); 3] = [
            (&[5, 6, 7, 8, 9], "fold 0 lacks cases (0 cases, 5 controls)"),
            (&[0, 1, 2, 3, 4], "fold 0 lacks cases (5 cases, 0 controls)"),
            (&[0, 1, 5, 6], "Need at least 5"),
        ];
        for (case_rows, expected) in cases {
            let result = binary_folds(case_rows, ValidationLevel::Strict);
            assert!(
                matches!(&result, Err(WgrError::InvalidInput(msg)) if msg.contains(expected)),
                "cases={case_rows:?}: {result:?}"
            );
        }
    }

    #[test]
    fn non_strict_levels_only_warn() {
        let levels = [
            ValidationLevel::Lenient,
            ValidationLevel::None,
            ValidationLevel::Basic,
            ValidationLevel::Full,
        ];
        for level in levels {
            for case_rows in [&[5, 6, 7, 8, 9][..], &[0, 1, 5, 6]] {
                assert_eq!(
                    binary_folds(case_rows, level.clone()).expect("non-strict"),
                    vec![5, 5]
                );
            }
        }
    }
}
