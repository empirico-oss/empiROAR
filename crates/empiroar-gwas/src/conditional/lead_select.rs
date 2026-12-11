//! Lead-variant selection for a round of conditional analysis.

use crate::entities::{AssociationResult, RegressionType};

/// Z score `beta / standard_error` for an association result. Returns `None`
/// when either component is missing or the standard error is non-finite/zero.
pub fn z_score(result: &AssociationResult) -> Option<f64> {
    let beta = result.beta? as f64;
    let se = result.standard_error? as f64;
    if !se.is_finite() || se == 0.0 || !beta.is_finite() {
        return None;
    }
    Some(beta / se)
}

/// Return true when a result is eligible to be selected as a lead: it has a
/// finite p-value, no error annotation, was not already selected, and is not a
/// `FisherExact` result.
///
/// `FisherExact` rows are excluded in every round — including the unconditioned
/// round 0. Fisher's exact test operates only on the genotype x case/control
/// contingency table and structurally cannot account for covariates, so its
/// p-value is not a covariate-adjusted regression estimate. The stepwise
/// conditional pipeline must use a consistent regression test type throughout
/// (score / Firth / logistic), so a variant that can only be tested by FET is
/// never chosen as a lead to condition on.
fn is_eligible(result: &AssociationResult, already_selected: &[String]) -> bool {
    if !result.p_value.is_finite() {
        return false;
    }
    if result.error_kind.is_some() {
        return false;
    }
    if result.regression_type == RegressionType::FisherExact {
        return false;
    }
    let variant_id = &result.variant_phenotype_pair.variant_id;
    !already_selected.iter().any(|id| id == variant_id)
}

/// Select the lead variant among `results` for a single round.
///
/// The lead is the eligible result with the smallest p-value; ties are broken
/// by the largest absolute Z score (strongest effect). `already_selected`
/// excludes variants chosen as leads in previous rounds so they cannot be
/// re-selected. `FisherExact` results are excluded in every round because their
/// p-values are not covariate-adjusted regression estimates (see
/// [`is_eligible`]). Returns `None` when no eligible result exists.
pub fn select_lead<'a>(
    results: &'a [AssociationResult],
    already_selected: &[String],
) -> Option<&'a AssociationResult> {
    results
        .iter()
        .filter(|r| is_eligible(r, already_selected))
        .min_by(|a, b| {
            match a
                .p_value
                .partial_cmp(&b.p_value)
                .unwrap_or(std::cmp::Ordering::Equal)
            {
                std::cmp::Ordering::Equal => {
                    let az = z_score(a).map(f64::abs).unwrap_or(0.0);
                    let bz = z_score(b).map(f64::abs).unwrap_or(0.0);
                    // Larger |Z| wins the tie -> reverse so it sorts as "less".
                    bz.partial_cmp(&az).unwrap_or(std::cmp::Ordering::Equal)
                }
                other => other,
            }
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entities::{
        BinaryContingencyTable, RegressionType, ResultStatus, VariantPhenotypePair,
    };
    use std::sync::Arc;

    fn zero_table() -> BinaryContingencyTable {
        BinaryContingencyTable {
            n_alt_cases: 0,
            n_alt_controls: 0,
            n_ref_cases: 0,
            n_ref_controls: 0,
            n: 0,
            n_cases: 0,
            n_controls: 0,
            n_alt_alleles: 0,
            n_ref_alleles: 0,
            min_cell_count: 0,
            n_gt_missing: 0,
        }
    }

    fn result(variant_id: &str, p_value: f64, beta: f32, se: f32) -> AssociationResult {
        result_with_type(
            variant_id,
            p_value,
            beta,
            se,
            RegressionType::LinearRegression,
        )
    }

    fn result_with_type(
        variant_id: &str,
        p_value: f64,
        beta: f32,
        se: f32,
        regression_type: RegressionType,
    ) -> AssociationResult {
        AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: variant_id.to_string(),
                phenotype_id: Arc::from("pheno"),
            },
            sample_set_id: Arc::from("all_samples"),
            chromosome: Arc::from("chr1"),
            position: 100,
            p_value,
            score_p_value: Some(p_value),
            firth_p_value: None,
            spa_p_value: None,
            fe_p_value: None,
            error_details: None,
            error_kind: None,
            result_status: ResultStatus::Ok,
            score_beta: Some(beta),
            firth_beta: None,
            score_odds_ratio: None,
            firth_odds_ratio: None,
            contingency_odds_ratio: None,
            beta: Some(beta),
            standard_error: Some(se),
            chi_square: None,
            score_statistic: None,
            score_variance: None,
            regression_type,
            table: zero_table(),
            forced_firth: None,
            forced_firth_attempted: None,
            genotype_recoded: None,
            reoriented: false,
            fisher_route: None,
            alleles: None,
        }
    }

    #[test]
    fn selects_smallest_p_value() {
        let results = vec![
            result("chr1:1:A:G", 1e-3, 0.1, 0.01),
            result("chr1:2:A:G", 1e-10, 0.2, 0.02),
            result("chr1:3:A:G", 1e-5, 0.3, 0.03),
        ];
        let lead = select_lead(&results, &[]).expect("lead");
        assert_eq!(lead.variant_phenotype_pair.variant_id, "chr1:2:A:G");
    }

    #[test]
    fn breaks_ties_by_absolute_z() {
        // Equal p; second has larger |Z| = |beta/se|.
        let results = vec![
            result("chr1:1:A:G", 1e-8, 0.1, 0.05), // |Z| = 2
            result("chr1:2:A:G", 1e-8, 0.3, 0.05), // |Z| = 6
        ];
        let lead = select_lead(&results, &[]).expect("lead");
        assert_eq!(lead.variant_phenotype_pair.variant_id, "chr1:2:A:G");
    }

    #[test]
    fn excludes_already_selected() {
        let results = vec![
            result("chr1:1:A:G", 1e-10, 0.2, 0.02),
            result("chr1:2:A:G", 1e-5, 0.3, 0.03),
        ];
        let selected = vec!["chr1:1:A:G".to_string()];
        let lead = select_lead(&results, &selected).expect("lead");
        assert_eq!(lead.variant_phenotype_pair.variant_id, "chr1:2:A:G");
    }

    #[test]
    fn skips_error_and_nonfinite_rows() {
        let mut errored = result("chr1:1:A:G", 1e-20, 0.2, 0.02);
        errored.error_kind = Some(crate::entities::GwasErrorKind::NoResultsEmitted);
        let results = vec![errored, result("chr1:2:A:G", 1e-5, 0.3, 0.03)];
        let lead = select_lead(&results, &[]).expect("lead");
        assert_eq!(lead.variant_phenotype_pair.variant_id, "chr1:2:A:G");
    }

    #[test]
    fn fisher_exact_excluded_from_lead_selection() {
        // A strong FisherExact hit and a weaker score hit. The FET row must be
        // skipped even though it has the smaller p-value: FET is not a
        // covariate-adjusted regression, so it can never be a conditional lead
        // (this holds in every round, including the unconditioned round 0).
        let results = vec![
            result_with_type("chr1:1:A:G", 1e-12, 0.5, 0.02, RegressionType::FisherExact),
            result_with_type("chr1:2:A:G", 1e-4, 0.3, 0.03, RegressionType::ScoreTest),
        ];
        let lead = select_lead(&results, &[]).expect("lead");
        assert_eq!(
            lead.variant_phenotype_pair.variant_id, "chr1:2:A:G",
            "FisherExact must never be selected as a conditional lead"
        );
    }

    #[test]
    fn all_fisher_exact_yields_no_lead() {
        // If every eligible row is FET, conditioning cannot proceed: there is no
        // covariate-adjusted regression variant to condition on, so no lead is
        // returned and the pipeline stops.
        let results = vec![
            result_with_type("chr1:1:A:G", 1e-12, 0.5, 0.02, RegressionType::FisherExact),
            result_with_type("chr1:2:A:G", 1e-8, 0.3, 0.03, RegressionType::FisherExact),
        ];
        assert!(select_lead(&results, &[]).is_none());
    }
}
