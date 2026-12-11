//! Degenerate phenotypes, case-control counts, and gated result rows.
//!
//! These decisions run before Level 0. A gated or degenerate phenotype
//! never reaches standardization or the genotype scan.

use crate::entities::*;
use crate::loco_generator::TraitType;
use empiroar_repos::sample_intersection::PhenotypeSampleCounts;
use log::warn;
#[cfg(test)]
use ndarray::Array1;
use std::collections::{HashMap, HashSet};

pub(super) fn cohort_sample_counts(
    analysis_data: &WgrAnalysisData,
) -> HashMap<String, PhenotypeSampleCounts> {
    analysis_data
        .phenotype_matrices
        .iter()
        .map(|(phenotype_id, vector)| {
            let non_null_count = vector.iter().filter(|value| value.is_finite()).count();
            let (n_cases, n_controls) = match analysis_data.trait_type(phenotype_id) {
                TraitType::Binary => {
                    let cases = vector.iter().filter(|&&value| value > 0.5).count();
                    (Some(cases), Some(non_null_count - cases))
                }
                TraitType::Quantitative => (None, None),
            };
            (
                phenotype_id.clone(),
                PhenotypeSampleCounts {
                    phenotype_id: phenotype_id.clone(),
                    non_null_count,
                    n_cases,
                    n_controls,
                },
            )
        })
        .collect()
}

/// One failure per binary phenotype with no cases or no controls in this
/// cohort, sorted by phenotype id so the warnings do not follow hash order.
///
/// A pair the case-count gate already skipped is not a failure: the caller
/// asked for it to be skipped, so it is reported once, as `insufficient_cases`.
pub(super) fn degenerate_phenotypes(
    per_phenotype_counts: &HashMap<String, PhenotypeSampleCounts>,
    sample_set_id: &str,
    gated_phenotypes: &[GatedPhenotype],
) -> Vec<WgrFailedPhenotype> {
    let gated_ids: HashSet<&str> = gated_phenotypes
        .iter()
        .map(|gated| gated.phenotype_id.as_str())
        .collect();
    let mut failed: Vec<WgrFailedPhenotype> = per_phenotype_counts
        .values()
        .filter(|counts| !gated_ids.contains(counts.phenotype_id.as_str()))
        .filter_map(|counts| {
            let degenerate = case_control_counts(counts)?.degenerate_response()?;
            Some(WgrFailedPhenotype {
                phenotype_id: counts.phenotype_id.clone(),
                stage: WgrStage::Preprocessing,
                error: WgrError::DegenerateNullModel(degenerate),
            })
        })
        .collect();
    failed.sort_by(|left, right| left.phenotype_id.cmp(&right.phenotype_id));
    for skipped in &failed {
        warn!(
            "Skipping binary phenotype '{}' for sample set '{}': {}",
            skipped.phenotype_id, sample_set_id, skipped.error
        );
    }
    failed
}

/// Every loaded quantitative phenotype whose complete count is below the
/// floor, sorted by phenotype id.
///
/// Binary columns are not an input. The comparison is one integer check per
/// quantitative phenotype and allocates only the skip list.
pub(super) fn resolve_quantitative_floor_skips(
    floor: empiroar_core::phenotype::QuantitativeSampleFloor,
    analysis_data: &WgrAnalysisData,
    per_phenotype_counts: &HashMap<String, PhenotypeSampleCounts>,
) -> Vec<QuantitativeFloorSkip> {
    let mut skipped: Vec<QuantitativeFloorSkip> = per_phenotype_counts
        .values()
        .filter(|counts| analysis_data.trait_type(&counts.phenotype_id) == TraitType::Quantitative)
        .filter_map(|counts| {
            floor.skips(counts.non_null_count)?;
            Some(QuantitativeFloorSkip {
                phenotype_id: counts.phenotype_id.clone(),
                n_complete: u32::try_from(counts.non_null_count).unwrap_or(u32::MAX),
                floor: floor.get(),
            })
        })
        .collect();
    skipped.sort_by(|left, right| left.phenotype_id.cmp(&right.phenotype_id));
    for skipped in &skipped {
        warn!("{}", skipped.detail());
    }
    skipped
}

/// Every loaded binary phenotype this gate skips, sorted by phenotype id.
///
/// The one place the gate predicate is applied to a cohort. It runs before
/// `degenerate_phenotypes`. A pair with no cases is a gate skip when the case
/// threshold fires. A pair with no controls is a gate skip when the control
/// threshold fires, and stays a degenerate failure only when that side is off.
/// An off gate resolves to an empty set without consulting any count.
pub(super) fn resolve_gated_phenotypes(
    gate: &empiroar_core::phenotype::CaseCountGate,
    sample_set_id: &str,
    per_phenotype_counts: &HashMap<String, PhenotypeSampleCounts>,
) -> Vec<GatedPhenotype> {
    if !gate.is_active() {
        return Vec::new();
    }
    let mut gated: Vec<GatedPhenotype> = per_phenotype_counts
        .values()
        .filter_map(|counts| {
            // A quantitative column has no case count and is never gated.
            let split = case_control_counts(counts)?;
            let verdict =
                gate.evaluate(sample_set_id, split.n_cases as u32, split.n_controls as u32)?;
            Some(GatedPhenotype {
                phenotype_id: counts.phenotype_id.clone(),
                n_cases: split.n_cases as u32,
                n_controls: split.n_controls as u32,
                side: verdict.side,
                case_threshold: verdict.case_threshold,
                control_threshold: verdict.control_threshold,
            })
        })
        .collect();
    gated.sort_by(|left, right| left.phenotype_id.cmp(&right.phenotype_id));
    for skipped in &gated {
        warn!("{}", skipped.log_line(sample_set_id));
    }
    gated
}

/// Phenotype-result row for a quantitative sample-floor skip. No offset
/// paths: the phenotype was declined before Level 0.
pub(crate) fn quantitative_floor_result(skipped: &QuantitativeFloorSkip) -> WgrPhenotypeResult {
    WgrPhenotypeResult {
        phenotype_id: skipped.phenotype_id.clone(),
        status: WgrPhenotypeRunStatus::QuantitativeSampleFloor,
        n_non_null_samples: skipped.n_complete as usize,
        n_cases: None,
        n_controls: None,
        offsets_rel_paths: indexmap::IndexMap::new(),
        level0_cache_rel_paths: None,
        cpu_time_level_0_seconds: None,
        cpu_time_gram_matrix_seconds: None,
        cpu_time_preprocess_seconds: None,
        duration_level_1_seconds: None,
        error_message: Some(skipped.detail()),
        error_stage: Some(
            WgrErrorKind::QuantitativeSampleFloor
                .serde_name()
                .to_string(),
        ),
        missingness_rate: None,
        valid_per_fold: Vec::new(),
        missing_per_fold: Vec::new(),
        dimensions: None,
        convergence: None,
    }
}

/// Phenotype-result row for a case-count skip. No offset paths: the
/// phenotype was declined before Level 0. Counts and the diagnostic text
/// are the same numbers the `insufficient_cases` record carries.
pub(crate) fn gated_phenotype_result(
    gated: &GatedPhenotype,
    n_non_null_samples: usize,
) -> WgrPhenotypeResult {
    WgrPhenotypeResult {
        phenotype_id: gated.phenotype_id.clone(),
        status: WgrPhenotypeRunStatus::InsufficientCases,
        n_non_null_samples,
        n_cases: Some(gated.n_cases as usize),
        n_controls: Some(gated.n_controls as usize),
        offsets_rel_paths: indexmap::IndexMap::new(),
        level0_cache_rel_paths: None,
        cpu_time_level_0_seconds: None,
        cpu_time_gram_matrix_seconds: None,
        cpu_time_preprocess_seconds: None,
        duration_level_1_seconds: None,
        error_message: Some(gated.detail()),
        error_stage: Some(WgrErrorKind::InsufficientCases.serde_name().to_string()),
        missingness_rate: None,
        valid_per_fold: Vec::new(),
        missing_per_fold: Vec::new(),
        dimensions: None,
        convergence: None,
    }
}

/// `Some` for a binary phenotype, whose counts carry both classes.
pub(super) fn case_control_counts(
    counts: &PhenotypeSampleCounts,
) -> Option<empiroar_core::phenotype::CaseControlCounts> {
    Some(empiroar_core::phenotype::CaseControlCounts {
        n_cases: counts.n_cases?,
        n_controls: counts.n_controls?,
    })
}

/// Fixture for the cohort-decision tests: phenotype vectors plus the ids the
/// loader classified as binary over the whole table.
#[cfg(test)]
pub(super) fn analysis_data_for_tests(
    binary: &[(&str, &[f64])],
    quantitative: &[(&str, &[f64])],
) -> WgrAnalysisData {
    let mut phenotype_matrices = HashMap::new();
    for (id, values) in binary.iter().chain(quantitative) {
        phenotype_matrices.insert(id.to_string(), Array1::from(values.to_vec()));
    }
    WgrAnalysisData {
        phenotype_matrices,
        binary_phenotype_ids: binary.iter().map(|(id, _)| id.to_string()).collect(),
        covariate_matrices: HashMap::new(),
    }
}

#[cfg(test)]
pub(crate) mod case_count_tests {
    use super::{
        analysis_data_for_tests, cohort_sample_counts, degenerate_phenotypes,
        gated_phenotype_result, quantitative_floor_result, resolve_gated_phenotypes,
        resolve_quantitative_floor_skips,
    };
    use crate::WgrPhenotypeRunStatus;
    use empiroar_core::phenotype::{CaseCountGate, ThresholdSource};
    use empiroar_repos::sample_intersection::PhenotypeSampleCounts;
    use std::collections::HashMap;

    const SAMPLE_SET: &str = "AFR";

    fn binary(columns: &[(&str, &[f64])]) -> HashMap<String, PhenotypeSampleCounts> {
        cohort_sample_counts(&analysis_data_for_tests(columns, &[]))
    }

    #[test]
    fn a_gate_skip_is_a_phenotype_result_that_names_the_phenotype() {
        let counts = binary(&[("rare", &[1.0, 0.0, 0.0, 0.0])]);
        let gated =
            resolve_gated_phenotypes(&CaseCountGate::from_pairs(Some(5), []), SAMPLE_SET, &counts);
        assert_eq!(gated.len(), 1);
        let row = gated_phenotype_result(&gated[0], counts["rare"].non_null_count);
        assert_eq!(row.phenotype_id, "rare");
        assert_eq!(row.status, WgrPhenotypeRunStatus::InsufficientCases);
        assert_eq!(row.n_cases, Some(1));
        assert_eq!(row.n_controls, Some(3));
        assert!(row.offsets_rel_paths.is_empty());
        assert_eq!(row.error_stage.as_deref(), Some("insufficient_cases"));
        let message = row.error_message.expect("skip names the threshold");
        assert!(message.contains("n_cases=1"), "{message}");
        assert!(message.contains("min_case_count=5"), "{message}");
    }

    #[test]
    fn nine_complete_samples_skip_under_floor_10_and_stay_under_3() {
        let values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
        let data = analysis_data_for_tests(&[], &[("qt", &values)]);
        let counts = cohort_sample_counts(&data);
        let floor_10 =
            empiroar_core::phenotype::QuantitativeSampleFloor::try_from_flag(10).unwrap();
        let skipped = resolve_quantitative_floor_skips(floor_10, &data, &counts);
        assert_eq!(skipped.len(), 1);
        assert_eq!(skipped[0].phenotype_id, "qt");
        assert_eq!(skipped[0].n_complete, 9);
        assert_eq!(skipped[0].floor, 10);
        let row = quantitative_floor_result(&skipped[0]);
        assert_eq!(row.status, WgrPhenotypeRunStatus::QuantitativeSampleFloor);
        assert_eq!(row.n_non_null_samples, 9);
        assert!(row.n_cases.is_none());
        assert!(row.offsets_rel_paths.is_empty());
        assert_eq!(
            row.error_stage.as_deref(),
            Some("quantitative_sample_floor")
        );
        let message = row.error_message.expect("detail names both numbers");
        assert!(message.contains("n_complete=9"), "{message}");
        assert!(message.contains("min_qt_samples=10"), "{message}");

        let floor_3 = empiroar_core::phenotype::QuantitativeSampleFloor::default_floor();
        assert!(resolve_quantitative_floor_skips(floor_3, &data, &counts).is_empty());

        let binary = analysis_data_for_tests(&[("bt", &[1.0, 0.0, 1.0])], &[]);
        let binary_counts = cohort_sample_counts(&binary);
        assert!(
            resolve_quantitative_floor_skips(floor_10, &binary, &binary_counts).is_empty(),
            "a binary column is not an input to the quantitative floor"
        );
    }

    #[test]
    fn a_quantitative_column_is_never_gated() {
        let counts = cohort_sample_counts(&analysis_data_for_tests(
            &[],
            &[("qt", &[0.0, 1.0, 0.0, 0.0])],
        ));
        assert_eq!(counts["qt"].n_cases, None);
        let gate = CaseCountGate::from_pairs(Some(10), []);
        assert!(resolve_gated_phenotypes(&gate, SAMPLE_SET, &counts).is_empty());
    }

    /// Under an active gate a pair with no cases is the skip the caller asked
    /// for, reported once as `insufficient_cases` rather than as a failure. A
    /// pair with no controls but enough cases is not the gate's concern and
    /// stays a degenerate failure.
    #[test]
    fn the_gate_takes_a_zero_case_pair_before_the_degenerate_check() {
        let counts = binary(&[("no_cases", &[0.0, 0.0, 0.0]), ("no_controls", &[1.0; 12])]);
        let gate = CaseCountGate::from_pairs(Some(10), []);
        let gated = resolve_gated_phenotypes(&gate, SAMPLE_SET, &counts);
        let gated_ids: Vec<&str> = gated.iter().map(|g| g.phenotype_id.as_str()).collect();
        assert_eq!(gated_ids, ["no_cases"]);
        assert_eq!(gated[0].n_cases, 0);
        assert_eq!(gated[0].n_controls, 3);

        let failed = degenerate_phenotypes(&counts, SAMPLE_SET, &gated);
        let failed_ids: Vec<&str> = failed.iter().map(|f| f.phenotype_id.as_str()).collect();
        assert_eq!(failed_ids, ["no_controls"]);
    }

    /// With the gate disabled for this sample set, a zero-case pair falls
    /// through to the degenerate check exactly as it does with no gate.
    #[test]
    fn a_zero_override_leaves_a_zero_case_pair_to_the_degenerate_check() {
        let counts = binary(&[("no_cases", &[0.0, 0.0, 0.0])]);
        let gate = CaseCountGate::from_pairs(Some(10), [(SAMPLE_SET.to_string(), 0)]);
        let gated = resolve_gated_phenotypes(&gate, SAMPLE_SET, &counts);
        assert!(gated.is_empty());
        assert_eq!(degenerate_phenotypes(&counts, SAMPLE_SET, &gated).len(), 1);
    }

    #[test]
    fn an_off_gate_resolves_to_nothing() {
        let counts = binary(&[("rare", &[0.0, 0.0, 0.0, 1.0])]);
        assert!(resolve_gated_phenotypes(&CaseCountGate::off(), SAMPLE_SET, &counts).is_empty());
    }

    /// The resolved set is the only input to both the early return and the
    /// phenotype loop, so its order has to be stable rather than inherited
    /// from hash iteration, and a quantitative sibling must never appear.
    #[test]
    fn the_gated_set_is_sorted_and_omits_quantitative_siblings() {
        let counts = cohort_sample_counts(&analysis_data_for_tests(
            &[
                ("zz_rare", &[0.0, 0.0, 0.0, 1.0]),
                ("aa_rare", &[0.0, 0.0, 1.0, 1.0, f64::NAN]),
            ],
            &[("qt", &[0.1, 0.2, 0.3, 0.4])],
        ));
        let gated =
            resolve_gated_phenotypes(&CaseCountGate::from_pairs(Some(5), []), SAMPLE_SET, &counts);
        let ids: Vec<&str> = gated.iter().map(|g| g.phenotype_id.as_str()).collect();
        assert_eq!(ids, vec!["aa_rare", "zz_rare"]);
        assert_eq!(gated[0].n_cases, 2);
        assert_eq!(gated[0].n_controls, 2);
        assert_eq!(gated[0].case_threshold.unwrap().value, 5);
        assert_eq!(
            gated[0].case_threshold.unwrap().source,
            ThresholdSource::Global
        );
    }

    #[test]
    fn an_override_of_zero_keeps_a_phenotype_the_global_threshold_would_skip() {
        let counts = binary(&[("rare", &[0.0, 0.0, 0.0, 1.0])]);
        let gate = CaseCountGate::from_pairs(Some(5), [(SAMPLE_SET.to_string(), 0)]);
        assert!(resolve_gated_phenotypes(&gate, SAMPLE_SET, &counts).is_empty());

        // The same override does not reach a different sample set.
        let gated = resolve_gated_phenotypes(&gate, "EUR", &counts);
        assert_eq!(gated.len(), 1);
        assert_eq!(
            gated[0].case_threshold.unwrap().source,
            ThresholdSource::Global
        );
    }

    #[test]
    fn the_predicate_is_strictly_less_than_the_resolved_threshold() {
        let counts = binary(&[("rare", &[0.0, 0.0, 1.0, 1.0])]);
        let kept = CaseCountGate::from_pairs(Some(2), []);
        assert!(resolve_gated_phenotypes(&kept, SAMPLE_SET, &counts).is_empty());
        let skipped = CaseCountGate::from_pairs(Some(3), []);
        assert_eq!(
            resolve_gated_phenotypes(&skipped, SAMPLE_SET, &counts).len(),
            1
        );
    }

    /// A control-only skip writes no offset path. The case threshold is
    /// absent, so the diagnostic does not invent a case cutoff.
    #[test]
    fn a_control_gate_skips_before_level_0_and_omits_the_case_threshold() {
        let counts = binary(&[("few_controls", &[1.0, 1.0, 1.0, 0.0])]);
        let gate = CaseCountGate::from_case_and_control_pairs(None, [], Some(2), []);
        let gated = resolve_gated_phenotypes(&gate, SAMPLE_SET, &counts);
        assert_eq!(gated.len(), 1);
        assert_eq!(gated[0].n_cases, 3);
        assert_eq!(gated[0].n_controls, 1);
        assert!(gated[0].case_threshold.is_none());
        assert_eq!(gated[0].control_threshold.unwrap().value, 2);
        let row = gated_phenotype_result(&gated[0], counts["few_controls"].non_null_count);
        assert!(row.offsets_rel_paths.is_empty());
        let message = row.error_message.expect("control skip names the threshold");
        assert!(message.contains("min_control_count=2"), "{message}");
        assert!(
            !message.contains("min_case_count"),
            "a control-only skip does not invent a case threshold: {message}"
        );
    }

    /// Equal to the control threshold is kept. An override of 0 disables
    /// that sample set only.
    #[test]
    fn control_equal_is_kept_and_override_zero_disables_that_sample_set() {
        let counts = binary(&[("pair", &[1.0, 1.0, 0.0, 0.0])]);
        let kept = CaseCountGate::from_case_and_control_pairs(None, [], Some(2), []);
        assert!(resolve_gated_phenotypes(&kept, SAMPLE_SET, &counts).is_empty());
        let disabled = CaseCountGate::from_case_and_control_pairs(
            None,
            [],
            Some(10),
            [(SAMPLE_SET.to_string(), 0)],
        );
        assert!(resolve_gated_phenotypes(&disabled, SAMPLE_SET, &counts).is_empty());
        let other = resolve_gated_phenotypes(&disabled, "EUR", &counts);
        assert_eq!(other.len(), 1);
        assert!(other[0].case_threshold.is_none());
    }
}

#[cfg(test)]
pub(crate) mod degenerate_tests {
    use super::{analysis_data_for_tests, cohort_sample_counts, degenerate_phenotypes};
    use crate::entities::WgrError;
    use empiroar_core::phenotype::DegenerateResponse;
    use std::collections::HashSet;

    /// A single-valued vector of a phenotype the loader called binary is still
    /// binary: one class is absent from this cohort, not from the table.
    #[test]
    fn a_binary_phenotype_with_one_class_in_the_cohort_is_degenerate() {
        let data = analysis_data_for_tests(
            &[
                ("no_cases", &[0.0, 0.0, f64::NAN, 0.0]),
                ("no_controls", &[1.0, 1.0, 1.0]),
                ("healthy", &[0.0, 1.0, 0.0, 1.0]),
            ],
            &[("constant_qt", &[0.0, 0.0, 0.0])],
        );
        let counts = cohort_sample_counts(&data);
        assert_eq!(counts["no_cases"].n_cases, Some(0));
        assert_eq!(counts["no_cases"].n_controls, Some(3));
        assert_eq!(counts["no_cases"].non_null_count, 3);
        assert_eq!(counts["healthy"].n_cases, Some(2));
        assert_eq!(counts["constant_qt"].n_cases, None);

        let declined = degenerate_phenotypes(&counts, "AFR", &[]);
        let ids: Vec<&str> = declined.iter().map(|f| f.phenotype_id.as_str()).collect();
        assert_eq!(ids, ["no_cases", "no_controls"]);
        assert!(matches!(
            declined[0].error,
            WgrError::DegenerateNullModel(DegenerateResponse::NoCases(_))
        ));
        assert!(matches!(
            declined[1].error,
            WgrError::DegenerateNullModel(DegenerateResponse::NoControls(_))
        ));
        let declined_ids: HashSet<&str> = ids.into_iter().collect();
        assert!(!declined_ids.contains("constant_qt"));
    }
}
