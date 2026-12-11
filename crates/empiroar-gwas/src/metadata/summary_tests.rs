use empiroar_repos::sample_intersection::PhenotypeSampleCounts;

use super::super::{GwasRunMetadata, SampleSetMetadata};
use std::sync::Arc;

use crate::entities::{
    GwasErrorKind, GwasErrorPayload, GwasErrorSummary, GwasWorkUnit, PhenotypeRegressionStats,
    RegressionCounts,
};

fn metadata(trait_type: Option<&str>) -> GwasRunMetadata {
    let mut config = crate::test_support::minimal_gwas_config("/out");
    config.trait_type = trait_type.map(str::to_string);
    GwasRunMetadata::without_results(crate::parameter_report::gwas_run_settings(&config))
}

fn phenotype(id: &str, counts: RegressionCounts) -> PhenotypeRegressionStats {
    PhenotypeRegressionStats {
        phenotype_id: id.to_string(),
        results_count: counts.total(),
        counts,
    }
}

fn binary_rows(score: u64, spa: u64) -> RegressionCounts {
    RegressionCounts {
        n_score_tests: score,
        n_spa_tests: spa,
        ..Default::default()
    }
}

fn linear_rows(rows: u64) -> RegressionCounts {
    RegressionCounts {
        n_linear_regressions: rows,
        ..Default::default()
    }
}

fn sample_set(id: &str, phenotype_stats: Vec<PhenotypeRegressionStats>) -> SampleSetMetadata {
    SampleSetMetadata {
        sample_set_id: id.to_string(),
        sample_count: 0,
        file_sample_count: None,
        intersected_sample_count: 0,
        phenotype_sample_counts: Vec::new(),
        sample_set_source_path: None,
        loco_used: false,
        loco_root_resolved_path: None,
        results_count: phenotype_stats.iter().map(|p| p.results_count).sum(),
        results_file_count: 0,
        output_partition_root: String::new(),
        regression_stats: None,
        phenotype_timings: Vec::new(),
        phenotype_stats,
        covariate_missingness: None,
    }
}

fn classify(metadata: &mut GwasRunMetadata, phenotypes: &[(&str, bool)]) {
    metadata.global_sample_intersection.per_phenotype = phenotypes
        .iter()
        .map(|(id, binary)| PhenotypeSampleCounts {
            phenotype_id: id.to_string(),
            non_null_count: 100,
            n_cases: binary.then_some(40),
            n_controls: binary.then_some(60),
        })
        .collect();
}

/// The block without its strategy line, which `resolved_strategy` tests own.
fn body(metadata: &GwasRunMetadata) -> Vec<String> {
    metadata
        .summary_lines()
        .into_iter()
        .filter(|line| !line.starts_with("  strategy: "))
        .collect()
}

#[test]
fn an_auto_detect_run_reports_each_trait_type_that_wrote_rows() {
    let mut metadata = metadata(None);
    classify(&mut metadata, &[("t2d", true), ("ldl", false)]);
    metadata.sample_sets = vec![
        sample_set(
            "EUR",
            vec![
                phenotype("ldl", linear_rows(300)),
                phenotype("t2d", binary_rows(290, 10)),
            ],
        ),
        sample_set(
            "AFR",
            vec![
                phenotype("ldl", linear_rows(200)),
                phenotype("t2d", binary_rows(195, 5)),
            ],
        ),
    ];

    let lines = metadata.summary_lines();
    assert_eq!(lines[0], "GWAS run summary:");
    assert!(
        lines[1].starts_with("  strategy: trait type auto-detect; correction "),
        "{lines:?}"
    );
    assert_eq!(
        &lines[2..],
        [
            "  binary: 2 pairs (1 phenotype, 2 sample sets), 500 rows (ScoreTest 485, SPA 15)",
            "  quantitative: 2 pairs (1 phenotype, 2 sample sets), 500 rows (LinearRegression 500)",
        ]
    );
}

#[test]
fn the_block_does_not_grow_with_phenotypes_or_sample_sets() {
    let run = |n_phenotypes: usize, n_sample_sets: usize| {
        let mut metadata = metadata(Some("binary"));
        let ids: Vec<String> = (0..n_phenotypes).map(|i| format!("p{i}")).collect();
        let classes: Vec<(&str, bool)> = ids.iter().map(|id| (id.as_str(), true)).collect();
        classify(&mut metadata, &classes);
        metadata.sample_sets = (0..n_sample_sets)
            .map(|s| {
                sample_set(
                    &format!("s{s}"),
                    ids.iter()
                        .map(|id| phenotype(id, binary_rows(10, 1)))
                        .collect(),
                )
            })
            .collect();
        metadata.summary_lines()
    };
    let small = run(3, 1);
    let large = run(500, 5);
    assert_eq!(small.len(), large.len());
    assert_eq!(
        large.last().unwrap(),
        "  binary: 2500 pairs (500 phenotypes, 5 sample sets), 27500 rows (ScoreTest 25000, SPA 2500)"
    );
}

/// Pairs are counted as written, not as phenotypes times sample sets: a
/// phenotype that ran in only some sample sets adds only those pairs.
#[test]
fn the_pair_count_follows_the_pairs_that_wrote_rows() {
    let mut metadata = metadata(Some("binary"));
    classify(&mut metadata, &[("t2d", true), ("cad", true), ("ra", true)]);
    metadata.sample_sets = vec![
        sample_set(
            "EUR",
            vec![
                phenotype("ra", binary_rows(1, 0)),
                phenotype("t2d", binary_rows(1, 0)),
            ],
        ),
        sample_set(
            "AFR",
            vec![
                phenotype("cad", binary_rows(1, 0)),
                phenotype("ra", binary_rows(1, 0)),
            ],
        ),
    ];
    assert_eq!(
        body(&metadata)[1],
        "  binary: 4 pairs (3 phenotypes, 2 sample sets), 4 rows (ScoreTest 4)"
    );
}

/// A row whose type has no counter still counts toward the group's rows.
#[test]
fn rows_without_a_type_counter_are_listed_as_other() {
    let mut metadata = metadata(Some("binary"));
    classify(&mut metadata, &[("t2d", true)]);
    let mut t2d = phenotype("t2d", binary_rows(4, 0));
    t2d.results_count = 6;
    metadata.sample_sets = vec![sample_set("EUR", vec![t2d])];
    assert_eq!(
        body(&metadata)[1],
        "  binary: 1 pair (1 phenotype, 1 sample set), 6 rows (ScoreTest 4, other 2)"
    );
}

/// A phenotype the intersection did not classify takes the trait its rows
/// imply.
#[test]
fn an_unclassified_phenotype_follows_its_row_types() {
    let mut metadata = metadata(None);
    metadata.sample_sets = vec![sample_set("EUR", vec![phenotype("bmi", linear_rows(7))])];
    assert_eq!(
        body(&metadata)[1],
        "  quantitative: 1 pair (1 phenotype, 1 sample set), 7 rows (LinearRegression 7)"
    );
}

#[test]
fn a_run_that_wrote_nothing_says_so() {
    assert_eq!(
        body(&metadata(Some("binary"))),
        ["GWAS run summary:", "  rows written: 0"]
    );
}

#[test]
fn filters_and_error_kinds_are_summed_and_listed_when_nonzero() {
    let mut metadata = metadata(Some("binary"));
    metadata.variant_filtering = Some(
        serde_json::from_value(serde_json::json!({
            "variant_qc_active": true,
            "variants_considered_count": 1000,
            "global_target_variants_present": false,
            "sample_set_qc": [
                {"sample_set_id": "EUR", "configured_thresholds": {"variant_list_present": false},
                 "stats": {"total_input": 1000, "passed": 900, "rejected_by_min_mac": 60,
                           "rejected_by_max_mac": 0, "rejected_by_min_maf": 0,
                           "rejected_by_max_maf": 0, "rejected_by_max_missing": 40}},
                {"sample_set_id": "AFR", "configured_thresholds": {"variant_list_present": false},
                 "stats": {"total_input": 1000, "passed": 970, "rejected_by_min_mac": 30,
                           "rejected_by_max_mac": 3, "rejected_by_min_maf": 4,
                           "rejected_by_max_maf": 5, "rejected_by_max_missing": 0}},
                {"sample_set_id": "EAS", "configured_thresholds": {"variant_list_present": false}}
            ],
            "row_effective_mac_filter": [
                {"sample_set_id": "EUR", "dropped_below_min": 12, "dropped_above_max": 0, "total_dropped": 12},
                {"sample_set_id": "AFR", "dropped_below_min": 0, "dropped_above_max": 7, "total_dropped": 7}
            ]
        }))
        .unwrap(),
    );
    metadata.error_summary = Some(error_summary(|builder| {
        builder.record_exception(
            unit("EUR", "t2d", "chr1"),
            GwasErrorKind::SpaCorrectionFailed,
            100,
            None,
        );
        builder.record_exception(
            unit("EUR", "t2d", "chr2"),
            GwasErrorKind::ScoreComputation,
            17,
            None,
        );
        // One gated pair records a diagnostic per chromosome.
        for (sample_set, chrom) in [("EUR", "chr1"), ("EUR", "chr2"), ("AFR", "chr1")] {
            builder.record_diagnostic(
                unit(sample_set, "rare", chrom),
                GwasErrorKind::InsufficientCases,
                GwasErrorPayload::default(),
                None,
            );
        }
    }));

    assert_eq!(
        body(&metadata),
        [
            "GWAS run summary:",
            "  rows written: 0",
            "  variant QC rejected, summed over sample sets: min_mac 90, max_mac 3, min_maf 4, max_maf 5, max_missing 40",
            "  row effective-MAC filter dropped (rows): below_min 12, above_max 7",
            "  exceptions: 117 rows in 2 scopes (score_computation 17, spa_correction_failed 100)",
            "  diagnostics (pairs): insufficient_cases 2",
        ]
    );
}

/// Without a classification or a binary-only counter, untyped rows do not
/// make a phenotype binary.
#[test]
fn an_unclassified_phenotype_with_only_untyped_rows_is_quantitative() {
    let mut metadata = metadata(None);
    let mut bmi = phenotype("bmi", RegressionCounts::default());
    bmi.results_count = 3;
    metadata.sample_sets = vec![sample_set("EUR", vec![bmi])];
    assert_eq!(
        body(&metadata)[1],
        "  quantitative: 1 pair (1 phenotype, 1 sample set), 3 rows (other 3)"
    );
}

#[test]
fn a_binary_group_lists_firth_and_fisher_rows() {
    let mut metadata = metadata(Some("binary"));
    classify(&mut metadata, &[("t2d", true)]);
    let counts = RegressionCounts {
        n_score_tests: 5,
        n_firth_regressions: 2,
        n_fisher_exact: 1,
        ..Default::default()
    };
    metadata.sample_sets = vec![sample_set("EUR", vec![phenotype("t2d", counts)])];
    assert_eq!(
        body(&metadata)[1],
        "  binary: 1 pair (1 phenotype, 1 sample set), 8 rows (ScoreTest 5, FirthRegression 2, FisherExact 1)"
    );
}

/// A `completed_with_failures` run names its failure kinds by pair, and
/// one exception scope is singular.
#[test]
fn failures_are_counted_by_pair_and_a_single_exception_scope_is_singular() {
    let mut metadata = metadata(Some("binary"));
    metadata.error_summary = Some(error_summary(|builder| {
        builder.record_exception(
            unit("EUR", "t2d", "chr1"),
            GwasErrorKind::ScoreComputation,
            4,
            None,
        );
        builder.record_failure(unit("EUR", "t2d", "chr1"), GwasErrorKind::LocoSkip, None);
        builder.record_failure(unit("EUR", "t2d", "chr2"), GwasErrorKind::LocoSkip, None);
        builder.record_failure(
            unit("AFR", "t2d", "chr1"),
            GwasErrorKind::NoResultsEmitted,
            None,
        );
        builder.record_failure(
            unit("AFR", "ldl", "chr1"),
            GwasErrorKind::NoResultsEmitted,
            None,
        );
    }));
    assert_eq!(
        &body(&metadata)[2..],
        [
            "  exceptions: 4 rows in 1 scope (score_computation 4)",
            "  failures (pairs): loco_skip 1, no_results_emitted 2",
        ]
    );
}

fn unit(sample_set: &str, phenotype: &str, chrom: &str) -> GwasWorkUnit {
    GwasWorkUnit::new(
        Arc::from(sample_set),
        Arc::from(phenotype),
        Arc::from(chrom),
    )
}

fn error_summary(
    record: impl FnOnce(
        &mut empiroar_runtime::run_errors::SummaryBuilder<
            GwasWorkUnit,
            GwasErrorKind,
            GwasErrorPayload,
        >,
    ),
) -> GwasErrorSummary {
    let mut builder = empiroar_runtime::run_errors::SummaryBuilder::new();
    record(&mut builder);
    builder.finish()
}
