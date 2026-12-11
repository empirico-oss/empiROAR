use std::sync::Arc;

use super::*;
use crate::ResultStatus;

pub(super) fn run_vectorized_fisher_exact(
    pair: &VariantPhenotypePair,
    identity: &VariantIdentity,
    table: BinaryContingencyTable,
    reason: Option<GwasError>,
    route: crate::entities::FisherRoute,
    sample_set_id: &Arc<str>,
    flipped: bool,
) -> Result<AssociationResult, String> {
    let p_value = table.fisher_exact_p_value();
    let contingency_or = table.odds_ratio();

    let error_kind = reason.as_ref().map(|f| f.kind());
    let error_details = reason.as_ref().map(|f| f.to_error_details());
    // The headline fields here are blank; `adopt_fisher_headline` is the
    // only transition to a Fisher headline and writes every one of them.
    let mut row = AssociationResult {
        variant_phenotype_pair: pair.clone(),
        sample_set_id: Arc::clone(sample_set_id),
        chromosome: Arc::clone(&identity.chrom),
        position: identity.position,
        chi_square: None,
        score_statistic: None,
        score_variance: None,
        regression_type: RegressionType::None,
        p_value: f64::NAN,
        score_p_value: None,
        firth_p_value: None,
        spa_p_value: None,
        fe_p_value: None,
        error_details,
        error_kind,
        result_status: ResultStatus::Failed,
        score_beta: None,
        firth_beta: None,
        score_odds_ratio: None,
        firth_odds_ratio: None,
        contingency_odds_ratio: contingency_or,
        beta: None,
        standard_error: None,
        table,
        forced_firth: None,
        forced_firth_attempted: None,
        genotype_recoded: Some(flipped),
        reoriented: false,
        fisher_route: None,
        alleles: identity.alleles.clone(),
    };
    row.adopt_fisher_headline(p_value);
    row.stamp_fisher_route(route);
    Ok(row)
}

#[inline]
pub(super) fn emit_fisher_exact_result(
    pair: &VariantPhenotypePair,
    identity: &VariantIdentity,
    table: BinaryContingencyTable,
    reason: Option<GwasError>,
    route: crate::entities::FisherRoute,
    sample_set_id_arc: &Arc<str>,
    _sample_set_id: &str,
    timing_accumulator: &SampleSetTestTimingAccumulator,
    flipped: bool,
) -> Result<AssociationResult, String> {
    let fisher_start = std::time::Instant::now();
    let fisher_result = run_vectorized_fisher_exact(
        pair,
        identity,
        table,
        reason,
        route,
        sample_set_id_arc,
        flipped,
    );
    let fisher_elapsed = fisher_start.elapsed();
    timing_accumulator.add_fisher_contingency_and_pvalue(fisher_elapsed);
    timing_accumulator.add_fisher(fisher_elapsed);
    #[cfg(feature = "otel")]
    empiroar_runtime::telemetry::record_gwas_test_variant_duration(
        _sample_set_id,
        "fisher",
        fisher_elapsed.as_secs_f64(),
    );
    fisher_result
}

#[cfg(test)]
mod tests {
    //! Row-assembly tests for the Fisher-exact emission seam.
    //!
    //! Scope is deliberately the *wrapper*, not the statistic: the p-value
    //! kernel `empiroar_regression::fast_fisher_exact_p_value` carries its own oracle
    //! tests. What is pinned here is that this seam plumbs the kernel output
    //! into both p-value fields, derives `beta` from the contingency odds
    //! ratio, leaves the competing regression statistics unset, and keeps
    //! `error_kind` / `error_details` / `result_status` mutually consistent.
    //!
    //! These paths are covered directly, not only through the end-to-end suite.

    use super::*;

    use empiroar_core::genotype_orientation::DatasetGenotypeCoding;

    use crate::entities::GwasErrorKind;
    use empiroar_regression::fast_fisher_exact_p_value;

    const VARIANT_ID: &str = "chr7:1234:A:G";

    fn build_processor() -> VectorizedBatchProcessor {
        // The Fisher-exact seam only consults the processor for variant
        // identity (which falls back to parsing the id), so no covariates,
        // phenotypes, or null models are required.
        let sample_ids: Vec<String> = (0..20u32).map(|i| format!("s{i}")).collect();
        VectorizedBatchProcessorBuilder::new(
            sample_ids,
            VectorizedBatchConfig::default(),
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor init")
    }

    /// Asymmetric 2x2 with a finite, non-unit odds ratio so `beta` is a
    /// falsifiable value: alt_cases=8, ref_cases=2, alt_controls=1,
    /// ref_controls=9 -> OR = (8*9)/(1*2) = 36.
    fn table() -> BinaryContingencyTable {
        BinaryContingencyTable {
            n_alt_cases: 8,
            n_ref_cases: 2,
            n_alt_controls: 1,
            n_ref_controls: 9,
            n: 20,
            n_cases: 10,
            n_controls: 10,
            n_alt_alleles: 9,
            n_ref_alleles: 11,
            min_cell_count: 1,
            n_gt_missing: 0,
        }
    }

    fn pair() -> VariantPhenotypePair {
        VariantPhenotypePair {
            variant_id: VARIANT_ID.to_string(),
            phenotype_id: Arc::from("phe_fisher"),
        }
    }

    fn identity(processor: &VectorizedBatchProcessor) -> VariantIdentity {
        processor
            .variant_identity(VARIANT_ID)
            .expect("installed or parsed identity")
    }

    fn install_alleles(processor: &VectorizedBatchProcessor, reference: &str, alternate: &str) {
        use crate::string_interner::StringInterner;
        use crate::vectorized_batch_processor::variant_identity::VariantIdentity;
        use empiroar_core::variant_alleles::VariantAlleles;
        use empiroar_genotype_io::genetic_entity_repo::DecodedVariantIdentity;

        let interner = StringInterner::new();
        let decoded = DecodedVariantIdentity {
            chrom: "chr7".to_string(),
            position: 1234,
            alleles: Some(Arc::new(VariantAlleles::new(
                Arc::from(reference),
                Arc::from(alternate),
            ))),
        };
        let identity = VariantIdentity::from_decoded(&decoded, &interner);
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(VARIANT_ID.to_string(), identity);
        processor.set_variant_metadata(Arc::new(metadata));
    }

    fn run(reason: Option<GwasError>, flipped: bool) -> AssociationResult {
        let processor = build_processor();
        install_alleles(&processor, "A", "G");
        let sample_set_id: Arc<str> = Arc::from("all_samples");
        let route = if reason.is_some() {
            crate::entities::FisherRoute::FailedFit
        } else {
            crate::entities::FisherRoute::CalledCell
        };
        let mut row = run_vectorized_fisher_exact(
            &pair(),
            &identity(&processor),
            table(),
            reason,
            route,
            &sample_set_id,
            flipped,
        )
        .expect("fisher-exact row assembly");
        row.finalize_with_fisher_fallback(FisherHeadline::default());
        row
    }

    /// Swapped relative to the tested orientation: stored roar ref is the
    /// allele the unfinalized row would label, and finalize must still
    /// report the tested (roar alt) allele.
    #[test]
    fn swapped_row_reports_tested_allele_as_effect_allele() {
        let processor = build_processor();
        install_alleles(&processor, "G", "A");
        let sample_set_id: Arc<str> = Arc::from("all_samples");
        let mut row = run_vectorized_fisher_exact(
            &pair(),
            &identity(&processor),
            table(),
            None,
            crate::entities::FisherRoute::CalledCell,
            &sample_set_id,
            true,
        )
        .expect("fisher-exact row assembly");

        assert_eq!(row.effect_allele(), Some("G"));
        row.finalize_with_fisher_fallback(FisherHeadline::default());
        assert_eq!(row.effect_allele(), Some("A"));
        assert_eq!(row.other_allele(), Some("G"));
    }

    #[test]
    fn legacy_shard_without_metadata_reports_null_alleles() {
        let processor = build_processor();
        let sample_set_id: Arc<str> = Arc::from("all_samples");
        let mut row = run_vectorized_fisher_exact(
            &pair(),
            &identity(&processor),
            table(),
            None,
            crate::entities::FisherRoute::CalledCell,
            &sample_set_id,
            false,
        )
        .expect("fisher-exact row assembly");
        row.finalize_with_fisher_fallback(FisherHeadline::default());
        assert_eq!(row.effect_allele(), None);
        assert_eq!(row.other_allele(), None);
    }

    #[test]
    fn plumbs_kernel_p_value_into_both_p_value_fields() {
        let t = table();
        let expected = fast_fisher_exact_p_value(
            t.n_alt_cases as i32,
            t.n_ref_cases as i32,
            t.n_alt_controls as i32,
            t.n_ref_controls as i32,
        );

        let row = run(None, false);

        assert!(
            expected.is_finite() && expected > 0.0,
            "fixture must produce a usable p-value, got {expected}"
        );
        assert_eq!(row.p_value, expected);
        assert_eq!(row.fe_p_value, Some(expected));
        assert_eq!(row.regression_type, RegressionType::FisherExact);
    }

    #[test]
    fn derives_beta_from_contingency_odds_ratio() {
        let row = run(None, false);

        let or = row
            .contingency_odds_ratio
            .expect("well-formed table yields an odds ratio");
        assert!((or - 36.0).abs() < 1e-4, "expected OR=36, got {or}");
        let beta = row.beta.expect("finite OR yields a beta");
        assert!(
            (beta - 36.0f32.ln()).abs() < 1e-6,
            "beta must be ln(OR); expected {}, got {beta}",
            36.0f32.ln()
        );
    }

    #[test]
    fn leaves_competing_regression_statistics_unset() {
        let row = run(None, false);

        assert_eq!(row.chi_square, None);
        assert_eq!(row.score_statistic, None);
        assert_eq!(row.score_variance, None);
        assert_eq!(row.score_p_value, None);
        assert_eq!(row.firth_p_value, None);
        assert_eq!(row.spa_p_value, None);
        assert_eq!(row.score_beta, None);
        assert_eq!(row.firth_beta, None);
        assert_eq!(row.score_odds_ratio, None);
        assert_eq!(row.firth_odds_ratio, None);
        assert_eq!(row.standard_error, None);
        assert!(!row.reoriented);
    }

    #[test]
    fn derives_chromosome_and_position_from_variant_id() {
        let row = run(None, false);

        assert_eq!(&*row.chromosome, "chr7");
        assert_eq!(row.position, 1234);
        assert_eq!(&*row.sample_set_id, "all_samples");
        assert_eq!(row.variant_phenotype_pair.variant_id, VARIANT_ID);
    }

    #[test]
    fn without_failure_reason_the_row_is_status_ok() {
        let row = run(None, false);

        assert_eq!(row.error_kind, None);
        assert_eq!(row.error_details, None);
        assert_eq!(row.result_status, ResultStatus::Ok);
    }

    #[test]
    fn a_score_failure_reason_fails_the_row_and_keeps_the_in_memory_p() {
        // The score-Err -> Fisher fallback carries the score failure forward.
        // The in-memory p-value stays finite for internal readers. ScoreComputation
        // describes the promoted Fisher test, so the row is Failed and the
        // Parquet headline is null.
        let reason = GwasError::from_kind(GwasErrorKind::ScoreComputation)
            .with_detail("singular information matrix");

        let row = run(Some(reason), false);

        assert_eq!(row.error_kind, Some(GwasErrorKind::ScoreComputation));
        let details = row.error_details.expect("reason must reach error_details");
        assert!(
            details.contains("singular information matrix"),
            "error_details must carry the supplied detail, got {details:?}"
        );
        assert_eq!(row.result_status, ResultStatus::Failed);
        assert!(row.p_value.is_finite());
        assert_eq!(
            crate::entities::emitted_headline_p_value(
                row.p_value,
                &row.regression_type,
                row.error_kind,
            ),
            None
        );
    }

    #[test]
    fn echoes_the_genotype_recoded_flag() {
        assert_eq!(run(None, true).genotype_recoded, Some(true));
        assert_eq!(run(None, false).genotype_recoded, Some(false));
    }

    #[test]
    fn emit_records_the_measured_duration_in_both_fisher_timing_buckets() {
        let processor = build_processor();
        let sample_set_id: Arc<str> = Arc::from("all_samples");
        let timing = SampleSetTestTimingAccumulator::default();

        let row = emit_fisher_exact_result(
            &pair(),
            &identity(&processor),
            table(),
            None,
            crate::entities::FisherRoute::CalledCell,
            &sample_set_id,
            "all_samples",
            &timing,
            false,
        )
        .expect("fisher-exact row assembly");

        let snapshot = timing.snapshot();
        assert_eq!(snapshot.fisher_count, 1);
        assert_eq!(
            snapshot.fisher_total_ns, snapshot.fisher_contingency_and_pvalue_ns,
            "emit must feed the same measured duration to both fisher buckets"
        );
        assert_eq!(row.regression_type, RegressionType::FisherExact);
    }
}
