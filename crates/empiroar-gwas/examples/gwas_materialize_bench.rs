//! Throughput of GWAS result materialization.
//!
//! Times [`ArrowResultRecord::populate_record_batch`] against the canonical
//! physical schema. The mix matches the chr21 ledger: 40% score, 8% Firth,
//! 52% Fisher. Run with `--release`.

use std::sync::Arc;
use std::time::Instant;

use empiroar_gwas::entities::{
    AssociationResult, BinaryContingencyTable, GwasErrorKind, RegressionType, ResultStatus,
    VariantPhenotypePair,
};
use empiroar_gwas::results_repo::ArrowResultRecord;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const BATCH_ROWS: usize = 10_000;
const ITERATIONS: usize = 200;

fn row(rng: &mut StdRng, i: usize) -> AssociationResult {
    let draw = i % 100;
    let (regression_type, error_kind) = if draw < 40 {
        (RegressionType::ScoreTest, None)
    } else if draw < 48 {
        (RegressionType::FirthRegression, None)
    } else {
        (
            RegressionType::FisherExact,
            Some(GwasErrorKind::FirthNonConvergence),
        )
    };
    let phenotype = if i % 2 == 0 { "height" } else { "bmi" };
    let sample_set = if i % 3 == 0 { "eur" } else { "afr" };
    AssociationResult {
        variant_phenotype_pair: VariantPhenotypePair {
            variant_id: format!("chr21:{}:A:G", 10_000_000 + i),
            phenotype_id: Arc::from(phenotype),
        },
        sample_set_id: Arc::from(sample_set),
        chromosome: Arc::from("chr21"),
        position: 10_000_000 + i as u32,
        p_value: rng.gen_range(1e-12..0.5),
        score_p_value: (draw < 48).then(|| rng.gen_range(1e-12..0.5)),
        firth_p_value: (draw >= 40 && draw < 48).then(|| rng.gen_range(1e-12..0.5)),
        spa_p_value: None,
        fe_p_value: (draw >= 48).then(|| rng.gen_range(1e-8..0.5)),
        error_details: error_kind.map(|_| "Firth failed: non-convergence".to_string()),
        error_kind,
        result_status: if error_kind.is_some() {
            ResultStatus::Failed
        } else {
            ResultStatus::Ok
        },
        score_beta: (draw < 48).then(|| rng.gen_range(-1.0..1.0)),
        firth_beta: (draw >= 40 && draw < 48).then(|| rng.gen_range(-1.0..1.0)),
        score_odds_ratio: (draw < 48).then(|| rng.gen_range(0.5..2.0)),
        firth_odds_ratio: (draw >= 40 && draw < 48).then(|| rng.gen_range(0.5..2.0)),
        contingency_odds_ratio: Some(rng.gen_range(0.5..2.0)),
        beta: (draw < 48).then(|| rng.gen_range(-1.0..1.0)),
        standard_error: (draw < 48).then(|| rng.gen_range(0.01..0.2)),
        chi_square: Some(rng.gen_range(0.0..40.0)),
        score_statistic: None,
        score_variance: None,
        regression_type,
        table: BinaryContingencyTable {
            n_alt_cases: rng.gen_range(0..50),
            n_alt_controls: rng.gen_range(0..200),
            n_ref_cases: rng.gen_range(10..500),
            n_ref_controls: rng.gen_range(10..2000),
            n: 1000,
            n_cases: 200,
            n_controls: 800,
            n_alt_alleles: rng.gen_range(1..250),
            n_ref_alleles: rng.gen_range(20..2500),
            min_cell_count: rng.gen_range(0..20),
            n_gt_missing: rng.gen_range(0..30),
        },
        forced_firth: (draw < 10).then_some(false),
        forced_firth_attempted: (draw < 10).then_some(true),
        genotype_recoded: None,
        reoriented: false,
        fisher_route: None,
        alleles: None,
    }
}

fn batch() -> Vec<AssociationResult> {
    let mut rng = StdRng::seed_from_u64(0x6c65_6467);
    (0..BATCH_ROWS).map(|i| row(&mut rng, i)).collect()
}

fn main() {
    let rows = batch();
    let schema = AssociationResult::schema();
    // Warm the allocator and the instruction cache before the timed loop.
    let _ = AssociationResult::populate_record_batch(&rows, &schema).expect("warmup");

    let mut samples = Vec::with_capacity(ITERATIONS);
    for _ in 0..ITERATIONS {
        let started = Instant::now();
        let produced = AssociationResult::populate_record_batch(&rows, &schema).expect("batch");
        let elapsed = started.elapsed();
        assert_eq!(produced.num_rows(), BATCH_ROWS);
        samples.push(elapsed.as_secs_f64());
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = samples[ITERATIONS / 2];
    let rows_per_sec = BATCH_ROWS as f64 / median;
    println!(
        "gwas_materialize_bench rows={BATCH_ROWS} iterations={ITERATIONS} median_s={median:.6} rows_per_s={rows_per_sec:.0}"
    );
}
