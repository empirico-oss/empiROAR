//! Tests for the meta sink pivot, write path, and run outcome.
//!
//! Moved with the stages they lock. Helpers stay here so the parent module
//! does not carry the fixture builder.

use super::*;
use crate::entities::RegressionType;
use crate::meta::contribution::{CohortAdmission, MetaContribution};
use crate::meta::regression_allowlist::RegressionAllowlist;
use std::error::Error;
use std::sync::Mutex;

/// In-memory repository used to assert what reached the sink without
/// spinning up a Parquet writer.
pub(crate) struct RecordingSink {
    pub batches: Mutex<Vec<Vec<MetaResult>>>,
    pub published: Mutex<Vec<String>>,
    pub finalized: Mutex<bool>,
}

impl RecordingSink {
    pub fn new() -> Self {
        Self {
            batches: Mutex::new(Vec::new()),
            published: Mutex::new(Vec::new()),
            finalized: Mutex::new(false),
        }
    }

    pub fn total_records(&self) -> usize {
        self.batches.lock().unwrap().iter().map(Vec::len).sum()
    }

    fn records(&self) -> Vec<MetaResult> {
        self.batches
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .cloned()
            .collect()
    }
}

impl ResultsRepository<MetaResult> for RecordingSink {
    fn store_batch(&self, results: &[MetaResult]) -> Result<(), Box<dyn Error>> {
        self.batches.lock().unwrap().push(results.to_vec());
        Ok(())
    }

    fn on_partition_complete(&self, partition_key: &str) -> Result<(), Box<dyn Error>> {
        self.published
            .lock()
            .unwrap()
            .push(partition_key.to_string());
        Ok(())
    }

    fn finalize(&self) -> Result<(), Box<dyn Error>> {
        *self.finalized.lock().unwrap() = true;
        Ok(())
    }
}

fn cohorts_arc(names: &[&str]) -> Arc<CohortResolver> {
    Arc::new(CohortResolver::new(
        names.iter().map(|s| s.to_string()).collect(),
    ))
}

/// Production list. A test that pools Fisher's exact passes
/// [`RegressionAllowlist::ALL`] to [`make_sink_with`].
fn make_sink(cohorts: &[&str], min: usize, require_all: bool) -> (MetaSink, Arc<RecordingSink>) {
    make_sink_with(cohorts, min, require_all, RegressionAllowlist::DEFAULT)
}

fn make_sink_with(
    cohorts: &[&str],
    min: usize,
    require_all: bool,
    regression_types: RegressionAllowlist,
) -> (MetaSink, Arc<RecordingSink>) {
    make_sink_method(
        cohorts,
        min,
        require_all,
        regression_types,
        crate::meta::IVW_FE_METHOD_DESCRIPTOR,
    )
}

fn make_sink_method(
    cohorts: &[&str],
    min: usize,
    require_all: bool,
    regression_types: RegressionAllowlist,
    method: crate::meta::MetaMethodDescriptor,
) -> (MetaSink, Arc<RecordingSink>) {
    let resolver = cohorts_arc(cohorts);
    let filter = MinCohortFilter {
        min_cohorts: min,
        require_all_cohorts: require_all,
        n_cohorts: resolver.len(),
    };
    let recorder = Arc::new(RecordingSink::new());
    let sink = MetaSink::new(
        method.build_aggregator(resolver.clone()),
        resolver,
        filter,
        recorder.clone() as Arc<dyn ResultsRepository<MetaResult>>,
        regression_types,
    )
    .with_min_cohort_mcc(0);
    (sink, recorder)
}

fn row<'a>(
    sample_set: &'a str,
    phenotype: &'a Arc<str>,
    chrom: &'a Arc<str>,
    variant_id: &'a str,
    beta: Option<f32>,
    se: Option<f32>,
) -> MetaInputRow<'a> {
    MetaInputRow {
        sample_set_id: sample_set,
        variant_id,
        phenotype_id: phenotype,
        chrom,
        position: 10,
        beta,
        standard_error: se,
        chi_square: None,
        regression_type: RegressionType::ScoreTest,
        n_samples: 1000,
        n_cases: 100,
        n_controls: 900,
        n_alt_alleles: 500,
        n_ref_alleles: 1500,
        n_alt_cases: 50,
        n_alt_controls: 450,
        n_ref_cases: 50,
        n_ref_controls: 450,
        min_cell_count: 50,
        p_value: 0.5,
        p_value_absent: false,
        error_kind: None,
        unrecognized_error_kind: false,
        unrecognized_regression_type: false,
        effect_allele: Some(alt_of(variant_id)),
    }
}

/// ALT token of a `chr:pos:ref:alt` fixture id. Not a production parser.
fn alt_of(variant_id: &str) -> &'static str {
    match variant_id.rsplit(':').next() {
        Some("A") => "A",
        Some("C") => "C",
        Some("T") => "T",
        _ => "G",
    }
}

#[test]
fn min_cohort_filter_admits_at_threshold_and_rejects_below() {
    let f = MinCohortFilter {
        min_cohorts: 2,
        require_all_cohorts: false,
        n_cohorts: 3,
    };
    assert!(!f.admits(1));
    assert!(f.admits(2));
    assert!(f.admits(3));
}

#[test]
fn min_cohort_filter_rejects_partial_when_require_all() {
    let f = MinCohortFilter {
        min_cohorts: 2,
        require_all_cohorts: true,
        n_cohorts: 3,
    };
    assert!(!f.admits(2));
    assert!(f.admits(3));
}

#[test]
fn pivot_emits_one_meta_row_per_variant_when_min_cohorts_met() {
    let (mut sink, recorder) = make_sink(&["pop1", "pop2"], 2, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let rows = vec![
        row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.1), Some(0.05)),
        row("pop2", &phe, &chr, "chr1:10:A:G", Some(0.2), Some(0.05)),
    ];
    sink.accept(rows);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_meta_records, 1);
    assert_eq!(counters.n_skipped_min_cohorts, 0);
    assert_eq!(counters.n_dropped_bad_se, 0);
    assert_eq!(counters.n_heterogeneity_computed, 1);
    assert_eq!(recorder.total_records(), 1);
    assert!(*recorder.finalized.lock().unwrap());
}

/// pop2 names a different base than pop1, so it is dropped and the variant
/// falls below `min_cohorts`. A second variant where both name `A` is the
/// inverse-variance pool of those two betas, not a flip.
#[test]
fn a_higher_cohort_with_a_different_allele_is_not_pooled() {
    let (mut sink, recorder) = make_sink(&["pop1", "pop2"], 2, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let mut mismatch_a = row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.4), Some(0.1));
    mismatch_a.effect_allele = Some("A");
    let mut mismatch_b = row("pop2", &phe, &chr, "chr1:10:A:G", Some(-0.4), Some(0.1));
    mismatch_b.effect_allele = Some("G");
    let mut shared_a = row("pop1", &phe, &chr, "chr1:20:A:C", Some(0.1), Some(0.05));
    shared_a.effect_allele = Some("A");
    let mut shared_b = row("pop2", &phe, &chr, "chr1:20:A:C", Some(0.3), Some(0.05));
    shared_b.effect_allele = Some("A");
    sink.accept(vec![mismatch_a, mismatch_b, shared_a, shared_b]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_allele_mismatch, 1);
    assert_eq!(counters.n_meta_records, 1);
    let rows = recorder.records();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].variant_id.as_ref(), "chr1:20:A:C");
    assert_eq!(rows[0].n_studies, 2);
    // Equal SE: the pool is the mean, not a sign flip of either beta.
    assert!(
        (rows[0].meta_beta - 0.2).abs() < 1e-6,
        "{}",
        rows[0].meta_beta
    );
}

/// pop2 arrives first with `G`. The reference is the lowest cohort's `A`, so
/// pop1 and pop3 pool and pop2 is dropped.
#[test]
fn the_lowest_cohort_allele_is_the_reference_when_a_higher_cohort_arrives_first() {
    let (mut sink, recorder) = make_sink(&["pop1", "pop2", "pop3"], 2, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let mut first = row("pop2", &phe, &chr, "chr1:10:A:G", Some(-0.4), Some(0.1));
    first.effect_allele = Some("G");
    let mut highest = row("pop3", &phe, &chr, "chr1:10:A:G", Some(0.3), Some(0.05));
    highest.effect_allele = Some("A");
    let mut lowest = row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.1), Some(0.05));
    lowest.effect_allele = Some("A");
    sink.accept(vec![first, highest, lowest]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_allele_mismatch, 1);
    let rows = recorder.records();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].cohorts_included, "pop1,pop3");
    assert!(
        (rows[0].meta_beta - 0.2).abs() < 1e-6,
        "{}",
        rows[0].meta_beta
    );
}

/// A null headline is not a contributor, so its allele does not constrain a
/// pair that names a different base. A no-beta row is the same non-contributor.
#[test]
fn a_dropped_headline_does_not_constrain_the_allele() {
    let (mut sink, recorder) = make_sink(&["popA", "popB", "popC"], 2, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let mut dropped = row("popA", &phe, &chr, "chr1:10:A:G", Some(0.9), Some(0.1));
    dropped.effect_allele = Some("G");
    dropped.p_value = f64::NAN;
    let mut no_beta = row("popA", &phe, &chr, "chr1:30:A:G", Some(f32::NAN), Some(0.1));
    no_beta.effect_allele = Some("G");
    let mut left = row("popB", &phe, &chr, "chr1:10:A:G", Some(0.1), Some(0.05));
    left.effect_allele = Some("A");
    let mut right = row("popC", &phe, &chr, "chr1:10:A:G", Some(0.3), Some(0.05));
    right.effect_allele = Some("A");
    let mut low = row("popB", &phe, &chr, "chr1:30:A:G", Some(0.2), Some(0.05));
    low.effect_allele = Some("A");
    low.min_cell_count = 0;
    let mut pooled = row("popC", &phe, &chr, "chr1:30:A:G", Some(0.2), Some(0.05));
    pooled.effect_allele = Some("A");
    sink.min_cohort_mcc = 5;
    sink.accept(vec![dropped, no_beta, left, right, low, pooled]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_allele_mismatch, 0);
    assert_eq!(counters.n_dropped_null_headline, 1);
    assert!(counters.n_excluded_low_mcc >= 1);
    let rows = recorder.records();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].variant_id.as_ref(), "chr1:10:A:G");
    assert_eq!(rows[0].n_studies, 2);
    assert!(
        (rows[0].meta_beta - 0.2).abs() < 1e-6,
        "{}",
        rows[0].meta_beta
    );
}

/// Admission MCC and MAC drop a cohort before it can set the reference.
/// Two later cohorts that name a different base are pooled.
#[test]
fn an_admission_drop_does_not_constrain_the_allele() {
    let (sink, recorder) = make_sink(&["popA", "popB", "popC"], 2, false);
    let mut sink =
        sink.with_cohort_admission(crate::meta::contribution::CohortAdmission::new(5, 100));
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let mut low_mcc = row("popA", &phe, &chr, "chr1:10:A:G", Some(0.9), Some(0.1));
    low_mcc.effect_allele = Some("G");
    low_mcc.min_cell_count = 1;
    let mut left = row("popB", &phe, &chr, "chr1:10:A:G", Some(0.1), Some(0.05));
    left.effect_allele = Some("A");
    let mut right = row("popC", &phe, &chr, "chr1:10:A:G", Some(0.3), Some(0.05));
    right.effect_allele = Some("A");
    let mut low_mac = row("popA", &phe, &chr, "chr1:40:A:G", Some(0.9), Some(0.1));
    low_mac.effect_allele = Some("G");
    low_mac.n_alt_alleles = 1;
    low_mac.n_ref_alleles = 40;
    let mut mac_left = row("popB", &phe, &chr, "chr1:40:A:G", Some(0.2), Some(0.05));
    mac_left.effect_allele = Some("A");
    let mut mac_right = row("popC", &phe, &chr, "chr1:40:A:G", Some(0.2), Some(0.05));
    mac_right.effect_allele = Some("A");
    sink.accept(vec![low_mcc, left, right, low_mac, mac_left, mac_right]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_allele_mismatch, 0);
    assert_eq!(counters.n_dropped_min_mcc, 1);
    assert_eq!(counters.n_dropped_min_mac, 1);
    let mut ids: Vec<_> = recorder
        .records()
        .iter()
        .map(|record| record.variant_id.to_string())
        .collect();
    ids.sort();
    assert_eq!(
        ids,
        vec!["chr1:10:A:G".to_string(), "chr1:40:A:G".to_string()]
    );
}

/// Duplicate rows for the SAME cohort (e.g. replay against a non-compacted
/// / legacy `append-naive` GWAS tree where one partition leaf holds several
/// parquet files repeating a variant) must be collapsed to a single
/// contribution: the cohort must not be inverse-variance weighted twice,
/// `n_studies` must count distinct cohorts, and the dropped rows are
/// counted in `n_dropped_duplicate_cohort`. Regression test for the
/// double-weighting bug.
#[test]
fn duplicate_same_cohort_rows_are_deduped_not_double_weighted() {
    let (mut sink, recorder) = make_sink(&["pop1", "pop2"], 2, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    // pop1 appears TWICE for the same variant (identical stats, as a real
    // recomputed duplicate would be); pop2 once.
    let rows = vec![
        row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.1), Some(0.05)),
        row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.1), Some(0.05)),
        row("pop2", &phe, &chr, "chr1:10:A:G", Some(0.2), Some(0.05)),
    ];
    sink.accept(rows);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();

    assert_eq!(counters.n_meta_records, 1);
    assert_eq!(
        counters.n_dropped_duplicate_cohort, 1,
        "the extra pop1 row must be dropped as a duplicate cohort"
    );

    let batches = recorder.batches.lock().unwrap();
    let result = &batches[0][0];
    // Two DISTINCT cohorts, not three raw contributions.
    assert_eq!(result.n_studies, 2, "n_studies must count distinct cohorts");
    assert_eq!(result.cohorts_included, "pop1,pop2");

    // Pooled estimate must equal the un-duplicated two-cohort IVW:
    // w1=w2=1/0.05^2=400; beta=(400*0.1 + 400*0.2)/800 = 0.15;
    // se=sqrt(1/800)=0.035355. If pop1 were double-weighted (w=800 vs 400)
    // beta would be pulled toward 0.1333 and se toward sqrt(1/1200).
    assert!(
        (result.meta_beta - 0.15).abs() < 1e-6,
        "meta_beta {} should be the un-double-weighted 0.15",
        result.meta_beta
    );
    assert!(
        (result.meta_se - (1.0f32 / 800.0).sqrt()).abs() < 1e-6,
        "meta_se {} should reflect two cohorts, not a triple-weighted pool",
        result.meta_se
    );
}

/// A variant that is duplicated within a single cohort and has no second
/// distinct cohort must still be gated out by `min_cohorts`: the duplicate
/// count must not let a one-cohort variant masquerade as meeting the gate.
#[test]
fn duplicate_within_one_cohort_does_not_satisfy_min_cohorts() {
    let (mut sink, recorder) = make_sink(&["pop1", "pop2"], 2, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    // pop1 twice, no pop2 -> only one distinct cohort.
    let rows = vec![
        row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.1), Some(0.05)),
        row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.1), Some(0.05)),
    ];
    sink.accept(rows);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();

    assert_eq!(counters.n_dropped_duplicate_cohort, 1);
    assert_eq!(
        counters.n_meta_records, 0,
        "one distinct cohort must not satisfy min_cohorts=2 via a duplicate"
    );
    assert_eq!(counters.n_skipped_min_cohorts, 1);
    assert_eq!(recorder.total_records(), 0);
}

/// A duplicate whose recomputed statistics are identical (the intended
/// pre-compaction case) is dropped but is NOT counted as divergent: the
/// retained value equals the dropped one, so the pool is value-preserving.
#[test]
fn identical_duplicate_cohort_is_not_flagged_divergent() {
    let (mut sink, _recorder) = make_sink(&["pop1", "pop2"], 2, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let rows = vec![
        row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.1), Some(0.05)),
        row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.1), Some(0.05)),
        row("pop2", &phe, &chr, "chr1:10:A:G", Some(0.2), Some(0.05)),
    ];
    sink.accept(rows);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_duplicate_cohort, 1);
    assert_eq!(
        counters.n_duplicate_cohort_divergent, 0,
        "identical recomputed duplicates must not be flagged divergent"
    );
}

/// A duplicate that carries a DIFFERENT beta/se for the same cohort (output
/// dir reused across differing runs, legacy `append-naive` output) violates
/// the value-preservation premise. The row is still collapsed to one, the
/// duplicate with the smaller standard error survives in either arrival
/// order, and the divergence is counted.
#[test]
fn divergent_duplicate_cohort_is_counted_separately() {
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    // pop1 appears twice with DIVERGENT stats; pop2 once. The precise pop1
    // row has the larger beta, so a beta-first order would keep the other.
    let precise = (Some(0.30), Some(0.05));
    let noisy = (Some(0.10), Some(0.07));
    for (first, second) in [(precise, noisy), (noisy, precise)] {
        let (mut sink, recorder) = make_sink(&["pop1", "pop2"], 2, false);
        let rows = vec![
            row("pop1", &phe, &chr, "chr1:10:A:G", first.0, first.1),
            row("pop1", &phe, &chr, "chr1:10:A:G", second.0, second.1),
            row("pop2", &phe, &chr, "chr1:10:A:G", Some(0.20), Some(0.05)),
        ];
        sink.accept(rows);
        sink.flush_block().unwrap();
        let counters = sink.finalize().unwrap();

        assert_eq!(counters.n_meta_records, 1);
        assert_eq!(
            counters.n_dropped_duplicate_cohort, 1,
            "the extra pop1 row is still collapsed"
        );
        assert_eq!(
            counters.n_duplicate_cohort_divergent, 1,
            "the dropped pop1 row carried divergent beta/se and must be counted"
        );

        // pop1 keeps (0.30, 0.05); the pool is the two-cohort IVW of
        // (0.30, 0.05) and (0.20, 0.05), i.e. beta=0.25. Keeping the noisy
        // row would give (400*0.20 + 204.08*0.10) / 604.08 = 0.166.
        let batches = recorder.batches.lock().unwrap();
        let result = &batches[0][0];
        assert_eq!(result.n_studies, 2);
        assert!(
            (result.meta_beta - 0.25).abs() < 1e-6,
            "meta_beta {} should reflect the retained pop1 row (beta=0.30, se=0.05)",
            result.meta_beta
        );
    }
}

/// `dedup_collapse_cohorts` must retain the first element of each equal
/// `cohort_idx` run, preserve ascending order of the surviving distinct
/// cohorts, and count only value-divergent drops. Covers a run of three
/// (two dropped, one divergent) to pin the in-place compaction.
#[test]
fn dedup_collapse_cohorts_retains_first_and_counts_divergence() {
    fn contrib(cohort_idx: u16, beta: f32, se: f32) -> MetaContribution {
        MetaContribution {
            cohort_idx,
            beta,
            se,
            n_samples: 1000,
            n_cases: 100,
            n_controls: 900,
            n_alt_alleles: 500,
            n_ref_alleles: 1500,
            regression_type: RegressionType::ScoreTest,
            min_cell_count: 50,
        }
    }
    // Pre-sorted by cohort_idx: cohort 0 run of three (identical, then a
    // divergent third), cohort 1 once, cohort 2 run of two (identical).
    let mut contribs = vec![
        contrib(0, 0.10, 0.05),
        contrib(0, 0.10, 0.05),
        contrib(0, 0.99, 0.05),
        contrib(1, 0.20, 0.06),
        contrib(2, 0.30, 0.07),
        contrib(2, 0.30, 0.07),
    ];
    let divergent = super::pivot::dedup_collapse_cohorts(&mut contribs);

    let kept: Vec<(u16, f32)> = contribs.iter().map(|c| (c.cohort_idx, c.beta)).collect();
    assert_eq!(
        kept,
        vec![(0, 0.10), (1, 0.20), (2, 0.30)],
        "one row per cohort, first-of-run retained, ascending order preserved"
    );
    assert_eq!(
        divergent, 1,
        "only the beta=0.99 drop diverged from the retained cohort-0 row"
    );
}

#[test]
fn pivot_skips_variant_when_min_cohorts_not_met() {
    let (mut sink, _recorder) = make_sink(&["pop1", "pop2", "pop3"], 3, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let rows = vec![
        row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.1), Some(0.05)),
        row("pop2", &phe, &chr, "chr1:10:A:G", Some(0.2), Some(0.05)),
    ];
    sink.accept(rows);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_meta_records, 0);
    assert_eq!(counters.n_skipped_min_cohorts, 1);
}

/// `full` pools all three cohorts. `reduced` lacks pop2, as a GWAS that
/// loco-skipped pop2 writes. `lonely` has only pop3, below `min_cohorts`,
/// and is still listed. A rejected row does not count as a contribution.
#[test]
fn cohort_coverage_lists_each_phenotypes_missing_cohorts() {
    let cohorts = ["pop1", "pop2", "pop3"];
    let (mut sink, _recorder) = make_sink(&cohorts, 2, false);
    let chr: Arc<str> = Arc::from("chr1");
    let full: Arc<str> = Arc::from("full");
    let reduced: Arc<str> = Arc::from("reduced");
    let lonely: Arc<str> = Arc::from("lonely");
    let variant = "chr1:10:A:G";
    let mut rows: Vec<MetaInputRow<'_>> = cohorts
        .iter()
        .map(|set| row(set, &full, &chr, variant, Some(0.1), Some(0.05)))
        .collect();
    rows.push(row("pop1", &reduced, &chr, variant, Some(0.1), Some(0.05)));
    rows.push(row("pop3", &reduced, &chr, variant, Some(0.2), Some(0.05)));
    rows.push(row("pop2", &reduced, &chr, "chr1:20:A:G", Some(0.2), None));
    rows.push(row("pop3", &lonely, &chr, variant, Some(0.1), Some(0.05)));
    sink.accept(rows);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();

    let owned: Vec<String> = cohorts.iter().map(|c| c.to_string()).collect();
    let coverage: Vec<(String, u32, Vec<String>)> = counters
        .cohort_coverage
        .per_phenotype(&owned)
        .into_iter()
        .map(|entry| {
            (
                entry.phenotype_id,
                entry.n_cohorts_contributing,
                entry.cohorts_missing,
            )
        })
        .collect();
    let missing = |ids: &[&str]| ids.iter().map(|id| id.to_string()).collect::<Vec<_>>();
    assert_eq!(
        coverage,
        [
            ("full".to_string(), 3, missing(&[])),
            ("lonely".to_string(), 1, missing(&["pop1", "pop2"])),
            ("reduced".to_string(), 2, missing(&["pop2"])),
        ]
    );
    assert_eq!(counters.n_skipped_min_cohorts, 1);
}

/// pop2 names another allele than pop1 on the only variant, so it is not
/// pooled and does not count as contributing.
#[test]
fn an_allele_mismatched_cohort_is_missing_from_cohort_coverage() {
    let (mut sink, _recorder) = make_sink(&["pop1", "pop2"], 2, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let mut reference = row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.4), Some(0.1));
    reference.effect_allele = Some("A");
    let mut mismatched = row("pop2", &phe, &chr, "chr1:10:A:G", Some(-0.4), Some(0.1));
    mismatched.effect_allele = Some("G");
    sink.accept(vec![reference, mismatched]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();

    assert_eq!(counters.n_allele_mismatch, 1);
    let coverage = counters
        .cohort_coverage
        .per_phenotype(&["pop1".to_string(), "pop2".to_string()]);
    assert_eq!(coverage.len(), 1);
    assert_eq!(coverage[0].n_cohorts_contributing, 1);
    assert_eq!(coverage[0].cohorts_missing, ["pop2"]);
}

#[test]
fn cohort_coverage_unions_a_revisited_phenotype_and_a_merged_group() {
    let cohorts: Vec<String> = ["c0", "c1", "c2"].map(String::from).to_vec();
    let a: Arc<str> = Arc::from("a");
    let b: Arc<str> = Arc::from("b");
    let mut coverage = CohortCoverage::default();
    coverage.observe(&a, 0b001);
    coverage.observe(&b, 0b010);
    coverage.observe(&Arc::from("a"), 0b100);
    let mut other = CohortCoverage::default();
    other.observe(&b, 0b001);
    let mut counters = MetaCounters {
        cohort_coverage: coverage,
        ..MetaCounters::default()
    };
    counters.merge_from(&MetaCounters {
        cohort_coverage: other,
        ..MetaCounters::default()
    });
    let summary: Vec<(String, u32, Vec<String>)> = counters
        .cohort_coverage
        .per_phenotype(&cohorts)
        .into_iter()
        .map(|e| (e.phenotype_id, e.n_cohorts_contributing, e.cohorts_missing))
        .collect();
    assert_eq!(
        summary,
        [
            ("a".to_string(), 2, vec!["c1".to_string()]),
            ("b".to_string(), 2, vec!["c2".to_string()]),
        ]
    );
}

#[test]
fn require_all_cohorts_filters_partial_variants() {
    let (mut sink, _recorder) = make_sink(&["pop1", "pop2", "pop3"], 2, true);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let rows = vec![
        row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.1), Some(0.05)),
        row("pop2", &phe, &chr, "chr1:10:A:G", Some(0.2), Some(0.05)),
    ];
    sink.accept(rows);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_meta_records, 0);
    assert_eq!(counters.n_skipped_min_cohorts, 1);
}

#[test]
fn unknown_cohort_id_is_silently_dropped() {
    let (mut sink, _recorder) = make_sink(&["pop1", "pop2"], 2, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let rows = vec![
        row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.1), Some(0.05)),
        row("pop2", &phe, &chr, "chr1:10:A:G", Some(0.2), Some(0.05)),
        row("popX", &phe, &chr, "chr1:10:A:G", Some(0.3), Some(0.05)),
    ];
    sink.accept(rows);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_meta_records, 1);
}

#[test]
fn rows_with_beta_but_unusable_se_are_counted_and_absent_from_pivot() {
    // Non-FE rows carrying a finite beta but a zero SE cannot be pooled,
    // so both are counted in n_dropped_no_usable_se and no meta row is
    // emitted.
    let (mut sink, _recorder) = make_sink(&["pop1", "pop2"], 2, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let rows = vec![
        row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.1), Some(0.0)),
        row("pop2", &phe, &chr, "chr1:10:A:G", Some(0.2), Some(0.0)),
    ];
    sink.accept(rows);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_meta_records, 0);
    assert_eq!(counters.n_skipped_min_cohorts, 0);
    assert_eq!(counters.n_dropped_bad_se, 0);
    assert_eq!(counters.n_dropped_no_usable_se, 2);
}

/// A saturated 2x2 has a zero cell. With the gate on it is
/// `n_excluded_low_mcc` and the saturated counter stays quiet. With the
/// gate off it is `n_dropped_saturated_fisher_exact`, not a missing beta
/// and not a missing SE.
#[test]
fn saturated_fisher_exact_row_is_counted_separately_not_silently_dropped() {
    let (mut sink, recorder) =
        make_sink_with(&["pop1", "pop2"], 1, false, RegressionAllowlist::ALL);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    // Non-degenerate cells with a zero alt-control count: OR saturates to
    // +inf, so the emitter would set beta = ln(OR) = +inf.
    let mut fe = row("pop1", &phe, &chr, "chr1:10:A:G", Some(f32::INFINITY), None);
    fe.regression_type = RegressionType::FisherExact;
    fe.n_alt_cases = 5;
    fe.n_alt_controls = 0;
    fe.n_ref_cases = 0;
    fe.n_ref_controls = 20;
    sink.accept(vec![fe]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_saturated_fisher_exact, 1);
    assert_eq!(counters.n_excluded_low_mcc, 0);
    assert_eq!(counters.n_dropped_no_usable_se, 0);
    assert_eq!(counters.n_dropped_null_headline, 0);
    assert_eq!(counters.n_meta_records, 0);
    assert_eq!(recorder.total_records(), 0);
}

fn admitted<'a>(
    sample_set: &'a str,
    phenotype: &'a Arc<str>,
    chrom: &'a Arc<str>,
    variant_id: &'a str,
) -> MetaInputRow<'a> {
    let mut row = row(
        sample_set,
        phenotype,
        chrom,
        variant_id,
        Some(0.1),
        Some(0.05),
    );
    row.min_cell_count = 10;
    row.n_alt_alleles = 200;
    row.n_ref_alleles = 1800;
    row.p_value = 0.01;
    row
}

/// Production wiring always passes a policy. Tests that pin the
/// admission leave the sink at [`CohortAdmission::OFF`].
fn with_admission(mut sink: MetaSink, admission: CohortAdmission) -> MetaSink {
    sink.cohort_admission = admission;
    sink
}

/// Production defaults drop on MAC before classify. A Firth row that
/// fails the gate must not recompute a pooling SE.
#[test]
fn production_admission_drops_before_classify_allocates_a_contribution() {
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let admission = CohortAdmission::new(0, 100);

    let (sink, _) = make_sink(&["pop1", "pop2"], 1, false);
    let mut sink = with_admission(sink, admission);
    let mut low_mac = admitted("pop1", &phe, &chr, "chr1:10:A:G");
    low_mac.regression_type = RegressionType::FirthRegression;
    low_mac.n_alt_alleles = 50;
    low_mac.n_ref_alleles = 1950;
    low_mac.p_value = 0.9;
    sink.accept(vec![low_mac]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mac, 1);
    assert_eq!(counters.n_dropped_min_mcc, 0);
    assert_eq!(counters.n_firth_se_recomputed, 0);
    assert_eq!(counters.n_dropped_no_usable_se, 0);
    assert_eq!(counters.n_meta_records, 0);

    let (sink, _) = make_sink(&["pop1", "pop2"], 1, false);
    let mut sink = with_admission(sink, admission);
    let mut high_p = admitted("pop1", &phe, &chr, "chr1:11:A:G");
    high_p.n_alt_alleles = 100;
    high_p.n_ref_alleles = 1900;
    high_p.p_value = 0.9;
    sink.accept(vec![high_p]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mac, 0);
    assert_eq!(counters.n_dropped_min_mcc, 0);
    assert_eq!(counters.n_firth_se_recomputed, 0);
    assert_eq!(counters.n_dropped_no_usable_se, 0);
    assert_eq!(counters.n_meta_records, 1);
}

#[test]
fn pivot_drops_mcc_below_the_gate_and_admits_the_boundary() {
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let admission = CohortAdmission::new(5, 0);
    let (sink, _) = make_sink(&["pop1", "pop2"], 1, false);
    let mut sink = with_admission(sink, admission);
    let mut sparse = admitted("pop1", &phe, &chr, "chr1:10:A:G");
    sparse.min_cell_count = 4;
    sink.accept(vec![sparse]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mcc, 1);
    assert_eq!(counters.n_meta_records, 0);

    let (sink, recorder) = make_sink(&["pop1", "pop2"], 1, false);
    let mut sink = with_admission(sink, admission);
    let mut boundary = admitted("pop1", &phe, &chr, "chr1:10:A:G");
    boundary.min_cell_count = 5;
    sink.accept(vec![boundary]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mcc, 0);
    assert_eq!(counters.n_meta_records, 1);
    assert_eq!(recorder.total_records(), 1);
}

#[test]
fn pivot_drops_mac_below_one_hundred_and_admits_the_boundary() {
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let admission = CohortAdmission::new(0, 100);
    let (sink, _) = make_sink(&["pop1", "pop2"], 1, false);
    let mut sink = with_admission(sink, admission);
    let mut low = admitted("pop1", &phe, &chr, "chr1:10:A:G");
    low.n_alt_alleles = 99;
    low.n_ref_alleles = 1901;
    sink.accept(vec![low]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mac, 1);
    assert_eq!(counters.n_meta_records, 0);

    let (sink, _) = make_sink(&["pop1", "pop2"], 1, false);
    let mut sink = with_admission(sink, admission);
    let mut boundary = admitted("pop1", &phe, &chr, "chr1:10:A:G");
    boundary.n_alt_alleles = 100;
    boundary.n_ref_alleles = 1900;
    sink.accept(vec![boundary]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mac, 0);
    assert_eq!(counters.n_meta_records, 1);
}

/// MAC is `min(n_alt_alleles, n_ref_alleles)`. A large alt count with a
/// ref count one below the gate is still below the gate.
#[test]
fn pivot_drops_when_ref_count_is_the_minor_allele_below_min_mac() {
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let admission = CohortAdmission::new(0, 100);
    let (sink, _) = make_sink(&["pop1", "pop2"], 1, false);
    let mut sink = with_admission(sink, admission);
    let mut low_ref = admitted("pop1", &phe, &chr, "chr1:10:A:G");
    low_ref.n_alt_alleles = 1901;
    low_ref.n_ref_alleles = 99;
    sink.accept(vec![low_ref]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mac, 1);
    assert_eq!(counters.n_meta_records, 0);

    let (sink, _) = make_sink(&["pop1", "pop2"], 1, false);
    let mut sink = with_admission(sink, admission);
    let mut boundary = admitted("pop1", &phe, &chr, "chr1:10:A:G");
    boundary.n_alt_alleles = 1901;
    boundary.n_ref_alleles = 100;
    sink.accept(vec![boundary]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mac, 0);
    assert_eq!(counters.n_meta_records, 1);
}

/// Admission does not read the headline. A non-significant or negative
/// headline with enough MAC is still a contribution.
#[test]
fn pivot_pools_a_non_significant_or_negative_headline() {
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    for p_value in [0.05 + f64::EPSILON, 0.9, -0.01] {
        let (sink, _) = make_sink(&["pop1", "pop2"], 1, false);
        let mut sink = with_admission(sink, CohortAdmission::new(0, 100));
        let mut row = admitted("pop1", &phe, &chr, "chr1:10:A:G");
        row.p_value = p_value;
        sink.accept(vec![row]);
        sink.flush_block().unwrap();
        let counters = sink.finalize().unwrap();
        assert_eq!(counters.n_dropped_min_mac, 0, "{p_value}");
        assert_eq!(counters.n_dropped_null_headline, 0, "{p_value}");
        assert_eq!(counters.n_meta_records, 1, "{p_value}");
    }
}

#[test]
fn a_row_failing_mcc_and_mac_increments_only_the_mcc_counter() {
    let (sink, _) = make_sink(&["pop1", "pop2"], 1, false);
    let mut sink = with_admission(sink, CohortAdmission::new(5, 100));
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let mut row = admitted("pop1", &phe, &chr, "chr1:10:A:G");
    row.min_cell_count = 4;
    row.n_alt_alleles = 10;
    row.n_ref_alleles = 1990;
    row.p_value = 0.9;
    sink.accept(vec![row]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mcc, 1);
    assert_eq!(counters.n_dropped_min_mac, 0);
    assert_eq!(counters.n_meta_records, 0);
}

#[test]
fn a_variant_whose_only_strong_cohort_fails_a_row_gate_is_skipped() {
    let (sink, recorder) = make_sink(&["pop1", "pop2"], 2, false);
    let mut sink = with_admission(sink, CohortAdmission::new(0, 100));
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let mut strong = admitted("pop1", &phe, &chr, "chr1:10:A:G");
    strong.n_alt_alleles = 50;
    strong.n_ref_alleles = 1950;
    let weak = admitted("pop2", &phe, &chr, "chr1:10:A:G");
    sink.accept(vec![strong, weak]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mac, 1);
    assert_eq!(counters.n_skipped_min_cohorts, 1);
    assert_eq!(counters.n_meta_records, 0);
    assert_eq!(recorder.total_records(), 0);
}

#[test]
fn cohort_admission_off_pools_a_row_the_defaults_would_drop() {
    let (mut sink, recorder) = make_sink(&["pop1", "pop2"], 1, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let mut row = admitted("pop1", &phe, &chr, "chr1:10:A:G");
    row.n_alt_alleles = 10;
    row.n_ref_alleles = 1990;
    row.p_value = 0.9;
    sink.accept(vec![row]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mcc, 0);
    assert_eq!(counters.n_dropped_min_mac, 0);
    assert_eq!(counters.n_meta_records, 1);
    assert_eq!(recorder.total_records(), 1);
}

/// The absent-column sentinel `1.0` is a contribution when MCC and MAC
/// admit the row.
#[test]
fn absent_column_sentinel_is_not_an_admission_drop() {
    let (sink, _) = make_sink(&["pop1", "pop2"], 1, false);
    let mut sink = with_admission(sink, CohortAdmission::new(0, 100));
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let mut row = admitted("pop1", &phe, &chr, "chr1:10:A:G");
    row.p_value = 1.0;
    row.p_value_absent = true;
    sink.accept(vec![row]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mac, 0);
    assert_eq!(counters.n_dropped_null_headline, 0);
    assert_eq!(counters.n_meta_records, 1);
}

#[test]
fn emitted_meta_mcc_and_meta_mac_ignore_the_dropped_cohort() {
    let (sink, recorder) = make_sink(&["pop1", "pop2"], 1, false);
    let mut sink = with_admission(sink, CohortAdmission::new(0, 100));
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let mut dropped = admitted("pop1", &phe, &chr, "chr1:10:A:G");
    dropped.min_cell_count = 2;
    dropped.n_alt_alleles = 20;
    dropped.n_ref_alleles = 1980;
    let mut pooled = admitted("pop2", &phe, &chr, "chr1:10:A:G");
    pooled.min_cell_count = 8;
    pooled.n_alt_alleles = 150;
    pooled.n_ref_alleles = 1850;
    sink.accept(vec![dropped, pooled]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mac, 1);
    assert_eq!(counters.n_meta_records, 1);
    let batches = recorder.batches.lock().unwrap();
    let row = &batches[0][0];
    assert_eq!(row.meta_mcc, 8);
    assert_eq!(row.meta_mac, 150);
    assert_eq!(row.direction, "?+");
}

/// `--min-cohort-mcc` is checked before admission. A row below both that
/// gate and `--min-mcc` increments only `n_excluded_low_mcc`, and a row
/// that clears the earlier gate but fails MAC does not resolve an SE.
#[test]
fn per_cohort_mcc_wins_over_admission_and_does_not_classify() {
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let admission = CohortAdmission::new(5, 100);

    let (mut sink, _) = make_sink(&["pop1", "pop2"], 1, false);
    sink.min_cohort_mcc = 5;
    sink.cohort_admission = admission;
    let mut below_both = admitted("pop1", &phe, &chr, "chr1:10:A:G");
    below_both.regression_type = RegressionType::FirthRegression;
    below_both.standard_error = None;
    below_both.chi_square = None;
    below_both.min_cell_count = 4;
    below_both.n_alt_alleles = 20;
    below_both.n_ref_alleles = 1980;
    sink.accept(vec![below_both]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_excluded_low_mcc, 1);
    assert_eq!(counters.n_dropped_min_mcc, 0);
    assert_eq!(counters.n_dropped_min_mac, 0);
    assert_eq!(counters.n_firth_se_recomputed, 0);
    assert_eq!(counters.n_firth_se_dropped, 0);
    assert_eq!(counters.n_dropped_no_usable_se, 0);
    assert_eq!(counters.n_meta_records, 0);

    let (mut sink, _) = make_sink(&["pop1", "pop2"], 1, false);
    sink.min_cohort_mcc = 5;
    sink.cohort_admission = admission;
    let mut low_mac = admitted("pop1", &phe, &chr, "chr1:11:A:G");
    low_mac.regression_type = RegressionType::FirthRegression;
    low_mac.standard_error = None;
    low_mac.chi_square = None;
    low_mac.min_cell_count = 5;
    low_mac.n_alt_alleles = 20;
    low_mac.n_ref_alleles = 1980;
    sink.accept(vec![low_mac]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_excluded_low_mcc, 0);
    assert_eq!(counters.n_dropped_min_mcc, 0);
    assert_eq!(counters.n_dropped_min_mac, 1);
    assert_eq!(counters.n_firth_se_recomputed, 0);
    assert_eq!(counters.n_firth_se_dropped, 0);
    assert_eq!(counters.n_dropped_no_usable_se, 0);
    assert_eq!(counters.n_meta_records, 0);
}

#[test]
fn gated_saturated_fisher_row_is_low_mcc_only() {
    let (mut sink, _) = make_sink(&["pop1", "pop2"], 1, false);
    sink.min_cohort_mcc = 5;
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let mut fe = row("pop1", &phe, &chr, "chr1:10:A:G", Some(f32::INFINITY), None);
    fe.regression_type = RegressionType::FisherExact;
    fe.min_cell_count = 0;
    sink.accept(vec![fe]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_excluded_low_mcc, 1);
    assert_eq!(counters.n_dropped_saturated_fisher_exact, 0);
    assert_eq!(counters.n_dropped_no_usable_se, 0);
}

/// A blank or unknown replay label is counted even when the cohort is
/// not configured. A known cohort that clears the earlier gates is also
/// `n_dropped_regression_type`.
#[test]
fn unrecognized_label_is_counted_before_admission() {
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");

    let (mut sink, _) = make_sink(&["pop1"], 1, false);
    sink.min_cohort_mcc = 0;
    let mut blank = row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.2), Some(0.05));
    blank.regression_type = RegressionType::None;
    blank.unrecognized_regression_type = true;
    blank.min_cell_count = 10;
    let mut stranger = row("other", &phe, &chr, "chr1:20:A:G", Some(0.2), Some(0.05));
    stranger.regression_type = RegressionType::None;
    stranger.unrecognized_regression_type = true;
    sink.accept(vec![blank, stranger]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_unrecognized_regression_type, 2);
    assert_eq!(counters.n_dropped_regression_type, 1);
    assert_eq!(counters.n_meta_records, 0);
    let warning = counters.unrecognized_regression_type_warning().unwrap();
    assert!(warning.contains("dropped_regression_type"), "{warning}");
    assert!(warning.contains("not pooled"), "{warning}");
}

/// Naming `None` pools a blank replay label on its stored beta and SE.
/// The type counter stays quiet. A row with no usable SE is the SE
/// counter, not a type drop.
#[test]
fn naming_none_pools_an_unrecognized_label() {
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let (mut sink, recorder) = make_sink_with(
        &["pop1", "pop2"],
        1,
        false,
        RegressionAllowlist::parse("ScoreTest,None").expect("labels"),
    );
    sink.min_cohort_mcc = 0;
    let score = row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.2), Some(0.05));
    let mut blank = row("pop2", &phe, &chr, "chr1:10:A:G", Some(0.4), Some(0.05));
    blank.regression_type = RegressionType::None;
    blank.unrecognized_regression_type = true;
    blank.min_cell_count = 10;
    sink.accept(vec![score, blank]);
    sink.flush_block().unwrap();
    let written = recorder.records();
    assert_eq!(written.len(), 1);
    assert_eq!(written[0].n_studies, 2);
    assert!(
        written[0].regression_types.contains("None"),
        "{}",
        written[0].regression_types
    );
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_unrecognized_regression_type, 1);
    assert_eq!(counters.n_dropped_regression_type, 0);
    assert_eq!(counters.n_dropped_no_usable_se, 0);
    assert_eq!(counters.n_meta_records, 1);
    let warning = counters.unrecognized_regression_type_warning().unwrap();
    assert!(
        warning.contains("is pooled when it has a finite beta"),
        "{warning}"
    );

    let (mut no_se, _) = make_sink_with(
        &["pop1"],
        1,
        false,
        RegressionAllowlist::parse("None").expect("labels"),
    );
    no_se.min_cohort_mcc = 0;
    let mut bare = row("pop1", &phe, &chr, "chr1:20:A:G", Some(0.4), None);
    bare.regression_type = RegressionType::None;
    bare.unrecognized_regression_type = true;
    bare.min_cell_count = 10;
    no_se.accept(vec![bare]);
    no_se.flush_block().unwrap();
    let counters = no_se.finalize().unwrap();
    assert_eq!(counters.n_dropped_no_usable_se, 1);
    assert_eq!(counters.n_dropped_regression_type, 0);
    assert_eq!(counters.n_unrecognized_regression_type, 1);
    assert_eq!(counters.n_meta_records, 0);
    let warning = counters
        .unrecognized_regression_type_warning()
        .expect("blank cell with no SE");
    assert!(warning.contains("dropped_no_usable_se"), "{warning}");
    assert!(warning.contains("is not pooled"), "{warning}");

    let (mut no_beta, _) = make_sink_with(
        &["pop1"],
        1,
        false,
        RegressionAllowlist::parse("None").expect("labels"),
    );
    no_beta.min_cohort_mcc = 0;
    let mut missing = row("pop1", &phe, &chr, "chr1:30:A:G", None, Some(0.05));
    missing.regression_type = RegressionType::None;
    missing.unrecognized_regression_type = true;
    missing.min_cell_count = 10;
    no_beta.accept(vec![missing]);
    no_beta.flush_block().unwrap();
    let counters = no_beta.finalize().unwrap();
    assert_eq!(counters.n_dropped_no_usable_se, 0);
    assert_eq!(counters.n_dropped_regression_type, 0);
    assert_eq!(counters.n_unrecognized_regression_type, 1);
    assert_eq!(counters.n_meta_records, 0);
    let warning = counters
        .unrecognized_regression_type_warning()
        .expect("blank cell with no beta");
    assert!(warning.contains("no finite beta"), "{warning}");
    assert!(warning.contains("increments no drop counter"), "{warning}");
}

#[test]
fn unrecognized_warning_follows_the_list_the_sink_was_built_with() {
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");

    let (mut dropped, _) = make_sink(&["pop1"], 1, false);
    dropped.min_cohort_mcc = 0;
    let mut blank = row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.2), Some(0.05));
    blank.regression_type = RegressionType::None;
    blank.unrecognized_regression_type = true;
    blank.min_cell_count = 10;
    dropped.accept(vec![blank]);
    dropped.flush_block().unwrap();
    let counters = dropped.finalize().unwrap();
    let warning = counters
        .unrecognized_regression_type_warning()
        .expect("one blank cell");
    assert!(warning.contains("dropped_regression_type"), "{warning}");
    assert!(
        warning.contains("only after the cell-count and MAC gates admit it"),
        "{warning}"
    );
    assert!(warning.contains("is not pooled"), "{warning}");

    let (mut pooled, _) = make_sink_with(
        &["pop1"],
        1,
        false,
        RegressionAllowlist::parse("None").expect("labels"),
    );
    pooled.min_cohort_mcc = 0;
    let mut named = row("pop1", &phe, &chr, "chr1:20:A:G", Some(0.4), Some(0.05));
    named.regression_type = RegressionType::None;
    named.unrecognized_regression_type = true;
    named.min_cell_count = 10;
    pooled.accept(vec![named]);
    pooled.flush_block().unwrap();
    let counters = pooled.finalize().unwrap();
    let warning = counters
        .unrecognized_regression_type_warning()
        .expect("one blank cell");
    assert!(
        warning.contains("is pooled when it has a finite beta"),
        "{warning}"
    );
    assert!(warning.contains("finite positive SE"), "{warning}");
}

/// A computed `None` row is not a blank cell. The default list drops it
/// after the earlier gates. Naming `None` pools it, and the unrecognized
/// counter stays zero because inline never sets that flag.
#[test]
fn a_computed_none_row_follows_the_list_and_is_not_unrecognized() {
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");

    let (mut dropped, recorder) = make_sink(&["pop1"], 1, false);
    dropped.min_cohort_mcc = 0;
    let mut computed = row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.2), Some(0.05));
    computed.regression_type = RegressionType::None;
    computed.unrecognized_regression_type = false;
    computed.min_cell_count = 10;
    dropped.accept(vec![computed]);
    dropped.flush_block().unwrap();
    let counters = dropped.finalize().unwrap();
    assert_eq!(counters.n_dropped_regression_type, 1);
    assert_eq!(counters.n_unrecognized_regression_type, 0);
    assert_eq!(counters.n_meta_records, 0);
    assert_eq!(recorder.total_records(), 0);
    assert!(counters.unrecognized_regression_type_warning().is_none());

    let (mut pooled, recorder) = make_sink_with(
        &["pop1"],
        1,
        false,
        RegressionAllowlist::parse("None").expect("labels"),
    );
    pooled.min_cohort_mcc = 0;
    let mut named = row("pop1", &phe, &chr, "chr1:20:A:G", Some(0.4), Some(0.05));
    named.regression_type = RegressionType::None;
    named.unrecognized_regression_type = false;
    named.min_cell_count = 10;
    pooled.accept(vec![named]);
    pooled.flush_block().unwrap();
    let written = recorder.records();
    assert_eq!(written.len(), 1);
    assert!(written[0].regression_types.contains("None"));
    let counters = pooled.finalize().unwrap();
    assert_eq!(counters.n_dropped_regression_type, 0);
    assert_eq!(counters.n_unrecognized_regression_type, 0);
    assert_eq!(counters.n_meta_records, 1);
    assert!(counters.unrecognized_regression_type_warning().is_none());

    let (mut no_se, _) = make_sink_with(
        &["pop1"],
        1,
        false,
        RegressionAllowlist::parse("None").expect("labels"),
    );
    no_se.min_cohort_mcc = 0;
    let mut bare = row("pop1", &phe, &chr, "chr1:30:A:G", Some(0.4), None);
    bare.regression_type = RegressionType::None;
    bare.unrecognized_regression_type = false;
    bare.min_cell_count = 10;
    no_se.accept(vec![bare]);
    no_se.flush_block().unwrap();
    let counters = no_se.finalize().unwrap();
    assert_eq!(counters.n_dropped_no_usable_se, 1);
    assert_eq!(counters.n_dropped_regression_type, 0);
    assert_eq!(counters.n_unrecognized_regression_type, 0);
    assert_eq!(counters.n_meta_records, 0);
    assert!(counters.unrecognized_regression_type_warning().is_none());

    let (mut no_beta, _) = make_sink_with(
        &["pop1"],
        1,
        false,
        RegressionAllowlist::parse("None").expect("labels"),
    );
    no_beta.min_cohort_mcc = 0;
    let mut missing = row("pop1", &phe, &chr, "chr1:40:A:G", None, Some(0.05));
    missing.regression_type = RegressionType::None;
    missing.unrecognized_regression_type = false;
    missing.min_cell_count = 10;
    no_beta.accept(vec![missing]);
    no_beta.flush_block().unwrap();
    let counters = no_beta.finalize().unwrap();
    assert_eq!(counters.n_dropped_no_usable_se, 0);
    assert_eq!(counters.n_dropped_regression_type, 0);
    assert_eq!(counters.n_unrecognized_regression_type, 0);
    assert_eq!(counters.n_meta_records, 0);
    assert!(counters.unrecognized_regression_type_warning().is_none());
}

/// The default production list keeps a Fisher's exact row out of the
/// weight. The score cohort still pools. The excluded row does not
/// resolve a Fisher's exact standard error.
#[test]
fn default_allowlist_keeps_fisher_exact_out_of_the_pool() {
    let (mut sink, recorder) = make_sink(&["pop1", "pop2"], 1, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let score = row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.2), Some(0.05));
    let mut fisher = row("pop2", &phe, &chr, "chr1:10:A:G", Some(0.4), None);
    fisher.regression_type = RegressionType::FisherExact;
    fisher.chi_square = Some(4.0);
    fisher.p_value = 0.045;
    fisher.min_cell_count = 10;
    sink.accept(vec![score, fisher]);
    sink.flush_block().unwrap();
    let written = recorder.records();
    assert_eq!(written.len(), 1);
    assert_eq!(written[0].n_studies, 1);
    assert_eq!(written[0].regression_types, "ScoreTest");
    assert!((written[0].meta_beta - 0.2).abs() < 1e-6);
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_regression_type, 1);
    assert_eq!(counters.n_dropped_fisher_se_from_p, 0);
    assert_eq!(counters.n_dropped_no_usable_se, 0);
    assert_eq!(counters.n_meta_records, 1);
}

/// The type list is the last gate. A Fisher's exact row that fails an
/// earlier gate, and a blank label read as `None`, do not increment
/// `n_dropped_regression_type`.
#[test]
fn default_allowlist_counts_an_earlier_gate_before_the_type_list() {
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");

    let (mut low_mcc, _) = make_sink(&["pop1"], 1, false);
    low_mcc.min_cohort_mcc = 5;
    let mut sparse = row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.4), None);
    sparse.regression_type = RegressionType::FisherExact;
    sparse.min_cell_count = 1;
    low_mcc.accept(vec![sparse]);
    low_mcc.flush_block().unwrap();
    let counters = low_mcc.finalize().unwrap();
    assert_eq!(counters.n_excluded_low_mcc, 1);
    assert_eq!(counters.n_dropped_regression_type, 0);
    assert_eq!(counters.n_dropped_fisher_se_from_p, 0);

    let (mut low_mac, _) = make_sink(&["pop1"], 1, false);
    low_mac.min_cohort_mcc = 0;
    low_mac.cohort_admission = CohortAdmission::new(0, 100);
    let mut rare = row("pop1", &phe, &chr, "chr1:20:A:G", Some(0.4), None);
    rare.regression_type = RegressionType::FisherExact;
    rare.min_cell_count = 10;
    rare.n_alt_alleles = 6;
    rare.n_ref_alleles = 1994;
    low_mac.accept(vec![rare]);
    low_mac.flush_block().unwrap();
    let counters = low_mac.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mac, 1);
    assert_eq!(counters.n_dropped_regression_type, 0);
    assert_eq!(counters.n_excluded_low_mcc, 0);

    let (mut unknown, _) = make_sink(&["pop1"], 1, false);
    unknown.min_cohort_mcc = 0;
    let mut blank = row("pop1", &phe, &chr, "chr1:30:A:G", Some(0.2), Some(0.05));
    blank.regression_type = RegressionType::None;
    blank.min_cell_count = 10;
    unknown.accept(vec![blank]);
    unknown.flush_block().unwrap();
    let counters = unknown.finalize().unwrap();
    assert_eq!(counters.n_dropped_regression_type, 1);
    assert_eq!(counters.n_excluded_low_mcc, 0);
    assert_eq!(counters.n_dropped_min_mac, 0);
    assert_eq!(counters.n_meta_records, 0);

    // `--min-mcc` wins over both the MAC gate and the type list.
    let (mut low_mcc_gate, _) = make_sink(&["pop1"], 1, false);
    low_mcc_gate.min_cohort_mcc = 0;
    low_mcc_gate.cohort_admission = CohortAdmission::new(5, 100);
    let mut thin = row("pop1", &phe, &chr, "chr1:40:A:G", Some(0.4), None);
    thin.regression_type = RegressionType::FisherExact;
    thin.min_cell_count = 1;
    thin.n_alt_alleles = 6;
    thin.n_ref_alleles = 1994;
    low_mcc_gate.accept(vec![thin]);
    low_mcc_gate.flush_block().unwrap();
    let counters = low_mcc_gate.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mcc, 1);
    assert_eq!(counters.n_dropped_min_mac, 0);
    assert_eq!(counters.n_dropped_regression_type, 0);

    // A blank label that also fails MAC is the MAC counter, not the type list.
    let (mut blank_mac, _) = make_sink(&["pop1"], 1, false);
    blank_mac.min_cohort_mcc = 0;
    blank_mac.cohort_admission = CohortAdmission::new(0, 100);
    let mut unlabeled = row("pop1", &phe, &chr, "chr1:50:A:G", Some(0.2), Some(0.05));
    unlabeled.regression_type = RegressionType::None;
    unlabeled.unrecognized_regression_type = true;
    unlabeled.min_cell_count = 10;
    unlabeled.n_alt_alleles = 6;
    unlabeled.n_ref_alleles = 1994;
    blank_mac.accept(vec![unlabeled]);
    blank_mac.flush_block().unwrap();
    let counters = blank_mac.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mac, 1);
    assert_eq!(counters.n_dropped_regression_type, 0);
    assert_eq!(counters.n_dropped_min_mcc, 0);
    assert_eq!(counters.n_unrecognized_regression_type, 1);
    let warning = counters
        .unrecognized_regression_type_warning()
        .expect("blank cell");
    assert!(
        warning.contains("only after the cell-count and MAC gates admit it"),
        "{warning}"
    );

    // A null headline wins before the type list.
    let (mut null_headline, _) = make_sink(&["pop1"], 1, false);
    null_headline.min_cohort_mcc = 0;
    let mut salvage = row("pop1", &phe, &chr, "chr1:60:A:G", Some(0.3), Some(0.05));
    salvage.regression_type = RegressionType::FisherExact;
    salvage.p_value = 0.04;
    salvage.min_cell_count = 10;
    salvage.error_kind = Some(crate::entities::GwasErrorKind::FirthNonConvergence);
    null_headline.accept(vec![salvage]);
    null_headline.flush_block().unwrap();
    let counters = null_headline.finalize().unwrap();
    assert_eq!(counters.n_dropped_null_headline, 1);
    assert_eq!(counters.n_dropped_regression_type, 0);
    assert_eq!(counters.n_dropped_min_mac, 0);
}

/// Naming `FisherExact` restores the historical mix: the recovered
/// standard error is the weight, and the type counter stays quiet.
#[test]
fn naming_fisher_exact_pools_it_with_the_score_row() {
    let (mut sink, recorder) = make_sink_with(
        &["pop1", "pop2"],
        2,
        false,
        RegressionAllowlist::parse("ScoreTest,FisherExact").expect("labels"),
    );
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let score = row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.2), Some(0.05));
    let mut fisher = row("pop2", &phe, &chr, "chr1:10:A:G", Some(0.4), None);
    fisher.regression_type = RegressionType::FisherExact;
    fisher.chi_square = Some(4.0);
    fisher.p_value = 0.045;
    fisher.min_cell_count = 10;
    sink.accept(vec![score, fisher]);
    sink.flush_block().unwrap();
    let written = recorder.records();
    assert_eq!(written.len(), 1);
    assert_eq!(written[0].n_studies, 2);
    assert_eq!(written[0].regression_types, "FisherExact,ScoreTest");
    assert!(
        (written[0].meta_beta - 0.2).abs() > 1e-4,
        "the Fisher weight must move the score beta, got {}",
        written[0].meta_beta
    );
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_regression_type, 0);
    assert_eq!(counters.n_meta_records, 1);
}

/// Fisher's exact rows when the caller names every type.
///
/// A Fisher's exact row stores `beta = ln(OR)` and no standard error. The
/// default replay gates are `--min-cohort-mcc 5`, `--min-mcc 0`, and
/// `--min-mac 100`. A sparse table dies on the cell-count gate. A
/// common-variant table with every cell at least 5 and minor-allele count
/// at least 100 is weighted with the score row only because this test
/// passes [`RegressionAllowlist::ALL`]. The production list drops that
/// row before either gate; the builder test locks that default.
#[test]
fn production_gates_drop_sparse_fisher_and_pool_a_common_one() {
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    // Cells are (alt cases, alt controls, ref cases, ref controls).
    // OR = (5 * 980) / (1 * 994) ≈ 4.93. Genotype MAC = 6. Smallest cell = 1.
    // A production Fisher row looks like this: the regression was skipped
    // because a cell was below the cell-count threshold.
    let sparse = fisher_table("pop2", &phe, &chr, "chr1:10:A:G", [5, 994, 1, 980], 6, 1994);
    // OR = (80 * 700) / (40 * 760) ≈ 1.84. Genotype MAC = 120.
    // Every cell is at least 40, so this table would not have been routed
    // to Fisher's exact by the default cell-count threshold.
    let common = fisher_table(
        "pop2",
        &phe,
        &chr,
        "chr1:20:A:G",
        [80, 760, 40, 700],
        120,
        1480,
    );
    let score_sparse = row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.2), Some(0.05));
    let score_common = row("pop1", &phe, &chr, "chr1:20:A:G", Some(0.2), Some(0.05));

    let (mut gated, recorder) =
        make_sink_with(&["pop1", "pop2"], 1, false, RegressionAllowlist::ALL);
    gated.min_cohort_mcc = 5;
    gated.cohort_admission = CohortAdmission::new(5, 100);
    gated.accept(vec![score_sparse, sparse, score_common, common]);
    gated.flush_block().unwrap();
    let written = recorder.records();
    assert_eq!(written.len(), 2);
    let sparse_out = written
        .iter()
        .find(|row| row.variant_id.as_ref() == "chr1:10:A:G")
        .expect("score-only sparse variant");
    let common_out = written
        .iter()
        .find(|row| row.variant_id.as_ref() == "chr1:20:A:G")
        .expect("pooled common variant");
    assert_eq!(sparse_out.n_studies, 1);
    assert_eq!(sparse_out.regression_types, "ScoreTest");
    assert!((sparse_out.meta_beta - 0.2).abs() < 1e-6);
    assert_eq!(common_out.n_studies, 2);
    assert_eq!(common_out.regression_types, "FisherExact,ScoreTest");
    assert!(
        (common_out.meta_beta - 0.2).abs() > 1e-4,
        "a common Fisher row must move the score beta, got {}",
        common_out.meta_beta
    );
    let counters = gated.finalize().unwrap();
    assert_eq!(counters.n_excluded_low_mcc, 1);
    assert_eq!(counters.n_dropped_min_mac, 0);
    assert_eq!(counters.n_dropped_regression_type, 0);
    assert_eq!(counters.n_dropped_fisher_se_from_p, 0);
    assert_eq!(counters.n_meta_records, 2);

    // Same sparse table, cell gate open: MAC 10 still loses to the default
    // admission of 100, and the SE arm is not consulted.
    let (mut mac_only, _) = make_sink_with(&["pop1", "pop2"], 1, false, RegressionAllowlist::ALL);
    mac_only.min_cohort_mcc = 0;
    mac_only.cohort_admission = CohortAdmission::new(0, 100);
    let sparse = fisher_table("pop2", &phe, &chr, "chr1:10:A:G", [5, 994, 1, 980], 6, 1994);
    mac_only.accept(vec![sparse]);
    mac_only.flush_block().unwrap();
    let counters = mac_only.finalize().unwrap();
    assert_eq!(counters.n_dropped_min_mac, 1);
    assert_eq!(counters.n_excluded_low_mcc, 0);
    assert_eq!(counters.n_dropped_fisher_se_from_p, 0);
    assert_eq!(counters.n_meta_records, 0);
}

/// A Fisher's exact input shaped like the writer: no stored SE, beta from
/// the contingency cross-product, p in (0, 1) so the default p-arm can
/// recover a weight.
fn fisher_table<'a>(
    sample_set: &'a str,
    phenotype: &'a Arc<str>,
    chrom: &'a Arc<str>,
    variant_id: &'a str,
    cells: [u32; 4],
    n_alt_alleles: u32,
    n_ref_alleles: u32,
) -> MetaInputRow<'a> {
    let [alt_cases, alt_controls, ref_cases, ref_controls] = cells;
    let or = (f64::from(alt_cases) * f64::from(ref_controls))
        / (f64::from(ref_cases) * f64::from(alt_controls));
    let beta = or.ln() as f32;
    let mut row = row(sample_set, phenotype, chrom, variant_id, Some(beta), None);
    row.regression_type = RegressionType::FisherExact;
    row.chi_square = None;
    row.p_value = 0.01;
    row.n_alt_cases = alt_cases;
    row.n_alt_controls = alt_controls;
    row.n_ref_cases = ref_cases;
    row.n_ref_controls = ref_controls;
    row.n_alt_alleles = n_alt_alleles;
    row.n_ref_alleles = n_ref_alleles;
    row.n_cases = alt_cases + ref_cases;
    row.n_controls = alt_controls + ref_controls;
    row.n_samples = row.n_cases + row.n_controls;
    row.min_cell_count = alt_cases.min(alt_controls).min(ref_cases).min(ref_controls);
    row
}

#[test]
fn fisher_from_p_drop_increments_both_se_counters() {
    let (mut sink, _) = make_sink_with(&["pop1", "pop2"], 1, false, RegressionAllowlist::ALL);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let mut fe = row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.3), None);
    fe.regression_type = RegressionType::FisherExact;
    fe.p_value = 1.0;
    fe.p_value_absent = true;
    fe.min_cell_count = 10;
    sink.accept(vec![fe]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_fisher_se_from_p, 1);
    assert_eq!(counters.n_dropped_no_usable_se, 1);
    assert_eq!(counters.n_excluded_low_mcc, 0);
}

/// A Fisher salvage has a finite beta and a null emitted headline.
/// It must be counted as `n_dropped_null_headline`, not as a missing beta,
/// and it must not enter the pool.
#[test]
fn null_headline_row_is_counted_and_not_pooled() {
    let (mut sink, recorder) = make_sink(&["pop1"], 1, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let mut row = row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.3), Some(0.05));
    row.p_value = 0.04;
    row.regression_type = RegressionType::FisherExact;
    row.error_kind = Some(crate::entities::GwasErrorKind::FirthNonConvergence);
    sink.accept(vec![row]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_dropped_null_headline, 1);
    assert_eq!(counters.n_dropped_no_usable_se, 0);
    assert_eq!(counters.n_meta_records, 0);
    assert_eq!(recorder.total_records(), 0);
}

/// One Score contribution with an awkward SE is bit-identical after the
/// f64 IVW evaluation, not a field copy. `1/3` is not dyadic, so an f64
/// round trip would change the f32 bits.
#[test]
fn one_score_contribution_copies_beta_and_se_when_min_cohorts_is_one() {
    let beta = 0.25_f32;
    let se = (1.0_f32) / 3.0;
    assert_ne!(se, 0.05, "the fixture must not be the dyadic-looking 0.05");
    let (mut sink, recorder) = make_sink(&["pop1", "pop2"], 1, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    sink.accept(vec![row(
        "pop1",
        &phe,
        &chr,
        "chr1:10:A:G",
        Some(beta),
        Some(se),
    )]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_meta_records, 1);
    assert_eq!(counters.n_heterogeneity_undefined_low_k, 1);
    let written = recorder.records();
    assert_eq!(written.len(), 1);
    let pooled = &written[0];
    assert_eq!(pooled.meta_beta.to_bits(), beta.to_bits());
    assert_eq!(pooled.meta_se.to_bits(), se.to_bits());
    assert_eq!(pooled.n_studies, 1);
    assert_eq!(
        pooled.heterogeneity_status,
        crate::meta::HeterogeneityStatus::UndefinedLowK
    );
    assert!(pooled.meta_q.is_nan());
    assert!(pooled.meta_i2.is_nan());
    assert_eq!(pooled.direction, "+?");
    assert_eq!(pooled.cohorts_included, "pop1");
    assert_eq!(
        pooled.meta_z.to_bits(),
        ((f64::from(beta) / f64::from(se)) as f32).to_bits()
    );
    assert_eq!(
        pooled.meta_p_value.to_bits(),
        crate::stats::normal_two_sided(f64::from(beta) / f64::from(se)).to_bits()
    );

    let (mut re_sink, re_recorder) = make_sink_method(
        &["pop1", "pop2"],
        1,
        false,
        RegressionAllowlist::DEFAULT,
        crate::meta::IVW_RE_DL_METHOD_DESCRIPTOR,
    );
    re_sink.accept(vec![row(
        "pop1",
        &phe,
        &chr,
        "chr1:10:A:G",
        Some(beta),
        Some(se),
    )]);
    re_sink.flush_block().unwrap();
    re_sink.finalize().unwrap();
    let re = &re_recorder.records()[0];
    assert_eq!(re.meta_beta.to_bits(), pooled.meta_beta.to_bits());
    assert_eq!(re.meta_se.to_bits(), pooled.meta_se.to_bits());
    assert_eq!(re.meta_z.to_bits(), pooled.meta_z.to_bits());
    assert_eq!(re.meta_p_value.to_bits(), pooled.meta_p_value.to_bits());
    assert_eq!(re.meta_method, crate::meta::META_METHOD_IVW_RE_DL);
}

/// A builder-built sink with one cohort and `min_cohorts = 1` writes the
/// Score row. Negative-zero beta becomes `+0.0` through the f64 IVW
/// evaluation; a subnormal SE keeps its bits. MAC and MCC are open so the
/// row is not dropped before pooling.
#[test]
fn one_negative_zero_score_contribution_becomes_positive_zero_through_builder() {
    let beta = -0.0_f32;
    let se = f32::from_bits(1);
    assert_eq!(beta.to_bits(), 0x8000_0000);
    assert_ne!(se.to_bits(), 0);
    let staging = tempfile::tempdir().unwrap();
    let final_dir = tempfile::tempdir().unwrap();
    let storage: Arc<dyn empiroar_storage::StorageBackend> =
        Arc::new(empiroar_storage::LocalStorageBackend::new());
    let mut sink = crate::meta::MetaSinkBuilder::new(
        staging.path().to_str().unwrap(),
        "run-neg-zero",
        "run-neg-zero",
        final_dir.path().to_str().unwrap(),
        storage,
        cohorts_arc(&["pop1"]),
    )
    .min_cohorts(1)
    .min_cohort_mcc(0)
    .cohort_admission(CohortAdmission::OFF)
    .build()
    .expect("one cohort and min_cohorts 1 must build");
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    sink.accept(vec![row(
        "pop1",
        &phe,
        &chr,
        "chr1:10:A:G",
        Some(beta),
        Some(se),
    )]);
    sink.flush_block().unwrap();
    assert_eq!(sink.out_batch.len(), 1);
    let written = &sink.out_batch[0];
    assert_eq!(written.meta_beta.to_bits(), 0);
    assert_eq!(written.meta_se.to_bits(), se.to_bits());
    assert_eq!(written.n_studies, 1);
    assert_eq!(
        written.heterogeneity_status,
        crate::meta::HeterogeneityStatus::UndefinedLowK
    );
    assert!(written.meta_q.is_nan());
    assert!(written.meta_i2.is_nan());
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_meta_records, 1);
    assert_eq!(counters.n_heterogeneity_undefined_low_k, 1);
    // Finalize compacts the staged batch into the output root and removes
    // the staging tree, so the published leaf is the written row.
    let staged = read_one_parquet_row(final_dir.path());
    assert_eq!(staged.meta_beta.to_bits(), 0);
    assert_eq!(staged.meta_se.to_bits(), se.to_bits());
    assert_eq!(staged.n_studies, 1);
    assert!(staged.meta_q.is_nan());
    assert!(staged.meta_i2.is_nan());
}

fn read_one_parquet_row(root: &std::path::Path) -> StagedMetaBits {
    let mut files = Vec::new();
    visit_parquet(root.to_path_buf(), &mut files);
    assert_eq!(
        files.len(),
        1,
        "expected one published parquet, got {files:?}"
    );
    let file = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
        std::fs::File::open(&files[0]).unwrap(),
    )
    .unwrap()
    .build()
    .unwrap();
    let batches: Vec<_> = file.map(|batch| batch.unwrap()).collect();
    assert_eq!(batches.len(), 1);
    let batch = &batches[0];
    assert_eq!(batch.num_rows(), 1);
    StagedMetaBits {
        meta_beta: arrow_f32(batch, "meta_beta"),
        meta_se: arrow_f32(batch, "meta_se"),
        meta_q: arrow_f64(batch, "meta_q"),
        meta_i2: arrow_f64(batch, "meta_i2"),
        n_studies: batch
            .column_by_name("n_studies")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::UInt16Array>()
            .unwrap()
            .value(0),
    }
}

struct StagedMetaBits {
    meta_beta: f32,
    meta_se: f32,
    meta_q: f64,
    meta_i2: f64,
    n_studies: u16,
}

fn visit_parquet(dir: std::path::PathBuf, out: &mut Vec<std::path::PathBuf>) {
    let entries = std::fs::read_dir(&dir).unwrap_or_else(|err| panic!("read {dir:?}: {err}"));
    for entry in entries {
        let path = entry.unwrap().path();
        if path.is_dir() {
            visit_parquet(path, out);
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("parquet") {
            out.push(path);
        }
    }
}

fn arrow_f32(batch: &arrow::record_batch::RecordBatch, name: &str) -> f32 {
    batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing {name}"))
        .as_any()
        .downcast_ref::<arrow::array::Float32Array>()
        .unwrap()
        .value(0)
}

fn arrow_f64(batch: &arrow::record_batch::RecordBatch, name: &str) -> f64 {
    batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing {name}"))
        .as_any()
        .downcast_ref::<arrow::array::Float64Array>()
        .unwrap()
        .value(0)
}

/// A negative contribution keeps its sign in the one direction slot, and a
/// repeated row of that cohort does not become a second study.
#[test]
fn one_negative_contribution_copies_beta_and_counts_a_duplicate() {
    let beta = -0.25_f32;
    let se = (1.0_f32) / 3.0;
    let (mut sink, recorder) = make_sink(&["pop1"], 1, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    sink.accept(vec![
        row("pop1", &phe, &chr, "chr1:10:A:G", Some(beta), Some(se)),
        row("pop1", &phe, &chr, "chr1:10:A:G", Some(beta), Some(se)),
    ]);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_meta_records, 1);
    assert_eq!(counters.n_dropped_duplicate_cohort, 1);
    let written = recorder.records();
    assert_eq!(written.len(), 1);
    assert_eq!(written[0].meta_beta.to_bits(), beta.to_bits());
    assert_eq!(written[0].meta_se.to_bits(), se.to_bits());
    assert_eq!(written[0].n_studies, 1);
    assert_eq!(written[0].direction, "-");
    assert_eq!(written[0].cohorts_included, "pop1");
    let z = f64::from(beta) / f64::from(se);
    assert_eq!(written[0].meta_z.to_bits(), (z as f32).to_bits());
    assert_eq!(
        written[0].meta_p_value.to_bits(),
        crate::stats::normal_two_sided(z).to_bits()
    );
}

/// A one-cohort z outside the f32 range saturates, and p uses the f64 z,
/// so the written p is the floor rather than zero.
#[test]
fn one_contribution_with_a_huge_z_floors_the_normal_tail() {
    let beta = f32::MAX;
    let se = f32::from_bits(1);
    let (mut sink, recorder) = make_sink(&["pop1"], 1, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    sink.accept(vec![row(
        "pop1",
        &phe,
        &chr,
        "chr1:10:A:G",
        Some(beta),
        Some(se),
    )]);
    sink.flush_block().unwrap();
    sink.finalize().unwrap();
    let written = recorder.records();
    assert_eq!(written.len(), 1);
    assert_eq!(written[0].meta_beta.to_bits(), beta.to_bits());
    assert_eq!(written[0].meta_se.to_bits(), se.to_bits());
    let z = f64::from(beta) / f64::from(se);
    assert!(z.is_finite());
    assert!((z as f32).is_infinite());
    assert_eq!(written[0].meta_z.to_bits(), (z as f32).to_bits());
    assert_eq!(
        written[0].meta_p_value.to_bits(),
        crate::stats::P_FLOOR.to_bits()
    );
    assert_eq!(
        written[0].meta_p_value.to_bits(),
        crate::stats::normal_two_sided(z).to_bits()
    );
}

#[test]
fn heterogeneity_counter_tracks_low_k_rows_when_min_cohorts_is_one() {
    let (mut sink, _recorder) = make_sink(&["pop1", "pop2"], 1, false);
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let rows = vec![row(
        "pop1",
        &phe,
        &chr,
        "chr1:10:A:G",
        Some(0.1),
        Some(0.05),
    )];
    sink.accept(rows);
    sink.flush_block().unwrap();
    let counters = sink.finalize().unwrap();
    assert_eq!(counters.n_meta_records, 1);
    assert_eq!(counters.n_heterogeneity_computed, 0);
    assert_eq!(counters.n_heterogeneity_undefined_low_k, 1);
}

/// Publishing drains the pivot first, so the rows reach the repository
/// before their partition is published, and a partition the run must not
/// write is not published.
#[test]
fn publish_partitions_drains_the_pivot_then_publishes_each_written_partition() {
    let (sink, recorder) = make_sink(&["pop1", "pop2"], 2, false);
    let mut sink = sink.with_skipped_partitions(MetaSkipSet::from_pairs([(
        "skipped".to_string(),
        "chr1".to_string(),
    )]));
    let phe: Arc<str> = Arc::from("phe");
    let chr: Arc<str> = Arc::from("chr1");
    let rows = vec![
        row("pop1", &phe, &chr, "chr1:10:A:G", Some(0.1), Some(0.05)),
        row("pop2", &phe, &chr, "chr1:10:A:G", Some(0.2), Some(0.05)),
    ];
    sink.accept(rows);
    sink.publish_partitions("chr1", &[Arc::clone(&phe), Arc::from("skipped")])
        .unwrap();
    assert_eq!(recorder.total_records(), 1);
    assert_eq!(
        recorder.published.lock().unwrap().as_slice(),
        ["phenotype_id=phe/chrom=chr1"]
    );
}

#[test]
fn soft_fail_message_is_none_on_ok_and_prefixed_on_failure() {
    let ok = MetaRunOutcome::ok(MetaCounters::default());
    assert!(ok.soft_fail_message(REPLAY_SOFT_FAIL_PREFIX).is_none());

    let failed = MetaRunOutcome::failed(
        MetaCounters::default(),
        "block flush failed: disk full".into(),
    );
    let message = failed
        .soft_fail_message(REPLAY_SOFT_FAIL_PREFIX)
        .expect("failed outcome must produce a soft-fail warning");
    assert!(
        message.starts_with(REPLAY_SOFT_FAIL_PREFIX),
        "warning must lead with the mode-specific prefix: {message}"
    );
    assert!(
        message.contains("block flush failed: disk full"),
        "warning must carry the underlying error detail: {message}"
    );
}
