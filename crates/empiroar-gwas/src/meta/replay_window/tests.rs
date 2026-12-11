use super::*;
use crate::entities::RegressionType;
use crate::meta::aggregator::InverseVarianceFE;
use crate::meta::sink::{MetaSink, RecordingSink};

const COHORT_NAMES: [&str; 6] = ["pop0", "pop1", "pop2", "pop3", "pop4", "pop5"];

fn cohorts(n: usize) -> Arc<CohortResolver> {
    Arc::new(CohortResolver::new(
        COHORT_NAMES[..n]
            .iter()
            .map(|name| name.to_string())
            .collect(),
    ))
}

fn window(n_cohorts: usize, min_cohorts: usize, cap: usize, dir: &std::path::Path) -> ReplayWindow {
    let resolver = cohorts(n_cohorts);
    let agg = Arc::new(InverseVarianceFE::new(Arc::clone(&resolver)));
    let filter = MinCohortFilter {
        min_cohorts,
        require_all_cohorts: false,
        n_cohorts: resolver.len(),
    };
    ReplayWindow::new(
        agg,
        resolver,
        filter,
        RegressionAllowlist::DEFAULT,
        0,
        CohortAdmission::OFF,
        cap,
        dir.to_path_buf(),
    )
}

fn finish(win: &mut ReplayWindow) -> Result<Vec<MetaResult>, ReplayWindowError> {
    let mut out = Vec::new();
    win.finish_group(|rows| {
        out.extend_from_slice(rows);
        Ok::<_, ReplayWindowError>(())
    })?;
    Ok(out)
}

fn input_row<'a>(
    variant_id: &'a str,
    phenotype: &'a Arc<str>,
    chrom: &'a Arc<str>,
    position: u32,
    beta: f32,
    se: f32,
    n_samples: u32,
) -> MetaInputRow<'a> {
    MetaInputRow {
        sample_set_id: "",
        variant_id,
        phenotype_id: phenotype,
        chrom,
        position,
        beta: Some(beta),
        standard_error: Some(se),
        chi_square: None,
        regression_type: RegressionType::ScoreTest,
        n_samples,
        n_cases: 10,
        n_controls: n_samples.saturating_sub(10),
        n_alt_alleles: 40 + n_samples,
        n_ref_alleles: 80 + n_samples,
        n_alt_cases: 4,
        n_alt_controls: 8,
        n_ref_cases: 6,
        n_ref_controls: 12,
        min_cell_count: 4,
        p_value: 0.05,
        p_value_absent: false,
        error_kind: None,
        unrecognized_error_kind: false,
        unrecognized_regression_type: false,
        effect_allele: Some("G"),
    }
}

/// Pool `rows` in one inline sink block, the path every replay drain must
/// match. Rows come back in `(position, id)` order.
fn sink_pool<'a>(
    n_cohorts: usize,
    min_cohorts: usize,
    rows: impl IntoIterator<Item = CohortContribution<'a>>,
) -> (Vec<MetaResult>, MetaCounters) {
    let resolver = cohorts(n_cohorts);
    let recorder = Arc::new(RecordingSink::new());
    let mut sink = MetaSink::new(
        Arc::new(InverseVarianceFE::new(Arc::clone(&resolver))),
        Arc::clone(&resolver),
        MinCohortFilter {
            min_cohorts,
            require_all_cohorts: false,
            n_cohorts,
        },
        recorder.clone(),
        RegressionAllowlist::DEFAULT,
    )
    .with_min_cohort_mcc(0);
    sink.accept(rows.into_iter().map(|item| MetaInputRow {
        sample_set_id: COHORT_NAMES[usize::from(item.cohort_idx)],
        ..item.row
    }));
    sink.flush_block().unwrap();
    let mut out = recorder.batches.lock().unwrap().concat();
    out.sort_by(|a, b| (a.position, &a.variant_id).cmp(&(b.position, &b.variant_id)));
    (out, sink.counters().clone())
}

fn assert_bit_match(actual: &MetaResult, expected: &MetaResult) {
    assert_eq!(actual.variant_id, expected.variant_id);
    assert_eq!(actual.meta_beta.to_bits(), expected.meta_beta.to_bits());
    assert_eq!(actual.meta_se.to_bits(), expected.meta_se.to_bits());
    assert_eq!(actual.meta_z.to_bits(), expected.meta_z.to_bits());
    assert_eq!(
        actual.meta_p_value.to_bits(),
        expected.meta_p_value.to_bits()
    );
    assert_eq!(actual.meta_q.to_bits(), expected.meta_q.to_bits());
    assert_eq!(actual.meta_i2.to_bits(), expected.meta_i2.to_bits());
    assert_eq!(actual.n_studies, expected.n_studies);
    assert_eq!(actual.direction, expected.direction);
    assert_eq!(actual.cohorts_included, expected.cohorts_included);
}

fn assert_counters(actual: &MetaCounters, expected: &MetaCounters) {
    assert_eq!(
        actual.n_dropped_duplicate_cohort,
        expected.n_dropped_duplicate_cohort
    );
    assert_eq!(
        actual.n_duplicate_cohort_divergent,
        expected.n_duplicate_cohort_divergent
    );
    assert_eq!(actual.n_skipped_min_cohorts, expected.n_skipped_min_cohorts);
    assert_eq!(actual.n_dropped_bad_se, expected.n_dropped_bad_se);
    assert_eq!(actual.n_meta_records, expected.n_meta_records);
    assert_eq!(
        actual.n_heterogeneity_computed,
        expected.n_heterogeneity_computed
    );
    assert_eq!(
        actual.n_heterogeneity_undefined_low_k,
        expected.n_heterogeneity_undefined_low_k
    );
}

struct Fixture {
    phenotype: Arc<str>,
    chrom: Arc<str>,
    /// Per cohort, row groups in file order. Each row is
    /// `(variant_ordinal, beta_milli, se_milli)`.
    groups: Vec<Vec<Vec<(u32, i32, i32)>>>,
    present: Vec<u16>,
}

fn six_cohort_fixture() -> Fixture {
    // Each file is position-ordered across row groups. Cohort 5 has
    // no row for variant 1.
    let groups = vec![
        vec![vec![(0, 100, 50)], vec![(1, 20, 40), (2, -40, 80)]],
        vec![vec![(0, 110, 55), (1, 30, 60)], vec![(2, 15, 70)]],
        vec![vec![(0, -15, 45)], vec![(1, 5, 35)], vec![(2, 25, 90)]],
        vec![vec![(0, 80, 40), (1, -10, 50)], vec![(2, 60, 100)]],
        vec![vec![(0, 5, 30)], vec![(1, 45, 65), (2, 10, 55)]],
        vec![vec![(0, -20, 70)], vec![(2, 35, 85)]],
    ];
    Fixture {
        phenotype: Arc::from("phe"),
        chrom: Arc::from("chr1"),
        groups,
        present: (0..6).collect(),
    }
}

fn variant_id(ordinal: u32) -> String {
    format!("chr1:{}:A:G", 1000 + ordinal * 10)
}

fn position(ordinal: u32) -> u32 {
    1000 + ordinal * 10
}

fn beta_se(milli_beta: i32, milli_se: i32, cohort: u16) -> (f32, f32) {
    (
        (milli_beta as f32) / 1000.0 + (cohort as f32) * 0.0001,
        (milli_se as f32) / 1000.0,
    )
}

fn play(
    win: &mut ReplayWindow,
    fixture: &Fixture,
    emit: &mut Vec<MetaResult>,
) -> Result<(), ReplayWindowError> {
    win.expect_cohort_files(fixture.present.iter().copied().map(|cohort| (cohort, 0)))?;
    let n_groups = fixture.groups.iter().map(Vec::len).max().unwrap_or(0);
    for group_idx in 0..n_groups {
        for &cohort in &fixture.present {
            let Some(group) = fixture.groups[cohort as usize].get(group_idx) else {
                continue;
            };
            let owned: Vec<_> = group
                .iter()
                .map(|&(ordinal, milli_beta, milli_se)| {
                    let (beta, se) = beta_se(milli_beta, milli_se, cohort);
                    (
                        variant_id(ordinal),
                        beta,
                        se,
                        position(ordinal),
                        1000 + u32::from(cohort),
                    )
                })
                .collect();
            let borrowed: Vec<CohortContribution<'_>> = owned
                .iter()
                .map(|(id, beta, se, pos, n)| {
                    CohortContribution::new(
                        cohort,
                        input_row(id, &fixture.phenotype, &fixture.chrom, *pos, *beta, *se, *n),
                    )
                })
                .collect();
            let next_position = fixture.groups[cohort as usize]
                .get(group_idx + 1)
                .and_then(|next| next.iter().map(|(ordinal, _, _)| position(*ordinal)).min());
            emit.extend(win.feed_batch(cohort, 0, borrowed, next_position)?);
        }
    }
    for &cohort in &fixture.present {
        emit.extend(win.file_finished(cohort, 0)?);
    }
    emit.extend(finish(win)?);
    Ok(())
}

fn reference(fixture: &Fixture, min_cohorts: usize) -> (Vec<MetaResult>, MetaCounters) {
    let mut owned = Vec::new();
    for &cohort in &fixture.present {
        for group in &fixture.groups[cohort as usize] {
            for &(ordinal, milli_beta, milli_se) in group {
                let (beta, se) = beta_se(milli_beta, milli_se, cohort);
                owned.push((cohort, variant_id(ordinal), position(ordinal), beta, se));
            }
        }
    }
    let rows = owned.iter().map(|(cohort, id, pos, beta, se)| {
        let n_samples = 1000 + u32::from(*cohort);
        CohortContribution::new(
            *cohort,
            input_row(
                id,
                &fixture.phenotype,
                &fixture.chrom,
                *pos,
                *beta,
                *se,
                n_samples,
            ),
        )
    });
    sink_pool(6, min_cohorts, rows)
}

#[test]
fn a_row_behind_the_drained_position_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let mut win = window(1, 1, 8, dir.path());
    win.expect_cohort_files([(0, 0)]).unwrap();
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let high_id = variant_id(2);
    let low_id = variant_id(0);
    let first = vec![CohortContribution::new(
        0,
        input_row(&high_id, &phenotype, &chrom, position(2), 0.1, 0.05, 1000),
    )];
    win.feed_batch(0, 0, first, None).unwrap();
    let late = vec![CohortContribution::new(
        0,
        input_row(&low_id, &phenotype, &chrom, position(0), 0.2, 0.05, 1000),
    )];
    let error = win
        .feed_batch(0, 0, late, None)
        .expect_err("a row behind the drained position must signal fallback");
    assert!(matches!(error, ReplayWindowError::Unsorted(_)), "{error:?}");
    assert!(win.fell_back());
}

/// c0 published 500 as its next position, so 450 drained from c1 alone.
/// A c0 row at 450 is behind what c0 published and must not pool a
/// second partial row; the re-read matches a serial drain.
#[test]
fn a_row_behind_the_published_next_position_falls_back_and_matches() {
    let dir = tempfile::tempdir().unwrap();
    let mut win = window(2, 1, 8, dir.path());
    win.expect_cohort_files([(0, 0), (1, 0)]).unwrap();
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let ids: Vec<String> = [100u32, 450, 600]
        .iter()
        .map(|p| format!("chr1:{p}:A:G"))
        .collect();
    let row = |cohort: u16, index: usize, position: u32| {
        CohortContribution::new(
            cohort,
            input_row(
                &ids[index],
                &phenotype,
                &chrom,
                position,
                0.1 * f32::from(cohort + 1),
                0.05,
                1000,
            ),
        )
    };
    let feeds = [
        (0u16, vec![(0usize, 100u32)], Some(500u32)),
        (1, vec![(0, 100), (1, 450)], None),
        (0, vec![(1, 450), (2, 600)], None),
    ];
    let mut streamed = Vec::new();
    let mut error = None;
    for (cohort, rows, next) in &feeds {
        let batch = rows
            .iter()
            .map(|&(index, position)| row(*cohort, index, position));
        match win.feed_batch(*cohort, 0, batch, *next) {
            Ok(rows) => streamed.extend(rows),
            Err(e) => {
                error = Some(e);
                break;
            }
        }
    }
    let error = error.unwrap_or_else(|| {
        panic!(
            "450 is behind c0's published 500; streamed {:?}",
            streamed
                .iter()
                .map(|r| (r.position, r.n_studies))
                .collect::<Vec<_>>()
        )
    });
    assert!(matches!(error, ReplayWindowError::Unsorted(_)), "{error:?}");
    assert!(win.fell_back());

    win.rebuffer_for_full_drain().unwrap();
    for (cohort, rows, _) in &feeds {
        for &(index, position) in rows {
            win.accept_retained(*cohort, &row(*cohort, index, position).row)
                .unwrap();
        }
    }
    win.mark_file_exhausted(0, 0).unwrap();
    win.mark_file_exhausted(1, 0).unwrap();
    let emitted = finish(&mut win).unwrap();
    let (expected, expected_counters) = sink_pool(
        2,
        1,
        feeds.iter().flat_map(|(cohort, rows, _)| {
            rows.iter()
                .map(|&(index, position)| row(*cohort, index, position))
        }),
    );
    assert_eq!(emitted.len(), expected.len());
    for (actual, exp) in emitted.iter().zip(&expected) {
        assert_bit_match(actual, exp);
    }
    assert_counters(win.counters(), &expected_counters);
}

#[test]
fn a_cursor_that_moves_backward_signals_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let mut win = window(1, 1, 8, dir.path());
    win.expect_cohort_files([(0, 0)]).unwrap();
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let feed = |win: &mut ReplayWindow, ordinal: u32, next: u32| {
        let id = variant_id(ordinal);
        let borrowed = vec![CohortContribution::new(
            0,
            input_row(&id, &phenotype, &chrom, position(ordinal), 0.1, 0.05, 1000),
        )];
        win.feed_batch(0, 0, borrowed, Some(next))
    };
    feed(&mut win, 1, position(2)).unwrap();
    feed(&mut win, 2, position(3)).unwrap();
    let error = feed(&mut win, 3, position(0))
        .expect_err("a backward cursor must signal fallback before any drain");
    assert!(matches!(error, ReplayWindowError::Unsorted(_)), "{error:?}");
    assert!(
        error.to_string().contains("next position went from"),
        "{error}"
    );
    assert!(win.fell_back());
}

/// A later row group that repeats the previous group's greatest position
/// is a split duplicate, not an unsorted file. The first copy stays held
/// while the next cursor equals it. Both copies collapse once, and the
/// divergent pair increments the divergent-duplicate counter.
#[test]
fn a_repeated_boundary_position_holds_the_first_copy_until_the_cursor_passes() {
    let dir = tempfile::tempdir().unwrap();
    let mut win = window(1, 1, 8, dir.path());
    win.expect_cohort_files([(0, 0)]).unwrap();
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let repeated = variant_id(1);
    let first = vec![CohortContribution::new(
        0,
        input_row(&repeated, &phenotype, &chrom, position(1), 0.1, 0.05, 1000),
    )];
    let drained = win
        .feed_batch(0, 0, first, Some(position(1)))
        .expect("the first copy stays held while the next group repeats it");
    assert!(
        drained.is_empty(),
        "the repeated id must not drain before the next group is fed"
    );
    let second = vec![CohortContribution::new(
        0,
        input_row(&repeated, &phenotype, &chrom, position(1), 0.4, 0.05, 1000),
    )];
    let mut emitted = win
        .feed_batch(0, 0, second, Some(position(2)))
        .expect("the repeat joins the held id instead of leaving the streaming path");
    emitted.extend(win.file_finished(0, 0).unwrap());
    emitted.extend(finish(&mut win).unwrap());
    assert!(!win.fell_back());
    assert_eq!(emitted.len(), 1);
    assert_eq!(emitted[0].n_studies, 1);
    assert_eq!(win.counters().n_dropped_duplicate_cohort, 1);
    assert_eq!(win.counters().n_duplicate_cohort_divergent, 1);
    assert_eq!(win.counters().n_meta_records, 1);
}

/// `chr1:9` sorts after `chr1:10` as a string. The position merge drains
/// it in one pass, in position order.
#[test]
fn an_unpadded_id_across_a_decimal_boundary_streams_on_position() {
    let dir = tempfile::tempdir().unwrap();
    let mut win = window(1, 1, 8, dir.path());
    win.expect_cohort_files([(0, 0)]).unwrap();
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let first = vec![CohortContribution::new(
        0,
        input_row("chr1:9:A:G", &phenotype, &chrom, 9, 0.1, 0.05, 1000),
    )];
    let drained = win.feed_batch(0, 0, first, Some(10)).unwrap();
    assert_eq!(
        drained.iter().map(|row| row.position).collect::<Vec<_>>(),
        [9],
        "position 9 is behind the unread position 10"
    );
    let second = vec![CohortContribution::new(
        0,
        input_row("chr1:10:A:G", &phenotype, &chrom, 10, 0.2, 0.05, 1000),
    )];
    let mut emitted = win.feed_batch(0, 0, second, None).unwrap();
    emitted.extend(finish(&mut win).unwrap());
    assert!(!win.fell_back());
    assert_eq!(emitted.len(), 1);
    assert_eq!(emitted[0].variant_id.as_ref(), "chr1:10:A:G");
}

/// `chr1:9` sorts after `chr1:10`, so an id cursor would stream this. The
/// position cursor sees 9 behind the witness 10.
#[test]
fn a_string_ordered_id_does_not_hide_a_backward_position() {
    let dir = tempfile::tempdir().unwrap();
    let mut win = window(1, 1, 8, dir.path());
    win.expect_cohort_files([(0, 0)]).unwrap();
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let first = vec![CohortContribution::new(
        0,
        input_row("chr1:10:A:G", &phenotype, &chrom, 10, 0.1, 0.05, 1000),
    )];
    let error = win
        .feed_batch(0, 0, first, Some(9))
        .expect_err("a next position behind the witness leaves the streaming path");
    assert!(
        error.to_string().contains("behind the group witness"),
        "{error}"
    );
    assert!(win.fell_back());
}

/// Both alleles of a multiallelic site at position 500, one ending row
/// group 0 of cohort 0 and one starting row group 1. The equal next
/// position holds both until the cursor passes 500, then each pools both
/// cohorts and they drain in id order.
#[test]
fn an_equal_next_position_holds_a_split_multiallelic_site() {
    let dir = tempfile::tempdir().unwrap();
    let mut win = window(2, 2, 8, dir.path());
    win.expect_cohort_files([(0, 0), (1, 0)]).unwrap();
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let row = |cohort: u16, id: &'static str| {
        CohortContribution::new(
            cohort,
            input_row(id, &phenotype, &chrom, 500, 0.1, 0.05, 1000),
        )
    };
    let mut emitted = win
        .feed_batch(0, 0, vec![row(0, "chr1:500:A:G")], Some(500))
        .unwrap();
    emitted.extend(
        win.feed_batch(
            1,
            0,
            vec![row(1, "chr1:500:A:G"), row(1, "chr1:500:A:C")],
            None,
        )
        .unwrap(),
    );
    assert!(
        emitted.is_empty(),
        "cohort 0 has not passed position 500, so neither allele drains"
    );
    emitted.extend(
        win.feed_batch(0, 0, vec![row(0, "chr1:500:A:C")], None)
            .unwrap(),
    );
    assert!(!win.fell_back());
    assert_eq!(
        emitted
            .iter()
            .map(|row| (row.variant_id.as_ref(), row.n_studies))
            .collect::<Vec<_>>(),
        [("chr1:500:A:C", 2), ("chr1:500:A:G", 2)]
    );
}

/// A non-positional id held in memory at one position must not pool a
/// row at another position. A copy already in a spill run is on disk and
/// is not indexed.
#[test]
fn one_id_at_two_positions_is_an_error_naming_both() {
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let dir = tempfile::tempdir().unwrap();
    let mut win = window(2, 2, 8, dir.path());
    win.expect_cohort_files([(0, 0), (1, 0)]).unwrap();
    let first = vec![
        CohortContribution::new(
            0,
            input_row("rs1", &phenotype, &chrom, 100, 0.1, 0.05, 1000),
        ),
        CohortContribution::new(
            0,
            input_row("rs2", &phenotype, &chrom, 300, 0.1, 0.05, 1000),
        ),
    ];
    win.feed_batch(0, 0, first, None).unwrap();
    assert_eq!(win.retained_unresolved(), 2);
    let second = vec![CohortContribution::new(
        1,
        input_row("rs1", &phenotype, &chrom, 200, 0.2, 0.05, 1000),
    )];
    let message = win
        .feed_batch(1, 0, second, None)
        .expect_err("one id at two positions must not pool")
        .to_string();
    assert!(
        message.contains("rs1") && message.contains("100") && message.contains("200"),
        "{message}"
    );
    assert!(!win.fell_back(), "this is not a fallback");
}

/// rs1@200 is behind the file's witness 300 and rs1 is already held at
/// 100. The id conflict is fatal; it must not be classified as an
/// unsorted file that a re-read would replace.
#[test]
fn an_unsorted_row_that_is_also_fatal_is_fatal() {
    let dir = tempfile::tempdir().unwrap();
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let mut win = window(2, 2, 8, dir.path());
    win.expect_cohort_files([(0, 0), (1, 0)]).unwrap();
    let first = vec![
        CohortContribution::new(
            0,
            input_row("rs1", &phenotype, &chrom, 100, 0.1, 0.05, 1000),
        ),
        CohortContribution::new(
            0,
            input_row("rs2", &phenotype, &chrom, 300, 0.1, 0.05, 1000),
        ),
    ];
    win.feed_batch(0, 0, first, Some(300)).unwrap();
    let behind = vec![CohortContribution::new(
        0,
        input_row("rs1", &phenotype, &chrom, 200, 0.1, 0.05, 1000),
    )];
    let error = win
        .feed_batch(0, 0, behind, Some(400))
        .expect_err("one id at two positions must fail");
    assert!(
        matches!(&error, ReplayWindowError::Fatal(message) if message.contains("already held")),
        "{error:?}"
    );
    assert!(!win.fell_back(), "a fatal feed is not a fallback");
}

/// The full-group drain emits in `(position, id)` order whether or not
/// the band spilled. String order would put `chr1:10` before `chr1:9`.
#[test]
fn the_full_group_drain_emits_in_position_order_with_and_without_spills() {
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let ids = [
        ("chr1:100:A:G", 100),
        ("chr1:10:A:G", 10),
        ("chr1:99:A:G", 99),
        ("chr1:9:A:G", 9),
    ];
    for cap in [8, 1] {
        let dir = tempfile::tempdir().unwrap();
        let mut win = window(1, 1, cap, dir.path());
        win.expect_cohort_files([(0, 0)]).unwrap();
        win.rebuffer_for_full_drain().unwrap();
        for (id, pos) in ids {
            win.accept_retained(0, &input_row(id, &phenotype, &chrom, pos, 0.1, 0.05, 1000))
                .unwrap();
            win.spill_if_over_cap().unwrap();
        }
        win.mark_file_exhausted(0, 0).unwrap();
        let emitted = finish(&mut win).unwrap();
        assert_eq!(
            emitted.iter().map(|row| row.position).collect::<Vec<_>>(),
            [9, 10, 99, 100],
            "cap {cap}"
        );
    }
}

/// Every id is spilled, so the spill merge is the only emitter. The
/// second batch fails; that error is returned and the runs are gone.
#[test]
fn an_emit_error_inside_the_spill_merge_propagates_and_deletes_the_runs() {
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let dir = tempfile::tempdir().unwrap();
    let mut win = window(1, 1, 1, dir.path()).with_emit_chunk(2);
    win.expect_cohort_files([(0, 0)]).unwrap();
    win.rebuffer_for_full_drain().unwrap();
    for ordinal in 0..6 {
        let id = variant_id(ordinal);
        win.accept_retained(
            0,
            &input_row(&id, &phenotype, &chrom, position(ordinal), 0.1, 0.05, 1000),
        )
        .unwrap();
        win.spill_if_over_cap().unwrap();
    }
    win.mark_file_exhausted(0, 0).unwrap();
    assert!(dir.path().read_dir().unwrap().next().is_some());
    let mut batches = Vec::new();
    let error = win
        .finish_group(|rows| {
            batches.push(rows.len());
            if batches.len() == 2 {
                return Err(ReplayWindowError::new("sink refused the batch"));
            }
            Ok(())
        })
        .expect_err("the sink error must propagate");
    assert_eq!(error.to_string(), "sink refused the batch");
    assert_eq!(batches, [2, 2]);
    assert!(dir.path().read_dir().unwrap().next().is_none());
}

/// A headline drop is not a cursor witness. The group's max being that
/// drop must not make a footer min behind it a backward cursor.
#[test]
fn a_headline_drop_at_the_group_max_does_not_advance_the_cursor() {
    let dir = tempfile::tempdir().unwrap();
    let mut win = window(2, 1, 8, dir.path());
    win.expect_cohort_files([(0, 0), (1, 0)]).unwrap();
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let accepted_id = "chr1:10:A:T";
    let dropped_id = "chr1:30:A:T";
    let mut accepted = input_row(accepted_id, &phenotype, &chrom, 10, 0.1, 0.05, 1000);
    accepted.effect_allele = Some("A");
    let mut dropped = input_row(dropped_id, &phenotype, &chrom, 30, 0.2, 0.05, 1000);
    dropped.effect_allele = Some("A");
    dropped.p_value = f64::NAN;
    let first = vec![
        CohortContribution::new(0, accepted),
        CohortContribution::new(0, dropped),
    ];
    let drained = win
        .feed_batch(0, 0, first, Some(15))
        .expect("a headline drop does not leave the streaming path");
    assert!(
        drained.is_empty(),
        "cohort 1 still holds every position, so the accepted row stays held"
    );
    assert_eq!(win.counters().n_dropped_null_headline, 1);
    assert_eq!(win.counters().n_allele_mismatch, 0);
}

#[test]
fn a_different_allele_is_absent_from_the_drained_rows() {
    let dir = tempfile::tempdir().unwrap();
    let mut win = window(2, 2, 8, dir.path());
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let mut mismatch = input_row("chr1:10:A:G", &phenotype, &chrom, 10, 0.4, 0.1, 1000);
    mismatch.effect_allele = Some("A");
    let mut other = input_row("chr1:10:A:G", &phenotype, &chrom, 10, -0.4, 0.1, 1000);
    other.effect_allele = Some("G");
    let mut shared_a = input_row("chr1:20:C:A", &phenotype, &chrom, 20, 0.1, 0.05, 1000);
    shared_a.effect_allele = Some("A");
    let mut shared_b = input_row("chr1:20:C:A", &phenotype, &chrom, 20, 0.3, 0.05, 1000);
    shared_b.effect_allele = Some("A");
    win.accept_retained(0, &mismatch).unwrap();
    win.accept_retained(1, &other).unwrap();
    win.accept_retained(0, &shared_a).unwrap();
    win.accept_retained(1, &shared_b).unwrap();
    let emitted = finish(&mut win).unwrap();
    assert_eq!(emitted.len(), 1);
    assert_eq!(emitted[0].variant_id.as_ref(), "chr1:20:C:A");
    assert!((emitted[0].meta_beta - 0.2).abs() < 1e-6);
    assert_eq!(win.counters().n_allele_mismatch, 1);
}

/// Cohort 1 is fed first with `G`; cohorts 0 and 2 name `A`. Whether the
/// variant drains live or from spill runs, cohort 0's allele is the
/// reference, cohort 1 is dropped, and one mismatch is counted.
#[test]
fn the_lowest_cohort_allele_is_the_reference_whatever_the_feed_order() {
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let split = variant_id(1);
    let shared = variant_id(2);
    for cap in [8, 1] {
        let dir = tempfile::tempdir().unwrap();
        let mut win = window(3, 2, cap, dir.path());
        win.expect_cohort_files([(0, 0), (1, 0), (2, 0)]).unwrap();
        let mut emitted = Vec::new();
        for (cohort, split_allele) in [(1u16, "G"), (0, "A"), (2, "A")] {
            let beta = 0.1 * f32::from(cohort + 1);
            let mut split_row =
                input_row(&split, &phenotype, &chrom, position(1), beta, 0.05, 1000);
            split_row.effect_allele = Some(split_allele);
            let shared_row = input_row(&shared, &phenotype, &chrom, position(2), beta, 0.05, 1000);
            let rows = vec![
                CohortContribution::new(cohort, split_row),
                CohortContribution::new(cohort, shared_row),
            ];
            emitted.extend(win.feed_batch(cohort, 0, rows, None).unwrap());
        }
        emitted.extend(finish(&mut win).unwrap());
        let pooled: Vec<_> = emitted
            .iter()
            .map(|row| (row.variant_id.as_ref(), row.cohorts_included.as_str()))
            .collect();
        assert_eq!(
            pooled,
            [
                (split.as_str(), "pop0,pop2"),
                (shared.as_str(), "pop0,pop1,pop2")
            ],
            "cap {cap}"
        );
        assert_eq!(win.counters().n_allele_mismatch, 1, "cap {cap}");
    }
}

#[test]
fn two_files_of_one_cohort_hold_until_both_are_past_the_variant() {
    let dir = tempfile::tempdir().unwrap();
    let mut win = window(2, 2, 8, dir.path());
    win.expect_cohort_files([(0, 0), (0, 1), (1, 0)]).unwrap();
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let id = variant_id(0);
    let pos = position(0);
    let feed = |win: &mut ReplayWindow, cohort: u16, slot: u32, beta: f32, next: Option<u32>| {
        let borrowed = vec![CohortContribution::new(
            cohort,
            input_row(&id, &phenotype, &chrom, pos, beta, 0.05, 1000),
        )];
        win.feed_batch(cohort, slot, borrowed, next).unwrap()
    };
    let early = feed(&mut win, 0, 0, 0.10, None);
    assert!(
        early.is_empty(),
        "finishing one file of a cohort must not emit"
    );
    let still = feed(&mut win, 1, 0, 0.20, None);
    assert!(
        still.is_empty(),
        "the unread sibling file must keep the variant unresolved"
    );
    let mut emitted = feed(&mut win, 0, 1, 0.11, None);
    emitted.extend(win.file_finished(0, 0).unwrap());
    emitted.extend(win.file_finished(0, 1).unwrap());
    emitted.extend(win.file_finished(1, 0).unwrap());
    emitted.extend(finish(&mut win).unwrap());
    assert_eq!(emitted.len(), 1, "one variant, one row");
    assert_eq!(emitted[0].n_studies, 2);
    assert_eq!(win.counters().n_dropped_duplicate_cohort, 1);
    assert_eq!(emitted[0].cohorts_included, "pop0,pop1");
}

#[test]
fn interleaved_cohort_row_groups_match_full_group_drain() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = six_cohort_fixture();
    let mut win = window(6, 1, 8, dir.path());
    let mut emitted = Vec::new();
    play(&mut win, &fixture, &mut emitted).unwrap();
    emitted.sort_by(|a, b| a.variant_id.cmp(&b.variant_id));
    let (mut expected, expected_counters) = reference(&fixture, 1);
    expected.sort_by(|a, b| a.variant_id.cmp(&b.variant_id));
    assert_eq!(
        emitted
            .iter()
            .map(|r| r.variant_id.as_ref())
            .collect::<Vec<_>>(),
        expected
            .iter()
            .map(|r| r.variant_id.as_ref())
            .collect::<Vec<_>>()
    );
    for (actual, exp) in emitted.iter().zip(&expected) {
        assert_bit_match(actual, exp);
    }
    assert_counters(win.counters(), &expected_counters);
    assert!(
        win.peak_unresolved() <= 8,
        "peak unresolved {} exceeded cap 8",
        win.peak_unresolved()
    );
}

#[test]
fn spill_when_the_band_exceeds_cap_still_matches() {
    let dir = tempfile::tempdir().unwrap();
    let n_variants = 6u32;
    let mut groups = vec![Vec::new(); 6];
    for cohort in 0..5u16 {
        let rows: Vec<_> = (0..n_variants)
            .map(|ordinal| (ordinal, 10 + i32::from(cohort), 40 + i32::from(cohort)))
            .collect();
        groups[cohort as usize].push(rows);
    }
    groups[5].push(vec![(0, 12, 44)]);
    groups[5].push((1..n_variants).map(|ordinal| (ordinal, 12, 44)).collect());
    let fixture = Fixture {
        phenotype: Arc::from("phe"),
        chrom: Arc::from("chr1"),
        groups,
        present: (0..6).collect(),
    };
    let mut win = window(6, 1, 3, dir.path());
    let mut emitted = Vec::new();
    play(&mut win, &fixture, &mut emitted).unwrap();
    emitted.sort_by(|a, b| a.variant_id.cmp(&b.variant_id));
    let (mut expected, expected_counters) = reference(&fixture, 1);
    expected.sort_by(|a, b| a.variant_id.cmp(&b.variant_id));
    assert_eq!(emitted.len(), expected.len());
    for (actual, exp) in emitted.iter().zip(&expected) {
        assert_bit_match(actual, exp);
    }
    assert_counters(win.counters(), &expected_counters);
    assert!(
        win.peak_unresolved() > 3,
        "the lagged band must have exceeded the cap"
    );
    assert!(dir.path().read_dir().unwrap().next().is_none());
}

#[test]
fn partial_variant_follows_min_cohorts() {
    let dir = tempfile::tempdir().unwrap();
    let mut groups = vec![Vec::new(); 6];
    groups[0].push(vec![(0, 100, 50)]);
    groups[1].push(vec![(0, 200, 60)]);
    let fixture = Fixture {
        phenotype: Arc::from("phe"),
        chrom: Arc::from("chr1"),
        groups,
        present: (0..6).collect(),
    };
    for (min_cohorts, expect_emit) in [(2usize, true), (3, false)] {
        let mut win = window(6, min_cohorts, 8, dir.path());
        let mut emitted = Vec::new();
        play(&mut win, &fixture, &mut emitted).unwrap();
        let (expected, expected_counters) = reference(&fixture, min_cohorts);
        assert_eq!(emitted.len(), usize::from(expect_emit));
        assert_eq!(expected.len(), usize::from(expect_emit));
        if expect_emit {
            assert_bit_match(&emitted[0], &expected[0]);
        }
        assert_counters(win.counters(), &expected_counters);
    }
}

#[test]
fn duplicate_inside_one_row_group_and_split_across_row_groups_collapse_once() {
    let dir = tempfile::tempdir().unwrap();
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let mut win = window(2, 1, 8, dir.path());
    win.expect_cohort_files([(0, 0), (1, 0)]).unwrap();
    let id = variant_id(0);
    let pos = position(0);
    let mut emitted = Vec::new();
    let mut feed = |cohort: u16, copies: &[(f32, f32, u32)], next_position: Option<u32>| {
        let borrowed: Vec<CohortContribution<'_>> = copies
            .iter()
            .map(|(beta, se, n)| {
                CohortContribution::new(
                    cohort,
                    input_row(&id, &phenotype, &chrom, pos, *beta, *se, *n),
                )
            })
            .collect();
        emitted.extend(win.feed_batch(cohort, 0, borrowed, next_position).unwrap());
    };
    feed(0, &[(0.10, 0.05, 1100), (0.10, 0.05, 1100)], Some(9999));
    feed(1, &[(0.20, 0.06, 1200)], Some(pos));
    feed(1, &[(0.90, 0.06, 1200)], None);
    emitted.extend(win.file_finished(0, 0).unwrap());
    emitted.extend(win.file_finished(1, 0).unwrap());
    emitted.extend(finish(&mut win).unwrap());
    assert_eq!(emitted.len(), 1);
    assert_eq!(emitted[0].n_studies, 2);
    assert_eq!(
        (
            win.counters().n_dropped_duplicate_cohort,
            win.counters().n_duplicate_cohort_divergent,
            emitted[0].n_studies,
        ),
        (2, 1, 2)
    );
    assert_eq!(emitted[0].cohorts_included, "pop0,pop1");
}

#[test]
fn empty_file_and_absent_file_do_not_hold_the_merge() {
    let dir = tempfile::tempdir().unwrap();
    let mut groups = vec![Vec::new(); 6];
    for cohort in [0usize, 2, 3, 5] {
        groups[cohort].push(vec![(0, 50 + cohort as i32, 40)]);
    }
    let fixture = Fixture {
        phenotype: Arc::from("phe-one"),
        chrom: Arc::from("chr2"),
        groups,
        present: vec![0, 1, 2, 3, 5],
    };
    let mut win = window(6, 2, 4, dir.path());
    let mut emitted = Vec::new();
    emitted.extend(win.file_finished(1, 0).unwrap());
    play(&mut win, &fixture, &mut emitted).unwrap();
    emitted.sort_by(|a, b| a.variant_id.cmp(&b.variant_id));
    let (mut expected, expected_counters) = reference(&fixture, 2);
    expected.sort_by(|a, b| a.variant_id.cmp(&b.variant_id));
    assert_eq!(emitted.len(), 1, "four present cohorts meet min_cohorts=2");
    assert_bit_match(&emitted[0], &expected[0]);
    assert_counters(win.counters(), &expected_counters);
    assert_eq!(emitted[0].n_studies, 4);
}

/// A full-group re-read over 400 variants with a cap of 8, spilled after
/// each 4-row batch. Spilled ids live on disk, so the id index holds at
/// most the cap plus one batch, and the rows match a serial drain.
#[test]
fn a_spilling_reread_keeps_the_id_index_within_the_cap() {
    const CAP: usize = 8;
    const BATCH: usize = 4;
    let dir = tempfile::tempdir().unwrap();
    let mut win = window(2, 1, CAP, dir.path());
    win.expect_cohort_files([(0, 0), (1, 0)]).unwrap();
    win.rebuffer_for_full_drain().unwrap();
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let ids: Vec<String> = (0..400).map(variant_id).collect();
    let row = |cohort: u16, ordinal: u32| {
        let (beta, se) = beta_se(100 + ordinal as i32, 50, cohort);
        CohortContribution::new(
            cohort,
            input_row(
                &ids[ordinal as usize],
                &phenotype,
                &chrom,
                position(ordinal),
                beta,
                se,
                1000,
            ),
        )
    };
    let feed: Vec<(u16, u32)> = [0u16, 1]
        .iter()
        .flat_map(|&cohort| (0..400).map(move |ordinal| (cohort, ordinal)))
        .collect();
    let mut peak_held = 0;
    for batch in feed.chunks(BATCH) {
        for &(cohort, ordinal) in batch {
            win.accept_retained(cohort, &row(cohort, ordinal).row)
                .unwrap();
        }
        win.spill_if_over_cap().unwrap();
        peak_held = peak_held.max(win.held_ids());
    }
    assert!(win.spill_runs() > 1);
    assert!(
        peak_held <= CAP + BATCH,
        "id index reached {peak_held}, past cap {CAP} plus one batch"
    );
    win.mark_file_exhausted(0, 0).unwrap();
    win.mark_file_exhausted(1, 0).unwrap();
    let mut emitted = finish(&mut win).unwrap();
    emitted.sort_by(|a, b| (a.position, &a.variant_id).cmp(&(b.position, &b.variant_id)));
    let (expected, expected_counters) = sink_pool(
        2,
        1,
        feed.iter().map(|&(cohort, ordinal)| row(cohort, ordinal)),
    );
    assert_eq!(emitted.len(), expected.len());
    for (actual, exp) in emitted.iter().zip(&expected) {
        assert_bit_match(actual, exp);
    }
    assert_counters(win.counters(), &expected_counters);
}

/// c0 runs ahead while c1 holds the opening position, so the band spills.
/// c1 then feeds the spilled positions; those rows join the spill merge.
/// A later band streams. Rows and counters match a serial drain, and
/// every variant is emitted once.
#[test]
fn rows_behind_the_spill_watermark_match_a_serial_drain() {
    const CAP: usize = 4;
    let dir = tempfile::tempdir().unwrap();
    let mut win = window(2, 1, CAP, dir.path());
    win.expect_cohort_files([(0, 0), (1, 0)]).unwrap();
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let ids: Vec<String> = (0..24).map(variant_id).collect();
    let row = |cohort: u16, ordinal: u32| {
        let (beta, se) = beta_se(100 + ordinal as i32, 50, cohort);
        CohortContribution::new(
            cohort,
            input_row(
                &ids[ordinal as usize],
                &phenotype,
                &chrom,
                position(ordinal),
                beta,
                se,
                1000,
            ),
        )
    };
    let feeds: [(u16, std::ops::Range<u32>, Option<u32>); 6] = [
        (0, 0..10, Some(position(10))),
        (1, 0..6, Some(position(6))),
        (1, 6..12, Some(position(12))),
        (0, 10..18, Some(position(18))),
        (1, 12..24, None),
        (0, 18..24, None),
    ];
    let mut emitted = Vec::new();
    for (cohort, ordinals, next) in feeds.clone() {
        let rows = ordinals.map(|ordinal| row(cohort, ordinal));
        emitted.extend(win.feed_batch(cohort, 0, rows, next).unwrap());
        assert!(win.held_ids() <= CAP + 12, "held {}", win.held_ids());
    }
    emitted.extend(finish(&mut win).unwrap());
    assert!(!win.fell_back());
    assert!(win.spill_runs() > 0, "the lagged band must spill");
    emitted.sort_by(|a, b| (a.position, &a.variant_id).cmp(&(b.position, &b.variant_id)));
    let (expected, expected_counters) = sink_pool(
        2,
        1,
        feeds.iter().flat_map(|(cohort, ordinals, _)| {
            ordinals.clone().map(|ordinal| row(*cohort, ordinal))
        }),
    );
    assert_eq!(emitted.len(), expected.len());
    for (actual, exp) in emitted.iter().zip(&expected) {
        assert_bit_match(actual, exp);
    }
    assert_counters(win.counters(), &expected_counters);
    assert!(dir.path().read_dir().unwrap().next().is_none());
}

/// c0 writes `id0` twice with different betas, one copy in a spill run
/// and one held after it. The spilled window pools it like the serial
/// sink.
#[test]
fn a_divergent_duplicate_split_by_a_spill_pools_like_the_serial_sink() {
    let dir = tempfile::tempdir().unwrap();
    let mut win = window(2, 1, 1, dir.path());
    win.expect_cohort_files([(0, 0), (1, 0)]).unwrap();
    win.rebuffer_for_full_drain().unwrap();
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let ids: Vec<String> = (0..2).map(variant_id).collect();
    let row = |cohort: u16, ordinal: usize, beta: f32| {
        CohortContribution::new(
            cohort,
            input_row(
                &ids[ordinal],
                &phenotype,
                &chrom,
                position(ordinal as u32),
                beta,
                0.05,
                1000,
            ),
        )
    };
    let bands: [&[(u16, usize, f32)]; 3] = [
        &[(0, 0, 0.1), (0, 1, 0.3)],
        &[(0, 0, 0.9), (1, 0, 0.2)],
        &[(1, 1, 0.4)],
    ];
    for band in bands {
        for &(cohort, ordinal, beta) in band {
            win.accept_retained(cohort, &row(cohort, ordinal, beta).row)
                .unwrap();
        }
        win.spill_if_over_cap().unwrap();
    }
    assert!(win.spill_runs() > 1, "each band must spill");
    win.mark_file_exhausted(0, 0).unwrap();
    win.mark_file_exhausted(1, 0).unwrap();
    let emitted = finish(&mut win).unwrap();
    let (expected, expected_counters) = sink_pool(
        2,
        1,
        bands
            .iter()
            .copied()
            .flatten()
            .map(|&(cohort, ordinal, beta)| row(cohort, ordinal, beta)),
    );
    assert_eq!(emitted.len(), expected.len());
    for (actual, exp) in emitted.iter().zip(&expected) {
        assert_bit_match(actual, exp);
    }
    assert_counters(win.counters(), &expected_counters);
    assert_eq!(win.counters().n_duplicate_cohort_divergent, 1);
}

/// One cohort holds two rows for a variant with the same allele and
/// different beta and SE, as two files of one leaf can. The copy with the
/// smaller SE survives in either arrival order, on the serial sink and on
/// the window whether or not each copy lands in its own spill run. It
/// carries the larger beta, so a beta-first order would keep the other.
#[test]
fn a_same_cohort_duplicate_keeps_the_smaller_se_regardless_of_arrival_and_spill() {
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let id = "chr1:10:A:G";
    let precise = (0.9f32, 0.03f32);
    let noisy = (0.1f32, 0.07f32);
    let rows = |copies: [(f32, f32); 2]| -> Vec<CohortContribution<'_>> {
        copies
            .into_iter()
            .zip([("chr1:15:A:G", 15), ("chr1:16:A:G", 16)])
            .flat_map(|((beta, se), (filler, filler_position))| {
                [
                    CohortContribution::new(
                        0,
                        input_row(id, &phenotype, &chrom, 10, beta, se, 1000),
                    ),
                    CohortContribution::new(
                        1,
                        input_row(filler, &phenotype, &chrom, filler_position, 0.2, 0.05, 1000),
                    ),
                ]
            })
            .collect()
    };
    let replayed = |copies: [(f32, f32); 2], spill: bool| -> Vec<MetaResult> {
        let dir = tempfile::tempdir().unwrap();
        let mut win = window(2, 1, if spill { 1 } else { 8192 }, dir.path());
        win.expect_cohort_files([(0, 0), (0, 1), (1, 0)]).unwrap();
        win.rebuffer_for_full_drain().unwrap();
        for band in rows(copies).chunks(2) {
            for item in band {
                win.accept_retained(item.cohort_idx, &item.row).unwrap();
            }
            win.spill_if_over_cap().unwrap();
        }
        if spill {
            assert_eq!(win.spill_runs(), 2, "one run per copy");
        }
        win.mark_file_exhausted(0, 0).unwrap();
        win.mark_file_exhausted(0, 1).unwrap();
        win.mark_file_exhausted(1, 0).unwrap();
        let emitted = finish(&mut win).unwrap();
        assert_eq!(win.counters().n_duplicate_cohort_divergent, 1);
        emitted
    };
    let (reference, _) = sink_pool(2, 1, rows([precise, noisy]));
    let duplicated = reference
        .iter()
        .find(|row| row.variant_id.as_ref() == id)
        .expect("the duplicated variant pools");
    assert_eq!(
        (duplicated.meta_beta.to_bits(), duplicated.n_studies),
        (precise.0.to_bits(), 1)
    );
    let assert_matches_reference = |actual: &[MetaResult], label: &str| {
        assert_eq!(actual.len(), reference.len(), "{label}");
        for (actual, expected) in actual.iter().zip(&reference) {
            assert_bit_match(actual, expected);
        }
    };
    for copies in [[noisy, precise], [precise, noisy]] {
        let (inline, counters) = sink_pool(2, 1, rows(copies));
        assert_eq!(counters.n_duplicate_cohort_divergent, 1);
        assert_matches_reference(&inline, &format!("sink, arrival {copies:?}"));
        for spill in [false, true] {
            assert_matches_reference(
                &replayed(copies, spill),
                &format!("window, arrival {copies:?}, spill={spill}"),
            );
        }
    }
}

#[test]
fn unsorted_reread_accept_retained_spills_when_band_exceeds_cap() {
    let dir = tempfile::tempdir().unwrap();
    let cap = 2usize;
    let mut win = window(1, 1, cap, dir.path());
    win.expect_cohort_files([(0, 0)]).unwrap();
    win.rebuffer_for_full_drain().unwrap();
    let phenotype: Arc<str> = Arc::from("phe");
    let chrom: Arc<str> = Arc::from("chr1");
    let mut peak_resident = 0usize;
    let groups = [vec![3u32, 1, 4], vec![0u32, 2, 5]];
    let ids: Vec<String> = (0..6).map(variant_id).collect();
    let (beta, se) = beta_se(100, 50, 0);
    let row = |ordinal: u32| {
        let id = &ids[ordinal as usize];
        input_row(id, &phenotype, &chrom, position(ordinal), beta, se, 1000)
    };
    for group in &groups {
        for &ordinal in group {
            win.accept_retained(0, &row(ordinal)).unwrap();
        }
        win.spill_if_over_cap().unwrap();
        let resident = win.retained_unresolved();
        peak_resident = peak_resident.max(resident);
        assert!(resident <= cap, "resident {resident} exceeded cap {cap}");
    }
    assert!(peak_resident <= cap);
    assert!(win.peak_unresolved() > cap);
    win.mark_file_exhausted(0, 0).unwrap();
    let emitted = finish(&mut win).unwrap();
    let (expected, _) = sink_pool(
        1,
        1,
        groups
            .iter()
            .flatten()
            .map(|&ordinal| CohortContribution::new(0, row(ordinal))),
    );
    assert_eq!(emitted.len(), expected.len());
    for (actual, exp) in emitted.iter().zip(&expected) {
        assert_bit_match(actual, exp);
    }
    assert!(dir.path().read_dir().unwrap().next().is_none());
}
