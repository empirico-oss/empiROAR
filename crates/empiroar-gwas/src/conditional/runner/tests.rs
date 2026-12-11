use super::*;
use crate::entities::{BinaryContingencyTable, RegressionType, ResultStatus, VariantPhenotypePair};
use std::collections::HashMap;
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

fn result(variant_id: &str, p_value: f64) -> AssociationResult {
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
        score_beta: Some(0.1),
        firth_beta: None,
        score_odds_ratio: None,
        firth_odds_ratio: None,
        contingency_odds_ratio: None,
        beta: Some(0.1),
        standard_error: Some(0.02),
        chi_square: None,
        score_statistic: None,
        score_variance: None,
        regression_type: RegressionType::LinearRegression,
        table: zero_table(),
        forced_firth: None,
        forced_firth_attempted: None,
        genotype_recoded: None,
        reoriented: false,
        fisher_route: None,
        alleles: None,
    }
}

fn capture(
    round: usize,
    lead_id: &str,
    lead_rank: usize,
    results: Vec<AssociationResult>,
) -> RoundCapture {
    let r2_by_variant = results
        .iter()
        .map(|r| {
            let id = r.variant_phenotype_pair.variant_id.clone();
            let r2 = if id == lead_id { 1.0 } else { 0.3 };
            (id, r2)
        })
        .collect::<HashMap<_, _>>();
    RoundCapture {
        round,
        lead_id: lead_id.to_string(),
        lead_rank,
        results,
        r2_by_variant,
    }
}

#[test]
fn summary_tracks_only_leads_and_variants_of_interest() {
    // Region has four variants; A and B become leads, C is a VOI, D is an
    // ordinary non-lead variant that must never appear in the summary.
    let a = "chr1:100:A:G";
    let b = "chr1:200:C:T";
    let c = "chr1:300:G:A"; // variant of interest
    let d = "chr1:400:T:C"; // ordinary variant

    let round0 = capture(
        0,
        a,
        0,
        vec![
            result(a, 1e-8),
            result(b, 1e-4),
            result(c, 1e-3),
            result(d, 5e-2),
        ],
    );
    // After conditioning on A: A's signal decays, B becomes the lead.
    let round1 = capture(
        1,
        b,
        0,
        vec![
            result(a, 2e-1),
            result(b, 1e-6),
            result(c, 9e-4),
            result(d, 6e-2),
        ],
    );

    let captures = vec![round0, round1];
    let selected = vec![a.to_string(), b.to_string()];
    let vois = vec![c.to_string()];

    let summary = assemble_summary(&captures, &selected, None, &vois, None, "pheno");

    // Two rounds x three tracked variants (A, B, C); D is excluded.
    assert_eq!(summary.rows.len(), 6);
    assert!(summary.rows.iter().all(|r| r.variant_id != d));

    // A is the round-0 lead and decays in round 1 (still tracked).
    let a0 = summary
        .rows
        .iter()
        .find(|r| r.variant_id == a && r.condition_num == 0)
        .expect("A in round 0");
    assert!(a0.is_lead);
    assert_eq!(a0.lead_round, Some(0));
    assert!((a0.r2.unwrap() - 1.0).abs() < 1e-12);
    let a1 = summary
        .rows
        .iter()
        .find(|r| r.variant_id == a && r.condition_num == 1)
        .expect("A tracked in round 1");
    assert!(!a1.is_lead);
    assert!(
        a1.p_value > a0.p_value,
        "A's p-value must decay after conditioning"
    );

    // B is the round-1 lead.
    let b1 = summary
        .rows
        .iter()
        .find(|r| r.variant_id == b && r.condition_num == 1)
        .expect("B in round 1");
    assert!(b1.is_lead);
    assert_eq!(b1.lead_round, Some(0));

    // C is reported every round, marked as a variant of interest, never lead.
    let c_rows: Vec<_> = summary.rows.iter().filter(|r| r.variant_id == c).collect();
    assert_eq!(c_rows.len(), 2);
    assert!(c_rows
        .iter()
        .all(|r| r.is_variant_of_interest && !r.is_lead));
}

#[test]
fn summary_skips_rounds_missing_the_tracked_variant() {
    let a = "chr1:100:A:G";
    let b = "chr1:200:C:T";
    // Round 0 has both; round 1 dropped B (e.g. filtered), so B is only
    // reported for round 0.
    let round0 = capture(0, a, 0, vec![result(a, 1e-8), result(b, 1e-5)]);
    let round1 = capture(1, a, 0, vec![result(a, 1e-8)]);
    let summary = assemble_summary(
        &[round0, round1],
        &[a.to_string(), b.to_string()],
        None,
        &[],
        None,
        "pheno",
    );
    let b_rounds: Vec<_> = summary
        .rows
        .iter()
        .filter(|r| r.variant_id == b)
        .map(|r| r.condition_num)
        .collect();
    assert_eq!(b_rounds, vec![0]);
}

#[test]
fn summary_includes_terminal_lead_and_voi_survival() {
    // Round 0's lead A cleared the threshold and was conditioned on. Round 1
    // is the terminal round: after conditioning out A, the best remaining
    // eligible signal B is sub-threshold, so B is recorded but never
    // conditioned on (absent from `selected_ids`) and surfaced via
    // `terminal_lead`. C is a rare variant of interest whose post-
    // conditioning statistics must remain visible even though it never leads.
    let a = "chr1:100:A:G";
    let b = "chr1:200:C:T"; // terminal (sub-threshold) lead
    let c = "chr1:300:G:A"; // variant of interest
    let d = "chr1:400:T:C"; // ordinary variant, never tracked

    let round0 = capture(
        0,
        a,
        0,
        vec![
            result(a, 1e-9),
            result(b, 1e-4),
            result(c, 1e-2),
            result(d, 5e-2),
        ],
    );
    // Terminal round conditioned on A: A decays, B is the best residual but
    // sub-threshold, C survives with a still-notable p-value.
    let round1 = capture(
        1,
        b,
        0,
        vec![
            result(a, 3e-1),
            result(b, 1e-6),
            result(c, 4e-4),
            result(d, 7e-2),
        ],
    );

    let captures = vec![round0, round1];
    // A is the only conditioned lead; B is the terminal (unconditioned) lead.
    let selected = vec![a.to_string()];
    let vois = vec![c.to_string()];

    let summary = assemble_summary(&captures, &selected, Some(b), &vois, None, "pheno");

    // D never appears; A, B, C are tracked across both rounds.
    assert!(summary.rows.iter().all(|r| r.variant_id != d));

    // The terminal lead B is present as this round's index_variant but is
    // not is_lead — it was never conditioned on.
    let b1 = summary
        .rows
        .iter()
        .find(|r| r.variant_id == b && r.condition_num == 1)
        .expect("terminal peak B in round 1");
    assert!(
        !b1.is_lead,
        "unconditioned residual must not be marked is_lead"
    );
    assert_eq!(b1.index_variant, b);
    assert!(b1.lead_round.is_none());
    let b0 = summary
        .rows
        .iter()
        .find(|r| r.variant_id == b && r.condition_num == 0)
        .expect("terminal peak B tracked in round 0 too");
    assert!(!b0.is_lead, "B is not a lead in round 0");

    assert!(
        summary
            .rows
            .iter()
            .filter(|r| r.is_lead)
            .all(|r| r.variant_id == a),
        "is_lead must be exactly the conditioned selected_ids"
    );

    // The VOI C's survival after conditioning is visible in the terminal
    // round — the whole point of emitting it.
    let c1 = summary
        .rows
        .iter()
        .find(|r| r.variant_id == c && r.condition_num == 1)
        .expect("VOI C must be reported in the terminal round");
    assert!(c1.is_variant_of_interest && !c1.is_lead);
}

#[test]
fn anchor_window_resolves_interval() {
    let spec = ConditionalRegionSpec::AnchorWindow {
        anchor_variant: "chr11:64591780:T:C".to_string(),
        flank_bp: 250_000,
    };
    let (interval, anchor) = spec.resolve().expect("resolve");
    assert_eq!(interval.chromosome, "chr11");
    assert_eq!(interval.start_pos, 64_591_780 - 250_000);
    assert_eq!(interval.end_pos, 64_591_780 + 250_000);
    assert_eq!(anchor.as_deref(), Some("chr11:64591780:T:C"));
}

#[test]
fn anchor_window_clamps_start_to_one() {
    let spec = ConditionalRegionSpec::AnchorWindow {
        anchor_variant: "chr1:100:A:G".to_string(),
        flank_bp: 250_000,
    };
    let (interval, _) = spec.resolve().expect("resolve");
    assert_eq!(interval.start_pos, 1);
}

#[test]
fn interval_spec_passes_through() {
    let interval = RegionalInterval {
        chromosome: "chr2".to_string(),
        start_pos: 10,
        end_pos: 20,
    };
    let spec = ConditionalRegionSpec::Interval(interval.clone());
    let (resolved, anchor) = spec.resolve().expect("resolve");
    assert_eq!(resolved, interval);
    assert!(anchor.is_none());
}

#[test]
fn stop_reason_labels_are_stable() {
    assert_eq!(StopReason::PStopThreshold.label(), "p_stop_threshold");
    assert_eq!(StopReason::MaxRounds.label(), "max_rounds");
    assert_eq!(StopReason::NoResults.label(), "no_results");
    assert_eq!(StopReason::NoEligibleLead.label(), "no_eligible_lead");
}

#[test]
fn region_round_data_default_is_unprobed_max_rounds() {
    // A default (e.g. an empty region that produced no rounds) reports no
    // residual signal and attributes the stop to the round budget rather
    // than fabricating a threshold crossing.
    let data = RegionRoundData::default();
    assert_eq!(data.stop_reason, StopReason::MaxRounds);
    assert!(data.residual_min_p_value.is_none());
    assert_eq!(data.rounds_run, 0);
}

/// Test sink that records each round's `(round, row_count)` and the total
/// rows it saw, standing in for a persistence backend so the streaming
/// contract can be exercised without a live GWAS run.
#[derive(Default)]
struct CollectingSink {
    rounds: Vec<(usize, usize)>,
    rows: Vec<PerRoundRow>,
}

impl PerRoundSink for CollectingSink {
    fn on_round(&mut self, round: usize, rows: &[PerRoundRow]) -> Result<(), Box<dyn Error>> {
        self.rounds.push((round, rows.len()));
        self.rows.extend_from_slice(rows);
        Ok(())
    }
}

fn per_round_row(variant_id: &str, round: usize) -> PerRoundRow {
    PerRoundRow::from_result(
        &result(variant_id, 1e-8),
        "sset",
        "L0",
        round,
        "pheno",
        variant_id,
        Some(1.0),
    )
}

#[test]
fn collecting_sink_receives_each_round_in_order() {
    let mut sink = CollectingSink::default();
    sink.on_round(
        0,
        &[
            per_round_row("chr1:1:A:G", 0),
            per_round_row("chr1:2:A:G", 0),
        ],
    )
    .unwrap();
    sink.on_round(1, &[per_round_row("chr1:1:A:G", 1)]).unwrap();

    assert_eq!(sink.rounds, vec![(0, 2), (1, 1)]);
    assert_eq!(sink.rows.len(), 3);
    // Identity keys are stamped at construction and survive to the sink.
    assert!(sink
        .rows
        .iter()
        .all(|r| r.sample_set_id == "sset" && r.locus_id == "L0"));
}

#[test]
fn null_sink_is_a_noop() {
    let mut sink = NullPerRoundSink;
    // Accepts any input without error and retains nothing observable.
    sink.on_round(0, &[per_round_row("chr1:1:A:G", 0)]).unwrap();
    sink.on_round(1, &[]).unwrap();
}

#[test]
fn tee_sink_fans_out_to_both() {
    let mut a = CollectingSink::default();
    let mut b = CollectingSink::default();
    {
        let mut tee = TeePerRoundSink {
            first: &mut a,
            second: &mut b,
        };
        tee.on_round(0, &[per_round_row("chr1:1:A:G", 0)]).unwrap();
        tee.on_round(1, &[per_round_row("chr1:2:A:G", 1)]).unwrap();
    }
    assert_eq!(a.rounds, vec![(0, 1), (1, 1)]);
    assert_eq!(b.rounds, vec![(0, 1), (1, 1)]);
    assert_eq!(a.rows.len(), 2);
    assert_eq!(b.rows.len(), 2);
}

#[test]
fn rejects_non_default_output_schema_before_session() {
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("out");
    let mut config = conditional_config(None);
    config.output_dir = output.to_str().unwrap().to_string();
    config.base.output_path = config.output_dir.clone();
    config.regions = vec![ConditionalRegionSpec::Interval(RegionalInterval {
        chromosome: "chr1".to_string(),
        start_pos: 1,
        end_pos: 100,
    })];
    config.base.output_schema =
        crate::results_repo::GwasOutputSchema::try_from_names_allowing_partial(&[
            "genetic_entity_id".to_string(),
            "position".to_string(),
            "p_value".to_string(),
        ])
        .unwrap();

    let err = run_gwas_conditional(config).expect_err("a subset schema is refused");
    let message = err.to_string();
    assert!(
        message.contains("gwas-conditional") && message.contains("--output-schema"),
        "{message}"
    );
    assert!(
        !output.join("metadata").exists(),
        "refusal happens before the session opens"
    );
}

fn conditional_config(region_label: Option<&str>) -> ConditionalGwasConfig {
    ConditionalGwasConfig {
        base: crate::test_support::minimal_gwas_config("gs://bucket/out"),
        regions: Vec::new(),
        p_stop_threshold: 5e-8,
        max_rounds: 2,
        emit_per_round: true,
        emit_per_round_parquet: true,
        label_ld: false,
        output_dir: "gs://bucket/out".to_string(),
        region_label: region_label.map(str::to_string),
        variants_of_interest: Vec::new(),
    }
}

fn interval() -> RegionalInterval {
    RegionalInterval {
        chromosome: "chr11".to_string(),
        start_pos: 64_000_000,
        end_pos: 64_500_000,
    }
}

/// The file names the layout produces are the documented output contract, so
/// the mapping from config to [`RegionNaming`] is pinned end to end. This is
/// the wiring the per-region path helpers encode; a mistake
/// here writes real results to the wrong names rather than failing.
#[test]
fn region_naming_drives_the_documented_artifact_names() {
    let layout = ConditionalOutputLayout::new(
        "gs://bucket/out",
        std::sync::Arc::new(empiroar_storage::InMemoryStorageBackend::new()),
    );
    let naming = region_naming(
        &conditional_config(Some("URAT1")),
        &interval(),
        "Urate",
        "r1",
    );

    let region_dir = "gs://bucket/out/conditional_URAT1_Urate_chr11_64000000_64500000_r1";
    assert_eq!(
        layout.summary_tsv(&naming),
        format!("{region_dir}/summary_Urate_URAT1_chr11_64000000_64500000_r1.tsv")
    );
    assert_eq!(
        layout.per_round_parquet(&naming),
        format!("{region_dir}/per_round_Urate_chr11_64000000_r1.parquet")
    );
    // The per-round TSVs sit under the output root, not the region dir.
    assert_eq!(
        layout.per_round_tsv(&naming, 3),
        "gs://bucket/out/per_round_Urate_chr11_64000000_r1_round3.tsv"
    );
}

#[test]
fn an_unlabeled_region_names_its_artifacts_region() {
    let naming = region_naming(&conditional_config(None), &interval(), "Urate", "r1");
    assert_eq!(naming.label, "region");
}

/// The per-round TSV sink's serialization, separated from its destination so
/// the column contract is checked without a write.
#[test]
fn per_round_tsv_emits_a_header_and_one_line_per_row() {
    let rows = vec![
        per_round_row("chr1:1:A:G", 2),
        per_round_row("chr1:2:A:G", 2),
    ];
    let tsv = PerRoundTsvSink::to_tsv(&rows);
    let lines: Vec<&str> = tsv.lines().collect();
    assert_eq!(lines.len(), 3);
    assert!(lines[0].starts_with("variant_id\tp_value\tbeta"));
    assert!(lines[1].starts_with("chr1:1:A:G\t"));
    assert!(
        lines[1].ends_with("\tLinearRegression"),
        "regression type is the last column, got: {}",
        lines[1]
    );
}
