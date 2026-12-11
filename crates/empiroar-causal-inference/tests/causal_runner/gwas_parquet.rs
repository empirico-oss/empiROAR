// ---------------------------------------------------------------------------
// End to end: real parquet in, real harmonization, real tables out
// ---------------------------------------------------------------------------

/// One row of a GWAS fixture leaf. Only the columns the reader canonicalizes from
/// are varied; the rest are constants a real writer would fill.
struct GwasFixtureRow {
    variant_id: &'static str,
    position: u32,
    beta: f32,
}

/// Write a GWAS parquet leaf at
/// `<root>/sample_set_id=all/phenotype_id=<phenotype>/chrom=1/part-0.parquet`.
///
/// The schema is built from `empiroar_sumstats::columns::gwas::LOAD_PROJECTION`, and
/// the partition columns are deliberately **absent from the file body** — exactly as
/// the real GWAS writer leaves them, so this exercises the reader's path recovery
/// rather than a convenience the real layout does not offer.
fn write_gwas_leaf(root: &Path, phenotype: &str, rows: &[GwasFixtureRow]) {
    use arrow::array::{ArrayRef, Float32Builder, Float64Builder, StringBuilder, UInt32Builder};
    use arrow::datatypes::{Field, Schema};
    use empiroar_sumstats::columns::gwas;
    use parquet::arrow::ArrowWriter;

    let schema = Arc::new(Schema::new(
        gwas::LOAD_PROJECTION
            .iter()
            .map(|column| Field::new(column.name, column.data_type.clone(), column.nullable))
            .collect::<Vec<_>>(),
    ));

    let mut variant_id = StringBuilder::new();
    let mut position = UInt32Builder::new();
    let mut p_value = Float64Builder::new();
    let mut beta = Float32Builder::new();
    let mut standard_error = Float32Builder::new();
    let mut regression_type = StringBuilder::new();
    let mut counts: Vec<UInt32Builder> = (0..10).map(|_| UInt32Builder::new()).collect();

    for fixture in rows {
        variant_id.append_value(fixture.variant_id);
        position.append_value(fixture.position);
        p_value.append_value(1e-12);
        beta.append_value(fixture.beta);
        standard_error.append_value(0.02);
        regression_type.append_value("LinearRegression");
        // n_samples, n_cases, n_controls, then the allele counts (3000/7000 gives an
        // effect-allele frequency of 0.3), then the 2x2 cells and min_cell_count.
        for (builder, value) in counts
            .iter_mut()
            .zip([10_000, 0, 0, 3_000, 7_000, 0, 0, 0, 0, 0])
        {
            builder.append_value(value);
        }
    }

    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(variant_id.finish()),
        Arc::new(position.finish()),
        Arc::new(p_value.finish()),
        Arc::new(beta.finish()),
        Arc::new(standard_error.finish()),
        Arc::new(regression_type.finish()),
    ];
    for mut builder in counts {
        arrays.push(Arc::new(builder.finish()));
    }
    let batch =
        arrow::record_batch::RecordBatch::try_new(schema.clone(), arrays).expect("fixture batch");

    let dir = root
        .join("sample_set_id=all")
        .join(format!("phenotype_id={phenotype}"))
        .join("chrom=1");
    std::fs::create_dir_all(&dir).expect("fixture directory");
    let file = std::fs::File::create(dir.join("part-0.parquet")).expect("fixture file");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("parquet writer");
    writer.write(&batch).expect("batch writes");
    writer.close().expect("parquet closes");
}

/// **The end-to-end arc.** Real GWAS parquet on disk → the real parquet
/// [`SumstatSource`] → the real [`AlleleHarmonizer`] → IVW-FE → the three result
/// tables, written through the production path.
///
/// Every other test in this file substitutes a fake for one of those, which is right
/// for isolating the runner but leaves the composition itself unasserted. This is the
/// test that fails if the reader's canonicalization and the harmonizer's expectations
/// disagree — for instance if the reader oriented `beta` to REF while the harmonizer
/// assumed ALT, which no unit test on either side could see.
///
/// The data is built so the answer is exact rather than merely plausible: the outcome's
/// effect is half the exposure's at every shared variant, so the causal estimate is
/// 0.5 in one direction and 2.0 in the other whatever the weights. A sign error would
/// give -0.5, and an allele-swap error would give a ratio that is not a clean multiple
/// at all.
#[test]
fn a_run_over_real_gwas_parquet_harmonizes_and_writes_all_three_tables() {
    let fixture = Fixture::new();
    let gwas_root = fixture.dir.path().join("gwas");

    // Three shared variants at an exact 2:1 ratio, plus one the outcome lacks — so
    // `MissingInOutcome` is exercised through the whole arc rather than only in a
    // unit test, and the instrument rows have something to reconcile.
    write_gwas_leaf(
        &gwas_root,
        "exposure",
        &[
            GwasFixtureRow {
                variant_id: "1:100:A:G",
                position: 100,
                beta: 0.20,
            },
            GwasFixtureRow {
                variant_id: "1:200:C:T",
                position: 200,
                beta: 0.40,
            },
            GwasFixtureRow {
                variant_id: "1:300:A:G",
                position: 300,
                beta: 0.10,
            },
            GwasFixtureRow {
                variant_id: "1:400:G:C",
                position: 400,
                beta: 0.30,
            },
        ],
    );
    write_gwas_leaf(
        &gwas_root,
        "outcome",
        &[
            GwasFixtureRow {
                variant_id: "1:100:A:G",
                position: 100,
                beta: 0.10,
            },
            GwasFixtureRow {
                variant_id: "1:200:C:T",
                position: 200,
                beta: 0.20,
            },
            GwasFixtureRow {
                variant_id: "1:300:A:G",
                position: 300,
                beta: 0.05,
            },
        ],
    );

    let root = gwas_root.to_str().expect("utf8 path");
    let sources: Vec<Arc<dyn SumstatSource>> = ["exposure", "outcome"]
        .iter()
        .map(|phenotype| {
            Arc::new(
                GwasParquetSumstatSource::discover(
                    root,
                    &LocalStorageBackend,
                    "all",
                    phenotype,
                    None,
                )
                .expect("discovery succeeds"),
            ) as Arc<dyn SumstatSource>
        })
        .collect();

    let summary = run_with_harmonizer(
        &fixture.run_config(),
        &fixture.config(),
        &sources,
        None,
        &AlleleHarmonizer::new(),
    )
    .expect("the run succeeds");

    // Two traits, both directions, with the two self pairs skipped.
    assert_eq!(summary.counts.estimates, 2, "{summary:?}");
    assert_eq!(summary.counts.failed_fits, 0, "{summary:?}");
    assert_eq!(summary.counts.self_pairs_skipped, 2, "{summary:?}");
    assert!(summary.pairs_accounted_for(1), "{summary:?}");

    // All three tables land, partitioned by outcome.
    for table in [tables::MR_RESULTS, tables::MR_INSTRUMENTS] {
        assert!(
            !fixture.final_files(table).is_empty(),
            "{table} produced no files"
        );
    }
    let mut partitions = fixture.outcome_partitions(tables::MR_RESULTS);
    partitions.dedup();
    assert_eq!(partitions, vec!["exposure", "outcome"]);

    // The estimates are the exact ratios the fixture encodes, which is what shows the
    // alleles were aligned rather than merely accepted.
    let estimates = read_estimate_rows(&fixture);
    let mut betas: Vec<f64> = estimates
        .iter()
        .inspect(|row| {
            // The *row's* analysis_type is the method's, not the stage's: a row is
            // produced by one method and the sidecar's discriminant names the stage
            // that ran. Both are asserted, because the two live at different
            // granularities and conflating them is how a stage rename silently stops
            // discriminating.
            assert_eq!(row.analysis_type, "mr_ivw_fe");
            assert!(
                row.error_kind.is_none(),
                "unexpected failure: {:?} / {:?}",
                row.error_kind,
                row.error_details
            );
        })
        .map(|row| row.beta.expect("a fitted estimate has a beta"))
        .collect();
    betas.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    assert_eq!(betas.len(), 2);
    assert!(
        (betas[0] - 0.5).abs() < 1e-9,
        "exposure -> outcome must be exactly 0.5, got {}",
        betas[0]
    );
    assert!(
        (betas[1] - 2.0).abs() < 1e-9,
        "outcome -> exposure must be exactly 2.0, got {}",
        betas[1]
    );

    // Instrument rows reconcile: the exposure direction carries four candidates, of
    // which three were fitted and one was dropped as absent from the outcome; the
    // reverse direction carries three, all fitted.
    let instruments = read_instrument_rows(&fixture);
    let exposure_side: Vec<&InstrumentRowView> = instruments
        .iter()
        .filter(|row| row.exposure_id == "exposure")
        .collect();
    assert_eq!(exposure_side.len(), 4, "every candidate needs a row");
    let dropped: Vec<&&InstrumentRowView> =
        exposure_side.iter().filter(|row| !row.selected).collect();
    assert_eq!(dropped.len(), 1);
    assert_eq!(dropped[0].variant_id, "1:400:G:C");
    assert_eq!(
        dropped[0].exclusion_reason.as_deref(),
        Some("missing_in_outcome")
    );

    let reverse_side = instruments
        .iter()
        .filter(|row| row.exposure_id == "outcome")
        .count();
    assert_eq!(reverse_side, 3);

    // Every fitted instrument is ALT-oriented, because that is what the reader
    // produces — so no LD sign flip was needed and the flag says so rather than
    // being left unset by accident.
    for row in &instruments {
        assert!(
            !row.allele_flipped,
            "{} should be ALT-oriented",
            row.variant_id
        );
        if row.selected {
            assert!(row.f_statistic.is_some(), "{}", row.variant_id);
            assert!(row.beta_outcome.is_some(), "{}", row.variant_id);
        }
    }

    // And the sidecar names the stage, not the crate.
    let metadata = fixture.metadata();
    assert_eq!(metadata["analysis_type"], "causal_pairwise_mr");
}

/// The allowlist's whole purpose, as an executable statement: the fit uses the named
/// variants and no others, and the estimate is the one that subset implies.
///
/// Asserting the *estimate* rather than only the instrument count, because a filter
/// that did nothing would leave the count right whenever the allowlist happens to name
/// everything — and an off-by-one in the retain would still produce a plausible number.
#[test]
fn an_allowlist_fits_only_the_variants_it_names() {
    let fixture = Fixture::new();
    // Two variants with different Wald ratios, so dropping one moves the IVW estimate to
    // the survivor's ratio exactly.
    let exposure = Arc::new(CountingSource::new(
        "exposure",
        vec![
            row("1:100:A:G", 100, 0.10, "A", "G"),
            row("1:200:C:T", 200, 0.10, "C", "T"),
        ],
    ));
    let outcome = Arc::new(CountingSource::new(
        "outcome",
        vec![
            row("1:100:A:G", 100, 0.05, "A", "G"),
            row("1:200:C:T", 200, 0.40, "C", "T"),
        ],
    ));
    let sources = [
        exposure.clone() as Arc<dyn SumstatSource>,
        outcome.clone() as Arc<dyn SumstatSource>,
    ];

    // The first variant only: beta 0.05 / 0.10 = 0.5. The second alone would give 4.0,
    // and both together something between, so the assertion distinguishes all three.
    let allowlist = InstrumentAllowlist::from_entries([("exposure", "1:100:A:G")]);
    let summary = run_with_allowlist(&fixture, &fixture.config(), &sources, &allowlist)
        .expect("an allowlisted run succeeds");

    // One estimate, not two: `outcome` is an exposure of the full grid too, and the
    // allowlist mentions no entry for it, so its direction is abandoned.
    assert_eq!(summary.counts.estimates, 1, "only exposure -> outcome fits");
    let estimates = read_estimate_rows(&fixture);
    let fitted: Vec<f64> = estimates
        .iter()
        .filter(|row| row.error_kind.is_none())
        .map(|row| row.beta.expect("a fitted estimate has a beta"))
        .collect();
    assert_eq!(fitted.len(), 1);
    assert!(
        (fitted[0] - 0.5).abs() < 1e-9,
        "the allowlisted instrument's Wald ratio (0.05/0.10), not the two-instrument fit \
         and not the other variant's 4.0: got {}",
        fitted[0]
    );

    let instruments = read_instrument_rows(&fixture);
    let selected: Vec<&InstrumentRowView> = instruments
        .iter()
        .filter(|row| row.exposure_id == "exposure" && row.selected)
        .collect();
    assert_eq!(
        selected.len(),
        1,
        "one instrument in the fit; the excluded variant was never loaded, so it has no \
         row at all rather than an excluded one"
    );
    assert_eq!(selected[0].variant_id, "1:100:A:G");
}

/// An exposure the allowlist admits nothing for is the same shape of dead exposure as
/// one nothing was significant for: recorded once, its pairs accounted for, run
/// survives. The detail is what distinguishes the two causes.
#[test]
fn an_exposure_whose_allowlist_matches_nothing_is_abandoned_and_accounted_for() {
    let fixture = Fixture::new();
    let live = Arc::new(CountingSource::new(
        "live",
        vec![row("1:100:A:G", 100, 0.10, "A", "G")],
    ));
    let starved = Arc::new(CountingSource::new(
        "starved",
        vec![row("1:100:A:G", 100, 0.20, "A", "G")],
    ));
    let sources = [
        live.clone() as Arc<dyn SumstatSource>,
        starved.clone() as Arc<dyn SumstatSource>,
    ];

    // `starved` is covered by the allowlist but its one entry names a variant the tree
    // does not carry, so coverage passes and the match count is zero.
    let allowlist =
        InstrumentAllowlist::from_entries([("live", "1:100:A:G"), ("starved", "1:999:T:C")]);
    let summary = run_with_allowlist(&fixture, &fixture.config(), &sources, &allowlist)
        .expect("one starved exposure is not a failed run");

    assert_eq!(summary.counts.exposures_without_instruments, 1);
    assert_eq!(
        summary.error_counts.get("insufficient_instruments"),
        Some(&1),
        "recorded once against the exposure, not once per pair"
    );
    assert!(summary.pairs_accounted_for(1));
    // One load, not two: `starved` is loaded once in its *outcome* role for the
    // live -> starved pair, and never in its exposure role. A filter applied after the
    // load instead of before it would show two here, which is what pins the ordering
    // the whole placement decision rests on.
    assert_eq!(
        (starved.scans(), starved.loads()),
        (1, 1),
        "the exposure was scanned and then skipped before its own projection"
    );
}

/// The `chr`-prefix trap. Every id parses, coverage is complete, and the run would
/// otherwise write valid empty tables and exit zero — so it fails instead, and says why.
#[test]
fn an_allowlist_that_matches_nothing_anywhere_fails_the_run() {
    let fixture = Fixture::new();
    let exposure = Arc::new(CountingSource::new(
        "exposure",
        vec![row("1:100:A:G", 100, 0.10, "A", "G")],
    ));
    let outcome = Arc::new(CountingSource::new(
        "outcome",
        vec![row("1:100:A:G", 100, 0.05, "A", "G")],
    ));
    let sources = [
        exposure.clone() as Arc<dyn SumstatSource>,
        outcome.clone() as Arc<dyn SumstatSource>,
    ];

    // The tree spells its ids without the prefix; the allowlist uses it.
    let allowlist = InstrumentAllowlist::from_entries([
        ("exposure", "chr1:100:A:G"),
        ("outcome", "chr1:100:A:G"),
    ]);
    let err = run_with_allowlist(&fixture, &fixture.config(), &sources, &allowlist)
        .expect_err("a whole-panel mismatch is a failed run");

    let message = err.to_string();
    assert!(message.contains("no exposure matched"), "{message}");
    assert!(
        message.contains("chr"),
        "the message must name the spelling as the likely cause: {message}"
    );
}

/// The whole-panel-mismatch check must not fire when the allowlist was never reached.
///
/// An exposure whose discovery scan finds nothing returns before the allowlist is
/// consulted, so a tree with no significant variants would otherwise fail blaming the
/// allowlist's spelling for an empty GWAS tree — a wrong diagnosis for a run that
/// succeeds with empty tables.
#[test]
fn an_allowlist_is_not_blamed_when_nothing_reached_the_discovery_threshold() {
    let fixture = Fixture::new();
    let mut null_a = row("1:100:A:G", 100, 0.10, "A", "G");
    null_a.p_value = 0.5;
    let mut null_b = row("1:100:A:G", 100, 0.05, "A", "G");
    null_b.p_value = 0.5;
    let sources = [
        Arc::new(CountingSource::new("exposure", vec![null_a])) as Arc<dyn SumstatSource>,
        Arc::new(CountingSource::new("outcome", vec![null_b])) as Arc<dyn SumstatSource>,
    ];

    let allowlist =
        InstrumentAllowlist::from_entries([("exposure", "1:100:A:G"), ("outcome", "1:100:A:G")]);
    let summary = run_with_allowlist(&fixture, &fixture.config(), &sources, &allowlist)
        .expect("an insignificant tree is not an allowlist failure");

    assert_eq!(summary.counts.estimates, 0);
    assert_eq!(summary.counts.exposures_without_instruments, 2);
    assert!(summary.pairs_accounted_for(1));
}

/// The provenance the sidecar owes a reader: how big the supplied file was, and how much
/// of it the run actually found. A large gap between the two is the diagnosis for a run
/// that succeeded while fitting far less than the operator intended.
#[test]
fn the_sidecar_records_the_allowlist_and_what_it_matched() {
    let fixture = Fixture::new();
    let exposure = Arc::new(CountingSource::new(
        "exposure",
        vec![
            row("1:100:A:G", 100, 0.10, "A", "G"),
            row("1:200:C:T", 200, 0.10, "C", "T"),
        ],
    ));
    let outcome = Arc::new(CountingSource::new(
        "outcome",
        vec![
            row("1:100:A:G", 100, 0.05, "A", "G"),
            row("1:200:C:T", 200, 0.05, "C", "T"),
        ],
    ));
    let sources = [
        exposure.clone() as Arc<dyn SumstatSource>,
        outcome.clone() as Arc<dyn SumstatSource>,
    ];

    // Four entries, of which three name a variant that is in its exposure's tree at the
    // discovery threshold: both of `exposure`'s and one of `outcome`'s.
    let allowlist = InstrumentAllowlist::from_entries([
        ("exposure", "1:100:A:G"),
        ("exposure", "1:200:C:T"),
        ("outcome", "1:100:A:G"),
        ("outcome", "1:999:T:C"),
    ]);
    run_with_allowlist(&fixture, &fixture.config(), &sources, &allowlist)
        .expect("an allowlisted run succeeds");

    let summary = &fixture.metadata()["analysis_specific"]["inputs"]["instrument_allowlist"];
    assert_eq!(summary["n_entries"], 4);
    assert_eq!(summary["n_exposures_covered"], 2);
    assert_eq!(
        summary["matches"]["variants_matched"], 3,
        "two for one exposure and one for the other; the fourth entry names nothing"
    );
    assert_eq!(summary["matches"]["exposures_with_matches"], 2);
    assert_eq!(summary["matches"]["exposures_with_zero_matches"], 0);
}

/// A run that supplied no allowlist says so by omission rather than by a zeroed object,
/// so a reader cannot mistake "unrestricted" for "restricted and matched nothing".
#[test]
fn a_run_without_an_allowlist_omits_the_sidecar_object() {
    let fixture = Fixture::new();
    let sources = panel(2);
    run(&fixture, &fixture.config(), &as_sources(&sources), None)
        .expect("an unrestricted run succeeds");

    let inputs = &fixture.metadata()["analysis_specific"]["inputs"];
    assert!(
        inputs.get("instrument_allowlist").is_none(),
        "absent, not null or zeroed: {inputs}"
    );
}
