// Slice lifetime: offsets, coverage skips, and a scope that fails to open.

/// `chr1:<p>` and `chr2:<p>` share their carriers, so a row pair differs
/// only through what the scan attaches per chromosome: without LOCO every
/// pair is equal, and with LOCO every phenotype in every set has a pair
/// that differs (a test at p = 1 can be equal under both). A fixture whose
/// offsets differed by a constant would score both chromosomes alike and
/// could not catch a row scored with the wrong chromosome's offsets.
#[test]
fn the_fixture_offsets_tell_the_chromosomes_apart() {
    for loco in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let phenotypes = [
            ("apart_bt", alternating_cases()),
            ("apart_qt", quantitative()),
        ];
        let rows = scan(prepared_runner(config(temp.path(), &phenotypes, loco))).sorted_rows();
        let statistics = |chrom: &str| -> Vec<(String, String)> {
            rows.iter()
                .filter_map(|row| {
                    let fields: Vec<&str> = row.split('/').collect();
                    (fields[2] == chrom).then(|| {
                        let position = fields[3].split(':').nth(1).unwrap_or_default();
                        (
                            format!("{}/{}/{position}", fields[0], fields[1]),
                            fields[6..8].join("/"),
                        )
                    })
                })
                .collect()
        };
        let (chr1, chr2) = (statistics("chr1"), statistics("chr2"));
        assert_eq!(chr1.len(), SETS.len() * phenotypes.len() * 3);
        let mut differing = std::collections::BTreeSet::new();
        for ((key, one), (other_key, two)) in chr1.iter().zip(&chr2) {
            assert_eq!(key, other_key);
            if one != two {
                differing.insert(key.rsplit_once('/').unwrap().0.to_string());
            }
        }
        let every_pair = SETS.len() * phenotypes.len();
        let expected = if loco { every_pair } else { 0 };
        assert_eq!(differing.len(), expected, "loco={loco}: {differing:?}");
    }
}

/// Rewrite every offsets file under `loco` with NaN offsets, so no sample
/// counts towards LOCO coverage.
fn blank_loco_offsets(loco: &Path) {
    use polars::prelude::*;
    for entry in std::fs::read_dir(loco).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            blank_loco_offsets(&path);
            continue;
        }
        let file = std::fs::File::open(&path).unwrap();
        let frame = ParquetReader::new(file).finish().unwrap();
        let sample_ids = frame.column("sample_id").unwrap().clone();
        let mut blank = df!(
            "sample_id" => sample_ids.as_materialized_series().clone(),
            "loco_offset" => vec![f64::NAN; frame.height()],
        )
        .unwrap();
        let mut file = std::fs::File::create(&path).unwrap();
        ParquetWriter::new(&mut file).finish(&mut blank).unwrap();
    }
}

/// A binary-only slice whose every pair falls below the LOCO coverage floor
/// still scans: each set is planned with nothing to fit, so its scopes
/// open, each pair is recorded `loco_skip` on each chromosome, no null
/// model is fit, and no scope reads the pair's offsets.
#[test]
fn a_binary_slice_below_the_loco_coverage_floor_records_loco_skip_and_fits_nothing() {
    let temp = tempfile::tempdir().unwrap();
    let id = "below_floor_bt";
    let config = config(temp.path(), &[(id, alternating_cases())], true);
    blank_loco_offsets(&temp.path().join("loco"));
    let runner = prepared_runner(config);
    let ledger = Arc::clone(runner.error_ledger());
    let scan = scan_watching_all(runner, &[], &[], &[id]);

    let mut skipped: Vec<String> = ledger
        .drain_into_summary()
        .failures
        .iter()
        .filter(|record| record.kind == crate::entities::GwasErrorKind::LocoSkip)
        .map(|record| {
            let unit = &record.work_unit;
            format!(
                "{}/{}/{}",
                unit.sample_set_id, unit.phenotype_id, unit.chromosome
            )
        })
        .collect();
    skipped.sort();
    let expected: Vec<String> = SETS
        .iter()
        .flat_map(|set| CHROMS.map(|(chrom, _)| format!("{set}/{id}/{chrom}")))
        .collect();
    assert_eq!(skipped, expected);
    assert_eq!(scan.chromosomes(), ["chr1", "chr2"], "both scopes opened");
    assert!(take_null_model_fit_chromosomes_for(id).is_empty());
    assert!(scan.fit_lifetimes.lock().unwrap().iter().all(Vec::is_empty));
    let reads = scan.read_lifetimes.lock().unwrap();
    assert!(
        reads.iter().all(|reading| reading[id].is_empty()),
        "{reads:?}"
    );
    assert_eq!(scan.sorted_rows(), Vec::<String>::new());
}

/// `runner` with rows recorded into the returned scan, ready to `run`.
fn recorded(runner: StreamingGwasRunner) -> (StreamingGwasRunner, Arc<Scan>) {
    let scan = Arc::new(Scan::default());
    let runner = runner.with_results_repository(Box::new(RowRecorder(Arc::clone(&scan))));
    (runner, scan)
}

/// A chromosome scope that fails to open fails the run at that boundary:
/// the rows of the chromosome scanned before it stay stored, and none of
/// its own are.
#[test]
fn a_scope_that_fails_to_open_mid_scan_fails_the_run_and_keeps_earlier_rows() {
    let temp = tempfile::tempdir().unwrap();
    let config = config(temp.path(), &[("open_fail_qt", quantitative())], true);
    let (mut runner, scan) = recorded(prepared_runner(config));
    for set in SETS {
        std::fs::remove_dir_all(
            temp.path()
                .join("loco")
                .join(format!("sample_set_id={set}"))
                .join("chrom=chr2"),
        )
        .unwrap();
    }

    let error = runner
        .run()
        .expect_err("chr2's offsets were removed after the open");
    assert!(error.to_string().contains("chrom=chr2"), "{error}");
    assert_eq!(scan.rows_on("chr1"), 3 * SETS.len());
    assert_eq!(scan.rows_on("chr2"), 0);
    assert!(!*scan.aborted.lock().unwrap(), "only a cancel aborts");
}

/// Requests cancellation when `chromosome` completes.
struct CancelAt(&'static str);

impl crate::block_observer::BlockObserver for CancelAt {
    fn on_results(&self, _: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_block_complete(&self, _: u64) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_chrom_complete(&self, chrom: &str) -> Result<(), Box<dyn Error>> {
        if chrom == self.0 {
            empiroar_core::cancel::request_cancel();
        }
        Ok(())
    }

    fn on_run_complete(&self) -> Result<(), Box<dyn Error>> {
        Ok(())
    }
}

/// A cancel requested before chr2's scope opens stops the open at its
/// null fits, and the runner aborts the results repository. Runs in its
/// own process: the cancel flag is process-global.
#[test]
fn a_cancel_before_a_scope_opens_aborts_the_repository() {
    if !crate::test_support::rerun_in_fresh_process(
        module_path!(),
        "a_cancel_before_a_scope_opens_aborts_the_repository",
    ) {
        return;
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            empiroar_core::cancel::reset_cancel();
        }
    }
    let _reset = Reset;
    let temp = tempfile::tempdir().unwrap();
    let config = config(
        temp.path(),
        &[("cancel_open_bt", alternating_cases())],
        true,
    );
    let (mut runner, scan) = recorded(prepared_runner(config));
    runner.add_block_observer(Arc::new(CancelAt("chr1")));

    let error = runner.run().expect_err("cancelled");
    assert!(
        empiroar_core::cancel::is_cancelled_message(&error.to_string()),
        "{error}"
    );
    assert!(*scan.aborted.lock().unwrap());
    assert!(scan.rows_on("chr1") > 0);
    assert_eq!(scan.rows_on("chr2"), 0);
}

/// A planned chromosome the scan never reaches opens no scope, so it gets
/// no LOCO null fit and no fit-failure record: the ledger records each of
/// its pairs only as `no_results_emitted`. chr2 is planned through the
/// target list, as a fallback-mode run trusts it, and no chr2 variant is
/// streamed.
#[test]
fn a_planned_chromosome_with_no_scanned_block_is_never_fit() {
    let temp = tempfile::tempdir().unwrap();
    let id = "unscanned_bt";
    let config = config(temp.path(), &[(id, alternating_cases())], true);
    let mut runner = streamed_in_order(config, &ordered(&CHROMS)[..3], 2);
    runner.target_chromosomes = Some(CHROMS.map(|(chrom, _)| chrom.to_string()).to_vec());
    let ledger = Arc::clone(runner.error_ledger());
    let scan = scan(runner);

    let mut fit_on: Vec<String> = take_null_model_fit_chromosomes_for(id)
        .into_iter()
        .map(|(_, _, chromosome)| chromosome)
        .collect();
    fit_on.dedup();
    assert_eq!(fit_on, ["chr1"]);
    assert_eq!(scan.chromosomes(), ["chr1"]);
    let summary = ledger.drain_into_summary();
    let mut chr2: Vec<String> = summary
        .exceptions
        .iter()
        .chain(&summary.failures)
        .chain(&summary.diagnostics)
        .filter(|record| &*record.work_unit.chromosome == "chr2")
        .map(|record| format!("{}/{:?}", record.work_unit.sample_set_id, record.kind))
        .collect();
    chr2.sort();
    assert_eq!(
        chr2,
        ["pop1/NoResultsEmitted", "pop2/NoResultsEmitted"],
        "no fit-failure kind on the unscanned chromosome"
    );
}
