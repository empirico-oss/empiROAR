// Slice release: a finished slice is freed before the next load, including cancel between slices.

/// Requests cancellation at the `n`th chromosome completion.
struct CancelAtCompletion(std::sync::atomic::AtomicUsize);

impl crate::block_observer::BlockObserver for CancelAtCompletion {
    fn on_results(&self, _: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_block_complete(&self, _: u64) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_chrom_complete(&self, _: &str) -> Result<(), Box<dyn Error>> {
        if self.0.fetch_sub(1, std::sync::atomic::Ordering::SeqCst) == 1 {
            empiroar_core::cancel::request_cancel();
        }
        Ok(())
    }

    fn on_run_complete(&self) -> Result<(), Box<dyn Error>> {
        Ok(())
    }
}

/// One phenotype per slice. The cancel lands after the second slice scored
/// chr1, before its slice-end snapshot, so only the snapshot `run` takes
/// on the way out keeps that slice's chunk time beside the first slice's.
/// Runs in its own process: the cancel flag is process-global.
#[test]
fn a_cancelled_slice_keeps_every_scored_slices_chunk_seconds() {
    if !crate::test_support::rerun_in_fresh_process(
        module_path!(),
        "a_cancelled_slice_keeps_every_scored_slices_chunk_seconds",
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
    let phenotypes = [
        ("chunk_first_bt", alternating_cases()),
        (
            "chunk_second_bt",
            alternating_cases().iter().map(|v| 1.0 - v).collect(),
        ),
    ];
    let mut config = config(temp.path(), &phenotypes, false);
    config.phenotype_slicing = crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(1));
    let (mut runner, _scan) = recorded(prepared_runner(config));
    // Slice one completes chr1 and chr2; slice two's chr1 is the third.
    runner.add_block_observer(Arc::new(CancelAtCompletion(3.into())));

    let error = runner.run().expect_err("cancelled in the second slice");
    assert!(
        empiroar_core::cancel::is_cancelled_message(&error.to_string()),
        "{error}"
    );
    let seconds = runner.phenotype_chunk_seconds();
    for set in SETS {
        let scored: Vec<&String> = seconds
            .get(set)
            .map(|phenotypes| phenotypes.keys().collect())
            .unwrap_or_default();
        for (id, _) in &phenotypes {
            assert!(
                scored.iter().any(|scored| scored.as_str() == *id),
                "{set}/{id}: {seconds:?}"
            );
        }
    }
}

/// One phenotype per slice. The cancel lands when the first slice
/// completes its last chromosome, so that slice finishes and is released,
/// and the check before the next load aborts the run: the repository is
/// aborted, the first slice's rows and chunk time are kept, and the second
/// slice never loads. Runs in its own process: the cancel flag is
/// process-global.
#[test]
fn a_cancel_between_slices_keeps_the_finished_slice_and_aborts() {
    if !crate::test_support::rerun_in_fresh_process(
        module_path!(),
        "a_cancel_between_slices_keeps_the_finished_slice_and_aborts",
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
    let phenotypes = [
        ("between_first_bt", alternating_cases()),
        ("between_second_qt", quantitative()),
    ];
    let run = |cancel_at: Option<usize>| {
        let temp = tempfile::tempdir().unwrap();
        let mut config = config(temp.path(), &phenotypes, false);
        config.phenotype_slicing =
            crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(1));
        let (mut runner, scan) = recorded(prepared_runner(config));
        if let Some(n) = cancel_at {
            runner.add_block_observer(Arc::new(CancelAtCompletion(n.into())));
        }
        slice_load_spy::take();
        let outcome = runner.run();
        (outcome, runner.phenotype_chunk_seconds(), scan)
    };
    let first_rows = |scan: &Scan| -> Vec<String> {
        let rows = scan.sorted_rows();
        rows.into_iter()
            .filter(|row| row.contains("/between_first_bt/"))
            .collect()
    };
    let (outcome, _, clean) = run(None);
    outcome.expect("uncancelled run");

    // Slice one completes chr1 and chr2.
    let (outcome, seconds, scan) = run(Some(2));
    let error = outcome.expect_err("cancelled between slices");
    assert!(
        empiroar_core::cancel::is_cancelled_message(&error.to_string()),
        "{error}"
    );
    assert!(*scan.aborted.lock().unwrap());
    let loads = slice_load_spy::take();
    assert_eq!(loads.starts.len(), 1, "the second slice never loads");
    assert_eq!(loads.alive(), [Alive::DEAD], "the first slice was released");
    assert!(!first_rows(&clean).is_empty());
    assert_eq!(first_rows(&scan), first_rows(&clean));
    assert_eq!(first_rows(&scan).len(), scan.sorted_rows().len());
    for set in SETS {
        let scored: Vec<&String> = seconds
            .get(set)
            .map(|phenotypes| phenotypes.keys().collect())
            .unwrap_or_default();
        assert_eq!(scored, ["between_first_bt"], "{set}: {seconds:?}");
    }
}

/// A planned repository that cannot count selected rows: every call but
/// `count_selected_rows` goes to `inner`.
struct PlannedWithoutCount(Arc<dyn GenotypeRepository>);

impl GenotypeRepository for PlannedWithoutCount {
    fn get_by_variant_id(&self, variant_id: &str) -> GenericResult<Option<ETXRoaringGenotype>> {
        self.0.get_by_variant_id(variant_id)
    }

    fn get_by_variant_ids(
        &self,
        variant_ids: &[String],
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        self.0.get_by_variant_ids(variant_ids)
    }

    fn stream_by_position(
        &self,
        chromosome: &str,
        start_pos: u64,
        end_pos: u64,
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        self.0.stream_by_position(chromosome, start_pos, end_pos)
    }

    fn stream_variants(
        &self,
        chunk_size: usize,
        sample_filter: Option<&[String]>,
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        self.0.stream_variants(chunk_size, sample_filter)
    }

    fn plan_blocks(&self, request: &BlockPlanRequest<'_>) -> GenericResult<Vec<BlockMetadata>> {
        self.0.plan_blocks(request)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Once a resume's results are committed, a failed count of the
/// chromosomes it skipped does not fail it. The run warns once, naming the
/// error, and counts the skipped chr1 by its planned rows.
#[test]
fn a_resume_whose_skipped_count_fails_warns_and_counts_planned_rows() {
    use crate::log_census::{CensusGuard, NotedCall};
    let temp = tempfile::tempdir().unwrap();
    let id = "uncounted_qt";
    let mut runner = prepared_runner(config(temp.path(), &[(id, quantitative())], false))
        .with_work_manifest(HashMap::from(SETS.map(|set| {
            (
                set.to_string(),
                HashMap::from([("chr2".to_string(), vec![id.to_string()])]),
            )
        })));
    runner.genotype_repository =
        Arc::new(PlannedWithoutCount(Arc::clone(&runner.genotype_repository)));
    let (mut runner, scan) = recorded(runner);
    let census = CensusGuard::install_info();
    census.reset();
    {
        let _noted = NotedCall::enter().expect("installed census");
        runner.run().expect("the resume succeeds");
    }
    let warnings: Vec<String> = census
        .noted_warnings()
        .into_iter()
        .filter(|warning| warning.contains("Counting the selected variants"))
        .collect();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].contains("cannot count selected rows without decoding"),
        "{warnings:?}"
    );
    assert_eq!(scan.rows_on("chr2"), 3 * SETS.len());
    assert_eq!(
        runner.variants_considered_count(),
        6,
        "chr2 scanned, chr1 planned"
    );
}

/// A dataset spelling its chromosomes `1` and `2`, resumed with a manifest
/// keyed by the same spelling, scores the remaining pairs under LOCO: the
/// manifest is looked up canonically by the plan, the scope's reads and
/// fits, and the block selectors alike.
#[test]
fn a_manifest_keyed_by_an_unprefixed_spelling_scores_its_remaining_pairs() {
    let temp = tempfile::tempdir().unwrap();
    let (bt, qt) = ("unprefixed_bt", "unprefixed_qt");
    let phenotypes = [(bt, alternating_cases()), (qt, quantitative())];
    let runner = prepared_runner(config_over(temp.path(), &UNPREFIXED, &phenotypes, true))
        .with_work_manifest(HashMap::from([
            (
                "pop1".to_string(),
                HashMap::from([("2".to_string(), vec![bt.to_string(), qt.to_string()])]),
            ),
            (
                "pop2".to_string(),
                HashMap::from([("2".to_string(), vec![qt.to_string()])]),
            ),
        ]));
    let scan = scan(runner);
    let mut partitions: Vec<String> = scan
        .sorted_rows()
        .iter()
        .map(|row| row.splitn(4, '/').take(3).collect::<Vec<_>>().join("/"))
        .collect();
    partitions.dedup();
    assert_eq!(
        partitions,
        [
            format!("pop1/{bt}/2"),
            format!("pop1/{qt}/2"),
            format!("pop2/{qt}/2"),
        ]
    );
    assert_eq!(scan.rows_on("2"), 9);
    assert_eq!(
        take_null_model_fit_chromosomes_for(bt),
        vec![(bt.to_string(), "pop1".to_string(), "chr2".to_string()); 2]
    );
    assert_eq!(
        crate::streaming_runner::last_gwas_scan_counts().blocks_decoded(),
        1
    );
}

/// Records every `on_block_complete` id.
#[derive(Default)]
struct BlockIds(Mutex<Vec<u64>>);

impl crate::block_observer::BlockObserver for BlockIds {
    fn on_results(&self, _: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_block_complete(&self, block_id: u64) -> Result<(), Box<dyn Error>> {
        self.0.lock().unwrap().push(block_id);
        Ok(())
    }

    fn on_chrom_complete(&self, _: &str) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_run_complete(&self) -> Result<(), Box<dyn Error>> {
        Ok(())
    }
}

/// Observers number the run's scored blocks from 1 across every slice, so
/// a later slice does not repeat an earlier slice's ids, and a slice that
/// loads nothing (an all-NaN phenotype) leaves no gap.
#[test]
fn observed_block_ids_count_the_runs_blocks_across_slices() {
    let temp = tempfile::tempdir().unwrap();
    let phenotypes = [
        ("block_ids_a", quantitative()),
        ("block_ids_empty", vec![f64::NAN; 60]),
        ("block_ids_b", quantitative()),
    ];
    let mut config = config(temp.path(), &phenotypes, false);
    config.phenotype_slicing = crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(1));
    let ids = Arc::new(BlockIds::default());
    let (mut runner, _scan) = recorded(prepared_runner(config));
    runner.add_block_observer(ids.clone());
    runner.run().expect("run");
    assert_eq!(*ids.0.lock().unwrap(), [1, 2, 3, 4]);
    let counts = crate::streaming_runner::last_gwas_scan_counts();
    assert_eq!(counts.blocks_decoded_by_slice, [2, 0, 2], "{counts:?}");
    assert_eq!(
        counts.released_slices, 1,
        "a slice that loads nothing does not trim"
    );
}

/// One run of [`a_finished_slice_is_released_before_the_next_slice_loads`].
struct ReleaseCase {
    name: &'static str,
    phenotypes: Vec<(&'static str, Vec<f64>)>,
    width: usize,
    loco: bool,
    /// `false` runs the implicit `all_samples` set, whose binary warm-up
    /// fits under that id.
    named_sets: bool,
    /// Every earlier slice's payloads at the start of each load.
    at_load: Vec<Vec<Alive>>,
    after_run: Vec<Alive>,
    /// Whether each load ended holding warm-up null models.
    warmed_up: Vec<bool>,
}

impl ReleaseCase {
    /// Three one-phenotype slices that all score.
    fn scored(
        name: &'static str,
        phenotypes: [(&'static str, Vec<f64>); 3],
        loco: bool,
        named_sets: bool,
    ) -> Self {
        let (dead, live) = (Alive::DEAD, Alive::LIVE);
        Self {
            name,
            phenotypes: phenotypes.into(),
            width: 1,
            loco,
            named_sets,
            at_load: vec![vec![], vec![dead], vec![dead, dead]],
            after_run: vec![dead, dead, live],
            warmed_up: vec![false; 3],
        }
    }
}

/// A scored slice followed by another planned slice frees its binary
/// bitmaps and quantitative values before the next slice starts loading,
/// and no null model, LOCO fit plan or per-slice derived cache survives
/// into that load, with named sets, the implicit `all_samples` set, LOCO,
/// or mixed binary and quantitative slices. The last planned slice keeps
/// its phenotypes while the runner lives. A slice that loads nothing is not
/// torn down: it holds no payload, and the next load replaces it.
#[test]
fn a_finished_slice_is_released_before_the_next_slice_loads() {
    let (dead, live) = (Alive::DEAD, Alive::LIVE);
    let empty = vec![f64::NAN; 60];
    let shifted: Vec<f64> = quantitative().iter().map(|v| 1.5 - v).collect();
    let flipped: Vec<f64> = alternating_cases().iter().map(|v| 1.0 - v).collect();
    let cases = [
        ReleaseCase::scored(
            "three scored slices",
            [
                ("release_bt", alternating_cases()),
                ("release_qt", quantitative()),
                ("release_qt2", shifted.clone()),
            ],
            false,
            true,
        ),
        ReleaseCase {
            warmed_up: vec![true, true, false],
            ..ReleaseCase::scored(
                "implicit all_samples set",
                [
                    ("release_all_bt", alternating_cases()),
                    ("release_all_bt2", flipped.clone()),
                    ("release_all_qt", quantitative()),
                ],
                false,
                false,
            )
        },
        ReleaseCase::scored(
            "loco",
            [
                ("release_loco_bt", alternating_cases()),
                ("release_loco_qt", quantitative()),
                ("release_loco_bt2", flipped.clone()),
            ],
            true,
            true,
        ),
        ReleaseCase {
            name: "two mixed slices",
            phenotypes: vec![
                ("release_mixed_bt", alternating_cases()),
                ("release_mixed_qt", quantitative()),
                ("release_mixed_bt2", flipped),
                ("release_mixed_qt2", shifted),
            ],
            width: 2,
            loco: false,
            named_sets: true,
            at_load: vec![vec![], vec![dead]],
            after_run: vec![dead, live],
            warmed_up: vec![false; 2],
        },
        ReleaseCase {
            at_load: vec![vec![], vec![dead], vec![dead, live]],
            ..ReleaseCase::scored(
                "empty middle slice",
                [
                    ("release_mid_bt", alternating_cases()),
                    ("release_mid_empty", empty.clone()),
                    ("release_mid_qt", quantitative()),
                ],
                false,
                true,
            )
        },
        ReleaseCase::scored(
            "empty trailing slice",
            [
                ("release_tail_bt", alternating_cases()),
                ("release_tail_qt", quantitative()),
                ("release_tail_empty", empty),
            ],
            false,
            true,
        ),
    ];
    for case in cases {
        let temp = tempfile::tempdir().unwrap();
        let mut config = config(temp.path(), &case.phenotypes, case.loco);
        if !case.named_sets {
            config.cli_sample_sets.clear();
        }
        config.phenotype_slicing =
            crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(case.width));
        let (mut runner, _scan) = recorded(prepared_runner(config));
        slice_load_spy::take();
        runner.run().expect("run");
        let loads = slice_load_spy::take();
        let expected: Vec<LoadStart> = case
            .at_load
            .into_iter()
            .map(|earlier| LoadStart {
                earlier,
                null_models: 0,
                loco_planned_sets: 0,
                slice_caches: SliceCacheCounts::default(),
            })
            .collect();
        assert_eq!(loads.starts, expected, "{}", case.name);
        assert_eq!(loads.alive(), case.after_run, "{}", case.name);
        let warmed_up: Vec<bool> = loads.warmed_up.iter().map(|&models| models > 0).collect();
        assert_eq!(warmed_up, case.warmed_up, "{}", case.name);
    }
}

/// A trailing slice that loads nothing still follows the scored slices, so
/// each of them is released and trims. The run ends holding that slice's
/// empty index, and its rows and records equal an unbatched run's.
#[test]
fn an_empty_trailing_slice_leaves_the_scan_as_an_unbatched_run_does() {
    let phenotypes = [
        ("tail_a", quantitative()),
        ("tail_b", quantitative().iter().map(|v| 1.5 - v).collect()),
        ("tail_empty", vec![f64::NAN; 60]),
    ];
    let run = |width: Option<usize>| {
        let temp = tempfile::tempdir().unwrap();
        let mut config = config(temp.path(), &phenotypes, false);
        config.phenotype_slicing =
            crate::run::PhenotypeSlicing::width(width.and_then(std::num::NonZeroUsize::new));
        let (mut runner, scan) = recorded(prepared_runner(config));
        let ledger = Arc::clone(runner.error_ledger());
        runner.run().expect("run");
        let counts = crate::streaming_runner::last_gwas_scan_counts();
        let loaded: Option<Vec<String>> = runner
            .processor()
            .loaded_phenotypes()
            .map(|index| index.all_ids().map(str::to_owned).collect());
        let summary = ledger.drain_into_summary();
        let mut records: Vec<String> = summary
            .exceptions
            .iter()
            .chain(&summary.failures)
            .chain(&summary.diagnostics)
            .map(|record| {
                let unit = &record.work_unit;
                format!(
                    "{}/{}/{}/{:?}",
                    unit.sample_set_id, unit.phenotype_id, unit.chromosome, record.kind
                )
            })
            .collect();
        records.sort();
        (counts, loaded, records, scan.sorted_rows())
    };
    let (batched, batched_loaded, batched_records, batched_rows) = run(Some(1));
    assert_eq!(batched.blocks_decoded_by_slice, [2, 2, 0], "{batched:?}");
    assert_eq!(batched.released_slices, 2, "{batched:?}");
    assert_eq!(batched_loaded, Some(Vec::new()), "the empty slice's index");
    let (unbatched, _, unbatched_records, unbatched_rows) = run(None);
    assert_eq!(unbatched.released_slices, 0, "{unbatched:?}");
    assert!(
        batched_records.iter().any(|record| {
            record.contains("/tail_empty/") && record.ends_with("MissingPhenotypeInput")
        }),
        "{batched_records:?}"
    );
    assert_eq!(batched_records, unbatched_records);
    assert_eq!(batched_rows.len(), 2 * SETS.len() * 6);
    assert_eq!(batched_rows, unbatched_rows);
}

/// A finalize that fails.
struct FailingFinalize;

impl ResultsRepository<AssociationResult> for FailingFinalize {
    fn store_batch(&self, _: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn finalize(&self) -> Result<(), Box<dyn Error>> {
        Err("finalize failed".into())
    }
}

/// A manifest that names only a phenotype the request does not leaves every
/// requested phenotype complete, so no slice loads and no processor is
/// built. A finalize error then fails the run with that error.
#[test]
fn a_finalize_error_without_a_loaded_slice_fails_the_run() {
    let temp = tempfile::tempdir().unwrap();
    let mut runner = prepared_runner(config(temp.path(), &[("loaded_qt", quantitative())], false))
        .with_work_manifest(HashMap::from([(
            "pop1".to_string(),
            HashMap::from([("chr1".to_string(), vec!["unrequested_qt".to_string()])]),
        )]))
        .with_results_repository(Box::new(FailingFinalize));
    let error = runner.run().expect_err("finalize fails");
    assert!(error.to_string().contains("finalize failed"), "{error}");
    assert!(runner.vectorized_processor.is_none(), "no slice loaded");
}
