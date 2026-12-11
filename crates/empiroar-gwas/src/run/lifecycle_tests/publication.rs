/// GWAS repository whose first publication of the interrupted key fails
/// with its error, once every earlier publication has committed. Without an
/// interruption it forwards every call.
struct InterruptsPublicationOf {
    staging: std::sync::Arc<
        empiroar_results::StagingResultsRepository<crate::entities::AssociationResult>,
    >,
    interrupt: Option<(&'static str, fn() -> Box<dyn std::error::Error>)>,
    fired: std::sync::atomic::AtomicBool,
}

impl crate::results_repo::ResultsRepository<crate::entities::AssociationResult>
    for InterruptsPublicationOf
{
    fn store_batch(
        &self,
        rows: &[crate::entities::AssociationResult],
    ) -> Result<(), Box<dyn std::error::Error>> {
        crate::results_repo::ResultsRepository::store_batch(self.staging.as_ref(), rows)
    }

    fn on_partition_complete(&self, key: &str) -> Result<(), Box<dyn std::error::Error>> {
        if let Some((interrupted, error)) = self.interrupt {
            if key == interrupted && !self.fired.swap(true, std::sync::atomic::Ordering::SeqCst) {
                self.staging.wait_for_compactions();
                return Err(error());
            }
        }
        crate::results_repo::ResultsRepository::on_partition_complete(self.staging.as_ref(), key)
    }

    fn seals_partitions(&self) -> bool {
        crate::results_repo::ResultsRepository::seals_partitions(self.staging.as_ref())
    }

    fn finalize(&self) -> Result<(), Box<dyn std::error::Error>> {
        crate::results_repo::ResultsRepository::finalize(self.staging.as_ref())
    }

    fn abort(&self) -> Result<(), Box<dyn std::error::Error>> {
        crate::results_repo::ResultsRepository::abort(self.staging.as_ref())
    }
}

/// Records each `(chromosome, phenotype)` that observers hear published.
#[derive(Default)]
struct PublishedPhenotypes(std::sync::Mutex<Vec<String>>);

impl crate::block_observer::BlockObserver for PublishedPhenotypes {
    fn on_results(
        &self,
        _: &[crate::entities::AssociationResult],
    ) -> Result<(), Box<dyn std::error::Error>> {
        Ok(())
    }

    fn on_block_complete(&self, _: u64) -> Result<(), Box<dyn std::error::Error>> {
        Ok(())
    }

    fn on_chrom_complete(&self, _: &str) -> Result<(), Box<dyn std::error::Error>> {
        Ok(())
    }

    fn on_phenotypes_published(
        &self,
        chrom: &str,
        phenotype_ids: &[std::sync::Arc<str>],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut published = self.0.lock().unwrap();
        published.extend(phenotype_ids.iter().map(|id| format!("{chrom}/{id}")));
        Ok(())
    }

    fn on_run_complete(&self) -> Result<(), Box<dyn std::error::Error>> {
        Ok(())
    }
}

/// How [`run_interrupting_publication`] interrupts a run.
enum Interruption {
    /// The GWAS repository fails the first publication of this partition
    /// key with this error.
    GwasPublication(&'static str, fn() -> Box<dyn std::error::Error>),
    /// The scan's meta publication of this chromosome fails (not a
    /// cancel), before the meta worker hears it.
    MetaPublication(&'static str),
}

/// Fails the meta publication of one chromosome, as a meta worker whose
/// publication failed does.
struct FailsMetaPublicationOn(&'static str);

impl crate::block_observer::BlockObserver for FailsMetaPublicationOn {
    fn on_results(
        &self,
        _: &[crate::entities::AssociationResult],
    ) -> Result<(), Box<dyn std::error::Error>> {
        Ok(())
    }

    fn on_block_complete(&self, _: u64) -> Result<(), Box<dyn std::error::Error>> {
        Ok(())
    }

    fn on_chrom_complete(&self, _: &str) -> Result<(), Box<dyn std::error::Error>> {
        Ok(())
    }

    fn on_phenotypes_published(
        &self,
        chrom: &str,
        _: &[std::sync::Arc<str>],
    ) -> Result<(), Box<dyn std::error::Error>> {
        if chrom == self.0 {
            return Err(format!("simulated meta publication failure on {chrom}").into());
        }
        Ok(())
    }

    fn on_run_complete(&self) -> Result<(), Box<dyn std::error::Error>> {
        Ok(())
    }
}

/// `config`'s run with inline meta through the production staging and
/// meta sinks, interrupted as `interruption` says. Returns the run's result
/// and the sorted `(chromosome, phenotype)` pairs observers heard
/// published.
fn run_interrupting_publication(
    config: &GwasConfig,
    interruption: Interruption,
) -> (Result<(), Box<dyn std::error::Error>>, Vec<String>) {
    use std::sync::Arc;
    let storage: Arc<dyn empiroar_storage::StorageBackend> =
        Arc::new(empiroar_storage::LocalStorageBackend::new());
    let partition_config =
        crate::PartitionConfig::new(config.output_schema.partitioned_schema()).unwrap();
    let staging = Arc::new(
        empiroar_results::StagingResultsRepository::new(
            &config.working_dir,
            "interrupted-gwas",
            &config.output_path,
            Arc::clone(&storage),
            partition_config.clone(),
            1,
        )
        .unwrap()
        .with_compacted_file_name(
            empiroar_results::CompactedFileName::first_run_part("interrupted").unwrap(),
        )
        .with_partition_commits(),
    );
    let interrupt = match interruption {
        Interruption::GwasPublication(key, error) => Some((key, error)),
        Interruption::MetaPublication(_) => None,
    };
    let mut runner = super::prepare_gwas_pipeline(
        config.clone(),
        super::SharedRunHandles::default(),
        None,
        None,
        config.write_mode,
    )
    .expect("the run prepares")
    .into_run()
    .expect("a fresh output root is not skipped")
    .streaming_runner
    .with_identity_columns_for_schema(partition_config.file_schema().as_ref())
    .with_results_repository(Box::new(InterruptsPublicationOf {
        staging,
        interrupt,
        fired: std::sync::atomic::AtomicBool::new(false),
    }));
    let plan = super::InlineMetaPlan::new(
        config,
        crate::meta::IVW_FE_METHOD_DESCRIPTOR,
        config.meta_output_dir.clone().unwrap(),
        Arc::clone(&storage),
        "interrupted".to_string(),
    );
    let resolver = Arc::new(crate::meta::CohortResolver::new(vec![
        "pop1".to_string(),
        "pop2".to_string(),
    ]));
    let sink = plan
        .sink_builder(config, "interrupted-meta", resolver)
        .write_mode(config.write_mode)
        .commit_partitions()
        .build()
        .unwrap();
    let published = Arc::new(PublishedPhenotypes::default());
    runner.add_block_observer(published.clone());
    if let Interruption::MetaPublication(chrom) = interruption {
        runner.add_block_observer(Arc::new(FailsMetaPublicationOn(chrom)));
    }
    runner.add_block_observer(Arc::new(
        crate::meta::MetaBlockObserver::start(sink).unwrap(),
    ));
    let result = runner.run().map(|_| ());
    let mut heard = published.0.lock().unwrap().clone();
    heard.sort();
    (result, heard)
}

/// A run cancelled after pop1's chr1 partition of `qt` committed and before
/// pop2's leaves that pair mixed: one sample set's GWAS partition, no meta
/// partition. An `append-skip-existing` resume computes pop2's partition,
/// replays the pair's meta from the complete GWAS output, and both outputs
/// equal a clean run's.
#[test]
fn a_resume_after_a_publication_cut_between_sample_sets_equals_a_clean_run() {
    let temp = tempfile::tempdir().unwrap();
    let chroms = [("chr1", 100), ("chr2", 200)];
    let clean_dir = temp.path().join("clean");
    std::fs::create_dir_all(&clean_dir).unwrap();
    let mut clean = runnable_gwas_config_with_chroms(&clean_dir, &chroms);
    clean.meta_output_dir = Some(clean_dir.join("meta").display().to_string());
    pin(&mut clean, "clean");
    execute_gwas_analysis(clean.clone()).expect("clean run");

    let run_dir = temp.path().join("run");
    std::fs::create_dir_all(&run_dir).unwrap();
    let meta_dir = run_dir.join("meta");
    let mut config = runnable_gwas_config_with_chroms(&run_dir, &chroms);
    config.meta_output_dir = Some(meta_dir.display().to_string());
    let (result, _) = run_interrupting_publication(
        &config,
        Interruption::GwasPublication("sample_set_id=pop2/phenotype_id=qt/chrom=chr1", || {
            Box::new(empiroar_core::cancel::Cancelled)
        }),
    );
    let error = result.expect_err("the cut publication cancels the run");
    assert!(error.is::<empiroar_core::cancel::Cancelled>(), "{error}");
    let gwas_root = PathBuf::from(&config.output_path);
    assert_eq!(
        sorted_rows(&gwas_root).keys().collect::<Vec<_>>(),
        [&PathBuf::from(
            "sample_set_id=pop1/phenotype_id=qt/chrom=chr1"
        )]
    );
    assert!(sorted_rows(&meta_dir).is_empty());

    config.write_mode = WriteMode::AppendSkipExisting;
    pin(&mut config, "cut-resume");
    execute_gwas_analysis(config.clone()).expect("the resume completes both outputs");
    assert_eq!(
        sorted_rows(&gwas_root),
        sorted_rows(Path::new(&clean.output_path))
    );
    assert_eq!(sorted_rows(&meta_dir), sorted_rows(&clean_dir.join("meta")));
}

/// A meta publication that fails on chr2 during the scan (not a cancel)
/// fails the run: GWAS keeps every partition it published, chr2's included,
/// and meta keeps chr1 only. An `append-skip-existing` resume finishes both
/// outputs, and they equal a clean run's.
#[test]
fn a_resume_after_a_mid_scan_meta_failure_equals_a_clean_run() {
    let temp = tempfile::tempdir().unwrap();
    let chroms = [("chr1", 100), ("chr2", 200)];
    let clean_dir = temp.path().join("clean");
    std::fs::create_dir_all(&clean_dir).unwrap();
    let mut clean = runnable_gwas_config_with_chroms(&clean_dir, &chroms);
    clean.meta_output_dir = Some(clean_dir.join("meta").display().to_string());
    pin(&mut clean, "clean");
    execute_gwas_analysis(clean.clone()).expect("clean run");

    let run_dir = temp.path().join("run");
    std::fs::create_dir_all(&run_dir).unwrap();
    let meta_dir = run_dir.join("meta");
    let mut config = runnable_gwas_config_with_chroms(&run_dir, &chroms);
    config.meta_output_dir = Some(meta_dir.display().to_string());
    let (result, heard) =
        run_interrupting_publication(&config, Interruption::MetaPublication("chr2"));
    let error = result
        .expect_err("the meta failure fails the run")
        .to_string();
    assert!(
        error.contains("simulated meta publication failure on chr2"),
        "{error}"
    );
    assert_eq!(heard, ["chr1/qt", "chr2/qt"]);
    // The repository is dropped without finalize; its compaction
    // coordinator's shutdown drains the publications already submitted.
    assert_eq!(
        sorted_rows(Path::new(&config.output_path)).len(),
        4,
        "GWAS keeps every partition it published, chr2's included"
    );
    assert_eq!(
        sorted_rows(&meta_dir).keys().collect::<Vec<_>>(),
        [&PathBuf::from("phenotype_id=qt/chrom=chr1")]
    );

    config.write_mode = WriteMode::AppendSkipExisting;
    pin(&mut config, "mid-scan-resume");
    execute_gwas_analysis(config.clone()).expect("the resume finishes both outputs");
    assert_eq!(
        sorted_rows(Path::new(&config.output_path)),
        sorted_rows(Path::new(&clean.output_path))
    );
    assert_eq!(sorted_rows(&meta_dir), sorted_rows(&clean_dir.join("meta")));
}

/// Two phenotypes; pop2's `(qt_b, chr1)` publication fails once with an
/// error that is not a cancel. The scan leaves that partition to finalize
/// and never tells meta that `qt_b` on chr1 is published, so its meta
/// partition is not published at the boundary; meta finalize publishes it,
/// and both outputs equal a clean run's.
#[test]
fn a_failed_gwas_publication_defers_its_phenotypes_meta_to_finalize() {
    let temp = tempfile::tempdir().unwrap();
    let chroms = [("chr1", 100), ("chr2", 200)];
    let two_phenotypes = |dir: &Path| -> GwasConfig {
        std::fs::create_dir_all(dir).unwrap();
        let mut config = runnable_gwas_config_with_chroms(dir, &chroms);
        let qt = |scale: f64| -> Vec<f64> {
            (0..60u32)
                .map(|i| f64::from(i % 3) * scale + f64::from((i * 7) % 11) * 0.1)
                .collect()
        };
        write_phenotype_columns(&config, &[("qt_a", qt(0.7)), ("qt_b", qt(0.4))]);
        config.meta_output_dir = Some(dir.join("meta").display().to_string());
        config
    };
    let mut clean = two_phenotypes(&temp.path().join("clean"));
    pin(&mut clean, "clean");
    execute_gwas_analysis(clean.clone()).expect("clean run");

    let config = two_phenotypes(&temp.path().join("run"));
    let (result, heard) = run_interrupting_publication(
        &config,
        Interruption::GwasPublication("sample_set_id=pop2/phenotype_id=qt_b/chrom=chr1", || {
            "simulated publication failure".into()
        }),
    );
    result.expect("a failed publication is left to finalize");
    assert_eq!(heard, ["chr1/qt_a", "chr2/qt_a", "chr2/qt_b"]);
    assert_eq!(
        sorted_rows(Path::new(&config.output_path)),
        sorted_rows(Path::new(&clean.output_path))
    );
    let meta = sorted_rows(Path::new(config.meta_output_dir.as_ref().unwrap()));
    assert!(meta.contains_key(&PathBuf::from("phenotype_id=qt_b/chrom=chr1")));
    assert_eq!(
        meta,
        sorted_rows(Path::new(clean.meta_output_dir.as_ref().unwrap()))
    );
}

/// A meta partition that could not be compacted fails the run after GWAS
/// committed every partition, which leaves GWAS complete and that meta
/// partition missing, as a SIGTERM between the two commits does. An
/// `append-skip-existing` resume replays it, and both outputs then equal a
/// clean run's.
#[test]
fn a_resume_replays_the_meta_partition_a_failed_run_left_out() {
    let temp = tempfile::tempdir().unwrap();
    let chroms = [("chr1", 100), ("chr2", 200)];
    let clean_dir = temp.path().join("clean");
    std::fs::create_dir_all(&clean_dir).unwrap();
    let mut clean = runnable_gwas_config_with_chroms(&clean_dir, &chroms);
    clean.meta_output_dir = Some(clean_dir.join("meta").display().to_string());
    pin(&mut clean, "clean");
    execute_gwas_analysis(clean.clone()).expect("clean run");

    let run_dir = temp.path().join("run");
    std::fs::create_dir_all(&run_dir).unwrap();
    let meta_dir = run_dir.join("meta");
    let mut config = runnable_gwas_config_with_chroms(&run_dir, &chroms);
    config.meta_output_dir = Some(meta_dir.display().to_string());
    pin(&mut config, "meta-left-out");
    // A regular file where chr2's meta partition directory goes.
    let blocker = meta_dir.join("phenotype_id=qt").join("chrom=chr2");
    std::fs::create_dir_all(blocker.parent().unwrap()).unwrap();
    std::fs::write(&blocker, b"").unwrap();
    let error = execute_gwas_analysis(config.clone())
        .expect_err("the chr2 meta compaction fails the run")
        .to_string();
    assert!(error.contains("append-skip-existing"), "{error}");
    let gwas_root = PathBuf::from(&config.output_path);
    assert_eq!(result_leaf_batches(&gwas_root).len(), 4, "GWAS committed");
    assert_eq!(
        result_leaf_batches(&meta_dir).keys().collect::<Vec<_>>(),
        [&PathBuf::from("phenotype_id=qt/chrom=chr1")]
    );

    std::fs::remove_file(&blocker).unwrap();
    config.write_mode = WriteMode::AppendSkipExisting;
    pin(&mut config, "meta-resumed");
    execute_gwas_analysis(config.clone()).expect("the resume replays chr2's meta");
    assert_eq!(
        sorted_rows(&gwas_root),
        sorted_rows(Path::new(&clean.output_path))
    );
    assert_eq!(sorted_rows(&meta_dir), sorted_rows(&clean_dir.join("meta")));
}

/// A fully completed inline run remains a successful no-op on resume;
/// probing meta occupancy must not replace either output's result files.
#[test]
fn inline_meta_append_skip_existing_is_noop_when_gwas_and_meta_are_complete() {
    let temp = tempfile::tempdir().unwrap();
    let meta_dir = temp.path().join("meta");
    let mut config = runnable_gwas_config(temp.path());
    config.meta_output_dir = Some(meta_dir.display().to_string());
    pin(&mut config, "complete-inline-first");
    execute_gwas_analysis(config.clone()).expect("first run completes GWAS and meta");
    let gwas_before = parquet_files(Path::new(&config.output_path));
    let meta_before = parquet_files(&meta_dir);
    assert_eq!(gwas_before.len(), 2);
    assert_eq!(meta_before.len(), 1);

    config.write_mode = WriteMode::AppendSkipExisting;
    pin(&mut config, "complete-inline-resume");
    execute_gwas_analysis(config.clone()).expect("completed inline run is a successful no-op");
    assert_eq!(parquet_files(Path::new(&config.output_path)), gwas_before);
    assert_eq!(parquet_files(&meta_dir), meta_before);
    assert_eq!(
        read_json(&meta_sidecar(&meta_dir, "complete-inline-resume"))["status"],
        "ok"
    );
}

/// `--variant-list` intervals reach the runner through prepare. An explicit
/// `regional_analyses` on the same config is a conditional round's region
/// and replaces those intervals.
#[test]
fn prepare_scopes_a_variant_list_interval_unless_the_round_sets_its_own() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    config.variant_list = Some("chr1:100-250,chr1:100:A:G".to_string());
    config.cli_sample_sets.clear();
    let prepared = super::prepare_gwas_pipeline(
        config.clone(),
        super::SharedRunHandles::default(),
        None,
        None,
        config.write_mode,
    )
    .expect("mixed list prepares")
    .into_run()
    .expect("not skipped");
    let intervals = &prepared.streaming_runner.regional_analyses;
    assert_eq!(intervals.len(), 1);
    assert_eq!(intervals[0].chromosome, "chr1");
    assert_eq!(intervals[0].start_pos, 100);
    assert_eq!(intervals[0].end_pos, 250);
    let ids = prepared
        .variant_ids_to_load
        .expect("the id token is an allowlist");
    assert_eq!(ids.len(), 1);
    assert!(ids.contains("chr1:100:A:G"));

    config.regional_analyses = vec![empiroar_identity::variant_utils::RegionalInterval {
        chromosome: "chr1".to_string(),
        start_pos: 1,
        end_pos: 50,
    }];
    let round = super::prepare_gwas_pipeline(
        config.clone(),
        super::SharedRunHandles::default(),
        None,
        None,
        config.write_mode,
    )
    .expect("round prepares")
    .into_run()
    .expect("not skipped");
    let round_intervals = &round.streaming_runner.regional_analyses;
    assert_eq!(round_intervals.len(), 1);
    assert_eq!(round_intervals[0].start_pos, 1);
    assert_eq!(round_intervals[0].end_pos, 50);
}

/// A plan whose `min_cohorts` is the config's, so prepare's exceeds check
/// sees the value the sink builder would later reject.
fn inline_meta_plan(config: &GwasConfig, meta_dir: &str) -> super::InlineMetaPlan {
    let method = crate::meta::lookup_meta_method_descriptor(&config.meta_method).unwrap();
    let storage = std::sync::Arc::new(empiroar_storage::LocalStorageBackend::new());
    let session_run_id = config.annotations.resolve_run_id().as_str().to_string();
    super::InlineMetaPlan::new(
        config,
        method,
        meta_dir.to_string(),
        storage,
        session_run_id,
    )
}

/// Overwrite must not delete a completed GWAS tree when inline meta cannot
/// run: one sample set and the default `meta_min_cohorts` of 2.
#[test]
fn overwrite_with_inline_meta_refuses_min_cohorts_above_one_sample_set_without_deleting() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    config.cli_sample_sets.truncate(1);
    pin(&mut config, "one-set-first");
    execute_gwas_analysis(config.clone()).expect("first run writes GWAS parquet");
    let before = parquet_files(Path::new(&config.output_path));
    assert!(
        !before.is_empty(),
        "the first run must leave parquet to preserve"
    );

    config.write_mode = WriteMode::Overwrite;
    config.meta_output_dir = Some(temp.path().join("meta").display().to_string());
    assert_eq!(config.meta_min_cohorts, 2);
    pin(&mut config, "one-set-overwrite");
    let plan = inline_meta_plan(&config, config.meta_output_dir.as_deref().unwrap());
    let err = match super::prepare_gwas_pipeline(
        config.clone(),
        super::SharedRunHandles::default(),
        None,
        Some(&plan),
        config.write_mode,
    ) {
        Ok(_) => panic!("min-cohorts above the sample-set count must fail before overwrite"),
        Err(error) => error,
    };
    let message = err.to_string();
    assert!(
        message.contains("min-cohorts (2) exceeds the number of cohorts (1)"),
        "{message}"
    );
    assert_eq!(
        parquet_files(Path::new(&config.output_path)),
        before,
        "the refusal must not delete the first run's parquet"
    );

    config.meta_min_cohorts = 1;
    let admitted = inline_meta_plan(&config, config.meta_output_dir.as_deref().unwrap());
    let prepared = super::prepare_gwas_pipeline(
        config.clone(),
        super::SharedRunHandles::default(),
        None,
        Some(&admitted),
        config.write_mode,
    );
    match prepared {
        Ok(_) => {}
        Err(error) => {
            let message = error.to_string();
            assert!(
                !message.contains("exceeds the number of cohorts"),
                "one sample set with meta_min_cohorts 1 must pass the new check: {message}"
            );
        }
    }
}

/// The all-skipped path must use the meta backend and propagate a failed
/// occupancy scan, rather than reporting success or opening staging.
#[test]
fn inline_meta_complete_gwas_propagates_meta_listing_failure_without_staging() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    pin(&mut config, "listing-first");
    execute_gwas_analysis(config.clone()).expect("first run completes GWAS");
    config.write_mode = WriteMode::AppendSkipExisting;
    config.working_dir = temp.path().join("unused-staging").display().to_string();
    let meta_dir = temp.path().join("meta").display().to_string();
    config.meta_output_dir = Some(meta_dir.clone());
    let storage = std::sync::Arc::new(crate::test_support::FailingListBackend(
        empiroar_storage::LocalStorageBackend::new(),
    ));
    let method = crate::meta::lookup_meta_method_descriptor(&config.meta_method).unwrap();
    // The plan's session id is whatever the annotations resolve to —
    // the same value the real `InlineMeta::start` would retain. The
    // listing failure below happens before any leaf is named.
    let session_run_id = config.annotations.resolve_run_id().as_str().to_string();
    let plan = super::InlineMetaPlan::new(&config, method, meta_dir, storage, session_run_id);

    let result = super::prepare_gwas_pipeline(
        config.clone(),
        super::SharedRunHandles::default(),
        None,
        Some(&plan),
        config.write_mode,
    );
    let err = result.err().expect("a failed meta listing must propagate");
    assert!(
        err.to_string().contains("failed to scan meta output"),
        "{err}"
    );
    assert!(!Path::new(&config.working_dir).exists());
}

/// The meta sink must write through the backend built for
/// `--meta-output-dir`. That backend is in memory here and `--output` is
/// local, so a sink handed the `--output` backend puts the meta partitions
/// on disk instead.
#[test]
fn the_inline_meta_sink_writes_through_the_meta_backend_not_the_output_one() {
    let temp = tempfile::tempdir().unwrap();
    let meta_dir = temp.path().join("meta").display().to_string();
    let config = runnable_gwas_config(temp.path());
    let method = crate::meta::lookup_meta_method_descriptor(&config.meta_method).unwrap();
    let meta_storage = std::sync::Arc::new(empiroar_storage::InMemoryStorageBackend::new());
    // The plan's session id is whatever the annotations resolve to —
    // the same value the real `InlineMeta::start` would retain.
    let session_run_id = config.annotations.resolve_run_id().as_str().to_string();
    let plan = super::InlineMetaPlan::new(
        &config,
        method,
        meta_dir.clone(),
        meta_storage.clone(),
        session_run_id,
    );

    let settings = crate::parameter_report::gwas_run_settings(&config);
    let report = crate::parameter_report::GwasInvocation::from_config(config.clone())
        .parameter_report()
        .expect("report");
    let session = empiroar_runtime::run_metadata::RunSession::start(
        meta_storage.clone(),
        crate::metadata::GWAS_RUN,
        config.annotations.clone(),
        config.output_path.clone(),
        config.write_mode,
    )
    .expect("session")
    .with_parameter_report(report);
    let failed_timings = std::sync::Mutex::new(None);
    let write_mode = config.write_mode;
    let inputs = super::RunInputs::resolve(
        &config,
        super::SharedRunHandles::default(),
        super::inputs::PhenotypeTableOptions::default(),
    )
    .expect("a valid config");
    let reports = super::execute_persisted_body(
        config,
        inputs,
        settings,
        Some(&plan),
        &session,
        write_mode,
        &failed_timings,
    )
    .expect("run succeeds");

    assert!(reports.meta.is_some());
    let keys =
        empiroar_storage::StorageBackend::list_all_objects_with_prefix(&*meta_storage, &meta_dir)
            .unwrap();
    assert!(
        keys.iter()
            .any(|key| key.starts_with("phenotype_id=") && key.ends_with(".parquet")),
        "meta partitions must land in the meta backend: {keys:?}"
    );
    assert!(parquet_files(Path::new(&meta_dir)).is_empty());
}

/// Meta partition keys directly under `dir`, from keys relative to a live root.
fn meta_partitions<'a>(keys: &'a [String], dir: &str) -> Vec<&'a String> {
    let prefix = format!("{dir}/phenotype_id=");
    keys.iter().filter(|key| key.starts_with(&prefix)).collect()
}

/// Keys under `gwas_dir` carrying a meta `phenotype_id=` partition outside
/// any GWAS `sample_set_id=` one: where the meta output was once misplaced.
fn misplaced_meta<'a>(keys: &'a [String], gwas_dir: &str) -> Vec<&'a String> {
    let prefix = format!("{gwas_dir}/");
    keys.iter()
        .filter(|key| {
            key.starts_with(&prefix)
                && key.contains("phenotype_id=")
                && !key.contains("sample_set_id=")
        })
        .collect()
}

fn live_meta_status(live: &crate::conditional::live_s3::LiveEndpoint, uri: &str) -> String {
    let sidecar: serde_json::Value = serde_json::from_slice(&live.read(uri)).expect("sidecar json");
    sidecar["status"].as_str().unwrap_or_default().to_string()
}

/// Against a real object store: `--output` and `--meta-output-dir`
/// are siblings in one bucket and the meta key does not extend the GWAS
/// key. Skipped unless an endpoint is configured; see
/// `crate::conditional::live_s3` for the MinIO recipe.
#[test]
fn live_s3_inline_meta_writes_under_a_sibling_meta_dir() {
    use crate::conditional::live_s3::{live_endpoint, skip_notice};
    let Some(live) = live_endpoint("inline-meta-sibling") else {
        return skip_notice("live_s3_inline_meta_writes_under_a_sibling_meta_dir");
    };
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    config.output_path = format!("{}/gwas_a_valid", live.root);
    config.meta_output_dir = Some(format!("{}/gwas_a_meta_valid", live.root));
    pin(&mut config, "live-inline-meta-sibling");
    execute_gwas_analysis(config).expect("run succeeds");

    let keys = live.keys();
    assert!(
        !meta_partitions(&keys, "gwas_a_meta_valid").is_empty(),
        "meta partitions must land under the meta dir: {keys:?}"
    );
    assert!(
        misplaced_meta(&keys, "gwas_a_valid").is_empty(),
        "no meta partition may land under --output: {keys:?}"
    );
    let sidecar = format!(
        "{}/gwas_a_meta_valid/metadata/meta_ivw_fe__live-inline-meta-sibling.jsonl",
        live.root
    );
    assert_eq!(live_meta_status(&live, &sidecar), "ok");
}

/// The meta dir in a second bucket: the GWAS backend cannot reach it, so
/// the sink must write through a backend of its own. Skipped unless both
/// the endpoint and `EMPIROAR_S3_TEST_BUCKET_2` are configured.
#[test]
fn live_s3_inline_meta_writes_to_a_meta_dir_in_another_bucket() {
    use crate::conditional::live_s3::{
        live_endpoint, second_bucket_endpoint, second_bucket_skip_notice, skip_notice,
    };
    const TEST: &str = "live_s3_inline_meta_writes_to_a_meta_dir_in_another_bucket";
    let Some(gwas) = live_endpoint("inline-meta-cross-bucket") else {
        return skip_notice(TEST);
    };
    let Some(meta) = second_bucket_endpoint("inline-meta-cross-bucket") else {
        return second_bucket_skip_notice(TEST);
    };
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    config.output_path = format!("{}/gwas", gwas.root);
    config.meta_output_dir = Some(format!("{}/meta", meta.root));
    pin(&mut config, "live-inline-meta-cross-bucket");
    execute_gwas_analysis(config).expect("run succeeds");

    let meta_keys = meta.keys();
    assert!(
        !meta_partitions(&meta_keys, "meta").is_empty(),
        "meta partitions must land in the second bucket: {meta_keys:?}"
    );
    let gwas_keys = gwas.keys();
    assert!(
        misplaced_meta(&gwas_keys, "gwas").is_empty(),
        "no meta partition may land in the GWAS bucket: {gwas_keys:?}"
    );
    let sidecar = format!(
        "{}/meta/metadata/meta_ivw_fe__live-inline-meta-cross-bucket.jsonl",
        meta.root
    );
    assert_eq!(live_meta_status(&meta, &sidecar), "ok");
}
