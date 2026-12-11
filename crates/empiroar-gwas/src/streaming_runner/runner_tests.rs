//! Tests that lock StreamingGwasRunner setup, gate, and timing behavior.

use super::*;
use crate::streaming_runner::select::tests::pheno;

use crate::entities::GwasErrorKind;
use std::sync::Arc;

pub(crate) fn bitmap_runner(n_samples: u32) -> StreamingGwasRunner {
    use empiroar_genotype_io::genetic_entity_repo::{
        BlockMetadata, BlockPlanRequest, GenericResult, GeneticEntityIterator, GenotypeRepository,
    };

    struct EmptyGenotypes;
    impl GenotypeRepository for EmptyGenotypes {
        fn get_by_variant_id(
            &self,
            _variant_id: &str,
        ) -> GenericResult<Option<empiroar_core::genetic_utils::ETXRoaringGenotype>> {
            Ok(None)
        }
        fn get_by_variant_ids(
            &self,
            _variant_ids: &[String],
        ) -> GenericResult<GeneticEntityIterator<'_>> {
            Ok(Box::new(std::iter::empty()))
        }
        fn stream_by_position(
            &self,
            _chromosome: &str,
            _start_pos: u64,
            _end_pos: u64,
        ) -> GenericResult<GeneticEntityIterator<'_>> {
            Ok(Box::new(std::iter::empty()))
        }
        fn stream_variants(
            &self,
            _chunk_size: usize,
            _sample_filter: Option<&[String]>,
        ) -> GenericResult<GeneticEntityIterator<'_>> {
            Ok(Box::new(std::iter::empty()))
        }
        fn plan_blocks(
            &self,
            _request: &BlockPlanRequest<'_>,
        ) -> GenericResult<Vec<BlockMetadata>> {
            Ok(Vec::new())
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }
    struct EmptyPhenotypes;
    impl empiroar_repos::phenotype_repo::PhenotypeRepository for EmptyPhenotypes {
        fn get_binary_phenotypes(&self) -> Result<Vec<PhenotypeBitmap>, Box<dyn Error>> {
            Ok(Vec::new())
        }
        fn get_binary_phenotypes_by_ids(
            &self,
            _ids: &[String],
        ) -> Result<Vec<PhenotypeBitmap>, Box<dyn Error>> {
            Ok(Vec::new())
        }
        fn get_original_sample_ids(&self) -> &[String] {
            &[]
        }
    }
    StreamingGwasRunner::new(
        Arc::new(EmptyGenotypes),
        Box::new(EmptyPhenotypes),
        (0..n_samples).map(|i| format!("S{i}")).collect(),
        crate::vectorized_batch_processor::VectorizedBatchConfig::default(),
        empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
    )
    .expect("empty repositories construct a runner")
}

/// An empty id vec is an empty membership set. It is not "no restriction".
#[test]
fn empty_variant_ids_select_nothing() {
    let runner = bitmap_runner(1).with_variant_ids(Vec::new());
    let filter = runner
        .variant_ids_filter
        .as_ref()
        .expect("an empty vec is a filter");
    assert!(filter.is_empty());
    assert!(!filter.contains("chr1:1:A:T"));
}

/// Planned triplets omit a gated pair and a triplet the work manifest
/// reports complete, and an all-gated loaded list is not emptied: the
/// empty-phenotype error stays unreachable from the gate. Nothing emits, so
/// drain lists exactly the planned triplets as `no_results_emitted`.
///
/// The manifest holds a partly complete pair (`EUR`/`chr1` lacks only
/// `rare`), a complete pair (`EUR`/`chr2` is absent) and a chromosome it
/// omits for every set (`chr3`).
#[test]
fn planned_triplets_omit_gated_pairs_and_keep_the_loaded_list() {
    use empiroar_core::phenotype::CaseCountGate;

    let manifest = [
        (
            "AFR".to_string(),
            [
                (
                    "chr1".to_string(),
                    vec!["rare".to_string(), "common".to_string()],
                ),
                ("chr2".to_string(), vec!["common".to_string()]),
            ]
            .into(),
        ),
        (
            "EUR".to_string(),
            [("chr1".to_string(), vec!["rare".to_string()])].into(),
        ),
    ]
    .into();
    let mut runner = bitmap_runner(4)
        .with_case_count_gate(CaseCountGate::from_pairs(Some(2), [("EUR".to_string(), 0)]))
        .with_work_manifest(manifest);
    runner.sample_sets = vec![
        SampleSet::from_indices(&[0, 1], "AFR".to_string()),
        SampleSet::from_indices(&[2, 3], "EUR".to_string()),
    ];
    let binary = vec![
        PhenotypeBitmap {
            id: "rare".to_string(),
            cases: croaring::Bitmap::of(&[0]),
            missing: croaring::Bitmap::new(),
        },
        PhenotypeBitmap {
            id: "common".to_string(),
            cases: croaring::Bitmap::of(&[0, 1, 2, 3]),
            missing: croaring::Bitmap::new(),
        },
    ];
    runner.compute_case_count_skip_set(&binary);
    let loaded = crate::vectorized_batch_processor::LoadedPhenotypeIndex::new(
        binary,
        crate::vectorized_batch_processor::AlignedQuantitative::new(),
        std::collections::HashMap::new(),
    );
    assert!(
        loaded.has_binary(),
        "an all-gated run still has loaded phenotypes"
    );
    let processor = crate::vectorized_batch_processor::VectorizedBatchProcessorBuilder::new(
        (*runner.master_sample_ids).clone(),
        runner.processor_config.clone(),
        runner.error_ledger.clone(),
        runner.genotype_coding,
    )
    .with_loaded_phenotypes(loaded)
    .build()
    .expect("processor");
    runner.vectorized_processor = Some(processor);

    runner.plan_loaded_slice(&["chr1", "chr2", "chr3"].map(str::to_string).into());
    let summary = runner.error_ledger.drain_into_summary();
    let mut planned: Vec<String> = summary
        .failures
        .iter()
        .filter(|record| record.kind == GwasErrorKind::NoResultsEmitted)
        .map(|record| {
            let unit = &record.work_unit;
            format!(
                "{}/{}/{}",
                unit.sample_set_id, unit.phenotype_id, unit.chromosome
            )
        })
        .collect();
    planned.sort();
    assert_eq!(
        planned,
        ["AFR/common/chr1", "AFR/common/chr2", "EUR/rare/chr1"],
        "the gated AFR/rare pair and manifest-complete triplets are not planned"
    );
}

/// The decode scope is the analysed sample sets. The covariate mask is
/// not part of it: QC counts a configured sample the mask later drops,
/// and that sample's container must still be decoded.
#[test]
fn decode_scope_is_the_analysed_sets_and_ignores_the_covariate_mask() {
    let mut runner = bitmap_runner(8);
    runner.sample_sets = vec![
        SampleSet::from_indices(&[0, 1], "A".to_string()),
        SampleSet::from_indices(&[4, 5], "B".to_string()),
    ];
    let mut mask = croaring::Bitmap::new();
    mask.add(1);
    mask.add(5);
    runner.complete_covariate_mask = Some(mask);
    let scope = runner.gwas_decode_scope();
    assert_eq!(scope.iter().collect::<Vec<_>>(), vec![0, 1, 4, 5]);
}

/// The timing helper copies every configured sample set's chunk counters
/// into the runner map the sidecar reader already uses. It clears those
/// counters only: a planted null model stays, so a mid-pass snapshot does
/// not drop the next block's fit.
#[test]
fn snapshot_phenotype_chunk_ns_stores_recorded_chunks() {
    let mut runner = bitmap_runner(2);
    runner.sample_sets = vec![
        SampleSet::from_indices(&[0], "EUR".to_string()),
        SampleSet::from_indices(&[1], "AFR".to_string()),
    ];
    let processor = crate::vectorized_batch_processor::VectorizedBatchProcessorBuilder::new(
        (*runner.master_sample_ids).clone(),
        runner.processor_config.clone(),
        runner.error_ledger.clone(),
        runner.genotype_coding,
    )
    .build()
    .expect("processor");
    processor.record_phenotype_chunk_for_test(
        "EUR",
        "pheno_a",
        std::time::Duration::from_nanos(1_500),
    );
    processor.record_phenotype_chunk_for_test(
        "AFR",
        "pheno_b",
        std::time::Duration::from_nanos(2_500),
    );
    processor.insert_placeholder_null_model_for_test("EUR", "pheno_a");
    processor.insert_placeholder_null_model_for_test("AFR", "pheno_b");
    assert_eq!(processor.null_model_count_for_test(), 2);
    runner.vectorized_processor = Some(processor);

    runner.snapshot_phenotype_chunk_ns();

    let stored = runner.phenotype_chunk_ns.lock().unwrap();
    assert_eq!(
        stored
            .get("EUR")
            .and_then(|phenotypes| phenotypes.get("pheno_a")),
        Some(&1_500)
    );
    assert_eq!(
        stored
            .get("AFR")
            .and_then(|phenotypes| phenotypes.get("pheno_b")),
        Some(&2_500)
    );
    drop(stored);
    let seconds = runner.phenotype_chunk_seconds();
    assert_eq!(
        seconds
            .get("EUR")
            .and_then(|phenotypes| phenotypes.get("pheno_a"))
            .copied(),
        Some(1_500.0 / 1_000_000_000.0)
    );
    assert!(runner.processor().phenotype_chunk_ns("EUR").is_empty());
    assert!(runner.processor().phenotype_chunk_ns("AFR").is_empty());
    assert_eq!(
        runner.processor().null_model_count_for_test(),
        2,
        "snapshot clears chunk counters only"
    );

    // The copy cleared the processor chunk map. A second snapshot must
    // observe that empty map and must not increase stored ns.
    runner.snapshot_phenotype_chunk_ns();
    let stored = runner.phenotype_chunk_ns.lock().unwrap();
    assert_eq!(
        stored
            .get("EUR")
            .and_then(|phenotypes| phenotypes.get("pheno_a")),
        Some(&1_500)
    );
    assert_eq!(
        stored
            .get("AFR")
            .and_then(|phenotypes| phenotypes.get("pheno_b")),
        Some(&2_500)
    );
    drop(stored);
    assert!(runner.processor().phenotype_chunk_ns("EUR").is_empty());
    assert!(runner.processor().phenotype_chunk_ns("AFR").is_empty());
    assert_eq!(runner.processor().null_model_count_for_test(), 2);
}

/// An empty id list loads nothing and needs no processor.
#[test]
fn an_empty_slice_load_needs_no_processor() {
    assert!(bitmap_runner(2).load_phenotype_slice(&[]).is_ok());
}

/// The chunk-timing snapshot `finish_slice` takes copies the configured
/// sample-set id that scoring used. The implicit set is `"all_samples"`; a
/// named set is its own id.
#[test]
fn snapshot_copies_the_configured_sample_set_id() {
    let mut runner = bitmap_runner(2);
    runner.sample_sets = vec![SampleSet::all_samples(2, "all_samples".to_string())];
    let processor = crate::vectorized_batch_processor::VectorizedBatchProcessorBuilder::new(
        (*runner.master_sample_ids).clone(),
        runner.processor_config.clone(),
        runner.error_ledger.clone(),
        runner.genotype_coding,
    )
    .build()
    .expect("processor");
    processor.record_phenotype_chunk_for_test(
        "all_samples",
        "bmi",
        std::time::Duration::from_nanos(4_000),
    );
    runner.vectorized_processor = Some(processor);
    runner.snapshot_phenotype_chunk_ns();
    let stored = runner.phenotype_chunk_ns.lock().unwrap();
    assert_eq!(
        stored
            .get("all_samples")
            .and_then(|phenotypes| phenotypes.get("bmi")),
        Some(&4_000)
    );
    drop(stored);

    let mut named = bitmap_runner(2);
    named.sample_sets = vec![SampleSet::from_indices(&[0, 1], "eur".to_string())];
    let processor = crate::vectorized_batch_processor::VectorizedBatchProcessorBuilder::new(
        (*named.master_sample_ids).clone(),
        named.processor_config.clone(),
        named.error_ledger.clone(),
        named.genotype_coding,
    )
    .build()
    .expect("processor");
    processor.record_phenotype_chunk_for_test(
        "eur",
        "height",
        std::time::Duration::from_nanos(7_000),
    );
    named.vectorized_processor = Some(processor);
    named.snapshot_phenotype_chunk_ns();
    let stored = named.phenotype_chunk_ns.lock().unwrap();
    assert_eq!(
        stored
            .get("eur")
            .and_then(|phenotypes| phenotypes.get("height")),
        Some(&7_000)
    );
    assert!(stored.get("all_samples").is_none());
}

#[test]
fn warmup_drops_only_phenotypes_gated_in_every_sample_set() {
    use empiroar_core::phenotype::CaseCountGate;

    let mut runner = bitmap_runner(4)
        .with_case_count_gate(CaseCountGate::from_pairs(Some(2), [("EUR".to_string(), 2)]));
    runner.sample_sets = vec![
        SampleSet::from_indices(&[0, 1], "AFR".to_string()),
        SampleSet::from_indices(&[2, 3], "EUR".to_string()),
    ];
    let binary = vec![
        PhenotypeBitmap {
            id: "mixed".to_string(),
            cases: croaring::Bitmap::of(&[0, 2, 3]),
            missing: croaring::Bitmap::new(),
        },
        PhenotypeBitmap {
            id: "gone".to_string(),
            cases: croaring::Bitmap::new(),
            missing: croaring::Bitmap::new(),
        },
    ];
    runner.compute_case_count_skip_set(&binary);
    // Both configured sets are named, so the all_samples warm-up is
    // discarded either way. The gate still drops `gone` from every set;
    // the implicit single-set run is what keeps a warm-up.
    assert!(runner.phenotypes_for_all_samples_warmup(&binary).is_empty());
    runner.sample_sets = vec![SampleSet::all_samples(4, "all_samples".to_string())];
    let warmup = runner.phenotypes_for_all_samples_warmup(&binary);
    assert_eq!(
        warmup.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(),
        vec!["mixed", "gone"]
    );
}

/// The implicit `all_samples` set's warm-up fits only the phenotypes the
/// work manifest leaves a partition for; without a manifest it fits all.
#[test]
fn warmup_skips_phenotypes_the_manifest_marks_complete() {
    let binary = vec![pheno("done"), pheno("open")];
    let ids = |warmup: Vec<PhenotypeBitmap>| -> Vec<String> {
        warmup.into_iter().map(|phenotype| phenotype.id).collect()
    };
    let runner = bitmap_runner(4);
    assert_eq!(
        ids(runner.phenotypes_for_all_samples_warmup(&binary)),
        ["done", "open"]
    );
    let runner = runner.with_work_manifest(std::collections::HashMap::from([(
        "all_samples".to_string(),
        std::collections::HashMap::from([("chr2".to_string(), vec!["open".to_string()])]),
    )]));
    assert_eq!(
        ids(runner.phenotypes_for_all_samples_warmup(&binary)),
        ["open"]
    );
}

#[test]
fn named_sample_sets_skip_the_discarded_all_samples_warmup() {
    let mut runner = bitmap_runner(4);
    runner.sample_sets = vec![
        SampleSet::from_indices(&[0, 1], "AFR".to_string()),
        SampleSet::from_indices(&[2, 3], "EUR".to_string()),
    ];
    let binary = vec![pheno("bt")];
    assert!(runner.skips_all_samples_warmup());
    assert!(runner.phenotypes_for_all_samples_warmup(&binary).is_empty());
}

#[test]
fn an_off_gate_does_not_allocate_a_skip_set() {
    let mut runner = bitmap_runner(2);
    assert!(runner.case_count_gate.is_none());
    runner.compute_case_count_skip_set(&[pheno("rare")]);
    assert!(runner.case_count_skip_set.is_none());
}

/// The offset search counts on the complete-covariate samples. The
/// processor recount uses a different mask and must not replace that
/// decision: putting the pair back makes the coverage filter record
/// `loco_skip` for a phenotype the load already declined.
#[test]
fn a_pre_loco_skip_survives_the_processor_recount() {
    use empiroar_core::phenotype::CaseCountGate;

    let gate = CaseCountGate::from_pairs(Some(2), []);
    let mut runner = bitmap_runner(4).with_case_count_gate(gate.clone());
    runner.sample_sets = vec![SampleSet::from_indices(&[0, 1, 2], "AFR".to_string())];
    runner.complete_covariate_mask = Some(croaring::Bitmap::of(&[0, 1]));
    let rare = PhenotypeBitmap {
        id: "rare".to_string(),
        cases: croaring::Bitmap::of(&[2]),
        missing: croaring::Bitmap::new(),
    };
    // The complete-covariate count drops the only case.
    let pre_loco = crate::case_count_gate::gate_counted_pairs(
        &gate,
        [("AFR".to_string(), "rare".to_string(), 0, 2)],
    );
    assert!(pre_loco.contains("AFR", "rare"));
    runner.merge_case_count_skip_set(pre_loco);
    let processor = crate::vectorized_batch_processor::VectorizedBatchProcessorBuilder::new(
        (*runner.master_sample_ids).clone(),
        runner.processor_config.clone(),
        runner.error_ledger.clone(),
        runner.genotype_coding,
    )
    .build()
    .expect("processor");
    runner.vectorized_processor = Some(processor);
    // The processor mask contains sample 2, so a recount would keep the
    // pair. The load decision stays.
    if runner.case_count_skip_set.is_none() {
        runner.compute_case_count_skip_set(&[rare]);
    }
    assert!(runner.is_case_gated("AFR", "rare"));
}

/// The before-fit spy is zero for a case-count-gated pair and non-zero
/// for a sibling kept in another set. That sibling's ancestry fit names
/// the configured sample-set id, not the `all_samples` warm-up id.
#[test]
fn case_count_gate_skips_the_fit_and_names_the_configured_sample_set() {
    use crate::vectorized_batch_processor::null_model::take_null_model_fit_chromosomes_for;
    use empiroar_core::phenotype::CaseCountGate;
    // Ids no other test fits: the fit spy is process-wide.
    const RARE: &str = "runner_gate_rare";
    const COMMON: &str = "runner_gate_common";

    let n = 40usize;
    let mut runner = bitmap_runner(n as u32).with_case_count_gate(CaseCountGate::from_pairs(
        Some(2),
        [("pop1".to_string(), 0)],
    ));
    let pop1_idx: Vec<u32> = (0..20).collect();
    let pop2_idx: Vec<u32> = (20..40).collect();
    let pop1 = SampleSet::from_indices(&pop1_idx, "pop1".to_string());
    let pop2 = SampleSet::from_indices(&pop2_idx, "pop2".to_string());
    runner.sample_sets = vec![pop1.clone(), pop2.clone()];

    // One case in pop1, none in pop2. The null-model fit needs a case and
    // a control, so an all-control bitmap never reaches the spy.
    let rare = PhenotypeBitmap {
        id: RARE.to_string(),
        cases: croaring::Bitmap::of(&[0]),
        missing: croaring::Bitmap::new(),
    };
    let common = PhenotypeBitmap {
        id: COMMON.to_string(),
        cases: croaring::Bitmap::of(&[0, 20, 21]),
        missing: croaring::Bitmap::new(),
    };
    let processor = crate::vectorized_batch_processor::VectorizedBatchProcessorBuilder::new(
        (*runner.master_sample_ids).clone(),
        {
            let mut config = runner.processor_config.clone();
            config.enable_firth_fallback = false;
            config
        },
        runner.error_ledger.clone(),
        runner.genotype_coding,
    )
    .build()
    .expect("processor");
    runner.vectorized_processor = Some(processor);

    // Count after the processor exists: without it the eligible set is
    // the ancestry bitmap only when the caller already built one, and an
    // empty fallback would gate every pair. pop1's override of 0 keeps
    // rare there. pop2's global threshold of 2 gates rare (zero cases)
    // and keeps common. Both sets are named, so the warm-up is skipped;
    // the ancestry fit below is the one the score test reads.
    runner.compute_case_count_skip_set(&[rare.clone(), common.clone()]);
    assert!(runner.is_case_gated("pop2", RARE));
    assert!(!runner.is_case_gated("pop1", RARE));
    assert!(!runner.is_case_gated("pop2", COMMON));
    assert!(
        runner
            .phenotypes_for_all_samples_warmup(&[rare.clone(), common.clone()])
            .is_empty(),
        "named sample sets do not warm up under all_samples"
    );
    let take_fits = || {
        [RARE, COMMON]
            .into_iter()
            .flat_map(take_null_model_fit_chromosomes_for)
            .map(|(phenotype, sample_set, _)| (phenotype, sample_set))
            .collect::<Vec<_>>()
    };
    take_fits();

    for sample_set in [pop1, pop2] {
        let post_gate: Vec<PhenotypeBitmap> = [rare.clone(), common.clone()]
            .into_iter()
            .filter(|phenotype| !runner.is_case_gated(&sample_set.sample_set_id, &phenotype.id))
            .collect();
        runner
            .processor()
            .fit_null_models(
                &post_gate,
                &sample_set.sample_set_id,
                Some(&sample_set.samples),
                None,
            )
            .expect("post-gate ancestry fit");
    }

    let calls = take_fits();
    assert!(
        calls
            .iter()
            .all(|(phenotype, sample_set)| !(phenotype == RARE && sample_set == "pop2")),
        "the gated pair is never fit under its sample set: {calls:?}"
    );
    assert!(
        calls
            .iter()
            .any(|(phenotype, sample_set)| phenotype == COMMON && sample_set == "pop2"),
        "the kept sibling is fit under the configured sample-set id: {calls:?}"
    );
}

/// A prepared persisted-output runner over `chr1` then `chr2` and two
/// quantitative phenotypes, scanning `phenotype_batch_size` phenotypes per
/// pass, with no results repository attached.
pub(crate) fn two_chromosome_runner(
    dir: &std::path::Path,
    phenotype_batch_size: Option<std::num::NonZeroUsize>,
) -> StreamingGwasRunner {
    let mut config =
        crate::test_support::runnable_gwas_config_with_chroms(dir, &[("chr1", 100), ("chr2", 100)]);
    let qt = |scale: f64| -> Vec<f64> {
        (0..60u32)
            .map(|i| f64::from(i % 3) * scale + f64::from((i * 7) % 11) * 0.1)
            .collect()
    };
    crate::test_support::write_phenotype_columns(&config, &[("qt_a", qt(0.7)), ("qt_b", qt(0.4))]);
    config.phenotype_slicing = crate::run::PhenotypeSlicing::width(phenotype_batch_size);
    crate::run::prepare_gwas_pipeline(
        config.clone(),
        crate::run::SharedRunHandles::default(),
        None,
        None,
        config.write_mode,
    )
    .expect("fixture prepares")
    .into_run()
    .expect("a fresh output root is not skipped")
    .streaming_runner
}

/// Lifecycle calls and stored rows, shared by a repository and an observer
/// so one log carries their relative order.
#[derive(Default)]
pub(crate) struct Recording {
    events: std::sync::Mutex<Vec<String>>,
    rows: std::sync::Mutex<Vec<String>>,
}

impl Recording {
    fn push(&self, event: String) {
        self.events.lock().unwrap().push(event);
    }

    pub(crate) fn events(&self) -> Vec<String> {
        self.events.lock().unwrap().clone()
    }

    fn sorted_rows(&self) -> Vec<String> {
        let mut rows = self.rows.lock().unwrap().clone();
        rows.sort();
        rows
    }
}

/// Records into a shared [`Recording`]. `on_partition_complete` returns
/// `Err` after recording for a key `refuses` names.
pub(crate) struct RecordingRepository {
    pub(crate) recording: Arc<Recording>,
    pub(crate) refuses: fn(&str) -> bool,
}

impl ResultsRepository<AssociationResult> for RecordingRepository {
    fn store_batch(&self, results: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        self.recording
            .rows
            .lock()
            .unwrap()
            .extend(results.iter().map(|row| {
                format!(
                    "{}/{}/{}/{}/{:x}",
                    row.sample_set_id,
                    row.variant_phenotype_pair.phenotype_id,
                    row.chromosome,
                    row.variant_phenotype_pair.variant_id,
                    row.p_value.to_bits()
                )
            }));
        Ok(())
    }

    fn on_partition_complete(&self, partition_key: &str) -> Result<(), Box<dyn Error>> {
        self.recording.push(format!("repository:{partition_key}"));
        if (self.refuses)(partition_key) {
            return Err(format!("publication refused for {partition_key}").into());
        }
        Ok(())
    }

    fn finalize(&self) -> Result<(), Box<dyn Error>> {
        self.recording.push("repository:finalize".to_string());
        Ok(())
    }
}

struct RecordingObserver(Arc<Recording>);

impl crate::block_observer::BlockObserver for RecordingObserver {
    fn on_results(&self, _: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_block_complete(&self, _: u64) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_chrom_complete(&self, chrom: &str) -> Result<(), Box<dyn Error>> {
        self.0.push(format!("observer:{chrom}"));
        Ok(())
    }

    fn on_run_complete(&self) -> Result<(), Box<dyn Error>> {
        Ok(())
    }
}

/// Runs [`two_chromosome_runner`] into a [`RecordingRepository`] and returns
/// what it recorded.
fn record_two_chromosome_run(
    phenotype_batch_size: Option<std::num::NonZeroUsize>,
    refuses: fn(&str) -> bool,
) -> Arc<Recording> {
    let temp = tempfile::tempdir().unwrap();
    let recording = Arc::new(Recording::default());
    let mut runner = two_chromosome_runner(temp.path(), phenotype_batch_size)
        .with_results_repository(Box::new(RecordingRepository {
            recording: Arc::clone(&recording),
            refuses,
        }));
    runner.add_block_observer(Arc::new(RecordingObserver(Arc::clone(&recording))));
    runner
        .run()
        .expect("a partition publication error does not fail the run");
    recording
}

const ONE_PASS_AND_TWO_PASSES: [Option<std::num::NonZeroUsize>; 2] =
    [None, std::num::NonZeroUsize::new(1)];

/// The partitions [`two_chromosome_runner`] plans on `chrom` for
/// `phenotypes`, as `(sample set, phenotype)` in planning order.
fn planned_on(phenotypes: &[&str]) -> Vec<(&'static str, String)> {
    phenotypes
        .iter()
        .flat_map(|id| ["pop1", "pop2"].map(|set| (set, id.to_string())))
        .collect()
}

/// What the repository hears when `chrom` completes: one publication per
/// planned partition.
pub(crate) fn repository_publications(chrom: &str, phenotypes: &[&str]) -> Vec<String> {
    planned_on(phenotypes)
        .into_iter()
        .map(|(set, id)| format!("repository:sample_set_id={set}/phenotype_id={id}/chrom={chrom}"))
        .collect()
}

/// The repository's publications for `chrom`, then the observer hearing
/// the chromosome.
fn chromosome_completion(chrom: &str, phenotypes: &[&str]) -> Vec<String> {
    let mut events = repository_publications(chrom, phenotypes);
    events.push(format!("observer:{chrom}"));
    events
}

/// `events` with each chromosome's publications sorted. Planning order
/// within a chromosome follows the loaded phenotype index and is not part
/// of the contract; the publications falling between the same lifecycle
/// events is.
fn sorted_within_chromosomes(events: Vec<String>) -> Vec<String> {
    let mut sorted = Vec::with_capacity(events.len());
    let mut publications: Vec<String> = Vec::new();
    for event in events {
        if event.starts_with("repository:sample_set_id=") {
            publications.push(event);
            continue;
        }
        publications.sort();
        sorted.append(&mut publications);
        sorted.push(event);
    }
    publications.sort();
    sorted.append(&mut publications);
    sorted
}

#[test]
fn each_chromosome_publishes_its_planned_partitions_before_observers_hear_it() {
    let both = ["qt_a", "qt_b"];
    let one_pass = [
        chromosome_completion("chr1", &both),
        chromosome_completion("chr2", &both),
        vec!["repository:finalize".to_string()],
    ]
    .concat();
    let two_passes = [
        chromosome_completion("chr1", &["qt_a"]),
        chromosome_completion("chr2", &["qt_a"]),
        chromosome_completion("chr1", &["qt_b"]),
        chromosome_completion("chr2", &["qt_b"]),
        vec!["repository:finalize".to_string()],
    ]
    .concat();
    for (width, expected) in ONE_PASS_AND_TWO_PASSES
        .into_iter()
        .zip([one_pass, two_passes])
    {
        assert_eq!(
            sorted_within_chromosomes(record_two_chromosome_run(width, |_| false).events()),
            sorted_within_chromosomes(expected),
            "phenotype batch width {width:?}"
        );
    }
}

/// A publication error stops its boundary at that partition, leaving the
/// rest to finalize; observers still hear every chromosome, and the run
/// stores the same rows.
#[test]
fn a_failing_partition_publication_still_finishes_with_the_same_rows() {
    for width in ONE_PASS_AND_TWO_PASSES {
        let healthy = record_two_chromosome_run(width, |_| false);
        let failing = record_two_chromosome_run(width, |_| true);
        let lifecycle = |events: Vec<String>| -> Vec<String> {
            events
                .into_iter()
                .filter(|event| !event.starts_with("repository:sample_set_id="))
                .collect()
        };
        let events = failing.events();
        for boundary in events.split(|event| event.starts_with("observer:")) {
            let publications = boundary
                .iter()
                .filter(|event| event.starts_with("repository:sample_set_id="))
                .count();
            assert!(
                publications <= 1,
                "width {width:?}: a boundary went on after a failed publication: {events:?}"
            );
        }
        assert!(
            events
                .iter()
                .any(|event| event.starts_with("repository:sample_set_id=")),
            "width {width:?}: the failing hook must run: {events:?}"
        );
        assert_eq!(
            lifecycle(events),
            lifecycle(healthy.events()),
            "phenotype batch width {width:?}"
        );
        assert!(!healthy.sorted_rows().is_empty());
        assert_eq!(
            failing.sorted_rows(),
            healthy.sorted_rows(),
            "phenotype batch width {width:?}"
        );
    }
}

/// Records each `(chromosome, phenotype)` that observers hear published.
#[derive(Default)]
struct PublishedPhenotypes(std::sync::Mutex<Vec<String>>);

impl crate::block_observer::BlockObserver for PublishedPhenotypes {
    fn on_results(&self, _: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_block_complete(&self, _: u64) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_chrom_complete(&self, _: &str) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_phenotypes_published(
        &self,
        chrom: &str,
        phenotype_ids: &[Arc<str>],
    ) -> Result<(), Box<dyn Error>> {
        let mut published = self.0.lock().unwrap();
        published.extend(phenotype_ids.iter().map(|id| format!("{chrom}/{id}")));
        Ok(())
    }

    fn on_run_complete(&self) -> Result<(), Box<dyn Error>> {
        Ok(())
    }
}

/// pop2's `(qt_a, chr1)` publication fails. Partitions publish phenotype by
/// phenotype, so the boundary stops after pop1's `qt_a`: unbatched, neither
/// `qt_a` nor the `qt_b` behind it is published on chr1; one phenotype per
/// slice, only `qt_a` is withheld. Observers never hear a phenotype that is
/// missing a sample set's partition.
#[test]
fn an_unpublished_partition_withholds_its_phenotype_from_observers() {
    let expected: [&[&str]; 2] = [
        &["chr2/qt_a", "chr2/qt_b"],
        &["chr1/qt_b", "chr2/qt_a", "chr2/qt_b"],
    ];
    for (width, expected) in ONE_PASS_AND_TWO_PASSES.into_iter().zip(expected) {
        let temp = tempfile::tempdir().unwrap();
        let mut runner = two_chromosome_runner(temp.path(), width).with_results_repository(
            Box::new(RecordingRepository {
                recording: Arc::new(Recording::default()),
                refuses: |key| key == "sample_set_id=pop2/phenotype_id=qt_a/chrom=chr1",
            }),
        );
        let observer = Arc::new(PublishedPhenotypes::default());
        runner.add_block_observer(observer.clone());
        runner
            .run()
            .expect("a partition publication error does not fail the run");
        let mut published = observer.0.lock().unwrap().clone();
        published.sort();
        assert_eq!(published, expected, "phenotype batch width {width:?}");
    }
}

#[test]
fn test_streaming_runner_creation() {
    // This test verifies the streaming runner can be created with minimal config
    let master_sample_ids = ["sample1".to_string(), "sample2".to_string()];
    let _config = VectorizedBatchConfig::default();

    // Mock repositories would be needed for full testing
    // This test just verifies the basic structure compiles
    assert_eq!(master_sample_ids.len(), 2);
}
