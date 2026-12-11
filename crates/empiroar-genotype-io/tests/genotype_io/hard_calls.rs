// Included into `parquet_utils_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

// ---------------------------------------------------------------- hard_calls

use empiroar_core::hard_call_rule::HardCallRule;
use empiroar_storage::StorageBackend;

fn hard_calls(json: &str) -> HardCallRule {
    serde_json::from_str(json).expect("hard_calls json")
}

fn dosage_ds() -> HardCallRule {
    hard_calls(r#"{"rule":"dosage","max_dosage_distance":0.1,"field":"DS"}"#)
}

fn file_gt() -> HardCallRule {
    hard_calls(r#"{"rule":"file","field":"GT"}"#)
}

const HARD_CALLS_ROOT: &str = "gs://bucket/hard-calls";

/// The two metadata merge paths, which must apply the same `hard_calls` rule.
#[derive(Debug, Clone, Copy)]
enum MergePath {
    Incremental,
    Cas,
}

impl MergePath {
    const BOTH: [Self; 2] = [Self::Incremental, Self::Cas];

    fn commit(
        self,
        storage: &InMemoryStorageBackend,
        part: u32,
        hard_calls: Option<HardCallRule>,
        mode: WriteMode,
    ) -> io::Result<()> {
        let mut contribution = cas_contribution(&["s1"], vec![cas_mapping("chr1", part, 1)]);
        contribution.coding =
            parquet_utils::DatasetCodingMetadata::TIER_C.with_hard_calls(hard_calls);
        match self {
            Self::Incremental => parquet_utils::write_metadata_file_incremental_with_storage(
                HARD_CALLS_ROOT,
                contribution.sample_ids,
                1,
                &contribution.description,
                contribution.new_file_mappings,
                mode,
                None,
                None,
                contribution.coding,
                storage,
            ),
            Self::Cas => parquet_utils::commit_metadata_incremental_cas(
                HARD_CALLS_ROOT,
                contribution,
                mode,
                storage,
            ),
        }
    }
}

fn committed_hard_calls(storage: &InMemoryStorageBackend) -> Option<HardCallRule> {
    parquet_utils::read_existing_metadata_with_storage(HARD_CALLS_ROOT, storage)
        .expect("read metadata")
        .expect("metadata exists")
        .hard_calls
}

#[test]
fn hard_calls_on_a_fresh_dataset_take_the_candidate() {
    for path in MergePath::BOTH {
        let storage = InMemoryStorageBackend::new();
        path.commit(
            &storage,
            0,
            Some(dosage_ds()),
            WriteMode::AppendSkipExisting,
        )
        .unwrap();
        assert_eq!(
            committed_hard_calls(&storage),
            Some(dosage_ds()),
            "{path:?}"
        );
    }
}

/// Equality is on the six-decimal canonical form, so an f32 that differs in
/// the seventh decimal is the same rule.
#[test]
fn hard_calls_matching_on_append_pass() {
    let same_at_six_decimals =
        hard_calls(r#"{"rule":"dosage","max_dosage_distance":0.1000001,"field":"DS"}"#);
    for path in MergePath::BOTH {
        let storage = InMemoryStorageBackend::new();
        path.commit(
            &storage,
            0,
            Some(dosage_ds()),
            WriteMode::AppendSkipExisting,
        )
        .unwrap();
        path.commit(
            &storage,
            1,
            Some(same_at_six_decimals),
            WriteMode::AppendSkipExisting,
        )
        .unwrap();
        assert_eq!(
            committed_hard_calls(&storage),
            Some(dosage_ds()),
            "{path:?}"
        );
    }
}

#[test]
fn hard_calls_differing_on_append_are_refused_naming_both() {
    for path in MergePath::BOTH {
        let storage = InMemoryStorageBackend::new();
        path.commit(
            &storage,
            0,
            Some(dosage_ds()),
            WriteMode::AppendSkipExisting,
        )
        .unwrap();
        let err = path
            .commit(&storage, 1, Some(file_gt()), WriteMode::AppendSkipExisting)
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "{path:?}");
        let message = err.to_string();
        assert!(message.contains("made by file (GT) onto"), "{message}");
        assert!(
            message.contains("made by dosage (DS, max dosage distance 0.1);"),
            "{message}"
        );
        assert!(
            message.contains("rule and its threshold must match"),
            "{message}"
        );
        assert_eq!(
            committed_hard_calls(&storage),
            Some(dosage_ds()),
            "{path:?}"
        );
    }
}

/// Append `rules` in order, one partition each: the final recorded rule, or the
/// index of the first append that was refused.
fn append_in_order(path: MergePath, rules: &[&str]) -> Result<Option<HardCallRule>, usize> {
    let storage = InMemoryStorageBackend::new();
    for (part, rule) in rules.iter().enumerate() {
        path.commit(
            &storage,
            part as u32,
            Some(hard_calls(rule)),
            WriteMode::AppendSkipExisting,
        )
        .map_err(|_| part)?;
    }
    Ok(committed_hard_calls(&storage))
}

const PLINK: &str = r#"{"rule":"file","field":"genotypes"}"#;
const PGEN: &str = r#"{"rule":"file","field":"hard-call track"}"#;
const FILE_MIXED: &str = r#"{"rule":"file","field":"mixed"}"#;
const DOSAGE_DS: &str = r#"{"rule":"dosage","max_dosage_distance":0.1,"field":"DS"}"#;

/// A PGEN chromosome appended onto a PLINK dataset, or a GP-derived dosage onto
/// a DS-derived one: the same rule from different fields records `mixed`, which
/// any later field of that rule keeps.
#[test]
fn hard_calls_differing_only_in_the_field_on_append_record_mixed() {
    let dosage_gp = r#"{"rule":"dosage","max_dosage_distance":0.1,"field":"GP"}"#;
    let dosage_mixed = r#"{"rule":"dosage","max_dosage_distance":0.1,"field":"mixed"}"#;
    for path in MergePath::BOTH {
        let file_mixed = Ok(Some(hard_calls(FILE_MIXED)));
        assert_eq!(
            append_in_order(path, &[PLINK, PGEN]),
            file_mixed,
            "{path:?}"
        );
        assert_eq!(append_in_order(path, &[PLINK, PGEN, PLINK]), file_mixed);
        assert_eq!(
            append_in_order(path, &[DOSAGE_DS, dosage_gp]),
            Ok(Some(hard_calls(dosage_mixed)))
        );
    }
}

#[test]
fn hard_calls_under_the_same_rule_with_a_different_threshold_are_refused() {
    let dosage_02 = r#"{"rule":"dosage","max_dosage_distance":0.2,"field":"DS"}"#;
    for path in MergePath::BOTH {
        assert_eq!(
            append_in_order(path, &[DOSAGE_DS, dosage_02]),
            Err(1),
            "{path:?}"
        );
    }
}

/// Recording `mixed` keeps the rule guard: the dosage append is refused
/// whether it arrives before or after the PGEN one.
#[test]
fn hard_calls_refuse_a_different_rule_in_any_append_order() {
    for path in MergePath::BOTH {
        assert_eq!(
            append_in_order(path, &[PLINK, PGEN, DOSAGE_DS]),
            Err(2),
            "{path:?}"
        );
        assert_eq!(
            append_in_order(path, &[PLINK, DOSAGE_DS, PGEN]),
            Err(1),
            "{path:?}"
        );
    }
}

/// A dataset written before the key existed has unknown provenance; stamping
/// this run's rule onto it would claim its earlier partitions too.
#[test]
fn hard_calls_on_a_dataset_without_the_key_stay_absent() {
    for path in MergePath::BOTH {
        let storage = InMemoryStorageBackend::new();
        path.commit(&storage, 0, None, WriteMode::AppendSkipExisting)
            .unwrap();
        path.commit(
            &storage,
            1,
            Some(dosage_ds()),
            WriteMode::AppendSkipExisting,
        )
        .unwrap();
        assert_eq!(committed_hard_calls(&storage), None, "{path:?}");
    }
}

/// The converse: partitions of unknown provenance make the whole dataset's
/// provenance unknown.
#[test]
fn hard_calls_appended_without_a_rule_leave_the_dataset_unrecorded() {
    for path in MergePath::BOTH {
        let storage = InMemoryStorageBackend::new();
        path.commit(
            &storage,
            0,
            Some(dosage_ds()),
            WriteMode::AppendSkipExisting,
        )
        .unwrap();
        path.commit(&storage, 1, None, WriteMode::AppendSkipExisting)
            .unwrap();
        assert_eq!(committed_hard_calls(&storage), None, "{path:?}");
    }
}

#[test]
fn hard_calls_under_overwrite_take_the_candidate() {
    for path in MergePath::BOTH {
        let storage = InMemoryStorageBackend::new();
        path.commit(&storage, 0, None, WriteMode::AppendSkipExisting)
            .unwrap();
        path.commit(&storage, 0, Some(file_gt()), WriteMode::Overwrite)
            .unwrap();
        assert_eq!(committed_hard_calls(&storage), Some(file_gt()), "{path:?}");
        path.commit(&storage, 0, Some(dosage_ds()), WriteMode::Overwrite)
            .unwrap();
        assert_eq!(
            committed_hard_calls(&storage),
            Some(dosage_ds()),
            "{path:?}"
        );
    }
}

#[test]
fn hard_calls_serialize_as_the_rule_threshold_and_field() {
    let storage = InMemoryStorageBackend::new();
    MergePath::Cas
        .commit(
            &storage,
            0,
            Some(dosage_ds()),
            WriteMode::AppendSkipExisting,
        )
        .unwrap();
    let bytes = storage
        .read_file(&storage.join_path(HARD_CALLS_ROOT, "metadata.json"))
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        json["hard_calls"],
        serde_json::json!({"rule": "dosage", "max_dosage_distance": 0.1, "field": "DS"})
    );
}

#[test]
fn hard_calls_absent_are_omitted_from_metadata_json() {
    let storage = InMemoryStorageBackend::new();
    MergePath::Cas
        .commit(&storage, 0, None, WriteMode::AppendSkipExisting)
        .unwrap();
    let bytes = storage
        .read_file(&storage.join_path(HARD_CALLS_ROOT, "metadata.json"))
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert!(json.get("hard_calls").is_none(), "{json}");
}

#[test]
fn metadata_json_without_hard_calls_reads_as_absent() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let root = temp_dir.path().to_str().unwrap();
    fs::write(
        temp_dir.path().join("metadata.json"),
        r#"{
            "total_sample_count": 1,
            "total_entity_count": 1,
            "sample_ids": ["s1"],
            "description": "legacy",
            "file_mappings": [],
            "roar_format_version": 3,
            "package_version": "0.0.0",
            "last_updated_utc": "2024-01-01T00:00:00Z",
            "reference_used": false
        }"#,
    )?;
    let metadata = parquet_utils::read_existing_metadata(root)?.expect("metadata");
    assert_eq!(metadata.hard_calls, None);
    Ok(())
}

/// An export calls nothing again, so it carries the source's coding, including
/// `hard_calls` and a gene-burden entity type.
#[test]
fn an_export_by_variant_ids_keeps_the_source_coding() {
    use empiroar_genotype_io::genetic_entity_repo::{GenotypeWriter, ParquetGenotypeRepository};

    let temp_dir = tempdir().unwrap();
    let source = temp_dir.path().join("source.roar");
    let exported = temp_dir.path().join("exported.roar");
    let coding = parquet_utils::DatasetCodingMetadata {
        genetic_entity_type: empiroar_core::genetic_entity_type::GeneticEntityType::GeneBurden,
        ..parquet_utils::DatasetCodingMetadata::TIER_C.with_hard_calls(Some(hard_calls(PLINK)))
    };
    let mut genotype = genetic_utils::ETXRoaringGenotype::new("chr1:100:A:G".to_string());
    genotype.hets.add(0);
    ParquetGenotypeRepository::build_dataset(&[genotype], vec!["s0".into(), "s1".into()])
        .output_path(source.to_str().unwrap())
        .coding(coding)
        .build()
        .expect("source dataset");

    ParquetGenotypeRepository::new(&source)
        .expect("open source")
        .export_by_variant_ids(
            &["chr1:100:A:G".to_string()],
            exported.to_str().unwrap(),
            "exported",
        )
        .expect("export");

    let metadata = parquet_utils::read_existing_metadata(exported.to_str().unwrap()).unwrap();
    assert_eq!(metadata.expect("metadata").coding(), coding);
}

#[test]
fn a_source_wrapped_in_arc_or_box_reports_the_inner_hard_calls() {
    use empiroar_genotype_io::parquet_utils::{GenotypeBatch, GenotypeBatchSource};

    struct RuledSource;

    impl GenotypeBatchSource for RuledSource {
        fn next_batch(&self, _: &str, _: usize, _: usize) -> io::Result<GenotypeBatch> {
            Ok(GenotypeBatch::default())
        }
        fn get_chromosomes(&self) -> Vec<String> {
            Vec::new()
        }
        fn get_variants_per_chrom(&self, _: &str) -> usize {
            0
        }
        fn get_sample_ids(&self) -> Vec<String> {
            Vec::new()
        }
        fn hard_calls(&self) -> Option<HardCallRule> {
            Some(file_gt())
        }
    }

    let shared: Arc<dyn GenotypeBatchSource + Send> = Arc::new(RuledSource);
    assert_eq!(shared.hard_calls(), Some(file_gt()));
    let boxed: Box<dyn GenotypeBatchSource> = Box::new(RuledSource);
    assert_eq!(boxed.hard_calls(), Some(file_gt()));
}
