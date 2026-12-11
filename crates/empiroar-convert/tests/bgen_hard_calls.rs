//! `--from bgen` hard calls through the library entry: the bytes each rule
//! writes, the provenance it records, and what is refused.
//!
//! The goldens are digests of every part file an ingest of the imputed cohort
//! writes. They were captured on the decode path that predates `--hard-calls`
//! (its probability floor at 0.9 and at 0.7, and its dosage band `[0.5, 1.5]`),
//! so each rule that replaced one writes the same bytes.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use croaring::Bitmap;
use empiroar_bgen::write::{BgenWriteOptions, BgenWriter};
use empiroar_convert::run::{ConvertConfig, ConvertInputFormat, ConvertOutputFormat};
use empiroar_convert::{run_convert, BgenIngestSettings};
use empiroar_core::hard_call_rule::HardCallChoice;
use empiroar_genotype_io::genotype_parquet_write::GenotypeColumnCompression;
use empiroar_genotype_io::parquet_utils::{GenotypeBatchSource, RoarGenotypeSource};
use empiroar_genotype_io::sidecar::{fnv1a64, SidecarPolicy};
use empiroar_storage::{LocalStorageBackend, StorageBackend, WriteMode};
use serde_json::json;
use tempfile::TempDir;

/// 2,000 samples by 100 biallelic variants of 8-bit soft probabilities.
const IMPUTED_BGEN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../empiroar/tests/fixtures/imputed_hard_call_oracle/cohort.bgen"
);

const PROBABILITY: HardCallChoice = HardCallChoice::Probability {
    min_probability: 0.9,
};

fn config(input: &str, output: &Path, working: &Path) -> ConvertConfig {
    ConvertConfig {
        input_path: None,
        concat_samples: Vec::new(),
        concat_outer: false,
        bed_path: None,
        bim_path: None,
        fam_path: None,
        bed_glob: None,
        from: ConvertInputFormat::Bgen,
        to: ConvertOutputFormat::Roar,
        output_path: output.to_string_lossy().into_owned(),
        chromosomes: None,
        num_threads: 2,
        rows_per_batch: 16,
        batches_per_file: 2,
        genotype_compression: GenotypeColumnCompression::default(),
        description: empiroar_convert::vcf_ingest::PLINK_DEFAULT_DESCRIPTION.to_string(),
        write_mode: WriteMode::ErrorIfExists,
        backup_metadata: false,
        variant_list_file: None,
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file: None,
        exclude_sample_set_file: None,
        working_dir: working.to_string_lossy().into_owned(),
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
        layout_optimization: empiroar_convert::optimize_layout::LayoutOptimization::Disabled,
        reference_path: None,
        reference_unaligned_variants: Default::default(),
        bim_ref_allele: Default::default(),
        ref_from_id: false,
        embed_variant_qc: false,
        embed_variant_qc_hwe: false,
        hard_calls: Some(PROBABILITY),
        vcf: Default::default(),
        bgen: BgenIngestSettings {
            input: Some(input.to_string()),
            sidecar: SidecarPolicy::Off,
            ..Default::default()
        },
        bgen_export: Default::default(),
        pgen: Default::default(),
        trees: Default::default(),
    }
}

/// What one ingest wrote: a digest over every part file, keyed by its path
/// relative to the dataset, and the recorded `hard_calls`.
struct Written {
    digest: String,
    hard_calls: serde_json::Value,
}

fn part_files(dir: &Path, root: &Path, parts: &mut BTreeMap<String, Vec<u8>>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            part_files(&path, root, parts);
        } else if path.extension().is_some_and(|ext| ext == "parquet") {
            let relative = path.strip_prefix(root).unwrap().to_string_lossy();
            parts.insert(relative.into_owned(), std::fs::read(&path).unwrap());
        }
    }
}

fn written(output: &Path) -> Written {
    let mut parts = BTreeMap::new();
    part_files(output, output, &mut parts);
    let mut bytes = Vec::new();
    for (path, content) in &parts {
        bytes.extend_from_slice(path.as_bytes());
        bytes.extend_from_slice(&(content.len() as u64).to_le_bytes());
        bytes.extend_from_slice(content);
    }
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(output.join("metadata.json")).unwrap()).unwrap();
    Written {
        digest: format!("{:016x}/{}", fnv1a64(&bytes), parts.len()),
        hard_calls: metadata["hard_calls"].clone(),
    }
}

fn ingest(root: &Path, name: &str, edit: impl FnOnce(&mut ConvertConfig)) -> Written {
    let output = root.join(name);
    let mut config = config(IMPUTED_BGEN, &output, &root.join(format!("{name}.work")));
    edit(&mut config);
    run_convert(config).unwrap_or_else(|err| panic!("{name}: {err}"));
    written(&output)
}

/// FNV-1a/64 over every part file's relative path, length and bytes, then the
/// number of part files.
const PROBABILITY_0_9: &str = "25b7183801fafd96/4";
const PROBABILITY_0_7: &str = "9de9b7538b89b69c/4";
const DOSAGE_0_5: &str = "c535f4b964b28cc1/4";

#[test]
fn each_rule_writes_its_golden_part_files() {
    let dir = TempDir::new().unwrap();
    let cases = [
        (
            "probability 0.9",
            PROBABILITY,
            PROBABILITY_0_9,
            json!({"rule": "probability", "min_probability": 0.9, "field": "probabilities"}),
        ),
        (
            "probability 0.7",
            HardCallChoice::Probability {
                min_probability: 0.7,
            },
            PROBABILITY_0_7,
            json!({"rule": "probability", "min_probability": 0.7, "field": "probabilities"}),
        ),
        (
            "dosage 0.5",
            HardCallChoice::Dosage {
                max_dosage_distance: 0.5,
            },
            DOSAGE_0_5,
            json!({"rule": "dosage", "max_dosage_distance": 0.5, "field": "probabilities"}),
        ),
    ];
    for (name, choice, digest, hard_calls) in cases {
        let written = ingest(dir.path(), name, |config| config.hard_calls = Some(choice));
        assert_eq!(written.digest, digest, "{name}");
        assert_eq!(written.hard_calls, hard_calls, "{name}");
    }
}

/// Any distance is a rule now, not only the one the old band reproduced, and it
/// is applied rather than ignored.
#[test]
fn dosage_at_any_distance_is_applied_and_recorded() {
    let dir = TempDir::new().unwrap();
    let written = ingest(dir.path(), "dosage 0.1", |config| {
        config.hard_calls = Some(HardCallChoice::Dosage {
            max_dosage_distance: 0.1,
        })
    });
    assert_eq!(
        written.hard_calls,
        json!({"rule": "dosage", "max_dosage_distance": 0.1, "field": "probabilities"})
    );
    assert_ne!(written.digest, DOSAGE_0_5);
    assert_ne!(written.digest, PROBABILITY_0_9);

    let report: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.path().join("dosage 0.1/bgen_ingest_report.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(report["hard_calls"], written.hard_calls);
    for removed in [
        "call_rule",
        "min_probability",
        "dosage_lower",
        "dosage_upper",
    ] {
        assert!(report.get(removed).is_none(), "{removed} is still reported");
    }
    assert!(
        report["calls_missing"].as_u64().unwrap() > report["source_missing"].as_u64().unwrap(),
        "dosages between the windows are missing"
    );
}

/// Refuse `edit` on both the single-cohort and the concat path, and show that
/// nothing was written: the inputs do not exist, so the refusal came first.
fn refusals(edit: impl Fn(&mut ConvertConfig)) -> Vec<String> {
    let dir = TempDir::new().unwrap();
    [Vec::new(), vec!["/missing/b.bgen".to_owned()]]
        .into_iter()
        .map(|concat_samples| {
            let output = dir.path().join("out.roar");
            let mut config = config("/missing/a.bgen", &output, &dir.path().join("work"));
            config.concat_samples = concat_samples;
            edit(&mut config);
            let message = run_convert(config).expect_err("refused").to_string();
            assert!(!output.exists(), "{message}");
            message
        })
        .collect()
}

/// Every BGEN stores probabilities, so there is nothing to default to.
#[test]
fn no_hard_calls_is_refused_with_the_rules_a_bgen_can_supply() {
    for message in refusals(|config| config.hard_calls = None) {
        assert!(
            message.starts_with(
                "--from bgen stores genotype probabilities, not hard calls. Choose how hard \
                 calls are made:"
            ),
            "{message}"
        );
        assert!(message.contains("--hard-calls probability"), "{message}");
        assert!(message.contains("--hard-calls dosage"), "{message}");
        assert!(!message.contains("--hard-calls file"), "{message}");
    }
}

#[test]
fn file_is_refused_because_a_bgen_stores_no_hard_calls() {
    for message in refusals(|config| config.hard_calls = Some(HardCallChoice::File)) {
        assert!(
            message.starts_with(
                "--hard-calls file cannot be used with --from bgen: a BGEN file stores genotype \
                 probabilities, not hard calls. Choose one of:"
            ),
            "{message}"
        );
    }
}

/// Write a two-variant BGEN of three samples whose ids start with `prefix`.
fn write_sample_set(path: &Path, prefix: &str) {
    let samples: Vec<String> = (0..3).map(|i| format!("{prefix}{i}")).collect();
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let mut writer = BgenWriter::create(
        &path.to_string_lossy(),
        &samples,
        BgenWriteOptions {
            compression: empiroar_bgen::Compression::Zlib,
            bits: 8,
        },
        storage,
    )
    .unwrap();
    for position in [100, 200] {
        writer
            .write_variant(
                "chr1",
                position,
                &format!("chr1:{position}:A:G"),
                "A",
                "G",
                &Bitmap::of(&[1]),
                &Bitmap::of(&[2]),
                &Bitmap::new(),
            )
            .unwrap();
    }
    writer.finish().unwrap();
}

/// Each concatenated cohort is decoded by, and records, the one rule the run
/// resolved, so the merged dataset states it as a single-cohort ingest does.
#[test]
fn a_concat_records_the_rule_its_cohorts_were_decoded_by() {
    let dir = TempDir::new().unwrap();
    let (a, b) = (dir.path().join("a.bgen"), dir.path().join("b.bgen"));
    write_sample_set(&a, "A");
    write_sample_set(&b, "B");
    for (name, choice, expected) in [
        (
            "probability",
            HardCallChoice::Probability {
                min_probability: 0.8,
            },
            json!({"rule": "probability", "min_probability": 0.8, "field": "probabilities"}),
        ),
        (
            "dosage",
            HardCallChoice::Dosage {
                max_dosage_distance: 0.1,
            },
            json!({"rule": "dosage", "max_dosage_distance": 0.1, "field": "probabilities"}),
        ),
    ] {
        let output = dir.path().join(format!("{name}.roar"));
        let mut config = config(&a.to_string_lossy(), &output, &dir.path().join("work"));
        config.concat_samples = vec![b.to_string_lossy().into_owned()];
        config.hard_calls = Some(choice);
        run_convert(config).unwrap_or_else(|err| panic!("{name}: {err}"));
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(output.join("metadata.json")).unwrap()).unwrap();
        assert_eq!(metadata["hard_calls"], expected, "{name}");
    }
}

/// A dataset made from a BGEN states its rule as a source too, through every
/// decorator a `--from roar` run can stack on it.
#[test]
fn a_roar_source_and_its_decorators_state_the_rule_the_dataset_records() {
    use empiroar_convert::convert::{
        ConversionReportAccumulator, MinorEncodingSource, PlinkAlleleAligner,
        ReferenceAligningSource, ReferenceUnalignedVariants,
    };
    use empiroar_convert::optimize_layout::{ReorderingGenotypeSource, SamplePermutation};
    use empiroar_identity::sample_utils::SampleIndex;

    let dir = TempDir::new().unwrap();
    let a = dir.path().join("a.bgen");
    write_sample_set(&a, "A");
    let output = dir.path().join("a.roar");
    let mut config = config(&a.to_string_lossy(), &output, &dir.path().join("work"));
    config.hard_calls = Some(HardCallChoice::Dosage {
        max_dosage_distance: 0.2,
    });
    run_convert(config).unwrap();

    let source = Arc::new(RoarGenotypeSource::new(&output.to_string_lossy(), 16).unwrap());
    let recorded = source.repository().metadata.hard_calls;
    assert_eq!(
        written(&output).hard_calls,
        json!({"rule": "dosage", "max_dosage_distance": 0.2, "field": "probabilities"})
    );
    assert!(recorded.is_some());
    assert_eq!(source.hard_calls(), recorded);

    let ids = source.get_sample_ids();
    let permutation =
        SamplePermutation::from_groups(vec![ids.clone()], &SampleIndex::from_owned(ids)).unwrap();
    let stacked = ReorderingGenotypeSource::wrap(
        ReferenceAligningSource::wrap(
            MinorEncodingSource::wrap(Arc::clone(&source), 3, false),
            Arc::new(PlinkAlleleAligner::default()),
            None,
            Arc::new(ConversionReportAccumulator::new()),
            ReferenceUnalignedVariants::Drop,
        ),
        permutation,
    );
    assert_eq!(stacked.hard_calls(), recorded);
}
