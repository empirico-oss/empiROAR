//! End-to-end tests for the variant-QC CLI-free entry point
//! [`execute_variant_qc_analysis`], plus the invalid-sample-set-config error
//! branch. Drives repo open -> sample-set construction (all_samples, indices,
//! file) -> QC -> parquet export against a real local dataset, and reads the
//! exported result back to pin exact metrics.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_genotype_io::genotype_parquet_write::GenotypeShardWriteOptions;
use empiroar_genotype_io::parquet_utils::{
    write_all_partitions, DatasetCodingMetadata, GenotypeBatch, GenotypeBatchSource,
    OrientedVariantRow, ParquetSerializingSource, VariantMetadata,
};
use empiroar_runtime::run_metadata::{read_run_metadata, RunAnnotations, RunId};
use empiroar_storage::LocalStorageBackend;
use empiroar_variant_ops::run::{execute_variant_qc_analysis, SampleSetConfig, VariantQcConfig};
use empiroar_variant_ops::variant_qc::run_variant_qc;
use empiroar_variant_ops::VARIANT_QC_RUN;

use polars::prelude::*;

fn make_genotype(
    variant_id: &str,
    hets: &[u32],
    alts: &[u32],
    missing: &[u32],
) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(variant_id.to_string());
    for &i in hets {
        g.hets.add(i);
    }
    for &i in alts {
        g.encoded_homs.add(i);
    }
    for &i in missing {
        g.missings.add(i);
    }
    g
}

/// Build a small local `.roar` dataset with 6 samples and 2 variants.
fn build_dataset() -> (tempfile::TempDir, String) {
    let tmp = tempfile::tempdir().unwrap();
    let roar = tmp.path().join("dataset.roar");
    let sample_ids: Vec<String> = (0..6).map(|i| format!("S{i}")).collect();
    let genotypes = vec![
        // chr1:100 -> S0,S1 het; S2 alt-hom; S3 missing; S4,S5 hom-ref.
        make_genotype("chr1:100:A:G", &[0, 1], &[2], &[3]),
        // chr1:200 -> S0 alt-hom; rest hom-ref.
        make_genotype("chr1:200:C:T", &[], &[0], &[]),
    ];
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar.to_str().unwrap())
        .description("run entry test")
        .rows_per_batch(10)
        .batches_per_file(1)
        .build()
        .unwrap();
    (tmp, roar.to_str().unwrap().to_string())
}

/// Two chromosomes, so an append can keep one and add the other.
fn build_two_chrom_dataset() -> (tempfile::TempDir, String) {
    let tmp = tempfile::tempdir().unwrap();
    let roar = tmp.path().join("dataset.roar");
    let sample_ids: Vec<String> = (0..4).map(|i| format!("S{i}")).collect();
    let genotypes = vec![
        make_genotype("chr1:100:A:G", &[0], &[], &[]),
        make_genotype("chr2:100:C:T", &[], &[1], &[]),
    ];
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar.to_str().unwrap())
        .description("two chrom run entry")
        .rows_per_batch(1)
        .batches_per_file(1)
        .build()
        .unwrap();
    (tmp, roar.to_str().unwrap().to_string())
}

fn sidecar_summary(out: &str, run_id: &str) -> serde_json::Value {
    read_run_metadata(&LocalStorageBackend::new(), out, VARIANT_QC_RUN, run_id)
        .unwrap_or_else(|err| panic!("sidecar {run_id} should exist: {err}"))["analysis_specific"]
        ["summary"]
        .clone()
}

fn read_results(dir: &str) -> DataFrame {
    let pattern = format!(
        "{}/sample_set_id=*/chrom=*/*.parquet",
        dir.trim_end_matches('/')
    );
    LazyFrame::scan_parquet(
        polars::polars_utils::pl_path::PlRefPath::new(pattern.clone()),
        ScanArgsParquet::default(),
    )
    .unwrap()
    .collect()
    .unwrap()
}

#[test]
fn execute_variant_qc_analysis_all_samples_writes_expected_metrics() {
    let (tmp, roar) = build_dataset();
    let out = tmp.path().join("out_all");
    let config = VariantQcConfig {
        genetic_data_path: roar,
        output_path: out.to_str().unwrap().to_string(),
        num_threads: 1,
        hwe_enabled: false,
        batch_size: 100,
        sample_sets: vec![SampleSetConfig {
            name: "all".to_string(),
            sample_file: None,
            sample_indices: None,
            all_samples: true,
        }],
        include_sample_ids: false,
        include_missing_sample_ids: false,
        include_ref_sample_ids: false,
        variant_list_file: None,
        regions: Vec::new(),
        chromosomes: Vec::new(),
        write_mode: empiroar_storage::WriteMode::ErrorIfExists,
        annotations: RunAnnotations {
            run_id: Some(RunId::parse("qc-entry").unwrap()),
            description: Some("panel screen".to_string()),
            ..RunAnnotations::default()
        },
    };

    execute_variant_qc_analysis(config).expect("analysis should succeed");

    let sidecar = out.join("metadata").join("variant_qc_run__qc-entry.jsonl");
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&sidecar).expect("sidecar exists")).unwrap();
    assert_eq!(doc["analysis_type"], "variant-qc");
    assert_eq!(doc["status"], "ok");
    assert_eq!(doc["metadata_schema_version"], 3);
    assert!(
        doc.get("parameter_resolution")
            .and_then(|value| value.as_array())
            .is_some_and(|entries| !entries.is_empty()),
        "completed sidecar must carry parameter_resolution"
    );
    assert_eq!(doc["description"], "panel screen");
    assert_eq!(doc["analysis_specific"]["summary"]["n_metric_rows"], 2);
    assert_eq!(doc["analysis_specific"]["summary"]["rows_written"], 2);
    assert_eq!(doc["analysis_specific"]["summary"]["skipped_partitions"], 0);
    assert!(
        !out.join("metadata")
            .join("gwas_run__qc-entry.jsonl")
            .exists(),
        "variant-qc must not write a GWAS sidecar"
    );

    let df = read_results(out.to_str().unwrap());
    // 2 variants x 1 sample set.
    assert_eq!(df.height(), 2);

    // chr1:100:A:G on all 6 samples: n_het=2, n_hom_alt=1, n_missing=1,
    // ac=2+2=4, n_not_missing=5, aaf=4/10=0.4, maf=0.4.
    let mask = df
        .column("genetic_entity_id")
        .unwrap()
        .str()
        .unwrap()
        .equal("chr1:100:A:G");
    let row = df.filter(&mask).unwrap();
    let n_het = row.column("n_het").unwrap().u32().unwrap().get(0).unwrap();
    let n_missing = row
        .column("n_missing")
        .unwrap()
        .u32()
        .unwrap()
        .get(0)
        .unwrap();
    let ac = row.column("ac").unwrap().u32().unwrap().get(0).unwrap();
    let maf = row.column("maf").unwrap().f64().unwrap().get(0).unwrap();
    assert_eq!(n_het, 2);
    assert_eq!(n_missing, 1);
    assert_eq!(ac, 4);
    assert!((maf - 0.4).abs() < 1e-12);
}

#[test]
fn execute_variant_qc_analysis_from_indices_subsets_samples() {
    let (tmp, roar) = build_dataset();
    let out = tmp.path().join("out_idx");
    let config = VariantQcConfig {
        genetic_data_path: roar,
        output_path: out.to_str().unwrap().to_string(),
        num_threads: 1,
        hwe_enabled: true,
        batch_size: 100,
        sample_sets: vec![SampleSetConfig {
            name: "subset".to_string(),
            sample_file: None,
            // Only samples 0,1,2 -> for chr1:100 that is 2 het + 1 alt-hom, 0 missing.
            sample_indices: Some(vec![0, 1, 2]),
            all_samples: false,
        }],
        include_sample_ids: true,
        include_missing_sample_ids: true,
        include_ref_sample_ids: true,
        variant_list_file: None,
        regions: Vec::new(),
        chromosomes: Vec::new(),
        write_mode: empiroar_storage::WriteMode::ErrorIfExists,
        annotations: RunAnnotations::default(),
    };

    execute_variant_qc_analysis(config).expect("analysis should succeed");

    let df = read_results(out.to_str().unwrap());
    let mask = df
        .column("genetic_entity_id")
        .unwrap()
        .str()
        .unwrap()
        .equal("chr1:100:A:G");
    let row = df.filter(&mask).unwrap();
    // ac = n_het(2) + 2*n_hom_alt(1) = 4; n_not_missing = 3; aaf = 4/6 = 0.667; maf = 0.333.
    let ac = row.column("ac").unwrap().u32().unwrap().get(0).unwrap();
    let maf = row.column("maf").unwrap().f64().unwrap().get(0).unwrap();
    assert_eq!(ac, 4);
    assert!((maf - (1.0 - 4.0 / 6.0)).abs() < 1e-9);
    // HWE enabled -> hwe_pvalue column populated (non-null).
    let hwe = row.column("hwe_pvalue").unwrap().f64().unwrap().get(0);
    assert!(hwe.is_some());
}

#[test]
fn execute_variant_qc_analysis_from_sample_file_reads_ids() {
    let (tmp, roar) = build_dataset();
    let sample_file = tmp.path().join("samples.txt");
    std::fs::write(&sample_file, "# comment\nS0\nS1\n\n").unwrap();
    let out = tmp.path().join("out_file");
    let config = VariantQcConfig {
        genetic_data_path: roar,
        output_path: out.to_str().unwrap().to_string(),
        num_threads: 1,
        hwe_enabled: false,
        batch_size: 100,
        sample_sets: vec![SampleSetConfig {
            name: "from_file".to_string(),
            sample_file: Some(sample_file.to_str().unwrap().to_string()),
            sample_indices: None,
            all_samples: false,
        }],
        include_sample_ids: false,
        include_missing_sample_ids: false,
        include_ref_sample_ids: false,
        variant_list_file: None,
        regions: Vec::new(),
        chromosomes: Vec::new(),
        write_mode: empiroar_storage::WriteMode::ErrorIfExists,
        annotations: RunAnnotations::default(),
    };

    // Drive the public `run_variant_qc` facade (delegates to
    // `execute_variant_qc_analysis`) so the thin wrapper is covered too.
    run_variant_qc(config).expect("analysis should succeed");
    let df = read_results(out.to_str().unwrap());
    // chr1:100 on {S0,S1}: both het -> n_het=2, ac=2, n_not_missing=2, aaf=0.5, maf=0.5.
    let mask = df
        .column("genetic_entity_id")
        .unwrap()
        .str()
        .unwrap()
        .equal("chr1:100:A:G");
    let row = df.filter(&mask).unwrap();
    let n_het = row.column("n_het").unwrap().u32().unwrap().get(0).unwrap();
    assert_eq!(n_het, 2);
}

#[test]
fn append_skip_existing_keeps_a_written_chromosome_and_adds_the_other() {
    let (tmp, roar) = build_two_chrom_dataset();
    let out = tmp.path().join("out_append");
    let out_str = out.to_str().unwrap().to_string();

    let mut first = VariantQcConfig {
        genetic_data_path: roar.clone(),
        output_path: out_str.clone(),
        num_threads: 1,
        hwe_enabled: false,
        batch_size: 100,
        sample_sets: vec![SampleSetConfig {
            name: "all".to_string(),
            sample_file: None,
            sample_indices: None,
            all_samples: true,
        }],
        include_sample_ids: false,
        include_missing_sample_ids: false,
        include_ref_sample_ids: false,
        variant_list_file: Some(tmp.path().join("chr1.txt").to_str().unwrap().to_string()),
        regions: Vec::new(),
        chromosomes: Vec::new(),
        write_mode: empiroar_storage::WriteMode::ErrorIfExists,
        annotations: RunAnnotations {
            run_id: Some(RunId::parse("qc-chr1").unwrap()),
            ..RunAnnotations::default()
        },
    };
    std::fs::write(tmp.path().join("chr1.txt"), "chr1:100:A:G\n").unwrap();
    execute_variant_qc_analysis(first.clone()).expect("chr1 run");

    let chr1 = out
        .join("sample_set_id=all")
        .join("chrom=chr1")
        .join("part-0.parquet");
    let chr1_bytes = std::fs::read(&chr1).expect("chr1 partition written");
    assert!(!out.join("sample_set_id=all").join("chrom=chr2").exists());

    first.variant_list_file = None;
    first.write_mode = empiroar_storage::WriteMode::AppendSkipExisting;
    first.annotations.run_id = Some(RunId::parse("qc-rest").unwrap());
    execute_variant_qc_analysis(first).expect("append run");

    assert_eq!(
        std::fs::read(&chr1).unwrap(),
        chr1_bytes,
        "chr1 must be untouched"
    );
    assert!(out
        .join("sample_set_id=all")
        .join("chrom=chr2")
        .join("part-0.parquet")
        .is_file());
    let df = read_results(&out_str);
    assert_eq!(df.height(), 2);
}

/// One RSID on chr1. The id is not recoverable from `parse_variant_id`, so
/// the writer has to be told the partition explicitly.
struct RsidChromSource {
    sample_ids: Vec<String>,
}

impl GenotypeBatchSource for RsidChromSource {
    fn next_batch(
        &self,
        chrom: &str,
        start: usize,
        count: usize,
    ) -> std::io::Result<empiroar_genotype_io::parquet_utils::GenotypeBatch> {
        if chrom != "chr1" || start > 0 || count == 0 {
            return Ok(GenotypeBatch::default());
        }
        let genotype = make_genotype("rs1", &[0], &[], &[]);
        Ok(GenotypeBatch::new(vec![OrientedVariantRow::new(
            VariantMetadata {
                chrom: "chr1".to_string(),
                pos: 100,
                id: "rs1".to_string(),
                ref_allele: "A".to_string(),
                alt_allele: "G".to_string(),
                info: empiroar_genotype_io::parquet_utils::RoarVariantInfo::empty(),
            },
            VariantOrientation::PROVISIONAL_PLINK,
            genotype,
        )]))
    }

    fn get_chromosomes(&self) -> Vec<String> {
        vec!["chr1".to_string()]
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        usize::from(chrom == "chr1")
    }

    fn get_sample_ids(&self) -> Vec<String> {
        self.sample_ids.clone()
    }
}

fn build_rsid_on_chr1_dataset() -> (tempfile::TempDir, String) {
    let tmp = tempfile::tempdir().unwrap();
    let roar = tmp.path().join("dataset.roar");
    let sample_ids: Vec<String> = (0..4).map(|i| format!("S{i}")).collect();
    let source = ParquetSerializingSource::new(RsidChromSource {
        sample_ids: sample_ids.clone(),
    });
    write_all_partitions(
        roar.to_str().unwrap(),
        empiroar_genotype_io::parquet_utils::make_genotypes_schema(),
        &source,
        &GenotypeShardWriteOptions {
            rows_per_batch: 1,
            batches_per_file: 1,
            ..GenotypeShardWriteOptions::default()
        },
        1,
        "rsid on chr1",
        DatasetCodingMetadata::TIER_C,
    )
    .unwrap();
    (tmp, roar.to_str().unwrap().to_string())
}

fn qc_config(
    roar: String,
    out: String,
    variant_list_file: Option<String>,
    chromosomes: Vec<String>,
    run_id: &str,
) -> VariantQcConfig {
    VariantQcConfig {
        genetic_data_path: roar,
        output_path: out,
        num_threads: 1,
        hwe_enabled: false,
        batch_size: 100,
        sample_sets: vec![SampleSetConfig {
            name: "all".to_string(),
            sample_file: None,
            sample_indices: None,
            all_samples: true,
        }],
        include_sample_ids: false,
        include_missing_sample_ids: false,
        include_ref_sample_ids: false,
        variant_list_file,
        regions: Vec::new(),
        chromosomes,
        write_mode: empiroar_storage::WriteMode::ErrorIfExists,
        annotations: RunAnnotations {
            run_id: Some(RunId::parse(run_id).unwrap()),
            ..RunAnnotations::default()
        },
    }
}

#[test]
fn chromosomes_flag_reads_one_partition_and_a_second_run_appends_the_other() {
    let (tmp, roar) = build_two_chrom_dataset();
    let out = tmp.path().join("out_chroms");
    let out_str = out.to_str().unwrap().to_string();
    let sample_sets = vec![SampleSetConfig {
        name: "all".to_string(),
        sample_file: None,
        sample_indices: None,
        all_samples: true,
    }];

    let chr21 = VariantQcConfig {
        genetic_data_path: roar.clone(),
        output_path: out_str.clone(),
        num_threads: 1,
        hwe_enabled: false,
        batch_size: 100,
        sample_sets: sample_sets.clone(),
        include_sample_ids: false,
        include_missing_sample_ids: false,
        include_ref_sample_ids: false,
        variant_list_file: None,
        regions: Vec::new(),
        chromosomes: vec!["chr1".to_string()],
        write_mode: empiroar_storage::WriteMode::AppendSkipExisting,
        annotations: RunAnnotations {
            run_id: Some(RunId::parse("qc-chr1").unwrap()),
            ..RunAnnotations::default()
        },
    };
    execute_variant_qc_analysis(chr21).expect("chr1 chromosome run");
    let df = read_results(&out_str);
    assert_eq!(df.height(), 1);
    assert_eq!(
        df.column("genetic_entity_id")
            .unwrap()
            .str()
            .unwrap()
            .get(0),
        Some("chr1:100:A:G")
    );
    assert!(out
        .join("sample_set_id=all")
        .join("chrom=chr1")
        .join(".claim")
        .is_file());

    let chr22 = VariantQcConfig {
        genetic_data_path: roar,
        output_path: out_str.clone(),
        num_threads: 1,
        hwe_enabled: false,
        batch_size: 100,
        sample_sets,
        include_sample_ids: false,
        include_missing_sample_ids: false,
        include_ref_sample_ids: false,
        variant_list_file: None,
        regions: Vec::new(),
        chromosomes: vec!["chr2".to_string()],
        write_mode: empiroar_storage::WriteMode::AppendSkipExisting,
        annotations: RunAnnotations {
            run_id: Some(RunId::parse("qc-chr2").unwrap()),
            ..RunAnnotations::default()
        },
    };
    execute_variant_qc_analysis(chr22).expect("chr2 chromosome run");
    let df = read_results(&out_str);
    assert_eq!(df.height(), 2);
    let summary = sidecar_summary(&out_str, "qc-chr2");
    assert_eq!(summary["n_metric_rows"], 1);
    assert_eq!(summary["rows_written"], 1);
    assert_eq!(summary["skipped_partitions"], 0);
}

/// A new run id that recomputes an already-written chromosome and writes
/// another must record the skip separately from rows that landed.
/// `n_metric_rows` stays the computed count.
#[test]
fn append_skip_existing_rerun_records_skipped_and_written_partitions() {
    let (tmp, roar) = build_two_chrom_dataset();
    let out = tmp.path().join("out_skip_one");
    let out_str = out.to_str().unwrap().to_string();

    let mut first = qc_config(
        roar.clone(),
        out_str.clone(),
        None,
        vec!["chr1".to_string()],
        "qc-chr1",
    );
    first.write_mode = empiroar_storage::WriteMode::AppendSkipExisting;
    execute_variant_qc_analysis(first).expect("chr1 written");

    let mut rerun = qc_config(
        roar,
        out_str.clone(),
        None,
        vec!["chr1".to_string(), "chr2".to_string()],
        "qc-rerun",
    );
    rerun.write_mode = empiroar_storage::WriteMode::AppendSkipExisting;
    execute_variant_qc_analysis(rerun).expect("chr1 skipped, chr2 written");

    let summary = sidecar_summary(&out_str, "qc-rerun");
    assert_eq!(summary["n_metric_rows"], 2);
    assert_eq!(summary["rows_written"], 1);
    assert_eq!(summary["skipped_partitions"], 1);
    assert_eq!(read_results(&out_str).height(), 2);
}

/// Recomputing only the chromosome that already exists writes nothing. The
/// sidecar must not report those computed rows as written.
#[test]
fn append_skip_existing_same_chromosome_new_run_id_writes_nothing() {
    let (tmp, roar) = build_two_chrom_dataset();
    let out = tmp.path().join("out_skip_same");
    let out_str = out.to_str().unwrap().to_string();

    let mut first = qc_config(
        roar.clone(),
        out_str.clone(),
        None,
        vec!["chr1".to_string()],
        "qc-chr1",
    );
    first.write_mode = empiroar_storage::WriteMode::AppendSkipExisting;
    execute_variant_qc_analysis(first).expect("chr1 written");
    let chr1 = out
        .join("sample_set_id=all")
        .join("chrom=chr1")
        .join("part-0.parquet");
    let chr1_bytes = std::fs::read(&chr1).expect("chr1 partition written");

    let mut rerun = qc_config(
        roar,
        out_str.clone(),
        None,
        vec!["chr1".to_string()],
        "qc-rerun",
    );
    rerun.write_mode = empiroar_storage::WriteMode::AppendSkipExisting;
    execute_variant_qc_analysis(rerun).expect("same chromosome skipped");

    let summary = sidecar_summary(&out_str, "qc-rerun");
    assert_eq!(summary["n_metric_rows"], 1);
    assert_eq!(summary["rows_written"], 0);
    assert_eq!(summary["skipped_partitions"], 1);
    assert_eq!(std::fs::read(&chr1).unwrap(), chr1_bytes);
}

#[test]
fn append_skip_existing_without_chromosomes_claims_every_dataset_chromosome() {
    let (tmp, roar) = build_two_chrom_dataset();
    let out = tmp.path().join("out_claim_all");
    let config = VariantQcConfig {
        genetic_data_path: roar,
        output_path: out.to_str().unwrap().to_string(),
        num_threads: 1,
        hwe_enabled: false,
        batch_size: 100,
        sample_sets: vec![SampleSetConfig {
            name: "all".to_string(),
            sample_file: None,
            sample_indices: None,
            all_samples: true,
        }],
        include_sample_ids: false,
        include_missing_sample_ids: false,
        include_ref_sample_ids: false,
        variant_list_file: None,
        regions: Vec::new(),
        chromosomes: Vec::new(),
        write_mode: empiroar_storage::WriteMode::AppendSkipExisting,
        annotations: RunAnnotations {
            run_id: Some(RunId::parse("qc-claim-all").unwrap()),
            ..RunAnnotations::default()
        },
    };

    execute_variant_qc_analysis(config).expect("unfiltered append-skip-existing run");

    for chrom in ["chr1", "chr2"] {
        let claim = out
            .join("sample_set_id=all")
            .join(format!("chrom={chrom}"))
            .join(".claim");
        assert!(
            claim.is_file(),
            "expected a claim marker at {}",
            claim.display()
        );
    }
}

#[test]
fn rsid_variant_list_with_chromosomes_reads_the_named_partition() {
    let (tmp, roar) = build_rsid_on_chr1_dataset();
    let list = tmp.path().join("rs1.txt");
    std::fs::write(&list, "rs1\n").unwrap();
    let out = tmp.path().join("out_rs1");
    execute_variant_qc_analysis(qc_config(
        roar,
        out.to_str().unwrap().to_string(),
        Some(list.to_str().unwrap().to_string()),
        vec!["chr1".to_string()],
        "qc-rs1",
    ))
    .expect("rsid plus named chromosome must not prune the partition");

    let df = read_results(out.to_str().unwrap());
    assert_eq!(df.height(), 1);
    assert_eq!(
        df.column("genetic_entity_id")
            .unwrap()
            .str()
            .unwrap()
            .get(0),
        Some("rs1")
    );
    assert!(out
        .join("sample_set_id=all")
        .join("chrom=chr1")
        .join("part-0.parquet")
        .is_file());
}

#[test]
fn absent_chromosome_is_rejected_before_any_output() {
    let (tmp, roar) = build_two_chrom_dataset();
    let out = tmp.path().join("out_absent_chrom");
    let mut config = qc_config(
        roar,
        out.to_str().unwrap().to_string(),
        None,
        vec!["chr9".to_string()],
        "qc-chr9",
    );
    config.write_mode = empiroar_storage::WriteMode::AppendSkipExisting;
    let err = execute_variant_qc_analysis(config)
        .expect_err("a chromosome absent from the dataset must error");
    assert!(
        err.to_string().contains(
            "--chromosomes: 'chr9' is not in the dataset. \
             Dataset chromosomes: chr1, chr2."
        ),
        "unexpected message: {err}"
    );
    assert!(
        !out.join("sample_set_id=all").exists(),
        "a rejected request must not claim or write a partition"
    );
}

#[test]
fn rsid_variant_list_miss_with_chromosomes_writes_no_rows() {
    let (tmp, roar) = build_rsid_on_chr1_dataset();
    let list = tmp.path().join("rs999.txt");
    std::fs::write(&list, "rs999\n").unwrap();
    let out = tmp.path().join("out_miss");
    execute_variant_qc_analysis(qc_config(
        roar,
        out.to_str().unwrap().to_string(),
        Some(list.to_str().unwrap().to_string()),
        vec!["chr1".to_string()],
        "qc-rs999",
    ))
    .expect("id miss is an empty result, not an error");
    assert!(
        !out.join("sample_set_id=all").exists(),
        "a non-matching id must not write a result row"
    );
}

#[test]
fn cpra_variant_list_with_disjoint_chromosomes_does_not_write_the_other_partition() {
    let (tmp, roar) = build_two_chrom_dataset();
    let list = tmp.path().join("chr1.txt");
    std::fs::write(&list, "chr1:100:A:G\n").unwrap();
    let out = tmp.path().join("out_disjoint");
    execute_variant_qc_analysis(qc_config(
        roar,
        out.to_str().unwrap().to_string(),
        Some(list.to_str().unwrap().to_string()),
        vec!["chr2".to_string()],
        "qc-disjoint",
    ))
    .expect("disjoint chromosome filter is an empty result, not an error");
    assert!(!out.join("sample_set_id=all").join("chrom=chr1").exists());
    assert!(!out.join("sample_set_id=all").join("chrom=chr2").exists());
}

#[test]
fn execute_variant_qc_analysis_invalid_sample_set_config_errors() {
    let (tmp, roar) = build_dataset();
    let out = tmp.path().join("out_err");
    let config = VariantQcConfig {
        genetic_data_path: roar,
        output_path: out.to_str().unwrap().to_string(),
        num_threads: 1,
        hwe_enabled: false,
        batch_size: 100,
        sample_sets: vec![SampleSetConfig {
            name: "bad".to_string(),
            // None of file/indices/all_samples set -> the else-Err branch.
            sample_file: None,
            sample_indices: None,
            all_samples: false,
        }],
        include_sample_ids: false,
        include_missing_sample_ids: false,
        include_ref_sample_ids: false,
        variant_list_file: None,
        regions: Vec::new(),
        chromosomes: Vec::new(),
        write_mode: empiroar_storage::WriteMode::ErrorIfExists,
        annotations: RunAnnotations {
            run_id: Some(RunId::parse("qc-bad").unwrap()),
            ..RunAnnotations::default()
        },
    };

    let err = execute_variant_qc_analysis(config).unwrap_err();
    let failed = out.join("metadata").join("variant_qc_run__qc-bad.jsonl");
    let failed_doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&failed).expect("failed sidecar")).unwrap();
    assert_eq!(failed_doc["status"], "failed");
    assert!(failed_doc["analysis_specific"].get("summary").is_none());
    assert!(
        err.to_string().contains("Invalid sample set configuration"),
        "unexpected error: {err}"
    );
}

/// A direct config with a batch of no variants is refused before the run
/// opens its dataset, naming the flag.
#[test]
fn variant_qc_refuses_a_batch_of_no_variants() {
    let tmp = tempfile::tempdir().unwrap();
    let config = VariantQcConfig {
        genetic_data_path: tmp.path().join("missing.roar").display().to_string(),
        output_path: tmp.path().join("out").display().to_string(),
        num_threads: 1,
        hwe_enabled: false,
        batch_size: 0,
        sample_sets: Vec::new(),
        include_sample_ids: false,
        include_missing_sample_ids: false,
        include_ref_sample_ids: false,
        variant_list_file: None,
        regions: Vec::new(),
        chromosomes: Vec::new(),
        write_mode: empiroar_storage::WriteMode::ErrorIfExists,
        annotations: RunAnnotations::default(),
    };
    let refusal = empiroar_variant_ops::run::execute_variant_qc_analysis(config)
        .expect_err("refused")
        .to_string();
    assert!(
        refusal.contains("--batch-size must be at least 1"),
        "{refusal}"
    );
}

/// `chr1:1000..=1015` in four single-row-group files of four, then one `chr2`
/// file. Every row has distinct calls.
fn build_region_dataset() -> (tempfile::TempDir, String) {
    let tmp = tempfile::tempdir().unwrap();
    let roar = tmp.path().join("dataset.roar");
    let sample_ids: Vec<String> = (0..6).map(|i| format!("S{i}")).collect();
    let mut genotypes = Vec::new();
    for (chrom, count) in [("chr1", 16u32), ("chr2", 4)] {
        for index in 0..count {
            genotypes.push(make_genotype(
                &format!("{chrom}:{}:A:G", 1000 + index),
                &[index % 6],
                &[(index + 1) % 6],
                &[(index + 2) % 6],
            ));
        }
    }
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar.to_str().unwrap())
        .description("region fixture")
        .rows_per_batch(4)
        .batches_per_file(1)
        .build()
        .unwrap();
    (tmp, roar.to_str().unwrap().to_string())
}

fn region_qc_config(roar: &str, out: &str, run_id: &str) -> VariantQcConfig {
    let mut config = qc_config(roar.to_string(), out.to_string(), None, Vec::new(), run_id);
    config.sample_sets.push(SampleSetConfig {
        name: "subset".to_string(),
        sample_file: None,
        sample_indices: Some(vec![1, 3, 4]),
        all_samples: false,
    });
    config.hwe_enabled = true;
    config.include_sample_ids = true;
    config.include_missing_sample_ids = true;
    config.include_ref_sample_ids = true;
    config
}

fn sorted_set_results(dir: &str, sample_set: &str) -> DataFrame {
    let pattern = format!(
        "{}/sample_set_id={sample_set}/chrom=*/*.parquet",
        dir.trim_end_matches('/')
    );
    LazyFrame::scan_parquet(
        polars::polars_utils::pl_path::PlRefPath::new(pattern),
        ScanArgsParquet::default(),
    )
    .unwrap()
    .sort(["genetic_entity_id"], SortMultipleOptions::default())
    .collect()
    .unwrap()
}

#[test]
fn region_and_equivalent_variant_list_write_identical_qc_tables() {
    use empiroar_genotype_io::genetic_entity_repo::{BlockPlanRequest, GenotypeRepository};
    use empiroar_identity::variant_utils::RegionalInterval;

    let (tmp, roar) = build_region_dataset();
    let ids: Vec<String> = (1005..=1010).map(|pos| format!("chr1:{pos}:A:G")).collect();
    let list = tmp.path().join("ids.txt");
    std::fs::write(&list, ids.join("\n")).unwrap();
    let by_region = tmp.path().join("by_region");
    let by_list = tmp.path().join("by_list");

    let mut region_config = region_qc_config(&roar, by_region.to_str().unwrap(), "qc-region");
    region_config.regions = vec![RegionalInterval {
        chromosome: "chr1".to_string(),
        start_pos: 1005,
        end_pos: 1010,
    }];
    execute_variant_qc_analysis(region_config).expect("region run");

    let mut list_config = region_qc_config(&roar, by_list.to_str().unwrap(), "qc-list");
    list_config.variant_list_file = Some(list.to_str().unwrap().to_string());
    execute_variant_qc_analysis(list_config).expect("list run");

    for sample_set in ["all", "subset"] {
        let region = sorted_set_results(by_region.to_str().unwrap(), sample_set);
        let listed = sorted_set_results(by_list.to_str().unwrap(), sample_set);
        assert_eq!(region.height(), ids.len(), "{sample_set}");
        let region_ids: Vec<String> = region
            .column("genetic_entity_id")
            .unwrap()
            .str()
            .unwrap()
            .iter()
            .map(|id| id.expect("variant id").to_owned())
            .collect();
        assert_eq!(region_ids, ids, "{sample_set}");
        assert!(
            region.equals_missing(&listed),
            "{sample_set}: region table differs from the variant-list table\n{region}\n{listed}"
        );
    }
    assert!(!by_region
        .join("sample_set_id=all")
        .join("chrom=chr2")
        .exists());

    // `region_decode_counters` checks that the run decodes only the two
    // overlapping row groups; here the plan alone must prune to them.
    let repo = ParquetGenotypeRepository::new(&roar).unwrap();
    let row_groups = |request: &BlockPlanRequest| -> usize {
        repo.plan_blocks(request)
            .unwrap()
            .iter()
            .map(|block| block.row_groups.len())
            .sum()
    };
    let plan = empiroar_identity::variant_selection_plan::VariantSelectionPlan::new(
        None,
        vec![RegionalInterval {
            chromosome: "chr1".to_string(),
            start_pos: 1005,
            end_pos: 1010,
        }],
        None,
    );
    assert_eq!(
        row_groups(&BlockPlanRequest::new(1).row_group_aligned(true)),
        5
    );
    assert_eq!(
        row_groups(
            &BlockPlanRequest::new(1)
                .with_selection_plan(&plan)
                .row_group_aligned(true)
        ),
        2
    );

    let doc = read_run_metadata(
        &LocalStorageBackend::new(),
        by_region.to_str().unwrap(),
        VARIANT_QC_RUN,
        "qc-region",
    )
    .unwrap();
    assert_eq!(
        doc["analysis_specific"]["inputs"]["regions"],
        serde_json::json!(["chr1:1005-1010"])
    );
    assert_eq!(
        doc["analysis_specific"]["summary"]["n_variants_processed"],
        ids.len()
    );
}

#[test]
fn region_and_variant_list_intersect_in_qc() {
    use empiroar_identity::variant_utils::RegionalInterval;

    let (tmp, roar) = build_region_dataset();
    let list = tmp.path().join("ids.txt");
    std::fs::write(
        &list,
        "chr1:1004:A:G\nchr1:1006:A:G\nchr1:1010:A:G\nchr1:1012:A:G\nchr2:1001:A:G\n",
    )
    .unwrap();
    let out = tmp.path().join("both");
    let mut config = region_qc_config(&roar, out.to_str().unwrap(), "qc-both");
    config.variant_list_file = Some(list.to_str().unwrap().to_string());
    config.regions = vec![RegionalInterval {
        chromosome: "chr1".to_string(),
        start_pos: 1005,
        end_pos: 1010,
    }];
    execute_variant_qc_analysis(config).expect("intersection run");

    let ids: Vec<String> = sorted_set_results(out.to_str().unwrap(), "all")
        .column("genetic_entity_id")
        .unwrap()
        .str()
        .unwrap()
        .iter()
        .map(|id| id.expect("variant id").to_owned())
        .collect();
    assert_eq!(ids, vec!["chr1:1006:A:G", "chr1:1010:A:G"]);
}
