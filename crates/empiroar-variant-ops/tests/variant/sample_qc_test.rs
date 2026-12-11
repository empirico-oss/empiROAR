//! End-to-end tests for [`execute_sample_qc_analysis`]: repo open -> sample
//! sets -> one-pass QC -> `sample_set_id=` partitions and the run sidecar,
//! read back to pin exact Hail `sample_qc` metrics.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_runtime::run_metadata::{read_run_metadata, RunAnnotations, RunId};
use empiroar_storage::{LocalStorageBackend, WriteMode};
use empiroar_variant_ops::run::{execute_sample_qc_analysis, SampleQcConfig, SampleSetConfig};
use empiroar_variant_ops::SAMPLE_QC_RUN;

use polars::polars_utils::pl_path::PlRefPath;
use polars::prelude::*;

fn make_genotype(
    variant_id: &str,
    hets: &[u32],
    homs: &[u32],
    missing: &[u32],
) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(variant_id.to_string());
    hets.iter().for_each(|&i| g.hets.add(i));
    homs.iter().for_each(|&i| g.encoded_homs.add(i));
    missing.iter().for_each(|&i| g.missings.add(i));
    g
}

/// Six samples, one variant per allele class the metrics distinguish.
fn build_dataset() -> (tempfile::TempDir, String) {
    let tmp = tempfile::tempdir().unwrap();
    let roar = tmp.path().join("dataset.roar");
    let sample_ids: Vec<String> = (0..6).map(|i| format!("S{i}")).collect();
    let genotypes = vec![
        // Transition: S0,S1 het; S2 hom-ALT; S3 missing.
        make_genotype("chr1:100:A:G", &[0, 1], &[2], &[3]),
        // Transversion: S0 het only (cohort AC = 1).
        make_genotype("chr1:200:C:A", &[0], &[], &[]),
        // Insertion: S4 het; S5 hom-ALT.
        make_genotype("chr2:300:A:AT", &[4], &[5], &[]),
    ];
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar.to_str().unwrap())
        .description("sample qc test")
        .rows_per_batch(1)
        .batches_per_file(1)
        .build()
        .unwrap();
    (tmp, roar.to_str().unwrap().to_string())
}

fn all_samples() -> SampleSetConfig {
    SampleSetConfig {
        name: "all".to_string(),
        sample_file: None,
        sample_indices: None,
        all_samples: true,
    }
}

fn subset(indices: &[u32]) -> SampleSetConfig {
    SampleSetConfig {
        name: "sub".to_string(),
        sample_file: None,
        sample_indices: Some(indices.to_vec()),
        all_samples: false,
    }
}

fn config(roar: &str, out: &str, sets: Vec<SampleSetConfig>, run_id: &str) -> SampleQcConfig {
    SampleQcConfig {
        genetic_data_path: roar.to_string(),
        output_path: out.to_string(),
        num_threads: 2,
        batch_size: 1,
        sample_sets: sets,
        variant_list_file: None,
        chromosomes: Vec::new(),
        memory_mib: Some(64),
        write_mode: WriteMode::ErrorIfExists,
        annotations: RunAnnotations {
            run_id: Some(RunId::parse(run_id).unwrap()),
            ..RunAnnotations::default()
        },
    }
}

fn summary(out: &str, run_id: &str) -> serde_json::Value {
    let doc = read_run_metadata(&LocalStorageBackend::new(), out, SAMPLE_QC_RUN, run_id)
        .unwrap_or_else(|err| panic!("sidecar {run_id} should exist: {err}"));
    assert_eq!(doc["analysis_type"], "sample-qc");
    assert_eq!(doc["status"], "ok");
    doc["analysis_specific"]["summary"].clone()
}

fn read_set(out: &str, set: &str) -> DataFrame {
    let pattern = format!("{out}/sample_set_id={set}/*.parquet");
    LazyFrame::scan_parquet(PlRefPath::new(pattern), ScanArgsParquet::default())
        .unwrap()
        .sort(["sample_id"], SortMultipleOptions::default())
        .collect()
        .unwrap()
}

fn ints(df: &DataFrame, column: &str) -> Vec<i64> {
    df.column(column)
        .unwrap()
        .i64()
        .unwrap()
        .no_null_iter()
        .collect()
}

fn floats(df: &DataFrame, column: &str) -> Vec<Option<f64>> {
    df.column(column).unwrap().f64().unwrap().iter().collect()
}

#[test]
fn two_sample_sets_share_one_pass_and_keep_their_own_singletons() {
    let (tmp, roar) = build_dataset();
    let out = tmp.path().join("out").to_str().unwrap().to_string();
    execute_sample_qc_analysis(config(
        &roar,
        &out,
        vec![all_samples(), subset(&[1, 4])],
        "two-sets",
    ))
    .expect("sample qc");

    let all = read_set(&out, "all");
    assert_eq!(all.height(), 6);
    let ids: Vec<&str> = all
        .column("sample_id")
        .unwrap()
        .str()
        .unwrap()
        .no_null_iter()
        .collect();
    assert_eq!(ids, ["S0", "S1", "S2", "S3", "S4", "S5"]);
    assert_eq!(ints(&all, "n_called"), [3, 3, 3, 2, 3, 3]);
    assert_eq!(ints(&all, "n_not_called"), [0, 0, 0, 1, 0, 0]);
    assert_eq!(ints(&all, "n_het"), [2, 1, 0, 0, 1, 0]);
    assert_eq!(ints(&all, "n_hom_var"), [0, 0, 1, 0, 0, 1]);
    assert_eq!(ints(&all, "n_hom_ref"), [1, 2, 2, 2, 2, 2]);
    assert_eq!(ints(&all, "n_transition"), [1, 1, 2, 0, 0, 0]);
    assert_eq!(ints(&all, "n_transversion"), [1, 0, 0, 0, 0, 0]);
    assert_eq!(ints(&all, "n_snp"), [2, 1, 2, 0, 0, 0]);
    assert_eq!(ints(&all, "n_insertion"), [0, 0, 0, 0, 1, 2]);
    assert_eq!(ints(&all, "n_deletion"), [0; 6]);
    assert_eq!(ints(&all, "n_star"), [0; 6]);
    // Only chr1:200 has cohort AC = 1.
    assert_eq!(ints(&all, "n_singleton"), [1, 0, 0, 0, 0, 0]);
    assert_eq!(floats(&all, "call_rate")[3], Some(2.0 / 3.0));
    assert_eq!(floats(&all, "r_ti_tv")[0], Some(1.0));
    assert_eq!(floats(&all, "r_ti_tv")[1], None);
    assert_eq!(floats(&all, "r_het_hom_var")[5], Some(0.0));
    assert_eq!(floats(&all, "r_insertion_deletion")[4], None);

    let sub = read_set(&out, "sub");
    assert_eq!(sub.height(), 2);
    // Within {S1, S4}, chr1:100 and chr2:300 each have AC = 1.
    assert_eq!(ints(&sub, "n_singleton"), [1, 1]);
    assert_eq!(ints(&sub, "n_het"), [1, 1]);

    let s = summary(&out, "two-sets");
    assert_eq!(s["n_variants_processed"], 3);
    assert_eq!(s["n_variants_without_alleles"], 0);
    assert_eq!(s["n_sample_sets"], 2);
    assert_eq!(s["rows_written"], 8);
    assert_eq!(s["skipped_sample_sets"], 0);
    assert_eq!(s["variants_by_allele_type"]["transition"], 1);
    assert_eq!(s["variants_by_allele_type"]["transversion"], 1);
    assert_eq!(s["variants_by_allele_type"]["insertion"], 1);
    assert_eq!(s["memory_budget_source"], "explicit");
    assert_eq!(s["memory_budget_bytes"], 64 * 1024 * 1024);
}

#[test]
fn chromosomes_and_variant_list_restrict_the_evaluated_variants() {
    let (tmp, roar) = build_dataset();

    let chr2_out = tmp.path().join("chr2").to_str().unwrap().to_string();
    let mut chr2 = config(&roar, &chr2_out, vec![all_samples()], "chr2");
    chr2.chromosomes = vec!["chr2".to_string()];
    execute_sample_qc_analysis(chr2).expect("chr2 run");
    let df = read_set(&chr2_out, "all");
    assert_eq!(ints(&df, "n_called"), [1; 6]);
    assert_eq!(ints(&df, "n_insertion"), [0, 0, 0, 0, 1, 2]);
    assert_eq!(summary(&chr2_out, "chr2")["n_variants_processed"], 1);

    let list = tmp.path().join("list.txt");
    std::fs::write(&list, "chr1:200:C:A\n").unwrap();
    let list_out = tmp.path().join("list").to_str().unwrap().to_string();
    let mut listed = config(&roar, &list_out, vec![all_samples()], "listed");
    listed.variant_list_file = Some(list.to_str().unwrap().to_string());
    execute_sample_qc_analysis(listed).expect("variant list run");
    let df = read_set(&list_out, "all");
    assert_eq!(ints(&df, "n_called"), [1; 6]);
    assert_eq!(ints(&df, "n_singleton"), [1, 0, 0, 0, 0, 0]);
    assert_eq!(ints(&df, "n_transversion"), [1, 0, 0, 0, 0, 0]);
    assert_eq!(summary(&list_out, "listed")["n_variants_processed"], 1);
}

#[test]
fn write_modes_guard_skip_and_replace_sample_set_partitions() {
    let (tmp, roar) = build_dataset();
    let out = tmp.path().join("out").to_str().unwrap().to_string();
    execute_sample_qc_analysis(config(&roar, &out, vec![all_samples()], "first")).expect("first");

    let refused = execute_sample_qc_analysis(config(&roar, &out, vec![all_samples()], "second"));
    assert!(
        refused.is_err(),
        "error-if-exists must refuse an existing partition"
    );

    let mut append = config(&roar, &out, vec![all_samples(), subset(&[1, 4])], "append");
    append.write_mode = WriteMode::AppendSkipExisting;
    execute_sample_qc_analysis(append).expect("append");
    let s = summary(&out, "append");
    assert_eq!(
        (
            s["rows_written"].as_u64(),
            s["skipped_sample_sets"].as_u64()
        ),
        (Some(2), Some(1))
    );
    assert_eq!(read_set(&out, "all").height(), 6);
    assert_eq!(read_set(&out, "sub").height(), 2);

    let mut every_set_skipped = config(&roar, &out, vec![all_samples()], "noop");
    every_set_skipped.write_mode = WriteMode::AppendSkipExisting;
    execute_sample_qc_analysis(every_set_skipped).expect("noop");
    let s = summary(&out, "noop");
    assert_eq!(
        (
            s["rows_written"].as_u64(),
            s["skipped_sample_sets"].as_u64()
        ),
        (Some(0), Some(1))
    );
    assert_eq!(s["n_variants_processed"], 0);

    let mut overwrite = config(&roar, &out, vec![all_samples()], "overwrite");
    overwrite.write_mode = WriteMode::Overwrite;
    execute_sample_qc_analysis(overwrite).expect("overwrite");
    assert_eq!(read_set(&out, "all").height(), 6);
}

/// A named set that matches nobody is refused inside sample-qc resolution,
/// before `prepare_sample_qc_partitions`. `execute_sample_qc_analysis_inner`
/// uses `?` on that result, so the partition directory is not created.
#[test]
fn empty_named_sample_set_is_refused_before_its_partition_is_created() {
    let (tmp, roar) = build_dataset();
    let ids = tmp.path().join("nobody.txt");
    std::fs::write(&ids, "NOT_IN_DATASET\n").unwrap();
    let out = tmp.path().join("out");
    let err = execute_sample_qc_analysis(config(
        &roar,
        out.to_str().unwrap(),
        vec![SampleSetConfig {
            name: "eur".to_string(),
            sample_file: Some(ids.to_str().unwrap().to_string()),
            sample_indices: None,
            all_samples: false,
        }],
        "empty-set",
    ))
    .expect_err("a named set that matches nobody must be refused");
    let message = err.to_string();
    assert!(message.contains("eur"), "{message}");
    assert!(message.contains(ids.to_str().unwrap()), "{message}");
    assert!(message.contains("NOT_IN_DATASET"), "{message}");
    assert!(message.contains("S0"), "{message}");
    assert!(
        !out.join("sample_set_id=eur").exists(),
        "the empty set's partition must not be created"
    );
}

#[test]
fn absent_chromosome_is_rejected_before_any_output() {
    let (tmp, roar) = build_dataset();
    let out = tmp.path().join("absent").to_str().unwrap().to_string();
    let mut absent = config(&roar, &out, vec![all_samples()], "absent");
    absent.chromosomes = vec!["chr9".to_string()];
    let err = execute_sample_qc_analysis(absent)
        .expect_err("a chromosome absent from the dataset must error");
    assert!(
        err.to_string().contains(
            "--chromosomes: 'chr9' is not in the dataset. \
             Dataset chromosomes: chr1, chr2."
        ),
        "unexpected message: {err}"
    );
    assert!(
        !std::path::Path::new(&out)
            .join("sample_set_id=all")
            .exists(),
        "a rejected request must not write a partition"
    );
}

fn named_file(name: &str, path: &std::path::Path) -> SampleSetConfig {
    SampleSetConfig {
        name: name.to_string(),
        sample_file: Some(path.to_str().unwrap().to_string()),
        sample_indices: None,
        all_samples: false,
    }
}

fn sample_ids(df: &DataFrame) -> Vec<String> {
    df.column("sample_id")
        .unwrap()
        .str()
        .unwrap()
        .no_null_iter()
        .map(str::to_string)
        .collect()
}

#[test]
fn a_fam_row_selects_column_two_under_the_flag_id() {
    let (tmp, roar) = build_dataset();
    let ids = tmp.path().join("eur.txt");
    std::fs::write(&ids, "FAM1 S1 0 0 1 -9\n").unwrap();
    let out = tmp.path().join("out").to_str().unwrap().to_string();
    execute_sample_qc_analysis(config(
        &roar,
        &out,
        vec![named_file("eur", &ids)],
        "fam-row",
    ))
    .expect("column 2 is the sample id");
    let df = read_set(&out, "eur");
    assert_eq!(sample_ids(&df), ["S1"]);
    assert!(!sample_ids(&df).contains(&"FAM1".to_string()));
}

#[test]
fn a_trailing_hash_token_is_not_a_dataset_id_and_the_present_id_is_kept() {
    let (tmp, roar) = build_dataset();
    let ids = tmp.path().join("partial.txt");
    std::fs::write(&ids, "S1\nS4  # note\n").unwrap();
    let out = tmp.path().join("out").to_str().unwrap().to_string();
    execute_sample_qc_analysis(config(
        &roar,
        &out,
        vec![named_file("eur", &ids)],
        "partial-hash",
    ))
    .expect("a partial miss warns and continues");
    let df = read_set(&out, "eur");
    assert_eq!(sample_ids(&df), ["S1"]);
    assert_eq!(df.height(), 1);
}

#[test]
fn a_repeated_filter_id_is_kept_once() {
    let (tmp, roar) = build_dataset();
    let ids = tmp.path().join("once.txt");
    std::fs::write(&ids, "S1\nS1\n").unwrap();
    let out = tmp.path().join("out").to_str().unwrap().to_string();
    execute_sample_qc_analysis(config(&roar, &out, vec![named_file("eur", &ids)], "once"))
        .expect("a repeated filter id is one sample");
    let df = read_set(&out, "eur");
    assert_eq!(sample_ids(&df), ["S1"]);
    assert_eq!(df.height(), 1);
}

#[test]
fn the_hive_default_partition_id_is_rejected_before_a_directory_is_created() {
    let (tmp, roar) = build_dataset();
    let out = tmp.path().join("out");
    let err = execute_sample_qc_analysis(config(
        &roar,
        out.to_str().unwrap(),
        vec![SampleSetConfig {
            name: "__HIVE_DEFAULT_PARTITION__".to_string(),
            sample_file: None,
            sample_indices: None,
            all_samples: true,
        }],
        "hive-default",
    ))
    .expect_err("the Hive null sentinel is not a sample_set_id");
    let message = err.to_string();
    assert!(message.contains("__HIVE_DEFAULT_PARTITION__"), "{message}");
    assert!(
        !out.join("sample_set_id=__HIVE_DEFAULT_PARTITION__")
            .exists(),
        "the partition directory must not be created"
    );
}

/// A direct config with a batch of no variants is refused before the run
/// opens its dataset, naming the flag.
#[test]
fn sample_qc_refuses_a_batch_of_no_variants() {
    let tmp = tempfile::tempdir().unwrap();
    let missing = tmp.path().join("missing.roar").display().to_string();
    let out = tmp.path().join("out").display().to_string();
    let mut empty = config(&missing, &out, Vec::new(), "empty-batch");
    empty.batch_size = 0;
    let refusal = empiroar_variant_ops::run::execute_sample_qc_analysis(empty)
        .expect_err("refused")
        .to_string();
    assert!(
        refusal.contains("--batch-size must be at least 1"),
        "{refusal}"
    );
}
