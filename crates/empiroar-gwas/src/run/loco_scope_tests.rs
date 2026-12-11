use std::path::{Path, PathBuf};

use empiroar_runtime::run_metadata::RunId;

use super::{
    execute_gwas_analysis, execute_gwas_analysis_with_shared_handles, is_result_leaf, GwasConfig,
    SharedRunHandles,
};
use crate::test_support::runnable_gwas_config_with_chroms;

const QT: &str = "qt";
const POP1: &str = "pop1";
const POP2: &str = "pop2";
/// `runnable_gwas_config_with_chroms` writes 60 samples, 30 per sample
/// set. If the fixture ever changes, these tests fail loudly (the
/// offsets no longer cover the sets) rather than silently passing.
const FIXTURE_SAMPLES: usize = 60;
const FIXTURE_SAMPLES_PER_SET: usize = FIXTURE_SAMPLES / 2;
/// pop2's covered-sample count in the partial-coverage roots: below the
/// omitted `--min-qt-samples` floor of 3, which is also the LOCO coverage
/// floor. An attached repository loco-skips pop2 while a skipped load
/// would analyze it.
const PARTIAL_COVERAGE: usize = 1;
/// Invalid parquet bytes: opening a decoy partition fails the load, so
/// success is direct proof the file was never opened.
const DECOY_BYTES: &[u8] = b"decoy partition: not a parquet file";

#[test]
fn loco_scope_provenance_requires_a_configured_root() {
    use crate::log_census::{CensusGuard, NotedCall};
    let census = CensusGuard::install_info();
    let scope = crate::loco_offset_repo::resolve_loco_load_scope(&[], &["chr1".into()]);
    for (roots, expected) in [
        (vec![], 0),
        (vec![("pop1".into(), None), ("pop2".into(), None)], 0),
        (
            vec![("pop1".into(), None), ("pop2".into(), Some("loco".into()))],
            1,
        ),
    ] {
        census.reset();
        {
            // The existing thread-local census isolates this call from
            // other parallel tests without installing a second logger.
            let _noted = NotedCall::enter().expect("installed census");
            super::log_loco_scope(&roots, &scope);
        }
        assert_eq!(census.noted_info(), expected, "resolved roots: {roots:?}");
    }
}

fn fixture_sample_ids() -> Vec<String> {
    (0..FIXTURE_SAMPLES).map(|i| format!("S{i}")).collect()
}

/// Write the partitioned LOCO root the production loader scans:
/// `<root>/sample_set_id=<set>/chrom=<c>/phenotype_id=qt/offsets.parquet`.
///
/// * `valid` chromosomes get real offset parquet files for both sample
///   sets: pop1's cover the whole set; pop2's cover only
///   `pop2_covered` samples, so an *attached* repository loco-skips
///   pop2 whenever `pop2_covered` is below the configured
///   `--min-qt-samples` floor (3 when the flag is omitted).
/// * `poisoned` chromosomes get [`DECOY_BYTES`] partitions for both
///   sample sets: any open fails the load.
fn write_loco_root(
    dir: &Path,
    pop1_ids: &[String],
    pop2_ids: &[String],
    valid: &[&str],
    poisoned: &[&str],
    pop2_covered: usize,
) -> PathBuf {
    use polars::prelude::*;

    let root = dir.join("loco");
    let covered_per_set = [
        (POP1, pop1_ids.to_vec()),
        (POP2, pop2_ids[..pop2_covered.min(pop2_ids.len())].to_vec()),
    ];
    for (sample_set, covered) in covered_per_set {
        let sample_set_segment = empiroar_storage::partition_encoding::build_partition_segment(
            "sample_set_id",
            sample_set,
        )
        .expect("sample set segment");
        let phenotype_segment =
            empiroar_storage::partition_encoding::build_partition_segment("phenotype_id", QT)
                .expect("phenotype segment");
        for chrom in valid.iter().chain(poisoned) {
            let chrom_segment =
                empiroar_storage::partition_encoding::build_partition_segment("chrom", chrom)
                    .expect("chrom segment");
            let leaf = root
                .join(&sample_set_segment)
                .join(chrom_segment)
                .join(&phenotype_segment);
            std::fs::create_dir_all(&leaf).expect("offset partition");
            let path = leaf.join("offsets.parquet");
            if poisoned.contains(chrom) {
                std::fs::write(&path, DECOY_BYTES).expect("write decoy partition");
            } else {
                let offsets: Vec<f64> = covered
                    .iter()
                    .enumerate()
                    .map(|(i, _)| 0.1 * ((i % 7) as f64))
                    .collect();
                let mut frame = df!(
                    "sample_id" => covered.clone(),
                    "loco_offset" => offsets,
                )
                .expect("offset frame");
                let mut file = std::fs::File::create(&path).expect("create offset parquet");
                ParquetWriter::new(&mut file)
                    .finish(&mut frame)
                    .expect("write offset parquet");
            }
        }
    }
    root
}

/// Overwrite every `offsets.parquet` under `root` with [`DECOY_BYTES`],
/// so any re-read fails. Used to prove a later round was served from
/// the shared LOCO cache rather than the filesystem.
fn poison_every_partition(root: &Path) {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("read {}: {e}", dir.display()))
            .flatten()
        {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.file_name().and_then(|n| n.to_str()) == Some("offsets.parquet") {
                std::fs::write(&path, DECOY_BYTES).expect("poison offset parquet");
            }
        }
    }
}

/// The `(sample_set_id, phenotype_id)` pairs that have a written result
/// leaf under the output root.
fn partition_pairs(root: &Path) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if is_result_leaf(root, &path) {
                let mut sample_set = String::new();
                let mut phenotype = String::new();
                for component in path.components() {
                    let text = component.as_os_str().to_string_lossy();
                    if let Some(id) = text.strip_prefix("sample_set_id=") {
                        sample_set = id.to_string();
                    } else if let Some(id) = text.strip_prefix("phenotype_id=") {
                        phenotype = id.to_string();
                    }
                }
                out.push((sample_set, phenotype));
            }
        }
    }
    out.sort();
    out
}

/// The `(sample_set_id, phenotype_id, kind)` failure records from the
/// persisted run's metadata sidecar.
fn failure_kinds(config: &GwasConfig, run_id: &str) -> Vec<(String, String, String)> {
    let path = Path::new(&config.output_path)
        .join("metadata")
        .join(format!("gwas_run__{run_id}.jsonl"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let json: serde_json::Value = serde_json::from_slice(&bytes).expect("sidecar json");
    json["analysis_specific"]["error_summary"]["failures"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|record| {
            (
                record["work_unit"]["sample_set_id"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string(),
                record["work_unit"]["phenotype_id"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string(),
                record["kind"].as_str().unwrap_or_default().to_string(),
            )
        })
        .collect()
}

fn pin(config: &mut GwasConfig, run_id: &str) {
    config.annotations.run_id = Some(RunId::parse(run_id).unwrap());
}

/// A persisted-run config over a `runnable_gwas_config_with_chroms`
/// dataset: explicit `qt` phenotype, both sample sets, and the LOCO root
/// configured as the global default.
fn loco_scoped_config(dir: &Path, dataset_chroms: &[(&str, u32)], loco_root: &Path) -> GwasConfig {
    let mut config = runnable_gwas_config_with_chroms(dir, dataset_chroms);
    config.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec![QT.to_string()]));
    config.loco_root_config = crate::loco_offset_repo::LocoRootConfig::default()
        .with_global_default(loco_root.to_string_lossy().into_owned());
    config
}

/// A chromosome-subsetted dataset (chr1 only) with no explicit filter:
/// the effective LOCO scope must come from the dataset metadata alone, so
/// the poisoned chr2/chr21 decoy partitions under the LOCO root are
/// never opened even though nothing in the request names chr1.
#[test]
fn loco_load_is_restricted_to_dataset_chromosomes_without_explicit_filter() {
    let temp = tempfile::tempdir().unwrap();
    let ids = fixture_sample_ids();
    let root = write_loco_root(
        temp.path(),
        &ids[..FIXTURE_SAMPLES_PER_SET],
        &ids[FIXTURE_SAMPLES_PER_SET..],
        &["chr1"],
        &["chr2", "chr21"],
        PARTIAL_COVERAGE,
    );
    let mut config = loco_scoped_config(temp.path(), &[("chr1", 100)], &root);
    pin(&mut config, "loco-scope-dataset");
    assert!(
        config.chromosomes.is_empty(),
        "fixture must not request an explicit filter"
    );

    execute_gwas_analysis(config.clone())
        .unwrap_or_else(|e| panic!("dataset-scoped LOCO load must succeed: {e}"));

    // pop1 is fully covered on chr1 and is analyzed; pop2's partition
    // covers only PARTIAL_COVERAGE of its 30 samples, below the minimum
    // coverage, so the attached repository loco-skips it. A load that
    // was skipped entirely (rather than restricted) would analyze pop2 too.
    let pairs = partition_pairs(Path::new(&config.output_path));
    assert!(
        pairs.contains(&(POP1.to_string(), QT.to_string())),
        "fully covered pop1/qt must be analyzed: {pairs:?}"
    );
    assert!(
        !pairs.contains(&(POP2.to_string(), QT.to_string())),
        "partially covered pop2/qt must be loco-skipped: {pairs:?}"
    );
    let causes = loco_skip_causes(&config, "loco-scope-dataset");
    assert_eq!(
        causes,
        [(
            POP2.to_string(),
            QT.to_string(),
            "below_min_samples".to_string()
        )],
        "a covered-but-sparse partition stays loco_skip without the opt-in flag"
    );
}

/// An explicit request is the LOCO scope: chr2 is in the dataset and in
/// the LOCO root (as a poisoned decoy) but was not requested, so it must
/// never be opened.
#[test]
fn explicit_request_limits_loco_reads_to_the_requested_chromosomes() {
    let temp = tempfile::tempdir().unwrap();
    let ids = fixture_sample_ids();
    let root = write_loco_root(
        temp.path(),
        &ids[..FIXTURE_SAMPLES_PER_SET],
        &ids[FIXTURE_SAMPLES_PER_SET..],
        &["chr1"],
        &["chr2"],
        PARTIAL_COVERAGE,
    );
    let mut config = loco_scoped_config(temp.path(), &[("chr1", 100), ("chr2", 500)], &root);
    config.chromosomes = vec!["chr1".to_string()];
    pin(&mut config, "loco-scope-explicit");

    execute_gwas_analysis(config.clone())
        .unwrap_or_else(|e| panic!("an unrequested chromosome's offsets must not be read: {e}"));

    let pairs = partition_pairs(Path::new(&config.output_path));
    assert!(
        pairs.contains(&(POP1.to_string(), QT.to_string())),
        "the requested chromosome's pop1/qt must be analyzed: {pairs:?}"
    );
    assert!(
        !pairs.contains(&(POP2.to_string(), QT.to_string())),
        "partially covered pop2/qt must be loco-skipped: {pairs:?}"
    );
}

/// A request naming a chromosome the dataset lacks is refused at the
/// preflight, before the LOCO load: the root's chr9 partition is a
/// poisoned decoy, so a load that reached it would fail with a loader
/// error instead.
#[test]
fn absent_requested_chromosome_is_refused_before_the_loco_load() {
    let temp = tempfile::tempdir().unwrap();
    let ids = fixture_sample_ids();
    let root = write_loco_root(
        temp.path(),
        &ids[..FIXTURE_SAMPLES_PER_SET],
        &ids[FIXTURE_SAMPLES_PER_SET..],
        &[],
        &["chr9"],
        PARTIAL_COVERAGE,
    );
    let mut config = loco_scoped_config(temp.path(), &[("chr1", 100)], &root);
    config.chromosomes = vec!["chr9".to_string()];
    pin(&mut config, "loco-scope-absent");

    let error = execute_gwas_analysis(config)
        .expect_err("a request naming nothing in the dataset must fail the run");
    let message = error.to_string();
    assert!(
        message.contains("--target-chromosomes") && message.contains("'chr9'"),
        "the preflight refusal must surface, got: {message}"
    );
    assert!(
        !message.contains("LOCO"),
        "the refusal must precede the LOCO loader, got: {message}"
    );
}

/// Restricting the load to the dataset scope must not starve the
/// missing-required-offset verdict: the dataset spans chr1+chr2 and the
/// root carries only chr1 offsets, so every set lacks chr2 coverage. With
/// gaps allowed, both are loco-skipped as an absent partition.
#[test]
fn missing_required_offset_validation_survives_scope_restriction() {
    let temp = tempfile::tempdir().unwrap();
    let ids = fixture_sample_ids();
    let root = write_loco_root(
        temp.path(),
        &ids[..FIXTURE_SAMPLES_PER_SET],
        &ids[FIXTURE_SAMPLES_PER_SET..],
        &["chr1"],
        &[],
        FIXTURE_SAMPLES_PER_SET,
    );
    let mut config = loco_scoped_config(temp.path(), &[("chr1", 100), ("chr2", 500)], &root);
    config.allow_missing_loco_offsets = true;
    pin(&mut config, "loco-scope-missing-chrom");

    execute_gwas_analysis(config.clone())
        .unwrap_or_else(|e| panic!("a load restricted to the dataset scope must succeed: {e}"));

    let pairs = partition_pairs(Path::new(&config.output_path));
    assert!(
        pairs.is_empty(),
        "every set lacks chr2 offsets, so no pair may be analyzed: {pairs:?}"
    );
    let causes = loco_skip_causes(&config, "loco-scope-missing-chrom");
    for set in [POP1, POP2] {
        assert!(
            causes.contains(&(
                set.to_string(),
                QT.to_string(),
                "partition_absent".to_string()
            )),
            "{set}/qt must be loco_skip for the absent chr2 partition: {causes:?}"
        );
    }
}

/// A requested chromosome with no offset partition fails the run by
/// default, before any partition is written, and names the opt-in flag.
#[test]
fn a_missing_chromosome_partition_fails_the_run_by_default() {
    let temp = tempfile::tempdir().unwrap();
    let ids = fixture_sample_ids();
    let root = write_loco_root(
        temp.path(),
        &ids[..FIXTURE_SAMPLES_PER_SET],
        &ids[FIXTURE_SAMPLES_PER_SET..],
        &["chr1"],
        &[],
        FIXTURE_SAMPLES_PER_SET,
    );
    let mut config = loco_scoped_config(temp.path(), &[("chr1", 100), ("chr2", 500)], &root);
    pin(&mut config, "loco-missing-chrom-default");

    let message = execute_gwas_analysis(config.clone())
        .expect_err("an absent requested partition must fail the run")
        .to_string();
    for needle in [
        "--allow-missing-loco-offsets",
        "'qt'",
        "'chr2'",
        "'pop1'",
        "'pop2'",
    ] {
        assert!(message.contains(needle), "{needle} missing from: {message}");
    }
    let pairs = partition_pairs(Path::new(&config.output_path));
    assert!(pairs.is_empty(), "no partition may be written: {pairs:?}");
    assert_failed_sidecar(&config, "loco-missing-chrom-default");
}

/// The refused run's sidecar is `failed`, records the default policy, and
/// holds no `loco_skip`: a refusal records nothing.
fn assert_failed_sidecar(config: &GwasConfig, run_id: &str) {
    let path = Path::new(&config.output_path)
        .join("metadata")
        .join(format!("gwas_run__{run_id}.jsonl"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let json: serde_json::Value = serde_json::from_slice(&bytes).expect("sidecar json");
    assert_eq!(json["status"], "failed", "{json}");
    assert_eq!(
        json["analysis_specific"]["parameters"]["allow_missing_loco_offsets"],
        false
    );
    assert!(loco_skip_causes(config, run_id).is_empty());
}

/// pop2 has no partition under its search path. By default the run fails
/// and names pop2, instead of silently pooling pop1 alone.
#[test]
fn a_sample_set_with_no_offsets_on_its_search_path_fails_the_run_by_default() {
    let temp = tempfile::tempdir().unwrap();
    let root = write_root_without_pop2(temp.path());
    let mut config = loco_scoped_config(temp.path(), &[("chr1", 100)], &root);
    pin(&mut config, "loco-empty-set-default");

    let message = execute_gwas_analysis(config.clone())
        .expect_err("a sample set with no offsets must fail the run")
        .to_string();
    let searched = format!("{}/sample_set_id=pop2/chrom=<CHR>", root.display());
    for needle in [
        "--allow-missing-loco-offsets",
        "'pop2'",
        "'qt'",
        searched.as_str(),
    ] {
        assert!(message.contains(needle), "{needle} missing from: {message}");
    }
    let pairs = partition_pairs(Path::new(&config.output_path));
    assert!(pairs.is_empty(), "no partition may be written: {pairs:?}");
    assert_failed_sidecar(&config, "loco-empty-set-default");
}

/// With gaps allowed, the set with no offsets is recorded as
/// `loco_skip` (cause `search_path_empty`) and the other set is analyzed.
#[test]
fn allowed_gaps_skip_a_sample_set_with_no_offsets_and_analyze_the_rest() {
    let temp = tempfile::tempdir().unwrap();
    let root = write_root_without_pop2(temp.path());
    let mut config = loco_scoped_config(temp.path(), &[("chr1", 100)], &root);
    config.allow_missing_loco_offsets = true;
    pin(&mut config, "loco-empty-set-allowed");

    execute_gwas_analysis(config.clone())
        .unwrap_or_else(|e| panic!("allowed gaps must not fail the run: {e}"));

    let pairs = partition_pairs(Path::new(&config.output_path));
    assert_eq!(pairs, [(POP1.to_string(), QT.to_string())]);
    assert_eq!(
        loco_skip_causes(&config, "loco-empty-set-allowed"),
        [(
            POP2.to_string(),
            QT.to_string(),
            "search_path_empty".to_string()
        )]
    );
}

/// Binary null models plan and read under LOCO with a listed set that has
/// no files: pop1 fits `bt` with offsets, pop2 is `search_path_empty`.
#[test]
fn allowed_gaps_fit_binary_null_models_beside_a_set_with_no_offsets() {
    let temp = tempfile::tempdir().unwrap();
    let ids = fixture_sample_ids();
    let root = write_root_without_pop2(temp.path());
    write_binary_offset_partition(&root, POP1, "chr1", &ids[..FIXTURE_SAMPLES_PER_SET]);
    let mut config = loco_scoped_config(temp.path(), &[("chr1", 100)], &root);
    write_binary_phenotype_column(temp.path());
    config.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec!["bt".to_string()]));
    config.trait_type = Some("binary".to_string());
    config.allow_missing_loco_offsets = true;
    pin(&mut config, "loco-empty-set-binary");

    execute_gwas_analysis(config.clone())
        .unwrap_or_else(|e| panic!("allowed gaps must not fail a binary run: {e}"));

    assert_eq!(
        partition_pairs(Path::new(&config.output_path)),
        [(POP1.to_string(), "bt".to_string())]
    );
    assert_eq!(
        loco_skip_causes(&config, "loco-empty-set-binary"),
        [(
            POP2.to_string(),
            "bt".to_string(),
            "search_path_empty".to_string()
        )]
    );
}

/// A root that matches nothing for any set (here, the run root's parent),
/// with gaps allowed: nothing is analyzed without offsets. Every pair is
/// `loco_skip` with cause `search_path_empty` and no partition is written.
#[test]
fn allowed_gaps_over_a_root_that_matches_nothing_analyze_nothing() {
    let temp = tempfile::tempdir().unwrap();
    let ids = fixture_sample_ids();
    let root = write_loco_root(
        temp.path(),
        &ids[..FIXTURE_SAMPLES_PER_SET],
        &ids[FIXTURE_SAMPLES_PER_SET..],
        &["chr1"],
        &[],
        FIXTURE_SAMPLES_PER_SET,
    );
    let parent = root.parent().expect("root has a parent").to_path_buf();
    let mut config = loco_scoped_config(temp.path(), &[("chr1", 100)], &parent);
    config.allow_missing_loco_offsets = true;
    pin(&mut config, "loco-empty-root-allowed");

    execute_gwas_analysis(config.clone())
        .unwrap_or_else(|e| panic!("allowed gaps must not fail the run: {e}"));

    assert!(partition_pairs(Path::new(&config.output_path)).is_empty());
    assert_eq!(
        loco_skip_causes(&config, "loco-empty-root-allowed"),
        [POP1, POP2].map(|set| (
            set.to_string(),
            QT.to_string(),
            "search_path_empty".to_string()
        ))
    );
}

/// The reduced pooling that was once hidden: with pop2 loco-skipped, inline meta's
/// sidecar names pop2 as the cohort missing from `qt`, even though `qt`
/// falls below `min_cohorts` and writes no meta row.
#[test]
fn inline_meta_names_the_loco_skipped_cohort_per_phenotype() {
    let temp = tempfile::tempdir().unwrap();
    let root = write_root_without_pop2(temp.path());
    let meta_dir = temp.path().join("meta");
    let mut config = loco_scoped_config(temp.path(), &[("chr1", 100)], &root);
    config.allow_missing_loco_offsets = true;
    config.meta_output_dir = Some(meta_dir.display().to_string());
    config.meta_method = crate::meta::IVW_FE_METHOD_DESCRIPTOR.method_id.to_string();
    config.meta_cohort_admission = crate::meta::CohortAdmission::OFF;
    config.meta_min_cohort_mcc = 0;
    let run_id = "loco-gap-inline-meta";
    pin(&mut config, run_id);

    execute_gwas_analysis(config).unwrap_or_else(|e| panic!("inline meta run: {e}"));

    let path = meta_dir
        .join("metadata")
        .join(format!("meta_ivw_fe__{run_id}.jsonl"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let sidecar: serde_json::Value = serde_json::from_slice(&bytes).expect("meta sidecar json");
    let analysis = &sidecar["analysis_specific"];
    assert_eq!(analysis["cohorts"], serde_json::json!([POP1, POP2]));
    assert_eq!(
        analysis["n_meta_records"], 0,
        "one cohort is below min_cohorts"
    );
    assert_eq!(
        analysis["per_phenotype"],
        serde_json::json!([
            {"phenotype_id": QT, "n_cohorts_contributing": 1, "cohorts_missing": [POP2]}
        ])
    );
}

/// pop2's partition exists but covers fewer samples than the floor. That
/// is a recorded `loco_skip` and never fails the run, with or without the
/// opt-in flag.
#[test]
fn a_sparse_partition_is_loco_skip_with_or_without_the_flag() {
    let ids = fixture_sample_ids();
    for (allow, run_id) in [
        (false, "loco-sparse-default"),
        (true, "loco-sparse-allowed"),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let root = write_loco_root(
            temp.path(),
            &ids[..FIXTURE_SAMPLES_PER_SET],
            &ids[FIXTURE_SAMPLES_PER_SET..],
            &["chr1"],
            &[],
            PARTIAL_COVERAGE,
        );
        let mut config = loco_scoped_config(temp.path(), &[("chr1", 100)], &root);
        config.allow_missing_loco_offsets = allow;
        pin(&mut config, run_id);
        execute_gwas_analysis(config.clone())
            .unwrap_or_else(|e| panic!("allow={allow}: a sparse partition must not fail: {e}"));
        assert_eq!(
            partition_pairs(Path::new(&config.output_path)),
            [(POP1.to_string(), QT.to_string())],
            "allow={allow}"
        );
        assert_eq!(
            loco_skip_causes(&config, run_id),
            [(
                POP2.to_string(),
                QT.to_string(),
                "below_min_samples".to_string()
            )],
            "allow={allow}"
        );
    }
}

/// pop2's partition exists, but its offsets are keyed on ids no pop2 sample
/// has. That is a missing offset: it fails by default and is
/// `no_sample_overlap` under the flag, never a sparse partition.
#[test]
fn offsets_keyed_on_other_sample_ids_are_a_missing_offset() {
    let ids = fixture_sample_ids();
    let foreign: Vec<String> = (0..FIXTURE_SAMPLES_PER_SET)
        .map(|i| format!("X{i}"))
        .collect();
    for (allow, run_id) in [
        (false, "loco-no-overlap-default"),
        (true, "loco-no-overlap-allowed"),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let root = write_loco_root(
            temp.path(),
            &ids[..FIXTURE_SAMPLES_PER_SET],
            &foreign,
            &["chr1"],
            &[],
            FIXTURE_SAMPLES_PER_SET,
        );
        let mut config = loco_scoped_config(temp.path(), &[("chr1", 100)], &root);
        config.allow_missing_loco_offsets = allow;
        pin(&mut config, run_id);
        let result = execute_gwas_analysis(config.clone());
        if allow {
            result.unwrap_or_else(|e| panic!("allowed gaps must not fail the run: {e}"));
            assert_eq!(
                loco_skip_causes(&config, run_id),
                [(
                    POP2.to_string(),
                    QT.to_string(),
                    "no_sample_overlap".to_string()
                )]
            );
        } else {
            let message = result.expect_err("no overlap fails by default").to_string();
            assert!(
                message.contains("sample set 'pop2', phenotype 'qt': none of the 30"),
                "{message}"
            );
        }
    }
}

/// Only pop1 has a LOCO root: pop2 is `search_path_empty` with the no-root
/// reason, fatal by default and recorded under the flag.
#[test]
fn a_set_with_no_root_beside_a_rooted_set_is_a_missing_offset() {
    let ids = fixture_sample_ids();
    for (allow, run_id) in [
        (false, "loco-no-root-default"),
        (true, "loco-no-root-allowed"),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let root = write_loco_root(
            temp.path(),
            &ids[..FIXTURE_SAMPLES_PER_SET],
            &ids[FIXTURE_SAMPLES_PER_SET..],
            &["chr1"],
            &[],
            FIXTURE_SAMPLES_PER_SET,
        );
        let mut config = loco_scoped_config(temp.path(), &[("chr1", 100)], &root);
        config.loco_root_config = crate::loco_offset_repo::LocoRootConfig::default()
            .add_override(POP1.to_string(), root.to_string_lossy().into_owned());
        config.allow_missing_loco_offsets = allow;
        pin(&mut config, run_id);
        let result = execute_gwas_analysis(config.clone());
        if allow {
            result.unwrap_or_else(|e| panic!("allowed gaps must not fail the run: {e}"));
            assert_eq!(
                partition_pairs(Path::new(&config.output_path)),
                [(POP1.to_string(), QT.to_string())]
            );
            assert_eq!(
                loco_skip_causes(&config, run_id),
                [(
                    POP2.to_string(),
                    QT.to_string(),
                    "search_path_empty".to_string()
                )]
            );
        } else {
            let message = result
                .expect_err("a rootless set fails by default")
                .to_string();
            assert!(message.contains("'pop2' has no LOCO root"), "{message}");
        }
    }
}

/// A batch step of the previous test's cohort analyzes pop2 alone and keeps
/// the cohort's pop1 override, so no set of the step has a root. It fails
/// by default and, under the flag, records pop2 as `search_path_empty`
/// like the unbatched run instead of scoring it uncorrected.
#[test]
fn a_batch_step_whose_only_set_is_rootless_matches_the_unbatched_run() {
    let ids = fixture_sample_ids();
    for (allow, run_id) in [
        (false, "loco-batch-step-default"),
        (true, "loco-batch-step-allowed"),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let root = write_loco_root(
            temp.path(),
            &ids[..FIXTURE_SAMPLES_PER_SET],
            &ids[FIXTURE_SAMPLES_PER_SET..],
            &["chr1"],
            &[],
            FIXTURE_SAMPLES_PER_SET,
        );
        let mut config = loco_scoped_config(temp.path(), &[("chr1", 100)], &root);
        config
            .cli_sample_sets
            .retain(|set| set.starts_with("pop2="));
        config.meta_min_cohorts = 1;
        config.loco_root_config = crate::loco_offset_repo::LocoRootConfig::default()
            .add_override(POP1.to_string(), root.to_string_lossy().into_owned());
        config.allow_missing_loco_offsets = allow;
        pin(&mut config, run_id);
        let result = execute_gwas_analysis(config.clone());
        assert!(
            partition_pairs(Path::new(&config.output_path)).is_empty(),
            "allow={allow}: pop2 is never scored without offsets"
        );
        if allow {
            result.unwrap_or_else(|e| panic!("allowed gaps must not fail the step: {e}"));
            assert_eq!(
                loco_skip_causes(&config, run_id),
                [(
                    POP2.to_string(),
                    QT.to_string(),
                    "search_path_empty".to_string()
                )]
            );
        } else {
            let message = result
                .expect_err("a rootless step fails by default")
                .to_string();
            assert!(message.contains("('pop2') has a LOCO root"), "{message}");
        }
    }
}

/// A binary-only `bt` config: offsets for `sets` under `<dir>/loco`, the
/// LOCO roots `roots` gives, and pop1 gated out by its case-count override.
fn gated_bt_config(
    dir: &Path,
    sets: &[&str],
    roots: impl FnOnce(&Path) -> crate::loco_offset_repo::LocoRootConfig,
    gate: empiroar_core::phenotype::CaseCountGate,
) -> GwasConfig {
    let ids = fixture_sample_ids();
    let root = dir.join("loco");
    for set in sets {
        let samples = if *set == POP1 {
            &ids[..FIXTURE_SAMPLES_PER_SET]
        } else {
            &ids[FIXTURE_SAMPLES_PER_SET..]
        };
        write_binary_offset_partition(&root, set, "chr1", samples);
    }
    let mut config = loco_scoped_config(dir, &[("chr1", 100)], &root);
    config.loco_root_config = roots(&root);
    write_binary_phenotype_column(dir);
    config.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec!["bt".to_string()]));
    config.trait_type = Some("binary".to_string());
    config.case_count_gate = gate;
    config
}

fn gate_pop1() -> empiroar_core::phenotype::CaseCountGate {
    empiroar_core::phenotype::CaseCountGate::from_pairs(None, [(POP1.to_string(), 1_000)])
}

fn pop1_root_only(root: &Path) -> crate::loco_offset_repo::LocoRootConfig {
    crate::loco_offset_repo::LocoRootConfig::default()
        .add_override(POP1.to_string(), root.to_string_lossy().into_owned())
}

/// The run uses LOCO because pop1 has a root, even when the case gate
/// leaves pop1 nothing to search: rootless pop2 is refused by default and
/// `search_path_empty` under the flag, never scored without offsets.
#[test]
fn a_rootless_set_is_refused_when_the_only_rooted_set_is_fully_gated() {
    for (allow, run_id) in [
        (false, "loco-gated-rooted-default"),
        (true, "loco-gated-rooted-allowed"),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let mut config = gated_bt_config(temp.path(), &[POP1], pop1_root_only, gate_pop1());
        config.allow_missing_loco_offsets = allow;
        pin(&mut config, run_id);
        let result = execute_gwas_analysis(config.clone());
        if allow {
            result.unwrap_or_else(|e| panic!("allowed gaps must not fail the run: {e}"));
            assert_eq!(
                loco_skip_causes(&config, run_id),
                [(
                    POP2.to_string(),
                    "bt".to_string(),
                    "search_path_empty".to_string()
                )]
            );
        } else {
            let message = result
                .expect_err("rootless pop2 is refused even when pop1 is fully gated")
                .to_string();
            assert!(message.contains("'pop2' has no LOCO root"), "{message}");
        }
        let pairs = partition_pairs(Path::new(&config.output_path));
        assert!(
            pairs.is_empty(),
            "allow={allow}: nothing is scored without offsets: {pairs:?}"
        );
    }
}

/// Every set rooted and every pair gated: a LOCO run with nothing listed
/// opens its scopes over no files and succeeds with no `loco_skip`.
#[test]
fn a_loco_run_whose_every_pair_is_gated_succeeds() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = gated_bt_config(
        temp.path(),
        &[POP1, POP2],
        |root| {
            crate::loco_offset_repo::LocoRootConfig::default()
                .with_global_default(root.to_string_lossy().into_owned())
        },
        empiroar_core::phenotype::CaseCountGate::from_pairs(Some(1_000), []),
    );
    pin(&mut config, "loco-all-gated");
    execute_gwas_analysis(config.clone())
        .unwrap_or_else(|e| panic!("a fully gated LOCO run must succeed: {e}"));
    assert!(partition_pairs(Path::new(&config.output_path)).is_empty());
    assert!(loco_skip_causes(&config, "loco-all-gated").is_empty());
}

/// A fully gated set's local root must exist, with or without the flag.
#[test]
fn a_fully_gated_set_with_a_missing_root_fails_the_run() {
    for (allow, run_id) in [
        (false, "loco-gated-missing-default"),
        (true, "loco-gated-missing-allowed"),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let mut config = gated_bt_config(
            temp.path(),
            &[POP2],
            |root| {
                crate::loco_offset_repo::LocoRootConfig::default()
                    .with_global_default(root.to_string_lossy().into_owned())
                    .add_override(
                        POP1.to_string(),
                        root.join("absent").to_string_lossy().into_owned(),
                    )
            },
            gate_pop1(),
        );
        config.allow_missing_loco_offsets = allow;
        pin(&mut config, run_id);
        let message = execute_gwas_analysis(config)
            .expect_err("a missing root fails the run")
            .to_string();
        assert!(
            message.contains("Failed to load LOCO offsets for 'pop1'")
                && message.contains("does not exist"),
            "allow={allow}: {message}"
        );
    }
}

/// A fully gated set is still checked against its root: pop1's override is
/// pop2's set directory, which fails the run although pop1 lists nothing.
#[test]
fn a_fully_gated_set_given_another_sets_directory_fails_the_run() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = gated_bt_config(
        temp.path(),
        &[POP1, POP2],
        |root| {
            crate::loco_offset_repo::LocoRootConfig::default()
                .with_global_default(root.to_string_lossy().into_owned())
                .add_override(
                    POP1.to_string(),
                    root.join("sample_set_id=pop2")
                        .to_string_lossy()
                        .into_owned(),
                )
        },
        gate_pop1(),
    );
    pin(&mut config, "loco-gated-wrong-dir");
    let message = execute_gwas_analysis(config)
        .expect_err("pop2's directory cannot serve pop1")
        .to_string();
    assert!(
        message.contains("Failed to load LOCO offsets for 'pop1'")
            && message.contains("'sample_set_id=pop2' directory"),
        "{message}"
    );
}

/// pop2's override is pop1's set directory. That is a configuration error,
/// with or without the flag: it would give pop2 pop1's offsets.
#[test]
fn a_set_directory_given_for_another_set_fails_the_run() {
    let ids = fixture_sample_ids();
    for (allow, run_id) in [
        (false, "loco-wrong-dir-default"),
        (true, "loco-wrong-dir-allowed"),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let root = write_loco_root(
            temp.path(),
            &ids[..FIXTURE_SAMPLES_PER_SET],
            &ids[FIXTURE_SAMPLES_PER_SET..],
            &["chr1"],
            &[],
            FIXTURE_SAMPLES_PER_SET,
        );
        let mut config = loco_scoped_config(temp.path(), &[("chr1", 100)], &root);
        config.loco_root_config = config.loco_root_config.add_override(
            POP2.to_string(),
            root.join("sample_set_id=pop1")
                .to_string_lossy()
                .into_owned(),
        );
        config.allow_missing_loco_offsets = allow;
        pin(&mut config, run_id);
        let message = execute_gwas_analysis(config)
            .expect_err("another set's directory is refused")
            .to_string();
        assert!(
            message.contains("Failed to load LOCO offsets for 'pop2'")
                && message.contains("'sample_set_id=pop1' directory"),
            "allow={allow}: {message}"
        );
    }
}

/// A root with pop1's full chr1 offsets and no `sample_set_id=pop2`
/// directory.
fn write_root_without_pop2(dir: &Path) -> PathBuf {
    let ids = fixture_sample_ids();
    let root = write_loco_root(
        dir,
        &ids[..FIXTURE_SAMPLES_PER_SET],
        &ids[FIXTURE_SAMPLES_PER_SET..],
        &["chr1"],
        &[],
        FIXTURE_SAMPLES_PER_SET,
    );
    std::fs::remove_dir_all(root.join(format!("sample_set_id={POP2}"))).expect("drop pop2");
    root
}

/// The `(sample_set_id, phenotype_id, cause)` of each `loco_skip` record,
/// deduplicated across chromosomes.
fn loco_skip_causes(config: &GwasConfig, run_id: &str) -> Vec<(String, String, String)> {
    let path = Path::new(&config.output_path)
        .join("metadata")
        .join(format!("gwas_run__{run_id}.jsonl"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let json: serde_json::Value = serde_json::from_slice(&bytes).expect("sidecar json");
    let mut causes: Vec<(String, String, String)> = json["analysis_specific"]["error_summary"]
        ["failures"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter(|record| record["kind"] == "loco_skip")
        .map(|record| {
            let text = |value: &serde_json::Value| value.as_str().unwrap_or_default().to_string();
            (
                text(&record["work_unit"]["sample_set_id"]),
                text(&record["work_unit"]["phenotype_id"]),
                text(&record["payload"]["cause"]),
            )
        })
        .collect();
    causes.sort();
    causes.dedup();
    causes
}

/// The lifecycle fixture writes only `qt`. Binary LOCO coverage looks up
/// `bt`, so this test adds an alternating case/control column beside it.
fn write_binary_phenotype_column(dir: &Path) {
    use polars::prelude::*;

    let path = dir.join("phenotypes").join("phenotypes.parquet");
    let mut frame = ParquetReader::new(std::fs::File::open(&path).expect("open phenotypes"))
        .finish()
        .expect("read phenotypes");
    let n = frame.height();
    let bt: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i % 2 == 0))).collect();
    frame
        .with_column(Series::new("bt".into(), bt).into())
        .expect("add bt");
    let mut file = std::fs::File::create(&path).expect("rewrite phenotypes");
    ParquetWriter::new(&mut file)
        .finish(&mut frame)
        .expect("write phenotypes");
}

/// Write one `phenotype_id=bt` offset partition. The quantitative fixture
/// writer only emits `qt`, and binary LOCO coverage looks up `bt`.
fn write_binary_offset_partition(root: &Path, sample_set: &str, chrom: &str, covered: &[String]) {
    use polars::prelude::*;

    let sample_set_segment =
        empiroar_storage::partition_encoding::build_partition_segment("sample_set_id", sample_set)
            .expect("sample set segment");
    let phenotype_segment =
        empiroar_storage::partition_encoding::build_partition_segment("phenotype_id", "bt")
            .expect("phenotype segment");
    let chrom_segment =
        empiroar_storage::partition_encoding::build_partition_segment("chrom", chrom)
            .expect("chrom segment");
    let leaf = root
        .join(sample_set_segment)
        .join(chrom_segment)
        .join(phenotype_segment);
    std::fs::create_dir_all(&leaf).expect("binary offset partition");
    let offsets: Vec<f64> = covered
        .iter()
        .enumerate()
        .map(|(i, _)| 0.1 * ((i % 7) as f64))
        .collect();
    let mut frame = df!(
        "sample_id" => covered.to_vec(),
        "loco_offset" => offsets,
    )
    .expect("binary offset frame");
    let mut file =
        std::fs::File::create(leaf.join("offsets.parquet")).expect("create binary offsets");
    ParquetWriter::new(&mut file)
        .finish(&mut frame)
        .expect("write binary offsets");
}

/// pop2's ancestry is the full 30-sample set. Eight of those samples have
/// a finite offset: below the previous hardcoded coverage floor of 10 and
/// at or above the omitted floor of 3. Eight is also below the binary
/// null-model minimum of 10, so a pair that clears coverage still writes
/// no row. The coverage decision is the ledger kind: `loco_skip` under
/// floor 10, and a null-model failure under floor 3.
#[test]
fn eight_finite_binary_offsets_follow_the_configured_coverage_floor() {
    let ids = fixture_sample_ids();
    let pop2 = &ids[FIXTURE_SAMPLES_PER_SET..];
    for (floor, run_id, expect_loco_skip) in [
        (10u32, "loco-bt-floor-10", true),
        (3, "loco-bt-floor-3", false),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let root = write_loco_root(
            temp.path(),
            &ids[..FIXTURE_SAMPLES_PER_SET],
            pop2,
            &["chr1"],
            &[],
            FIXTURE_SAMPLES_PER_SET,
        );
        write_binary_offset_partition(&root, POP1, "chr1", &ids[..FIXTURE_SAMPLES_PER_SET]);
        write_binary_offset_partition(&root, POP2, "chr1", &pop2[..8]);
        let mut config = loco_scoped_config(temp.path(), &[("chr1", 100)], &root);
        write_binary_phenotype_column(temp.path());
        config.phenotype_plan =
            empiroar_core::PhenotypePlan::from_requested(Some(vec!["bt".to_string()]));
        config.trait_type = Some("binary".to_string());
        config.quantitative_sample_floor =
            empiroar_core::phenotype::QuantitativeSampleFloor::try_from_flag(floor).unwrap();
        pin(&mut config, run_id);
        execute_gwas_analysis(config.clone())
            .unwrap_or_else(|err| panic!("binary floor {floor} must succeed: {err}"));
        let failures = failure_kinds(&config, run_id);
        let skipped =
            failures.contains(&(POP2.to_string(), "bt".to_string(), "loco_skip".to_string()));
        assert_eq!(
            skipped, expect_loco_skip,
            "floor {floor}: loco_skip={skipped}, failures={failures:?}"
        );
        let null_model_failed = failures.iter().any(|(sample_set, phenotype, kind)| {
            sample_set == POP2 && phenotype == "bt" && kind == "standard_null_model_fit_failed"
        });
        assert_eq!(
            null_model_failed, !expect_loco_skip,
            "floor {floor}: a cleared coverage floor reaches the null model, failures={failures:?}"
        );
    }
}

/// Five finite offsets are below an explicit floor of 10 and at or above
/// the omitted floor of 3. The same pair is `loco_skip` only under 10.
#[test]
fn five_finite_offsets_are_loco_skip_under_floor_10_and_kept_under_3() {
    let ids = fixture_sample_ids();
    for (floor, run_id, expect_pop2) in [(10u32, "loco-floor-10", false), (3, "loco-floor-3", true)]
    {
        let temp = tempfile::tempdir().unwrap();
        let root = write_loco_root(
            temp.path(),
            &ids[..FIXTURE_SAMPLES_PER_SET],
            &ids[FIXTURE_SAMPLES_PER_SET..],
            &["chr1"],
            &[],
            5,
        );
        let mut config = loco_scoped_config(temp.path(), &[("chr1", 100)], &root);
        config.quantitative_sample_floor =
            empiroar_core::phenotype::QuantitativeSampleFloor::try_from_flag(floor).unwrap();
        pin(&mut config, run_id);
        execute_gwas_analysis(config.clone())
            .unwrap_or_else(|err| panic!("floor {floor} must succeed: {err}"));
        let pairs = partition_pairs(Path::new(&config.output_path));
        let pop2 = pairs.contains(&(POP2.to_string(), QT.to_string()));
        assert_eq!(
            pop2, expect_pop2,
            "floor {floor}: pop2/qt present={pop2}, pairs={pairs:?}"
        );
        let failures = failure_kinds(&config, run_id);
        let skipped =
            failures.contains(&(POP2.to_string(), QT.to_string(), "loco_skip".to_string()));
        assert_eq!(!expect_pop2, skipped, "floor {floor}: {failures:?}");
    }
}

/// A conditional-style round loop shares one LOCO cache: after round 1
/// loads the (resolved) scope, round 2 must be served from the cache
/// even after every offset file on disk is poisoned.
#[test]
fn repeated_rounds_reuse_loaded_offsets_without_rereading() {
    let temp = tempfile::tempdir().unwrap();
    let ids = fixture_sample_ids();
    let root = write_loco_root(
        temp.path(),
        &ids[..FIXTURE_SAMPLES_PER_SET],
        &ids[FIXTURE_SAMPLES_PER_SET..],
        &["chr1"],
        &[],
        PARTIAL_COVERAGE,
    );
    let mut config = loco_scoped_config(temp.path(), &[("chr1", 100)], &root);
    let handles = SharedRunHandles::default();

    config.output_path = temp.path().join("round1").display().to_string();
    config.working_dir = temp.path().join("round1-staging").display().to_string();
    pin(&mut config, "loco-reuse-r1");
    execute_gwas_analysis_with_shared_handles(config.clone(), handles.clone())
        .unwrap_or_else(|e| panic!("round 1 must load the scoped offsets: {e}"));

    // Any re-read now fails; only the cached offsets can serve round 2.
    poison_every_partition(&root);

    config.output_path = temp.path().join("round2").display().to_string();
    config.working_dir = temp.path().join("round2-staging").display().to_string();
    pin(&mut config, "loco-reuse-r2");
    execute_gwas_analysis_with_shared_handles(config.clone(), handles)
        .unwrap_or_else(|e| panic!("round 2 must reuse the cached offsets: {e}"));

    // The reused repository keeps round 1's semantics: fully covered
    // pop1 analyzed, partially covered pop2 loco-skipped.
    let pairs = partition_pairs(Path::new(&config.output_path));
    assert!(
        pairs.contains(&(POP1.to_string(), QT.to_string())),
        "reused offsets must still analyze pop1/qt: {pairs:?}"
    );
    assert!(
        !pairs.contains(&(POP2.to_string(), QT.to_string())),
        "reused offsets must still loco-skip pop2/qt: {pairs:?}"
    );
}

/// A round whose (resolved) scope differs from the cached entry must
/// reload rather than answer from the previous round's offsets: adding
/// chr2 — whose root partition is poisoned — must fail round 2 by
/// genuinely opening chr2, where a stale reuse would have succeeded.
#[test]
fn a_changed_scope_reloads_rather_than_reusing_the_previous_round() {
    let temp = tempfile::tempdir().unwrap();
    let ids = fixture_sample_ids();
    let root = write_loco_root(
        temp.path(),
        &ids[..FIXTURE_SAMPLES_PER_SET],
        &ids[FIXTURE_SAMPLES_PER_SET..],
        &["chr1"],
        &["chr2"],
        PARTIAL_COVERAGE,
    );
    let mut config = loco_scoped_config(temp.path(), &[("chr1", 100), ("chr2", 500)], &root);
    let handles = SharedRunHandles::default();

    config.chromosomes = vec!["chr1".to_string()];
    config.output_path = temp.path().join("round1").display().to_string();
    config.working_dir = temp.path().join("round1-staging").display().to_string();
    pin(&mut config, "loco-reload-r1");
    execute_gwas_analysis_with_shared_handles(config.clone(), handles.clone())
        .unwrap_or_else(|e| panic!("the chr1-scoped round must succeed: {e}"));

    config.chromosomes = vec!["chr1".to_string(), "chr2".to_string()];
    config.output_path = temp.path().join("round2").display().to_string();
    config.working_dir = temp.path().join("round2-staging").display().to_string();
    pin(&mut config, "loco-reload-r2");
    let error = execute_gwas_analysis_with_shared_handles(config, handles)
        .expect_err("the widened scope must reload and genuinely open the poisoned chr2");
    assert!(
        error.to_string().contains("chrom=chr2/"),
        "the reload must fail inside the LOCO loader on the decoy, got: {error}"
    );
}

/// `(sample_set_id, genetic_entity_id, beta)` of every written row, sorted.
fn written_betas(root: &Path) -> Vec<(String, String, Option<f64>)> {
    use polars::prelude::*;
    let mut rows = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if !is_result_leaf(root, &path) {
                continue;
            }
            let sample_set = path
                .components()
                .find_map(|part| {
                    part.as_os_str()
                        .to_string_lossy()
                        .strip_prefix("sample_set_id=")
                        .map(str::to_string)
                })
                .unwrap_or_default();
            let frame = ParquetReader::new(std::fs::File::open(&path).unwrap())
                .finish()
                .unwrap();
            let variants = frame.column("genetic_entity_id").unwrap().str().unwrap();
            let betas = frame.column("beta").unwrap().f32().unwrap();
            for index in 0..frame.height() {
                rows.push((
                    sample_set.clone(),
                    variants.get(index).unwrap_or_default().to_string(),
                    betas.get(index).map(f64::from),
                ));
            }
        }
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    rows
}

/// A region-scoped round with LOCO, as `gwas-conditional` runs one, returns
/// the rows a persisted run of the same request writes: both runs scan
/// through one sink path, and the region keeps one chr1 variant per set.
#[test]
fn a_region_scoped_sample_set_round_with_loco_matches_a_persisted_run() {
    let temp = tempfile::tempdir().unwrap();
    let ids = fixture_sample_ids();
    let root = write_loco_root(
        temp.path(),
        &ids[..FIXTURE_SAMPLES_PER_SET],
        &ids[FIXTURE_SAMPLES_PER_SET..],
        &["chr1", "chr2"],
        &[],
        FIXTURE_SAMPLES_PER_SET,
    );
    let mut config = loco_scoped_config(temp.path(), &[("chr1", 100), ("chr2", 500)], &root);
    config.regional_analyses = vec![empiroar_identity::variant_utils::RegionalInterval {
        chromosome: "chr1".to_string(),
        start_pos: 100,
        end_pos: 100,
    }];
    config.chromosomes = vec!["chr1".to_string()];
    pin(&mut config, "loco-region-disk");
    execute_gwas_analysis(config.clone()).expect("persisted region");
    let persisted = written_betas(Path::new(&config.output_path));
    assert_eq!(
        persisted
            .iter()
            .map(|(set, variant, _)| (set.as_str(), variant.as_str()))
            .collect::<Vec<_>>(),
        [(POP1, "chr1:100:A:G"), (POP2, "chr1:100:A:G")],
        "the region keeps one variant per set: {persisted:?}"
    );

    let mut memory = config;
    memory.return_results_in_memory = true;
    memory.output_path = temp.path().join("region-memory").display().to_string();
    memory.working_dir = temp.path().join("region-memory-work").display().to_string();
    pin(&mut memory, "loco-region-memory");
    let mut returned: Vec<(String, String, Option<f64>)> = execute_gwas_analysis(memory)
        .expect("in-memory region")
        .expect("rows")
        .iter()
        .map(|row| {
            (
                row.sample_set_id.to_string(),
                row.variant_phenotype_pair.variant_id.to_string(),
                row.beta.map(f64::from),
            )
        })
        .collect();
    returned.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    assert_eq!(returned, persisted);
}
