//! Write-mode contract for `grm` and the scattered-GRM gather.
//!
//! A refusal lands before compute (or, for the gather, before any part is
//! read) and leaves every byte under the output root, the run-metadata
//! sidecars included, as it was. Refusals that must precede the input are
//! proven by pointing the run at a dataset that does not exist.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::path::{Path, PathBuf};

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genetic_utils::{
    gather_scattered_sparse, run_grm, GrmComputeMode, GrmConfig, GrmOutputFormat,
};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_runtime::run_metadata::{RunAnnotations, RunId};
use empiroar_storage::WriteMode;

const MISSING_INPUT: &str = "/nonexistent/empiroar-grm-write-mode/dataset.roar";
const N_SAMPLES: usize = 20;

fn build_dataset(dir: &Path) -> String {
    let sample_ids: Vec<String> = (0..N_SAMPLES).map(|i| format!("S{i:04}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..60)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + v as u32));
            for s in 0..N_SAMPLES {
                let src = if s == 1 { 0 } else { s };
                match (src * 3 + v * 7) % 5 {
                    0 | 1 => {}
                    2 | 3 => {
                        g.hets.add(s as u32);
                    }
                    _ => {
                        g.encoded_homs.add(s as u32);
                    }
                }
            }
            g
        })
        .collect();
    let path = dir.join("dataset.roar").to_str().unwrap().to_string();
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(&path)
        .description("grm write-mode fixture")
        .rows_per_batch(8)
        .batches_per_file(1)
        .build()
        .expect("build dataset");
    path
}

fn sample_ids(dataset: &str) -> Vec<String> {
    ParquetGenotypeRepository::new(dataset)
        .expect("repo")
        .metadata
        .sample_ids
        .clone()
}

fn config(dataset: &str, out: &Path, formats: &[GrmOutputFormat]) -> GrmConfig {
    let mut cfg = GrmConfig::with_required_paths(dataset, out.to_str().unwrap());
    cfg.block_size = 16;
    cfg.min_maf = 0.0;
    cfg.band_size = 8;
    cfg.sample_set_id = "EUR".to_string();
    cfg.output_formats = formats.iter().copied().collect::<BTreeSet<_>>();
    cfg
}

fn with_run_id(mut cfg: GrmConfig, run_id: &str) -> GrmConfig {
    cfg.annotations = RunAnnotations {
        run_id: Some(RunId::parse(run_id).unwrap()),
        ..RunAnnotations::default()
    };
    cfg
}

/// GCTA flat scatter part `part` of `num_parts`: dense `gcta-bin`, no cutoff.
fn gcta_bin_part(dataset: &str, out: &Path, part: usize, num_parts: usize) -> GrmConfig {
    let mut cfg = config(dataset, out, &[GrmOutputFormat::GctaBin]);
    cfg.compute_mode = GrmComputeMode::Dense;
    cfg.relatedness_cutoff = None;
    cfg.grm_part = Some((part, num_parts));
    cfg
}

/// Tiled screen-refine parquet part `part` of `num_parts`.
fn parquet_part(dataset: &str, out: &Path, part: usize, num_parts: usize) -> GrmConfig {
    let mut cfg = config(dataset, out, &[GrmOutputFormat::Parquet]);
    cfg.grm_part = Some((part, num_parts));
    cfg
}

fn scatter(dataset: &str, out: &Path, parts: &[usize], num_parts: usize) {
    for &part in parts {
        run_grm(parquet_part(dataset, out, part, num_parts))
            .unwrap_or_else(|e| panic!("part {part}/{num_parts}: {e}"));
    }
}

/// Every file under `root`, with its bytes. Missing roots snapshot empty.
fn snapshot(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn walk(dir: &Path, root: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(&path, root, out);
            } else {
                let bytes = std::fs::read(&path).unwrap();
                out.insert(path.strip_prefix(root).unwrap().to_path_buf(), bytes);
            }
        }
    }
    let mut files = BTreeMap::new();
    walk(root, root, &mut files);
    files
}

fn gather(
    grm_input: &Path,
    output: &Path,
    mode: WriteMode,
    ids: impl FnOnce() -> Result<Vec<String>, Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    gather_scattered_sparse(
        grm_input.to_str().unwrap(),
        output.to_str().unwrap(),
        "EUR",
        &[GrmOutputFormat::GctaSp, GrmOutputFormat::SaigeMtx],
        mode,
        ids,
    )
    .map(|_| ())
}

fn never_read() -> Result<Vec<String>, Box<dyn Error>> {
    panic!("the source dataset must not be opened")
}

#[test]
fn a_fresh_run_id_into_an_occupied_parquet_and_saige_output_is_refused_before_compute() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("out");
    let formats = [GrmOutputFormat::Parquet, GrmOutputFormat::SaigeMtx];
    run_grm(with_run_id(config(&dataset, &out, &formats), "first")).unwrap();
    let before = snapshot(&out);

    let err = run_grm(with_run_id(config(MISSING_INPUT, &out, &formats), "second"))
        .expect_err("an occupied output must be refused")
        .to_string();

    assert!(err.contains("EUR.sparseGRM.mtx"), "{err}");
    assert!(err.contains("sample_set_id=EUR"), "{err}");
    assert_eq!(snapshot(&out), before, "no result or sidecar byte changes");
}

#[test]
fn skip_with_a_flat_format_is_refused_before_the_repository_opens() {
    let tmp = tempfile::tempdir().unwrap();
    let cases: [(&[GrmOutputFormat], &str); 4] = [
        (&[GrmOutputFormat::SaigeMtx], "saige-mtx"),
        (&[GrmOutputFormat::GctaSp], "gcta-sp"),
        (
            &[GrmOutputFormat::Parquet, GrmOutputFormat::SaigeMtx],
            "saige-mtx",
        ),
        (&[GrmOutputFormat::GctaBin], "gcta-bin"),
    ];
    for (formats, named) in cases {
        let out = tmp.path().join(named);
        let mut cfg = config(MISSING_INPUT, &out, formats);
        if formats.contains(&GrmOutputFormat::GctaBin) {
            cfg.compute_mode = GrmComputeMode::Dense;
            cfg.relatedness_cutoff = None;
        }
        cfg.write_mode = WriteMode::AppendSkipExisting;

        let err = run_grm(cfg).expect_err("skip must be refused").to_string();

        assert_eq!(
            err,
            format!(
                "grm: --write-mode append-skip-existing is not supported for \
                 --output-formats {named}; supported: error-if-exists, overwrite"
            )
        );
        assert!(!out.exists(), "{named}: nothing is created");
    }
}

#[test]
fn overwrite_replaces_every_member_of_a_flat_fileset() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("out");
    let formats = [GrmOutputFormat::SaigeMtx, GrmOutputFormat::GctaSp];
    run_grm(config(&dataset, &out, &formats)).unwrap();
    let fresh = snapshot(&out.join("grm"));
    for name in fresh.keys() {
        std::fs::write(out.join("grm").join(name), b"stale").unwrap();
    }

    let mut rerun = config(&dataset, &out, &formats);
    rerun.write_mode = WriteMode::Overwrite;
    run_grm(rerun).unwrap();

    assert_eq!(snapshot(&out.join("grm")), fresh);
}

#[test]
fn a_gcta_scatter_part_over_an_existing_grm_id_writes_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("out");
    std::fs::create_dir_all(out.join("grm")).unwrap();
    std::fs::write(out.join("grm").join("EUR.part_2_1.grm.id"), b"stale").unwrap();
    let before = snapshot(&out);

    let err = run_grm(gcta_bin_part(MISSING_INPUT, &out, 1, 2))
        .expect_err("an existing member must be refused")
        .to_string();

    assert!(err.contains("EUR.part_2_1.grm.id"), "{err}");
    assert_eq!(snapshot(&out), before);
}

#[test]
fn skip_leaves_a_complete_scatter_part_untouched_without_computing_it() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("out");
    run_grm(gcta_bin_part(&dataset, &out, 1, 2)).unwrap();
    let before = snapshot(&out.join("grm"));

    let mut rerun = with_run_id(gcta_bin_part(MISSING_INPUT, &out, 1, 2), "skip");
    rerun.write_mode = WriteMode::AppendSkipExisting;
    run_grm(rerun).expect("a complete part is skipped without opening the input");

    assert_eq!(snapshot(&out.join("grm")), before);
}

#[test]
fn skip_refuses_a_partial_scatter_part() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("out");
    run_grm(gcta_bin_part(&dataset, &out, 1, 2)).unwrap();
    std::fs::remove_file(out.join("grm").join("EUR.part_2_1.grm.N.bin")).unwrap();
    let before = snapshot(&out);

    let mut rerun = with_run_id(gcta_bin_part(MISSING_INPUT, &out, 1, 2), "skip");
    rerun.write_mode = WriteMode::AppendSkipExisting;
    let err = run_grm(rerun)
        .expect_err("a partial part must be refused")
        .to_string();

    assert!(err.contains("EUR.part_2_1.grm.N.bin"), "{err}");
    assert_eq!(snapshot(&out), before);
}

#[test]
fn a_tiled_run_with_another_part_count_is_refused_naming_the_marker() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("out");
    scatter(&dataset, &out, &[1], 4);
    let marker = out.join("grm/sample_set_id=EUR/_grm_parts.json");
    let recorded: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&marker).unwrap()).unwrap();
    assert_eq!(recorded, serde_json::json!({"num_parts": 4}));
    let before = snapshot(&out);

    let err = run_grm(with_run_id(parquet_part(MISSING_INPUT, &out, 2, 2), "k2"))
        .expect_err("K=2 over a K=4 scatter must be refused")
        .to_string();

    assert!(err.contains("_grm_parts.json"), "{err}");
    assert!(err.contains("num_parts 4"), "{err}");
    assert!(err.contains("2 of 2"), "{err}");
    assert_eq!(snapshot(&out), before);
}

#[test]
fn skip_refuses_existing_parts_that_record_no_part_count() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("out");
    scatter(&dataset, &out, &[1], 2);
    std::fs::remove_file(out.join("grm/sample_set_id=EUR/_grm_parts.json")).unwrap();
    let before = snapshot(&out);

    let mut rerun = with_run_id(parquet_part(MISSING_INPUT, &out, 2, 2), "skip");
    rerun.write_mode = WriteMode::AppendSkipExisting;
    let err = run_grm(rerun)
        .expect_err("marker-less parts must be refused")
        .to_string();

    assert!(err.contains("_grm_parts.json"), "{err}");
    assert_eq!(snapshot(&out), before);
}

#[test]
fn gather_refuses_parts_that_record_no_part_count() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let parts = tmp.path().join("parts");
    scatter(&dataset, &parts, &[1, 2], 2);
    std::fs::remove_file(parts.join("grm/sample_set_id=EUR/_grm_parts.json")).unwrap();
    let gathered = tmp.path().join("gathered");

    let err = gather(&parts, &gathered, WriteMode::ErrorIfExists, || {
        Ok(sample_ids(&dataset))
    })
    .expect_err("marker-less parts must be refused")
    .to_string();

    assert!(err.contains("_grm_parts.json"), "{err}");
    assert!(err.contains("rerun"), "the remedy is named: {err}");
    assert!(!gathered.exists());
}

#[test]
fn gather_refuses_a_missing_part_and_a_part_beyond_the_recorded_count() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let parts = tmp.path().join("parts");
    scatter(&dataset, &parts, &[1, 3], 3);
    let gathered = tmp.path().join("gathered");

    let missing = gather(&parts, &gathered, WriteMode::ErrorIfExists, || {
        Ok(sample_ids(&dataset))
    })
    .expect_err("a missing part must be refused")
    .to_string();
    assert!(missing.contains("missing grm_part=2"), "{missing}");

    scatter(&dataset, &parts, &[2], 3);
    let sample_dir = parts.join("grm/sample_set_id=EUR");
    std::fs::create_dir_all(sample_dir.join("grm_part=4")).unwrap();
    std::fs::copy(
        sample_dir.join("grm_part=1/part-00000000.parquet"),
        sample_dir.join("grm_part=4/part-00000000.parquet"),
    )
    .unwrap();
    let beyond = gather(&parts, &gathered, WriteMode::ErrorIfExists, || {
        Ok(sample_ids(&dataset))
    })
    .expect_err("a part beyond K must be refused")
    .to_string();
    assert!(beyond.contains("grm_part=4"), "{beyond}");
    assert!(!gathered.exists());
}

#[test]
fn rerunning_gather_refuses_before_reading_parts_and_overwrite_replaces() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let parts = tmp.path().join("parts");
    scatter(&dataset, &parts, &[1, 2], 2);
    let gathered = tmp.path().join("gathered");
    gather(&parts, &gathered, WriteMode::ErrorIfExists, || {
        Ok(sample_ids(&dataset))
    })
    .unwrap();
    let fresh = snapshot(&gathered);

    let missing_parts = tmp.path().join("no-parts");
    let err = gather(
        &missing_parts,
        &gathered,
        WriteMode::ErrorIfExists,
        never_read,
    )
    .expect_err("an existing gather target must be refused")
    .to_string();
    assert!(err.contains("EUR.grm.sp"), "{err}");
    assert!(err.contains("EUR.sparseGRM.mtx"), "{err}");
    assert_eq!(snapshot(&gathered), fresh);

    for name in fresh.keys() {
        std::fs::write(gathered.join(name), b"stale").unwrap();
    }
    gather(&parts, &gathered, WriteMode::Overwrite, || {
        Ok(sample_ids(&dataset))
    })
    .unwrap();
    assert_eq!(
        snapshot(&gathered),
        fresh,
        "overwrite replaces every member"
    );

    let fresh_output = tmp.path().join("never");
    let skip = gather(
        &missing_parts,
        &fresh_output,
        WriteMode::AppendSkipExisting,
        never_read,
    )
    .expect_err("skip must be refused")
    .to_string();
    assert_eq!(
        skip,
        "grm-gather: --write-mode append-skip-existing is not supported for a gathered \
         GRM fileset; supported: error-if-exists, overwrite"
    );
    assert!(!fresh_output.exists());
}

fn sample_set_entries(out: &Path) -> BTreeSet<String> {
    std::fs::read_dir(out.join("grm/sample_set_id=EUR"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect()
}

#[test]
fn a_whole_result_run_into_a_tiled_sample_set_is_refused_or_replaces_it_whole() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("out");
    scatter(&dataset, &out, &[1, 2], 2);
    let before = snapshot(&out);
    let whole = |input: &str, mode: WriteMode| {
        let mut cfg = with_run_id(config(input, &out, &[GrmOutputFormat::Parquet]), "whole");
        cfg.write_mode = mode;
        run_grm(cfg)
    };

    let err = whole(MISSING_INPUT, WriteMode::ErrorIfExists)
        .expect_err("a tiled sample set is an existing output")
        .to_string();
    assert!(err.contains("sample_set_id=EUR"), "{err}");
    let err = whole(MISSING_INPUT, WriteMode::AppendSkipExisting)
        .expect_err("skip cannot keep tiled parts as a whole result")
        .to_string();
    assert!(err.contains("grm_part"), "{err}");
    assert_eq!(snapshot(&out), before);

    whole(&dataset, WriteMode::Overwrite).unwrap();
    assert_eq!(
        sample_set_entries(&out),
        BTreeSet::from(["part-00000000.parquet".to_string()]),
        "overwrite replaces the tiled parts with the whole result"
    );
}

/// Dense tiled parquet part `part` of `num_parts`, `band_rows` rows per band file.
fn dense_part(
    dataset: &str,
    out: &Path,
    (part, num_parts): (usize, usize),
    band_rows: usize,
) -> GrmConfig {
    let mut cfg = config(dataset, out, &[GrmOutputFormat::Parquet]);
    cfg.compute_mode = GrmComputeMode::Dense;
    cfg.grm_band_rows = band_rows;
    cfg.grm_part = Some((part, num_parts));
    cfg
}

/// The `(i, j)` cells of a gathered `.grm.sp`.
fn gathered_cells(gathered: &Path) -> BTreeSet<(usize, usize)> {
    std::fs::read_to_string(gathered.join("grm/EUR.grm.sp"))
        .unwrap()
        .lines()
        .map(|line| {
            let mut fields = line.split('\t');
            let i = fields.next().unwrap().parse().unwrap();
            let j = fields.next().unwrap().parse().unwrap();
            (i, j)
        })
        .collect()
}

#[test]
fn a_tiled_part_into_a_whole_result_sample_set_is_refused_under_every_mode() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("out");
    run_grm(config(&dataset, &out, &[GrmOutputFormat::Parquet])).unwrap();
    let before = snapshot(&out);

    for mode in [
        WriteMode::ErrorIfExists,
        WriteMode::Overwrite,
        WriteMode::AppendSkipExisting,
    ] {
        let mut cfg = with_run_id(dense_part(MISSING_INPUT, &out, (1, 1), 8192), "tiled");
        cfg.grm_part = None;
        cfg.write_mode = mode;
        let err = run_grm(cfg)
            .expect_err("a part beside a whole result must be refused")
            .to_string();
        assert!(err.contains("part-00000000.parquet"), "{mode}: {err}");
        assert_eq!(snapshot(&out), before, "{mode}");
    }
}

#[test]
fn an_interrupted_multi_band_part_is_refused_by_skip_and_by_the_gather() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let parts = tmp.path().join("parts");
    for part in 1..=2 {
        run_grm(dense_part(&dataset, &parts, (part, 2), 4)).unwrap();
    }
    let part_dir = parts.join("grm/sample_set_id=EUR/grm_part=2");
    let mut bands: Vec<PathBuf> = std::fs::read_dir(&part_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "parquet"))
        .collect();
    bands.sort();
    assert!(bands.len() >= 2, "part 2 must span several band files");
    // An interruption leaves the first bands and no completion marker.
    std::fs::remove_file(bands.last().unwrap()).unwrap();
    std::fs::remove_file(part_dir.join("_part_complete.json")).unwrap();
    let before = snapshot(&parts);

    let mut rerun = with_run_id(dense_part(MISSING_INPUT, &parts, (2, 2), 4), "skip");
    rerun.write_mode = WriteMode::AppendSkipExisting;
    let err = run_grm(rerun)
        .expect_err("an unfinished part must not be skipped")
        .to_string();
    assert!(err.contains("_part_complete.json"), "{err}");
    assert!(err.contains("--write-mode overwrite"), "{err}");
    assert_eq!(snapshot(&parts), before);

    let gathered = tmp.path().join("gathered");
    let err = gather(&parts, &gathered, WriteMode::ErrorIfExists, never_read)
        .expect_err("an unfinished part must not be gathered")
        .to_string();
    assert!(err.contains("grm_part=2"), "{err}");
    assert!(!gathered.exists());

    let mut recover = with_run_id(dense_part(&dataset, &parts, (2, 2), 4), "recover");
    recover.write_mode = WriteMode::Overwrite;
    run_grm(recover).expect("overwrite recomputes the unfinished part");
    gather(&parts, &gathered, WriteMode::ErrorIfExists, || {
        Ok(sample_ids(&dataset))
    })
    .expect("the recovered scatter gathers");
}

#[test]
fn a_gathered_scatter_with_zero_band_dense_parts_holds_every_cell() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let num_parts = N_SAMPLES + 2;
    let scattered = tmp.path().join("scattered");
    for part in 1..=num_parts {
        run_grm(dense_part(&dataset, &scattered, (part, num_parts), 4)).unwrap();
    }
    let single = tmp.path().join("single");
    run_grm(dense_part(&dataset, &single, (1, 1), 4)).unwrap();
    let completion: serde_json::Value = serde_json::from_slice(
        &std::fs::read(scattered.join(format!(
            "grm/sample_set_id=EUR/grm_part={num_parts}/_part_complete.json"
        )))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(completion["files"], 1, "a zero-band part writes one file");
    assert_eq!(completion["cells"], 0);

    let ids = || Ok(sample_ids(&dataset));
    gather(
        &scattered,
        &tmp.path().join("g_scattered"),
        WriteMode::ErrorIfExists,
        ids,
    )
    .unwrap();
    gather(
        &single,
        &tmp.path().join("g_single"),
        WriteMode::ErrorIfExists,
        || Ok(sample_ids(&dataset)),
    )
    .unwrap();

    assert_eq!(
        gathered_cells(&tmp.path().join("g_scattered")),
        gathered_cells(&tmp.path().join("g_single"))
    );
}

#[test]
fn a_part_whose_input_fails_to_open_does_not_pin_the_part_count() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("out");

    run_grm(parquet_part(MISSING_INPUT, &out, 1, 4)).expect_err("the input does not exist");
    assert!(!out.join("grm/sample_set_id=EUR/_grm_parts.json").exists());

    scatter(&dataset, &out, &[1], 2);
    let recorded: serde_json::Value = serde_json::from_slice(
        &std::fs::read(out.join("grm/sample_set_id=EUR/_grm_parts.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(recorded, serde_json::json!({"num_parts": 2}));
}

#[test]
fn skip_refuses_a_scatter_part_whose_bin_was_cut_short() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("out");
    run_grm(gcta_bin_part(&dataset, &out, 1, 2)).unwrap();
    let bin = out.join("grm/EUR.part_2_1.grm.bin");
    let full = std::fs::read(&bin).unwrap();
    std::fs::write(&bin, &full[..full.len() / 2]).unwrap();
    let before = snapshot(&out);

    let mut rerun = with_run_id(gcta_bin_part(MISSING_INPUT, &out, 1, 2), "skip");
    rerun.write_mode = WriteMode::AppendSkipExisting;
    let err = run_grm(rerun)
        .expect_err("a cut .grm.bin must not be kept")
        .to_string();

    assert!(err.contains("EUR.part_2_1.grm.bin"), "{err}");
    assert!(err.contains("--write-mode overwrite"), "{err}");
    assert_eq!(snapshot(&out), before);
}

#[test]
fn skip_refuses_a_scatter_part_whose_overwrite_was_interrupted() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("out");
    run_grm(gcta_bin_part(&dataset, &out, 1, 2)).unwrap();
    // An overwrite removes .grm.id first and was killed after its new .grm.bin.
    std::fs::remove_file(out.join("grm/EUR.part_2_1.grm.id")).unwrap();
    std::fs::write(out.join("grm/EUR.part_2_1.grm.bin"), [0u8; 16]).unwrap();
    let before = snapshot(&out);

    let mut rerun = with_run_id(gcta_bin_part(MISSING_INPUT, &out, 1, 2), "skip");
    rerun.write_mode = WriteMode::AppendSkipExisting;
    let err = run_grm(rerun)
        .expect_err("an interrupted overwrite must not be kept")
        .to_string();

    assert!(err.contains("EUR.part_2_1.grm.id"), "{err}");
    assert_eq!(snapshot(&out), before);
}

#[test]
fn whole_result_parquet_skip_over_a_whole_result_leaves_it_unchanged() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("out");
    run_grm(with_run_id(
        config(&dataset, &out, &[GrmOutputFormat::Parquet]),
        "first",
    ))
    .unwrap();
    let before = snapshot(&out.join("grm"));

    let mut rerun = with_run_id(config(&dataset, &out, &[GrmOutputFormat::Parquet]), "skip");
    rerun.write_mode = WriteMode::AppendSkipExisting;
    run_grm(rerun).expect("skip keeps a whole-result parquet GRM");

    assert_eq!(snapshot(&out.join("grm")), before);
}

#[test]
fn unreadable_markers_are_refused_with_the_remedy() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("out");
    scatter(&dataset, &out, &[1], 2);
    let sample_dir = out.join("grm/sample_set_id=EUR");
    std::fs::write(sample_dir.join("grm_part=1/_part_complete.json"), b"").unwrap();

    let mut skip = with_run_id(parquet_part(MISSING_INPUT, &out, 1, 2), "skip");
    skip.write_mode = WriteMode::AppendSkipExisting;
    let err = run_grm(skip)
        .expect_err("an empty completion record must not be kept")
        .to_string();
    assert!(err.contains("_part_complete.json"), "{err}");
    assert!(err.contains("--write-mode overwrite"), "{err}");

    std::fs::write(sample_dir.join("_grm_parts.json"), b"").unwrap();
    let err = run_grm(with_run_id(parquet_part(MISSING_INPUT, &out, 2, 2), "k"))
        .expect_err("an empty part-count marker must be refused")
        .to_string();
    assert!(err.contains("_grm_parts.json"), "{err}");
    assert!(err.contains("Delete"), "{err}");
}
