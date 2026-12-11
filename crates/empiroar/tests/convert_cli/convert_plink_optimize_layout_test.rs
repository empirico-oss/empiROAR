//! `convert --from plink --optimize-layout` round-trip: same proof as
//! `tests/optimize_layout_test.rs` but exercises the PLINK ingest path so
//! we confirm the layout decorator works against any `GenotypeBatchSource`
//! impl, not just the roar one.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use croaring::Bitmap;
use empiroar::cli::args::ConvertArgs;
use empiroar::cli::commands::{convert_config_from_args, execute_plink_conversion};
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use empiroar_identity::sample_set_config::read_sample_ids_from_file;
use empiroar_storage::WriteMode;
use tempfile::TempDir;

use empiroar::cli::{Source, Sourced};

/// An explicit-tier resolved thread budget (the mappings take the resolved
/// `runtime.threads` shape).
fn budget(count: u32) -> Sourced<u32> {
    Sourced::new(count, Source::Explicit)
}

fn create_test_plink_files(dir: &Path) -> io::Result<(PathBuf, PathBuf, PathBuf)> {
    let bed_path = dir.join("plink.bed");
    let bim_path = dir.join("plink.bim");
    let fam_path = dir.join("plink.fam");

    {
        let mut bim = File::create(&bim_path)?;
        for (chrom, pos) in [
            ("1", 1000),
            ("1", 1100),
            ("1", 1200),
            ("1", 1300),
            ("2", 2000),
            ("2", 2100),
            ("2", 2200),
            ("2", 2300),
        ] {
            writeln!(bim, "{chrom}\tchr{chrom}:{pos}:A:T\t0\t{pos}\tA\tT")?;
        }
    }
    {
        let mut fam = File::create(&fam_path)?;
        for i in 1..=8 {
            writeln!(fam, "FAM{i}\tIND{i}\t0\t0\t1\t-9")?;
        }
    }
    {
        let mut bed = File::create(&bed_path)?;
        bed.write_all(&[0x6c, 0x1b, 0x01])?;
        // 8 variants × 8 individuals = 8 variants × 2 bytes (4 individuals each)
        let data = [
            0b00_01_10_11u8,
            0b00_01_10_11u8, // variant 0
            0b01_10_11_00u8,
            0b01_10_11_00u8, // variant 1
            0b10_11_00_01u8,
            0b10_11_00_01u8, // variant 2
            0b11_00_01_10u8,
            0b11_00_01_10u8, // variant 3
            0b00_00_01_01u8,
            0b10_10_11_11u8, // variant 4
            0b01_01_10_10u8,
            0b11_11_00_00u8, // variant 5
            0b10_10_11_11u8,
            0b00_00_01_01u8, // variant 6
            0b11_11_00_00u8,
            0b01_01_10_10u8, // variant 7
        ];
        bed.write_all(&data)?;
    }
    Ok((bed_path, bim_path, fam_path))
}

fn collect_variant_counts(
    repo: &ParquetGenotypeRepository,
    sample_set: &Bitmap,
) -> Vec<(String, u64, u64, u64)> {
    let mut out = Vec::new();
    for chunk in repo.stream_variants(2048, None).expect("stream") {
        let variants = chunk.expect("decode");
        for v in variants {
            out.push((
                v.variant_id.clone(),
                v.hets.and_cardinality(sample_set),
                v.encoded_homs.and_cardinality(sample_set),
                v.missings.and_cardinality(sample_set),
            ));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn sample_set_bitmap(dataset_sample_ids: &[String], sample_set_ids: &[String]) -> Bitmap {
    let target: std::collections::HashSet<&str> =
        sample_set_ids.iter().map(String::as_str).collect();
    let mut b = Bitmap::new();
    for (idx, id) in dataset_sample_ids.iter().enumerate() {
        if target.contains(id.as_str()) {
            b.add(idx as u32);
        }
    }
    b
}

#[test]
fn convert_from_plink_with_optimize_layout_preserves_per_ancestry_counts() {
    let plink_tmp = TempDir::new().expect("tmp");
    let (bed, bim, fam) = create_test_plink_files(plink_tmp.path()).expect("plink fixture");

    // First convert the PLINK fixture WITHOUT optimization to get a
    // canonical "input" roar dataset to compare against.
    let unopt_tmp = TempDir::new().expect("tmp");
    let unopt_path = unopt_tmp.path().to_str().expect("utf8").to_string();
    {
        let mut args = ConvertArgs::for_plink_bed_triplet(
            unopt_path.clone(),
            bed.to_str().expect("utf8"),
            bim.to_str().expect("utf8"),
            fam.to_str().expect("utf8"),
        );
        args.working_dir = plink_tmp.path().to_str().expect("utf8").to_string();
        args.write_mode = WriteMode::Overwrite;
        args.optimize_layout = false;
        let config = convert_config_from_args(args, &budget(1)).expect("config");
        execute_plink_conversion(config).expect("convert unopt");
    }

    // Now convert with --optimize-layout against the same PLINK fixture.
    let sample_set_tmp = TempDir::new().expect("tmp");
    let ancestries: Vec<(&str, Vec<String>)> = vec![
        ("A", (1..=4).map(|i| format!("IND{i}")).collect()),
        ("B", (5..=8).map(|i| format!("IND{i}")).collect()),
    ];
    let mut jsonl_lines = Vec::new();
    for (name, ids) in &ancestries {
        let fam_path = sample_set_tmp.path().join(format!("{name}.fam"));
        let contents = ids
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(&fam_path, contents).expect("write sample-id");
        jsonl_lines.push(format!(
            r#"{{"sample_set_id":"{name}","sample_set_ids":"{}"}}"#,
            fam_path.to_str().expect("utf8")
        ));
    }
    let jsonl_path = sample_set_tmp.path().join("ancestries.jsonl");
    fs::write(&jsonl_path, jsonl_lines.join("\n")).expect("write jsonl");

    let opt_tmp = TempDir::new().expect("tmp");
    let opt_path = opt_tmp.path().to_str().expect("utf8").to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet(
        opt_path.clone(),
        bed.to_str().expect("utf8"),
        bim.to_str().expect("utf8"),
        fam.to_str().expect("utf8"),
    );
    args.working_dir = plink_tmp.path().to_str().expect("utf8").to_string();
    args.write_mode = WriteMode::Overwrite;
    args.optimize_layout = true;
    args.sample_set_config = Some(jsonl_path.to_str().expect("utf8").to_string());

    let config = convert_config_from_args(args, &budget(1)).expect("config");
    execute_plink_conversion(config).expect("convert optimized");

    let unopt_repo = ParquetGenotypeRepository::new(&unopt_path).expect("unopt open");
    let opt_repo = ParquetGenotypeRepository::new(&opt_path).expect("opt open");

    let fam_ids = read_sample_ids_from_file(fam.to_str().expect("utf8")).expect("fam");
    let expected_opt_ids: Vec<String> =
        ancestries.iter().flat_map(|(_, ids)| ids.clone()).collect();
    assert_eq!(unopt_repo.metadata.sample_ids, fam_ids);
    assert_eq!(opt_repo.metadata.sample_ids, expected_opt_ids);

    for (_anc_name, anc_ids) in &ancestries {
        let in_bitmap = sample_set_bitmap(&unopt_repo.metadata.sample_ids, anc_ids);
        let out_bitmap = sample_set_bitmap(&opt_repo.metadata.sample_ids, anc_ids);

        let in_counts = collect_variant_counts(&unopt_repo, &in_bitmap);
        let out_counts = collect_variant_counts(&opt_repo, &out_bitmap);

        assert_eq!(in_counts.len(), out_counts.len(), "variant count drift");
        for (i, o) in in_counts.iter().zip(out_counts.iter()) {
            assert_eq!(i, o, "per-variant per-ancestry counts must be invariant");
        }
    }
}

fn write_ancestry_jsonl(dir: &Path, ancestries: &[(&str, Vec<String>)]) -> PathBuf {
    let mut jsonl_lines = Vec::new();
    for (name, ids) in ancestries {
        let fam_path = dir.join(format!("{name}.fam"));
        let contents = ids
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(&fam_path, contents).expect("write sample-id");
        jsonl_lines.push(format!(
            r#"{{"sample_set_id":"{name}","sample_set_ids":"{}"}}"#,
            fam_path.to_str().expect("utf8")
        ));
    }
    let jsonl_path = dir.join("ancestries.jsonl");
    fs::write(&jsonl_path, jsonl_lines.join("\n")).expect("write jsonl");
    jsonl_path
}

/// Regression for the PLINK optimize-layout append guard (`run.rs`
/// `execute_triplet_conversion` early guard).
///
/// With `--optimize-layout`, convert persists the *permuted* sample order to
/// `metadata.json`. The early append guard must compare that persisted order
/// against the permuted order it is about to write (`output_sample_ids`), not
/// the raw `.fam` order (`canonical_sample_ids`). Comparing against the raw
/// order rejected every legitimate append into an already-optimized root with
/// "Sample ID mismatch with existing dataset".
///
/// Drives the PLINK path: convert chr1 with optimization into a fresh root
/// (`error-if-exists`), then append chr2 with the same optimization into that
/// root (`append-skip-existing`). The ancestry blocks below produce a
/// non-identity permutation (IND5..IND8 precede IND1..IND4), so the raw-order
/// comparison in the old guard fails on the second call.
#[test]
fn convert_from_plink_optimize_layout_appends_into_optimized_root() {
    let plink_tmp = TempDir::new().expect("tmp");
    let (bed, bim, fam) = create_test_plink_files(plink_tmp.path()).expect("plink fixture");

    let sample_set_tmp = TempDir::new().expect("tmp");
    let ancestries: Vec<(&str, Vec<String>)> = vec![
        ("B", (5..=8).map(|i| format!("IND{i}")).collect()),
        ("A", (1..=4).map(|i| format!("IND{i}")).collect()),
    ];
    let jsonl_path = write_ancestry_jsonl(sample_set_tmp.path(), &ancestries);

    let output_tmp = TempDir::new().expect("tmp");
    let output_path = output_tmp.path().to_str().expect("utf8").to_string();

    let make_config = |chromosomes: &str, write_mode: WriteMode| {
        let mut args = ConvertArgs::for_plink_bed_triplet(
            output_path.clone(),
            bed.to_str().expect("utf8"),
            bim.to_str().expect("utf8"),
            fam.to_str().expect("utf8"),
        );
        args.working_dir = plink_tmp.path().to_str().expect("utf8").to_string();
        args.optimize_layout = true;
        args.sample_set_config = Some(jsonl_path.to_str().expect("utf8").to_string());
        args.chromosomes = Some(chromosomes.to_string());
        args.write_mode = write_mode;
        convert_config_from_args(args, &budget(1)).expect("config")
    };

    // First writer creates the optimized root with chr1 only.
    execute_plink_conversion(make_config("chr1", WriteMode::ErrorIfExists)).expect("convert chr1");

    // Second writer appends chr2 into the already-optimized root. Before the
    // fix, the early guard compared the persisted (permuted) order against the
    // raw .fam order and failed with "Sample ID mismatch with existing dataset".
    execute_plink_conversion(make_config("chr2", WriteMode::AppendSkipExisting))
        .expect("append chr2 into optimized root must succeed");

    let output_repo = ParquetGenotypeRepository::new(&output_path).expect("output open");
    let expected_opt_ids: Vec<String> =
        ancestries.iter().flat_map(|(_, ids)| ids.clone()).collect();
    assert_eq!(
        output_repo.metadata.sample_ids, expected_opt_ids,
        "appended root must retain the single permuted sample order"
    );

    let chroms: std::collections::HashSet<&str> = output_repo
        .metadata
        .file_mappings
        .iter()
        .map(|m| m.chrom.as_str())
        .collect();
    assert!(
        chroms.contains("chr1") && chroms.contains("chr2"),
        "both the initial and appended chromosomes must be present, got {chroms:?}"
    );
}

/// Companion to the append-success test above: guards the *genuine mismatch*
/// side of the same CAS invariant across the full convert write->commit path.
///
/// `merge_metadata_state_rejects_reordered_sample_ids_on_nonempty_base` pins
/// this at the pure-function boundary; this test drives it end-to-end through
/// the PLINK convert path. The early guard is intentionally gone (it compared
/// against the wrong base and rejected legitimate optimized appends), so a
/// reordered cohort must now be caught by the CAS guard in
/// `merge_metadata_state` at commit time.
///
/// The append reuses the exact same eight members but a different ancestry
/// order (A before B vs. B before A), so `output_sample_ids` disagrees with the
/// persisted order element-for-element. The append must fail with
/// `sample_ids must be identical`, and — because the CAS aborts before touching
/// `metadata.json` — the persisted cohort order must be unchanged.
#[test]
fn convert_from_plink_optimize_layout_rejects_reordered_cohort_append_at_commit() {
    let plink_tmp = TempDir::new().expect("tmp");
    let (bed, bim, fam) = create_test_plink_files(plink_tmp.path()).expect("plink fixture");

    let sample_set_tmp = TempDir::new().expect("tmp");
    // Initial (persisted) order: ancestry B (IND5..IND8) then A (IND1..IND4).
    let initial_ancestries: Vec<(&str, Vec<String>)> = vec![
        ("B", (5..=8).map(|i| format!("IND{i}")).collect()),
        ("A", (1..=4).map(|i| format!("IND{i}")).collect()),
    ];
    let initial_jsonl = write_ancestry_jsonl(sample_set_tmp.path(), &initial_ancestries);

    // Append attempt: same eight members, ancestry order flipped (A then B).
    let reordered_set_tmp = TempDir::new().expect("tmp");
    let reordered_ancestries: Vec<(&str, Vec<String>)> = vec![
        ("A", (1..=4).map(|i| format!("IND{i}")).collect()),
        ("B", (5..=8).map(|i| format!("IND{i}")).collect()),
    ];
    let reordered_jsonl = write_ancestry_jsonl(reordered_set_tmp.path(), &reordered_ancestries);

    let output_tmp = TempDir::new().expect("tmp");
    let output_path = output_tmp.path().to_str().expect("utf8").to_string();

    let make_config = |chromosomes: &str, write_mode: WriteMode, jsonl: &Path| {
        let mut args = ConvertArgs::for_plink_bed_triplet(
            output_path.clone(),
            bed.to_str().expect("utf8"),
            bim.to_str().expect("utf8"),
            fam.to_str().expect("utf8"),
        );
        args.working_dir = plink_tmp.path().to_str().expect("utf8").to_string();
        args.optimize_layout = true;
        args.sample_set_config = Some(jsonl.to_str().expect("utf8").to_string());
        args.chromosomes = Some(chromosomes.to_string());
        args.write_mode = write_mode;
        convert_config_from_args(args, &budget(1)).expect("config")
    };

    execute_plink_conversion(make_config(
        "chr1",
        WriteMode::ErrorIfExists,
        &initial_jsonl,
    ))
    .expect("convert chr1");

    let persisted_order_before = ParquetGenotypeRepository::new(&output_path)
        .expect("output open")
        .metadata
        .sample_ids
        .clone();
    let expected_persisted: Vec<String> = initial_ancestries
        .iter()
        .flat_map(|(_, ids)| ids.clone())
        .collect();
    assert_eq!(
        persisted_order_before, expected_persisted,
        "sanity: initial write must persist the B-then-A permuted order"
    );

    let err = execute_plink_conversion(make_config(
        "chr2",
        WriteMode::AppendSkipExisting,
        &reordered_jsonl,
    ))
    .expect_err("reordered cohort append must be rejected at CAS commit");
    let msg = err.to_string();
    assert!(
        msg.contains("sample_ids must be identical"),
        "mismatch must surface the CAS sample-order error, got: {msg}"
    );

    let persisted_order_after = ParquetGenotypeRepository::new(&output_path)
        .expect("output reopen")
        .metadata
        .sample_ids
        .clone();
    assert_eq!(
        persisted_order_after, persisted_order_before,
        "a failed CAS must leave the persisted cohort order untouched"
    );
}
