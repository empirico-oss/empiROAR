//! `--to tsv` end to end: build a small roar dataset, run the export through the
//! same `run_convert` dispatch the CLI reaches, and compare the file byte for
//! byte against a hand-computed table.
//!
//! The assertions are on the *exact line sequence* rather than on a parsed map,
//! because row order is part of this format's contract — its reader is a person
//! scrolling through it, and a file whose rows shuffle between runs is not one
//! you can diff.
//!
//! Two of the cases exist only to catch a silent inversion: a flipped Tier-A
//! row and a Tier-B (reference-swapped) row store non-ALT homozygotes in the
//! `encoded_homs` slot, and an exporter that emitted the stored bitmaps would
//! write a clean, well-formed table of wrong genotypes. An unflipped
//! minor-encoded row still stores ALT/ALT.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use empiroar_convert::optimize_layout::LayoutOptimization;
use empiroar_convert::{run_convert, ConvertConfig, ConvertInputFormat, ConvertOutputFormat};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_genotype_io::genotype_parquet_write::GenotypeColumnCompression;
use empiroar_genotype_io::parquet_utils::parse_parquet_dataset_metadata;
use empiroar_storage::WriteMode;

use empiroar::cli::{Source, Sourced};

/// An explicit-tier resolved thread budget (the mappings take the resolved
/// `runtime.threads` shape).
fn budget(count: u32) -> Sourced<u32> {
    Sourced::new(count, Source::Explicit)
}

/// The cap the exporter enforces, restated here rather than imported: it is a
/// user-facing promise ("fewer than 20"), and a test that reads it from the
/// implementation would keep passing if the implementation changed it.
const MAX_TSV_VARIANTS: usize = 20;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn genotype(id: &str, hets: &[u32], alt_homs: &[u32], missings: &[u32]) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(id.to_string());
    for &i in hets {
        g.hets.add(i);
    }
    for &i in alt_homs {
        g.encoded_homs.add(i);
    }
    for &i in missings {
        g.missings.add(i);
    }
    g
}

fn build_roar(dir: &Path, name: &str, genotypes: &[ETXRoaringGenotype], samples: usize) -> String {
    let path = dir.join(name);
    let sample_ids: Vec<String> = (0..samples).map(|i| format!("S{i}")).collect();
    ParquetGenotypeRepository::build_dataset(genotypes, sample_ids)
        .output_path(path.to_str().unwrap())
        .description("tsv export test")
        .rows_per_batch(10)
        .batches_per_file(1)
        .build()
        .expect("build roar dataset");
    path.to_str().unwrap().to_string()
}

/// Stamp the dataset-level storage tier that production convert attaches;
/// `build_dataset` always writes Tier-C defaults.
fn set_dataset_coding(roar: &str, minor_allele_encoded: bool, reference_used: bool) {
    let metadata_path = Path::new(roar).join("metadata.json");
    let bytes = fs::read(&metadata_path).unwrap();
    let mut metadata = parse_parquet_dataset_metadata(
        bytes,
        roar,
        // Local fixture: the local backend satisfies the inference contract.
        &empiroar_storage::LocalStorageBackend::new(),
    )
    .unwrap();
    metadata.minor_allele_encoded = minor_allele_encoded;
    metadata.reference_used = reference_used;
    fs::write(
        &metadata_path,
        serde_json::to_vec_pretty(&metadata).unwrap(),
    )
    .unwrap();
}

/// The two-variant, four-sample dataset most cases read.
///
/// `chr1:100` covers all four call classes in one row; `chr1:200` is entirely
/// hom-ref, which is the case that only exists in the output (storage records it
/// by omission).
fn build_standard_dataset(dir: &Path) -> String {
    build_roar(
        dir,
        "dataset.roar",
        &[
            genotype("chr1:100:A:G", &[0], &[1], &[2]),
            genotype("chr1:200:C:T", &[], &[], &[]),
        ],
        4,
    )
}

fn write_lines(dir: &Path, name: &str, lines: &[&str]) -> String {
    let path = dir.join(name);
    fs::write(&path, format!("{}\n", lines.join("\n"))).unwrap();
    path.to_str().unwrap().to_string()
}

// ---------------------------------------------------------------------------
// Driving the export
// ---------------------------------------------------------------------------

/// A `--to tsv` config with every unrelated field at its inert default.
fn tsv_config(input: &str, output: &str) -> ConvertConfig {
    ConvertConfig {
        input_path: Some(input.to_string()),
        concat_samples: Vec::new(),
        concat_outer: false,
        bed_path: None,
        bim_path: None,
        fam_path: None,
        bed_glob: None,
        from: ConvertInputFormat::Roar,
        to: ConvertOutputFormat::Tsv,
        output_path: output.to_string(),
        chromosomes: None,
        num_threads: 1,
        rows_per_batch: 10,
        batches_per_file: 1,
        genotype_compression: GenotypeColumnCompression::default(),
        description: "tsv export test".to_string(),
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
        working_dir: std::env::temp_dir().to_string_lossy().into_owned(),
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
        layout_optimization: LayoutOptimization::Disabled,
        reference_path: None,
        reference_unaligned_variants: Default::default(),
        bim_ref_allele: Default::default(),
        ref_from_id: false,
        embed_variant_qc: false,
        embed_variant_qc_hwe: false,
        hard_calls: None,
        vcf: Default::default(),
        bgen: Default::default(),
        bgen_export: Default::default(),
        pgen: Default::default(),
        trees: Default::default(),
    }
}

/// Every emitted line, header included, in file order.
fn lines_of(path: &Path) -> Vec<String> {
    fs::read_to_string(path)
        .expect("read the exported tsv")
        .lines()
        .map(str::to_string)
        .collect()
}

/// The data rows keyed by `(variant, sample)`, for cases about content rather
/// than order.
fn rows_of(path: &Path) -> HashMap<(String, String), String> {
    let lines = lines_of(path);
    assert_eq!(
        lines[0], "genomic_entity_id\tsample_id\tgt",
        "the header names the three columns"
    );
    lines[1..]
        .iter()
        .map(|line| {
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 3, "every row has three fields: {line}");
            (
                (cols[0].to_string(), cols[1].to_string()),
                cols[2].to_string(),
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The table itself
// ---------------------------------------------------------------------------

#[test]
fn the_export_is_one_row_per_variant_sample_pair_in_locus_then_cohort_order() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_standard_dataset(tmp.path());
    let out = tmp.path().join("out.tsv");

    run_convert(tsv_config(&input, out.to_str().unwrap())).expect("tsv export");

    assert_eq!(
        lines_of(&out),
        vec![
            "genomic_entity_id\tsample_id\tgt",
            // chr1:100 — S0 het, S1 hom-alt, S2 missing, S3 hom-ref.
            "chr1:100:A:G\tS0\t0/1",
            "chr1:100:A:G\tS1\t1/1",
            "chr1:100:A:G\tS2\t./.",
            "chr1:100:A:G\tS3\t0/0",
            // chr1:200 — hom-ref throughout, which storage records by omission.
            "chr1:200:C:T\tS0\t0/0",
            "chr1:200:C:T\tS1\t0/0",
            "chr1:200:C:T\tS2\t0/0",
            "chr1:200:C:T\tS3\t0/0",
        ]
    );
}

/// Rows are ordered by locus, not by whichever partition the reader opened
/// first, so the same command twice produces the same bytes.
#[test]
fn variants_are_emitted_in_chromosome_then_position_order() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_roar(
        tmp.path(),
        "scattered.roar",
        &[
            genotype("chr2:50:A:G", &[], &[], &[]),
            genotype("chr10:10:A:G", &[], &[], &[]),
            genotype("chr1:300:A:G", &[], &[], &[]),
            genotype("chr1:100:A:G", &[], &[], &[]),
        ],
        1,
    );
    let out = tmp.path().join("scattered.tsv");

    run_convert(tsv_config(&input, out.to_str().unwrap())).expect("tsv export");

    let emitted: Vec<String> = lines_of(&out)[1..]
        .iter()
        .map(|line| line.split('\t').next().unwrap().to_string())
        .collect();
    assert_eq!(
        emitted,
        vec![
            "chr1:100:A:G",
            "chr1:300:A:G",
            "chr2:50:A:G",
            // Chromosome order is numeric, so chr10 follows chr2 rather than
            // sorting between chr1 and chr2 as a string would.
            "chr10:10:A:G",
        ]
    );
}

// ---------------------------------------------------------------------------
// Orientation decode: the failure that would otherwise be silent
// ---------------------------------------------------------------------------

#[test]
fn a_minor_encoded_dataset_is_decoded_to_parquet_alt_before_gt_is_written() {
    let tmp = tempfile::tempdir().unwrap();
    // Source truth (parquet-ALT): S0 het, S1/S2 hom-ALT, S3 hom-REF. Tier-A flip
    // storage keeps only S3 in `encoded_homs`, so the export has to complement
    // against the full cohort to get the calls back.
    let mut flipped = genotype("chr1:100:A:G", &[0], &[3], &[]);
    flipped.set_encoded_allele_is_alt(true);
    flipped.set_encoded_allele_flip(true);
    let input = build_roar(tmp.path(), "tier_a.roar", &[flipped], 4);
    set_dataset_coding(&input, true, false);
    let out = tmp.path().join("tier_a.tsv");

    run_convert(tsv_config(&input, out.to_str().unwrap())).expect("tsv export");

    let rows = rows_of(&out);
    // Emitting the stored bitmaps would invert this: S3 would read `1/1` and
    // S1/S2 `0/0`, with nothing anywhere raising an error.
    assert_eq!(rows[&("chr1:100:A:G".into(), "S0".into())], "0/1");
    assert_eq!(rows[&("chr1:100:A:G".into(), "S1".into())], "1/1");
    assert_eq!(rows[&("chr1:100:A:G".into(), "S2".into())], "1/1");
    assert_eq!(rows[&("chr1:100:A:G".into(), "S3".into())], "0/0");
}

#[test]
fn a_reference_swapped_dataset_is_decoded_to_parquet_alt_before_gt_is_written() {
    let tmp = tempfile::tempdir().unwrap();
    // Tier B: `encoded_allele_is_alt = false`, so `encoded_homs` holds the REF
    // homozygotes. Stored S1 is hom-REF and the un-stored S3 is the hom-ALT.
    let mut swapped = genotype("chr1:100:A:G", &[0], &[1], &[2]);
    swapped.set_encoded_allele_is_alt(false);
    let input = build_roar(tmp.path(), "tier_b.roar", &[swapped], 4);
    set_dataset_coding(&input, false, true);
    let out = tmp.path().join("tier_b.tsv");

    run_convert(tsv_config(&input, out.to_str().unwrap())).expect("tsv export");

    let rows = rows_of(&out);
    assert_eq!(rows[&("chr1:100:A:G".into(), "S0".into())], "0/1");
    assert_eq!(
        rows[&("chr1:100:A:G".into(), "S1".into())],
        "0/0",
        "the stored encoded_homs slot holds REF homs on a swapped row"
    );
    assert_eq!(rows[&("chr1:100:A:G".into(), "S2".into())], "./.");
    assert_eq!(
        rows[&("chr1:100:A:G".into(), "S3".into())],
        "1/1",
        "the true hom-ALT is the one storage left implicit"
    );
}

// ---------------------------------------------------------------------------
// Selection
// ---------------------------------------------------------------------------

#[test]
fn a_variant_list_keeps_only_the_ids_it_names() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_standard_dataset(tmp.path());
    let out = tmp.path().join("filtered.tsv");

    let mut config = tsv_config(&input, out.to_str().unwrap());
    config.variant_list_file = Some(write_lines(tmp.path(), "variants.txt", &["chr1:100:A:G"]));
    run_convert(config).expect("tsv export");

    assert_eq!(
        lines_of(&out),
        vec![
            "genomic_entity_id\tsample_id\tgt",
            "chr1:100:A:G\tS0\t0/1",
            "chr1:100:A:G\tS1\t1/1",
            "chr1:100:A:G\tS2\t./.",
            "chr1:100:A:G\tS3\t0/0",
        ]
    );
}

/// An id the dataset does not hold is reported and skipped, not fatal: a
/// carriers lookup over a list assembled elsewhere is the normal case, and one
/// absent site should not cost the other nineteen.
#[test]
fn a_requested_id_the_dataset_does_not_hold_is_skipped_rather_than_fatal() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_standard_dataset(tmp.path());
    let out = tmp.path().join("partial.tsv");

    let mut config = tsv_config(&input, out.to_str().unwrap());
    config.variant_list_file = Some(write_lines(
        tmp.path(),
        "variants.txt",
        &["chr1:100:A:G", "chr9:999:A:T"],
    ));
    run_convert(config).expect("tsv export");

    let rows = rows_of(&out);
    assert_eq!(rows.len(), 4, "only the id that exists contributes rows");
    assert!(rows.keys().all(|(id, _)| id == "chr1:100:A:G"));
}

#[test]
fn the_sample_filters_choose_and_renumber_the_exported_cohort() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_standard_dataset(tmp.path());
    let out = tmp.path().join("subset.tsv");

    let mut config = tsv_config(&input, out.to_str().unwrap());
    config.variant_list_file = Some(write_lines(tmp.path(), "variants.txt", &["chr1:100:A:G"]));
    // Ask for three and drop one, so the kept cohort is the difference and the
    // include file's own order (S3 before S1) does not leak into the output.
    config.filter_sample_set_file = Some(write_lines(tmp.path(), "keep.txt", &["S3", "S1", "S2"]));
    config.exclude_sample_set_file = Some(write_lines(tmp.path(), "drop.txt", &["S2"]));
    run_convert(config).expect("tsv export");

    assert_eq!(
        lines_of(&out),
        vec![
            "genomic_entity_id\tsample_id\tgt",
            // Dataset order, not include-file order. S1 was hom-alt, S3 hom-ref,
            // and S0's het must not reach the output through a stale index.
            "chr1:100:A:G\tS1\t1/1",
            "chr1:100:A:G\tS3\t0/0",
        ]
    );
}

// ---------------------------------------------------------------------------
// The cap
// ---------------------------------------------------------------------------

fn dataset_of(dir: &Path, name: &str, variants: usize) -> String {
    let genotypes: Vec<ETXRoaringGenotype> = (0..variants)
        .map(|i| genotype(&format!("chr1:{}:A:G", 100 + i), &[0], &[], &[]))
        .collect();
    build_roar(dir, name, &genotypes, 2)
}

#[test]
fn a_selection_one_under_the_cap_exports() {
    let tmp = tempfile::tempdir().unwrap();
    let input = dataset_of(tmp.path(), "just_under.roar", MAX_TSV_VARIANTS - 1);
    let out = tmp.path().join("just_under.tsv");

    run_convert(tsv_config(&input, out.to_str().unwrap())).expect("19 variants is allowed");

    assert_eq!(
        lines_of(&out).len(),
        1 + (MAX_TSV_VARIANTS - 1) * 2,
        "header plus 19 variants times 2 samples"
    );
}

#[test]
fn a_whole_dataset_at_the_cap_is_refused_without_writing_anything() {
    let tmp = tempfile::tempdir().unwrap();
    let input = dataset_of(tmp.path(), "at_cap.roar", MAX_TSV_VARIANTS);
    let out = tmp.path().join("at_cap.tsv");

    let err =
        run_convert(tsv_config(&input, out.to_str().unwrap())).expect_err("20 variants is refused");

    assert!(
        err.to_string().contains("fewer than 20"),
        "the message must name the cap: {err}"
    );
    assert!(!out.exists(), "a refused export writes no file");
}

/// The list is sized before the dataset is read, so an oversized request costs
/// nothing and cannot disagree with what the exporter would have loaded.
#[test]
fn a_variant_list_at_the_cap_is_refused_without_writing_anything() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_standard_dataset(tmp.path());
    let out = tmp.path().join("oversized.tsv");

    let ids: Vec<String> = (0..MAX_TSV_VARIANTS)
        .map(|i| format!("chr1:{}:A:T", i + 1))
        .collect();
    let mut config = tsv_config(&input, out.to_str().unwrap());
    config.variant_list_file = Some(write_lines(
        tmp.path(),
        "many.txt",
        &ids.iter().map(String::as_str).collect::<Vec<_>>(),
    ));

    let err = run_convert(config).expect_err("a list at the cap is refused");

    assert!(err.to_string().contains("fewer than 20"), "{err}");
    assert!(!out.exists(), "a refused export writes no file");
}

// ---------------------------------------------------------------------------
// Publication safety
// ---------------------------------------------------------------------------

#[test]
fn an_id_that_would_break_the_row_structure_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    // A tab inside a sample id would shift every later column; the file would
    // still parse, into different data.
    let path = tmp.path().join("tabbed.roar");
    ParquetGenotypeRepository::build_dataset(
        &[genotype("chr1:100:A:G", &[0], &[], &[])],
        vec!["S0".to_string(), "S\t1".to_string()],
    )
    .output_path(path.to_str().unwrap())
    .description("tab in a sample id")
    .rows_per_batch(10)
    .batches_per_file(1)
    .build()
    .expect("build roar dataset");
    let out = tmp.path().join("tabbed.tsv");

    let err = run_convert(tsv_config(path.to_str().unwrap(), out.to_str().unwrap()))
        .expect_err("an unrepresentable id is refused");

    assert!(err.to_string().contains("TSV field"), "{err}");
    assert!(!out.exists(), "a refused export writes no file");
}

#[test]
fn a_remote_destination_is_refused_rather_than_failing_inside_the_writer() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_standard_dataset(tmp.path());

    let err = run_convert(tsv_config(&input, "gs://bucket/out.tsv"))
        .expect_err("an object-store destination is refused");

    assert!(err.to_string().contains("local file"), "{err}");
}

/// A failure partway through leaves the destination as it was. Every row is
/// independently parseable text, so a truncated export looks exactly like a
/// smaller successful one — there is no half-written container to notice.
#[test]
fn a_failure_partway_through_leaves_the_previous_file_in_place() {
    let tmp = tempfile::tempdir().unwrap();
    // The second variant claims a Tier-A flip the dataset metadata does not
    // declare, which the decode refuses — after the first variant's rows have
    // already been written.
    let mut inconsistent = genotype("chr1:200:C:T", &[0], &[], &[]);
    inconsistent.set_encoded_allele_flip(true);
    let input = build_roar(
        tmp.path(),
        "inconsistent.roar",
        &[genotype("chr1:100:A:G", &[0], &[], &[]), inconsistent],
        2,
    );

    let out = tmp.path().join("out.tsv");
    fs::write(&out, "previous export\n").unwrap();

    let err = run_convert(ConvertConfig {
        write_mode: WriteMode::Overwrite,
        ..tsv_config(&input, out.to_str().unwrap())
    })
    .expect_err("a coding mismatch must fail the export");
    assert!(err.to_string().contains("coding mismatch"), "{err}");

    assert_eq!(
        fs::read_to_string(&out).unwrap(),
        "previous export\n",
        "the destination must still hold what it held before the failed run"
    );
}

/// The published file takes the mode `File::create` gives a new file, not the
/// staging file's private `0o600`: an export in a shared directory must be
/// readable by whoever the umask allows.
#[cfg(unix)]
#[test]
fn the_published_tsv_has_the_default_file_mode() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = tempfile::tempdir().unwrap();
    let input = build_standard_dataset(tmp.path());
    let out = tmp.path().join("out.tsv");
    run_convert(tsv_config(&input, out.to_str().unwrap())).expect("tsv export");

    let reference = tmp.path().join("reference");
    fs::File::create(&reference).unwrap();
    let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode();
    assert_eq!(mode(&out), mode(&reference));
}

// ---------------------------------------------------------------------------
// The CLI path
// ---------------------------------------------------------------------------

/// The same export reached the way a user reaches it, so the arg mapping and the
/// mode matrix are covered against the real exporter rather than a stub.
#[test]
fn the_cli_path_maps_to_tsv_onto_the_same_export() {
    use empiroar::cli::args::{ConvertArgs, InputFormat, OutputFormat};
    use empiroar::cli::commands::convert_config_from_args;

    let tmp = tempfile::tempdir().unwrap();
    let input = build_standard_dataset(tmp.path());
    let out = tmp.path().join("via_cli.tsv").to_str().unwrap().to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet("placeholder", "b", "i", "f");
    args.to = OutputFormat::Tsv;
    args.from = InputFormat::Roar;
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.input = Some(input);
    args.output = out.clone();
    args.variant_list = Some(write_lines(tmp.path(), "variants.txt", &["chr1:100:A:G"]));
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();

    let config = convert_config_from_args(args, &budget(1)).expect("config");
    assert_eq!(config.to, ConvertOutputFormat::Tsv);
    run_convert(config).expect("roar -> tsv export");

    let rows = rows_of(Path::new(&out));
    assert_eq!(rows.len(), 4, "1 variant * 4 samples");
    assert_eq!(rows[&("chr1:100:A:G".into(), "S0".into())], "0/1");
}
