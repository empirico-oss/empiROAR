//! PGEN through the real convert pipeline.
//!
//! The `empiroar-pgen` suite pins the byte layout against hand-built fixtures
//! and the external oracle checks it against real `plink2`. What this file
//! asserts is the thing neither can: that a PLINK 2 fileset ingested through
//! `run_convert` produces a dataset the rest of empiroar opens and uses —
//! correct metadata, canonical row identity, and calls that survive a read back
//! through the production repository.
//!
//! Every fixture gives its samples **all four call classes**, including
//! missing, because both known orientation traps flip hom-ref against hom-alt
//! and an assertion over homozygotes alone would pass with either bug present.

use std::collections::HashMap;

use empiroar_convert::run::{ConvertConfig, ConvertInputFormat, ConvertOutputFormat};
use empiroar_convert::{run_convert, PgenIngestSettings};
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use empiroar_genotype_io::genotype_parquet_write::GenotypeColumnCompression;
use empiroar_storage::WriteMode;
use tempfile::TempDir;

/// `0` hom-REF, `1` het, `2` hom-ALT, `.` missing.
fn calls(spec: &str) -> Vec<u8> {
    spec.chars()
        .map(|c| match c {
            '0' => 0u8,
            '1' => 1,
            '2' => 2,
            '.' => 3,
            other => panic!("unknown call '{other}'"),
        })
        .collect()
}

/// Write a storage-mode-`0x02` fileset: fixed width, every record type 0.
///
/// Hand-assembled rather than produced by this repository's own writer, which
/// does not exist yet at this point in the stack — and which, when it does,
/// still must not author the fixture its reader is checked against.
fn write_fileset(dir: &std::path::Path, stem: &str, variants: &[(&str, u32, Vec<u8>)]) -> String {
    let samples = 6usize;
    let mut pgen = vec![0x6c, 0x1b, 0x02];
    pgen.extend_from_slice(&(variants.len() as u32).to_le_bytes());
    pgen.extend_from_slice(&(samples as u32).to_le_bytes());
    // Encoding bits zeroed as a fixed-width mode requires; no reference allele
    // is provisional.
    pgen.push(0b0100_0000);
    for (_, _, codes) in variants {
        let mut packed = vec![0u8; samples.div_ceil(4)];
        for (index, code) in codes.iter().enumerate() {
            packed[index / 4] |= code << ((index % 4) * 2);
        }
        pgen.extend_from_slice(&packed);
    }

    let mut pvar = String::from("#CHROM\tPOS\tID\tREF\tALT\n");
    for (chrom, pos, _) in variants {
        pvar.push_str(&format!("{chrom}\t{pos}\t{chrom}:{pos}\tA\tG\n"));
    }

    let mut psam = String::from("#FID\tIID\tSEX\n");
    for i in 0..samples {
        psam.push_str(&format!("0\tS{i}\tNA\n"));
    }

    let base = dir.join(stem);
    std::fs::write(base.with_extension("pgen"), &pgen).unwrap();
    std::fs::write(base.with_extension("pvar"), pvar).unwrap();
    std::fs::write(base.with_extension("psam"), psam).unwrap();
    base.with_extension("pgen").to_string_lossy().into_owned()
}

fn ingest_config(input: &str, output: &str, working: &str) -> ConvertConfig {
    ConvertConfig {
        input_path: None,
        concat_samples: Vec::new(),
        concat_outer: false,
        bed_path: None,
        bim_path: None,
        fam_path: None,
        bed_glob: None,
        from: ConvertInputFormat::Pgen,
        to: ConvertOutputFormat::Roar,
        output_path: output.to_string(),
        chromosomes: None,
        num_threads: 2,
        rows_per_batch: 2,
        batches_per_file: 2,
        genotype_compression: GenotypeColumnCompression::default(),
        // The convert default, worded for PLINK. Left as-is on purpose: the
        // ingest is expected to substitute a PGEN wording, and a custom
        // description here would skip that path entirely.
        description: empiroar_convert::binary_ingest::PLINK_DEFAULT_DESCRIPTION.to_string(),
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
        working_dir: working.to_string(),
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
        hard_calls: None,
        vcf: Default::default(),
        bgen: Default::default(),
        bgen_export: Default::default(),
        pgen: PgenIngestSettings {
            input: Some(input.to_string()),
            ..Default::default()
        },
        trees: Default::default(),
    }
}

/// Read every variant back through the production repository, keyed by id.
fn read_back(path: &str) -> HashMap<String, (Vec<u32>, Vec<u32>, Vec<u32>)> {
    let repo = ParquetGenotypeRepository::new(path).expect("the dataset must open");
    let mut out = HashMap::new();
    for chunk in repo
        .stream_variants(64, None)
        .expect("the dataset must stream")
    {
        for genotype in chunk.expect("every chunk must decode") {
            out.insert(
                genotype.variant_id.clone(),
                (
                    genotype.hets.to_vec(),
                    genotype.encoded_homs.to_vec(),
                    genotype.missings.to_vec(),
                ),
            );
        }
    }
    out
}

fn fixture() -> Vec<(&'static str, u32, Vec<u8>)> {
    vec![
        ("chr1", 100, calls("012.00")),
        ("chr1", 200, calls("2.1001")),
        ("chr1", 300, calls("......")),
        ("chr2", 400, calls("101.22")),
        ("chr2", 500, calls("000001")),
    ]
}

#[test]
fn a_pgen_fileset_ingests_into_a_readable_roar_dataset() {
    let dir = TempDir::new().unwrap();
    let input = write_fileset(dir.path(), "cohort", &fixture());
    let output = dir.path().join("out.roar").to_string_lossy().into_owned();
    let working = dir.path().join("work").to_string_lossy().into_owned();

    run_convert(ingest_config(&input, &output, &working)).expect("the ingest must succeed");

    let repo = ParquetGenotypeRepository::new(&output).expect("the dataset must open");
    assert_eq!(
        repo.metadata.sample_ids,
        (0..6).map(|i| format!("S{i}")).collect::<Vec<_>>()
    );
    assert!(
        repo.metadata.description.contains("PGEN"),
        "the dataset must not claim it came from PLINK 1: {}",
        repo.metadata.description
    );

    let rows = read_back(&output);
    assert_eq!(rows.len(), 5);

    // Every class, on a row that carries all four.
    let (hets, alt_homs, missings) = &rows["chr1:100:A:G"];
    assert_eq!(hets, &vec![1]);
    assert_eq!(alt_homs, &vec![2]);
    assert_eq!(missings, &vec![3]);

    // The inversion trap: this row's hom-ref and hom-alt samples are swapped
    // relative to the one above, so a flipped table would show up here.
    let (hets, alt_homs, missings) = &rows["chr1:200:A:G"];
    assert_eq!(hets, &vec![2, 5]);
    assert_eq!(alt_homs, &vec![0]);
    assert_eq!(missings, &vec![1]);

    // An all-missing variant is a real thing a genotyping run produces, and the
    // one most likely to be dropped or mis-encoded.
    let (hets, alt_homs, missings) = &rows["chr1:300:A:G"];
    assert!(hets.is_empty());
    assert!(alt_homs.is_empty());
    assert_eq!(missings, &vec![0, 1, 2, 3, 4, 5]);
}

/// `--hard-calls file` reads the hard-call track, which is what an ingest with
/// no choice already reads, so the dataset is the same and records the rule.
#[test]
fn hard_calls_file_is_accepted_and_reads_the_hard_call_track() {
    let dir = TempDir::new().unwrap();
    let input = write_fileset(dir.path(), "cohort", &fixture());
    let working = dir.path().join("work").to_string_lossy().into_owned();
    let implied = dir
        .path()
        .join("implied.roar")
        .to_string_lossy()
        .into_owned();
    let chosen = dir
        .path()
        .join("chosen.roar")
        .to_string_lossy()
        .into_owned();

    run_convert(ingest_config(&input, &implied, &working)).expect("no choice");
    run_convert(ConvertConfig {
        hard_calls: Some(empiroar_core::hard_call_rule::HardCallChoice::File),
        ..ingest_config(&input, &chosen, &working)
    })
    .expect("--hard-calls file");

    assert_eq!(read_back(&chosen), read_back(&implied));
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(format!("{chosen}/metadata.json")).unwrap()).unwrap();
    assert_eq!(
        metadata["hard_calls"],
        serde_json::json!({"rule": "file", "field": "hard-call track"})
    );
}

#[test]
fn the_ingest_report_records_what_the_dataset_cannot() {
    let dir = TempDir::new().unwrap();
    let input = write_fileset(dir.path(), "cohort", &fixture());
    let output = dir.path().join("out.roar").to_string_lossy().into_owned();
    let working = dir.path().join("work").to_string_lossy().into_owned();

    run_convert(ingest_config(&input, &output, &working)).expect("the ingest must succeed");

    let report: serde_json::Value = serde_json::from_slice(
        &std::fs::read(std::path::Path::new(&output).join("pgen_ingest_report.json"))
            .expect("the ingest report must be written beside the dataset"),
    )
    .expect("the report must be JSON");

    assert_eq!(report["rows_emitted"], 5);
    assert_eq!(report["shards"], 1);
    // Six samples over five variants.
    let total: u64 = [
        "hom_ref_calls",
        "het_calls",
        "hom_alt_calls",
        "missing_calls",
    ]
    .iter()
    .map(|key| report[*key].as_u64().unwrap())
    .sum();
    assert_eq!(total, 30);
    assert!(
        report["missing_calls"].as_u64().unwrap() >= 8,
        "the fixture's missing calls must be counted: {report}"
    );
    assert_eq!(
        report["raw_records"], 5,
        "a fixed-width fileset is all record type 0"
    );
}

/// The refusal that keeps ordinals meaning one thing. Applied at the library
/// entry point, not only in the CLI, because `run_convert` is reachable with a
/// hand-built config that never passed through clap.
#[test]
fn row_dropping_filters_are_refused_at_the_library_entry_point() {
    let dir = TempDir::new().unwrap();
    let input = write_fileset(dir.path(), "cohort", &fixture());
    let output = dir.path().join("out.roar").to_string_lossy().into_owned();
    let working = dir.path().join("work").to_string_lossy().into_owned();

    for (label, mutate) in [
        (
            "--variant-list",
            Box::new(|c: &mut ConvertConfig| c.variant_list_file = Some("/dev/null".into()))
                as Box<dyn Fn(&mut ConvertConfig)>,
        ),
        (
            "--min-maf",
            Box::new(|c: &mut ConvertConfig| c.min_maf = Some(0.01)),
        ),
        (
            "--filter-samples",
            Box::new(|c: &mut ConvertConfig| c.filter_sample_set_file = Some("/dev/null".into())),
        ),
        (
            "--exclude-samples",
            Box::new(|c: &mut ConvertConfig| c.exclude_sample_set_file = Some("/dev/null".into())),
        ),
    ] {
        let mut config = ingest_config(&input, &output, &working);
        mutate(&mut config);
        let error = run_convert(config)
            .map(|_| String::new())
            .unwrap_err()
            .to_string();
        assert!(error.contains(label), "{label} must be named: {error}");
        assert!(
            error.contains("`variant-filter`"),
            "the refusal must name the way to filter: {error}"
        );
    }
    assert!(
        !std::path::Path::new(&output).exists(),
        "a refused run must not leave a dataset behind"
    );
}

#[test]
fn a_glob_over_several_filesets_ingests_as_one_cohort() {
    let dir = TempDir::new().unwrap();
    write_fileset(
        dir.path(),
        "part_a",
        &[
            ("chr1", 100, calls("012.00")),
            ("chr1", 200, calls("2.1001")),
        ],
    );
    write_fileset(
        dir.path(),
        "part_b",
        &[
            ("chr2", 300, calls("101.22")),
            ("chr2", 400, calls("...012")),
        ],
    );
    let output = dir.path().join("out.roar").to_string_lossy().into_owned();
    let working = dir.path().join("work").to_string_lossy().into_owned();

    let mut config = ingest_config("", &output, &working);
    config.pgen = PgenIngestSettings {
        glob: Some(dir.path().join("*.pgen").to_string_lossy().into_owned()),
        ..Default::default()
    };
    run_convert(config).expect("a glob must ingest as one cohort");

    let rows = read_back(&output);
    assert_eq!(rows.len(), 4);
    assert!(rows.contains_key("chr1:100:A:G"));
    assert!(rows.contains_key("chr2:400:A:G"));
}
