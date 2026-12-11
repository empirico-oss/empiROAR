//! BGEN through the real convert pipeline, and back.
//!
//! The `empiroar-bgen` suite pins the byte layout against hand-built fixtures.
//! What this file asserts is the thing that suite cannot: that a BGEN ingested
//! through `run_convert` produces a dataset the rest of empiroar can actually
//! open and use — correct metadata, canonical row identity, and calls that
//! survive a read back through the production repository.
//!
//! Every fixture gives its four samples **distinct call classes** — hom-ref,
//! het, hom-alt, missing. Both known orientation traps flip hom-ref against
//! hom-alt, so an assertion over homozygotes alone would pass with either bug
//! present.

use std::collections::HashMap;
use std::sync::Arc;

use croaring::Bitmap;
use empiroar_bgen::write::{BgenWriteOptions, BgenWriter};
use empiroar_bgen::Compression;
use empiroar_convert::run::{ConvertConfig, ConvertInputFormat, ConvertOutputFormat};
use empiroar_convert::{run_convert, BgenExportSettings, BgenIngestSettings};
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use empiroar_genotype_io::genotype_parquet_write::GenotypeColumnCompression;
use empiroar_storage::{LocalStorageBackend, StorageBackend, WriteMode};
use tempfile::TempDir;

/// One variant's calls, as sample indices per class.
struct Calls {
    hets: Vec<u32>,
    alt_homs: Vec<u32>,
    missings: Vec<u32>,
}

fn bitmap(values: &[u32]) -> Bitmap {
    let mut b = Bitmap::new();
    b.add_many(values);
    b
}

/// Write a BGEN with four samples covering all four call classes.
///
/// Built with the production writer rather than by hand: the byte layout is
/// already pinned by literal fixtures in `empiroar-bgen`, and what this file
/// exercises is the pipeline above it.
fn write_named_bgen(
    path: &str,
    samples: &[String],
    variants: &[(&str, u32, &str, &str, Calls)],
) -> Vec<String> {
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let mut writer = BgenWriter::create(
        path,
        &samples,
        BgenWriteOptions {
            compression: Compression::Zlib,
            bits: 8,
        },
        storage,
    )
    .expect("the fixture must be writable");

    for (chrom, pos, ref_allele, alt_allele, calls) in variants {
        writer
            .write_variant(
                chrom,
                *pos,
                &format!("{chrom}:{pos}:{ref_allele}:{alt_allele}"),
                ref_allele,
                alt_allele,
                &bitmap(&calls.hets),
                &bitmap(&calls.alt_homs),
                &bitmap(&calls.missings),
            )
            .expect("a variant must be writable");
    }
    writer.finish().expect("the container must close");
    samples.to_vec()
}

fn write_input_bgen(path: &str, variants: &[(&str, u32, &str, &str, Calls)]) -> Vec<String> {
    let samples: Vec<String> = (0..4).map(|i| format!("S{i}")).collect();
    write_named_bgen(path, &samples, variants)
}

#[test]
fn cross_shard_sample_order_warns_once_per_ingest_plan() {
    use std::sync::Mutex;

    struct OrderWarnings(Mutex<Vec<log::Level>>);

    impl log::Log for OrderWarnings {
        fn enabled(&self, _: &log::Metadata<'_>) -> bool {
            true
        }

        fn log(&self, record: &log::Record<'_>) {
            if record
                .args()
                .to_string()
                .contains("cross-shard sample order")
            {
                self.0.lock().unwrap().push(record.level());
            }
        }

        fn flush(&self) {}
    }

    static WARNINGS: OrderWarnings = OrderWarnings(Mutex::new(Vec::new()));
    log::set_logger(&WARNINGS).expect("install the sample-order log capture");
    log::set_max_level(log::LevelFilter::Debug);

    let dir = TempDir::new().unwrap();
    for chrom in ["chr1", "chr2"] {
        let path = dir.path().join(format!("{chrom}.bgen"));
        let calls = Calls {
            hets: vec![1],
            alt_homs: vec![2],
            missings: vec![3],
        };
        write_input_bgen(path.to_str().unwrap(), &[(chrom, 100, "A", "G", calls)]);

        // In the BGEN header, the first-variant offset is relative to byte 4.
        // Remove the sample identifier block and clear bit 31 of the flags.
        let mut bytes = std::fs::read(&path).unwrap();
        let first_variant = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize + 4;
        let header_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let header_end = header_len as usize + 4;
        bytes.drain(header_end..first_variant);
        bytes[..4].copy_from_slice(&header_len.to_le_bytes());
        bytes[header_end - 1] &= 0x7f;
        std::fs::write(&path, bytes).unwrap();
    }
    let sample_file = dir.path().join("cohort.sample");
    std::fs::write(
        &sample_file,
        "ID_1 ID_2 missing\n0 0 0\nS0 S0 0\nS1 S1 0\nS2 S2 0\nS3 S3 0\n",
    )
    .unwrap();

    for output in ["first.roar", "second.roar"] {
        let mut config = ingest_config(
            dir.path().join("chr1.bgen").to_str().unwrap(),
            dir.path().join(output).to_str().unwrap(),
            dir.path().to_str().unwrap(),
        );
        config.bgen.input = None;
        config.bgen.glob = Some(dir.path().join("*.bgen").to_str().unwrap().to_owned());
        config.bgen.sample_file = Some(sample_file.to_str().unwrap().to_owned());
        run_convert(config).unwrap();
        let warnings = std::mem::take(&mut *WARNINGS.0.lock().unwrap());
        assert_eq!(warnings, [log::Level::Warn]);
    }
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
        from: ConvertInputFormat::Bgen,
        to: ConvertOutputFormat::Roar,
        output_path: output.to_string(),
        chromosomes: None,
        num_threads: 2,
        rows_per_batch: 2,
        batches_per_file: 2,
        genotype_compression: GenotypeColumnCompression::default(),
        // The convert default, worded for PLINK. Left as-is on purpose: the
        // ingest is expected to substitute a BGEN wording, and a custom
        // description here would skip that path entirely.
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
        hard_calls: Some(empiroar_core::hard_call_rule::HardCallChoice::Probability {
            min_probability: 0.9,
        }),
        vcf: Default::default(),
        bgen: BgenIngestSettings {
            input: Some(input.to_string()),
            ..Default::default()
        },
        bgen_export: Default::default(),
        pgen: Default::default(),
        trees: Default::default(),
    }
}

/// Read every variant back through the production repository, keyed by id.
fn decoded_alt_calls(path: &str) -> HashMap<String, (Vec<u32>, Vec<u32>, Vec<u32>)> {
    let repo = ParquetGenotypeRepository::new(path).expect("the dataset must open");
    let coding = DatasetGenotypeCoding::from_dataset_metadata(
        repo.metadata.minor_allele_encoded,
        repo.metadata.reference_used,
    );
    let n_samples = repo.metadata.total_sample_count as u32;
    let mut out = HashMap::new();
    for chunk in repo
        .stream_variants(64, None)
        .expect("the dataset must stream")
    {
        for genotype in chunk.expect("every chunk must decode") {
            let decoded = coding
                .into_alt_coded_for_analysis(genotype, n_samples)
                .expect("decode output")
                .genotype()
                .clone();
            out.insert(
                decoded.variant_id.clone(),
                (
                    decoded.hets.to_vec(),
                    decoded.encoded_homs.to_vec(),
                    decoded.missings.to_vec(),
                ),
            );
        }
    }
    out
}

fn read_back(path: &str) -> HashMap<String, (Vec<u32>, Vec<u32>, Vec<u32>)> {
    let repo = ParquetGenotypeRepository::new(path).expect("the dataset must open");
    let mut out = HashMap::new();
    // The iterator yields one chunk per call, not one variant.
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

fn fixture_variants() -> Vec<(&'static str, u32, &'static str, &'static str, Calls)> {
    vec![
        (
            "chr1",
            100,
            "A",
            "G",
            Calls {
                hets: vec![1],
                alt_homs: vec![2],
                missings: vec![3],
            },
        ),
        (
            "chr1",
            200,
            "C",
            "T",
            Calls {
                hets: vec![2],
                alt_homs: vec![0],
                missings: vec![1],
            },
        ),
        (
            "chr2",
            300,
            "GG",
            "A",
            Calls {
                hets: vec![0, 3],
                alt_homs: vec![1],
                missings: vec![],
            },
        ),
    ]
}

/// The acceptance case: a BGEN becomes a dataset the rest of empiroar can open.
#[test]
fn a_bgen_ingest_produces_a_dataset_the_repository_can_read() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("cohort.bgen");
    let output = dir.path().join("out.roar");
    let samples = write_input_bgen(&input.to_string_lossy(), &fixture_variants());

    run_convert(ingest_config(
        &input.to_string_lossy(),
        &output.to_string_lossy(),
        &dir.path().join("work").to_string_lossy(),
    ))
    .expect("the conversion must succeed");

    let repo = ParquetGenotypeRepository::new(output.to_str().unwrap())
        .expect("the produced dataset must open through the production repository");

    assert_eq!(
        repo.metadata.sample_ids, samples,
        "the cohort's sample order is what every genotype bitmap indexes"
    );
    assert_eq!(repo.metadata.total_entity_count, 3);
    assert!(
        repo.metadata.description.contains("BGEN"),
        "the provenance must not still say PLINK: {}",
        repo.metadata.description
    );

    let chroms: std::collections::BTreeSet<&str> = repo
        .metadata
        .file_mappings
        .iter()
        .map(|m| m.chrom.as_str())
        .collect();
    assert_eq!(
        chroms,
        ["chr1", "chr2"].into_iter().collect(),
        "both chromosomes must be partitioned"
    );

    let rows = read_back(output.to_str().unwrap());
    assert_eq!(
        rows.len(),
        3,
        "every variant must survive; got {:?}",
        rows.keys()
    );
    // Row identity is rewritten to canonical CPRA, never carried from the BGEN
    // id or rsid columns.
    assert_eq!(
        rows["chr1:100:A:G"],
        (vec![1], vec![2], vec![3]),
        "all four call classes must survive the round trip"
    );
    assert_eq!(rows["chr1:200:C:T"], (vec![2], vec![0], vec![1]));
    assert_eq!(rows["chr2:300:GG:A"], (vec![0, 3], vec![1], vec![]));
}

/// The ingest report carries what the dataset itself cannot: how many calls the
/// rule declined to make, and how many rows came from where.
#[test]
fn a_bgen_ingest_writes_a_report_beside_the_metadata() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("cohort.bgen");
    let output = dir.path().join("out.roar");
    write_input_bgen(&input.to_string_lossy(), &fixture_variants());

    run_convert(ingest_config(
        &input.to_string_lossy(),
        &output.to_string_lossy(),
        &dir.path().join("work").to_string_lossy(),
    ))
    .unwrap();

    let report: serde_json::Value = serde_json::from_slice(
        &std::fs::read(output.join("bgen_ingest_report.json"))
            .expect("the report must sit beside metadata.json"),
    )
    .expect("the report must be JSON");

    assert_eq!(
        report["hard_calls"],
        serde_json::json!({"rule": "probability", "min_probability": 0.9, "field": "probabilities"})
    );
    assert_eq!(report["sample_identity"], "embedded");
    assert_eq!(report["bgen_spec_version"], "bgen-1.2");
    assert_eq!(report["variants_scanned"], 3);
    assert_eq!(report["rows_emitted"], 3);
    assert_eq!(
        report["rows_unphased"], 3,
        "every row came from an unphased block"
    );
    // 4 samples x 3 variants = 12 calls, and the classes must add up.
    let total = report["calls_hom_ref"].as_u64().unwrap()
        + report["calls_het"].as_u64().unwrap()
        + report["calls_hom_alt"].as_u64().unwrap()
        + report["calls_missing"].as_u64().unwrap();
    assert_eq!(total, 12, "every sample of every row must be accounted for");
    assert_eq!(report["calls_missing"], 2);
    assert_eq!(
        report["source_missing"], 2,
        "both no-calls came from the file rather than from the floor declining"
    );
}

/// A `--from bgen` run that also asks for a row filter must be refused, not
/// silently unfiltered: the anchor table counts unfiltered rows, so dropping any
/// would make an ordinal mean two different things.
#[test]
fn a_row_filter_is_refused_by_the_library_entry_point_too() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("cohort.bgen");
    let output = dir.path().join("out.roar");
    write_input_bgen(&input.to_string_lossy(), &fixture_variants());

    let mut config = ingest_config(
        &input.to_string_lossy(),
        &output.to_string_lossy(),
        &dir.path().join("work").to_string_lossy(),
    );
    config.min_maf = Some(0.1);

    let err = run_convert(config).expect_err("a row filter must be refused");
    assert!(err.to_string().contains("--min-maf"), "{err}");
    assert!(err.to_string().contains("`variant-filter`"), "{err}");
    assert!(
        !output.exists(),
        "the refusal must happen before anything is written"
    );
}

/// BGEN → ROAR → BGEN → ROAR. The second dataset must agree with the first,
/// which is what proves the writer and the reader share one understanding of the
/// format rather than two compensating errors.
#[test]
fn a_bgen_round_trip_through_roar_preserves_every_call() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("cohort.bgen");
    let first = dir.path().join("first.roar");
    let exported = dir.path().join("exported.bgen");
    let second = dir.path().join("second.roar");
    write_input_bgen(&input.to_string_lossy(), &fixture_variants());

    run_convert(ingest_config(
        &input.to_string_lossy(),
        &first.to_string_lossy(),
        &dir.path().join("w1").to_string_lossy(),
    ))
    .expect("first ingest");

    let mut export = ingest_config(
        &input.to_string_lossy(),
        &exported.to_string_lossy(),
        &dir.path().join("w2").to_string_lossy(),
    );
    export.from = ConvertInputFormat::Roar;
    export.to = ConvertOutputFormat::Bgen;
    export.input_path = Some(first.to_string_lossy().into_owned());
    export.bgen = Default::default();
    export.bgen_export = BgenExportSettings::default();
    export.hard_calls = None;
    run_convert(export).expect("export to bgen");

    run_convert(ingest_config(
        &exported.to_string_lossy(),
        &second.to_string_lossy(),
        &dir.path().join("w3").to_string_lossy(),
    ))
    .expect("second ingest");

    let before = read_back(first.to_str().unwrap());
    let after = read_back(second.to_str().unwrap());
    assert_eq!(
        before, after,
        "a round trip through BGEN must preserve every call of every sample"
    );

    let repo = ParquetGenotypeRepository::new(second.to_str().unwrap()).unwrap();
    assert_eq!(
        repo.metadata.sample_ids,
        (0..4).map(|i| format!("S{i}")).collect::<Vec<_>>(),
        "the exporter must embed the cohort so the re-ingest needs no .sample file"
    );
}

#[test]
fn two_bgen_sample_sets_outer_join_on_the_sample_axis() {
    let dir = TempDir::new().unwrap();
    let a_path = dir.path().join("cohort_a.bgen");
    let b_path = dir.path().join("cohort_b.bgen");
    let output = dir.path().join("merged.roar");
    let a_samples = vec!["A0".to_string(), "A1".to_string()];
    let b_samples = vec!["B0".to_string()];
    write_named_bgen(
        &a_path.to_string_lossy(),
        &a_samples,
        &[
            (
                "chr1",
                100,
                "A",
                "G",
                Calls {
                    hets: vec![0],
                    alt_homs: vec![],
                    missings: vec![],
                },
            ),
            (
                "chr1",
                300,
                "G",
                "T",
                Calls {
                    hets: vec![],
                    alt_homs: vec![1],
                    missings: vec![],
                },
            ),
        ],
    );
    write_named_bgen(
        &b_path.to_string_lossy(),
        &b_samples,
        &[(
            "chr1",
            200,
            "C",
            "T",
            Calls {
                hets: vec![0],
                alt_homs: vec![],
                missings: vec![],
            },
        )],
    );

    let mut config = ingest_config(
        &a_path.to_string_lossy(),
        &output.to_string_lossy(),
        &dir.path().join("work").to_string_lossy(),
    );
    config.concat_samples = vec![b_path.to_string_lossy().into_owned()];
    config.concat_outer = true;
    run_convert(config).expect("bgen sample-axis outer join");

    let repo = ParquetGenotypeRepository::new(output.to_str().unwrap()).expect("open merged");
    assert_eq!(
        repo.metadata.sample_ids,
        vec!["A0".to_string(), "A1".to_string(), "B0".to_string()]
    );
    assert_eq!(repo.metadata.total_entity_count, 3);
    let rows = read_back(output.to_str().unwrap());
    // Shared-axis private sites. A has the first and third; B has the second.
    // B's one sample is global index 2, stored missing where B has no row.
    assert_eq!(rows["chr1:100:A:G"].0, vec![0]);
    assert_eq!(rows["chr1:100:A:G"].2, vec![2]);
    assert_eq!(rows["chr1:200:C:T"].0, vec![2]);
    assert_eq!(rows["chr1:200:C:T"].2, vec![0, 1]);
    assert_eq!(rows["chr1:300:G:T"].1, vec![1]);
    assert_eq!(rows["chr1:300:G:T"].2, vec![2]);
}

#[test]
fn bgen_inner_join_matches_same_sites_stored_in_reverse_order() {
    let dir = TempDir::new().unwrap();
    let a_path = dir.path().join("cohort_a.bgen");
    let b_path = dir.path().join("cohort_b.bgen");
    let output = dir.path().join("merged.roar");
    write_named_bgen(
        &a_path.to_string_lossy(),
        &["A0".to_string()],
        &[
            (
                "chr1",
                100,
                "G",
                "T",
                Calls {
                    hets: vec![0],
                    alt_homs: vec![],
                    missings: vec![],
                },
            ),
            (
                "chr1",
                100,
                "G",
                "A",
                Calls {
                    hets: vec![],
                    alt_homs: vec![0],
                    missings: vec![],
                },
            ),
        ],
    );
    write_named_bgen(
        &b_path.to_string_lossy(),
        &["B0".to_string()],
        &[
            (
                "chr1",
                100,
                "G",
                "A",
                Calls {
                    hets: vec![0],
                    alt_homs: vec![],
                    missings: vec![],
                },
            ),
            (
                "chr1",
                100,
                "G",
                "T",
                Calls {
                    hets: vec![],
                    alt_homs: vec![0],
                    missings: vec![],
                },
            ),
        ],
    );

    let mut config = ingest_config(
        &a_path.to_string_lossy(),
        &output.to_string_lossy(),
        &dir.path().join("work").to_string_lossy(),
    );
    config.concat_samples = vec![b_path.to_string_lossy().into_owned()];
    run_convert(config).expect("inner join with reversed allele order");

    let rows = decoded_alt_calls(output.to_str().unwrap());
    assert_eq!(rows.len(), 2);
    assert_eq!(rows["chr1:100:G:A"].1, vec![0]);
    assert_eq!(rows["chr1:100:G:A"].0, vec![1]);
    assert!(rows["chr1:100:G:A"].2.is_empty());
    assert_eq!(rows["chr1:100:G:T"].0, vec![0]);
    assert_eq!(rows["chr1:100:G:T"].1, vec![1]);
    assert!(rows["chr1:100:G:T"].2.is_empty());
}

#[test]
fn bgen_outer_join_keeps_both_alts_when_file_order_differs_from_allele_order() {
    // G:T then G:A at the same position. Allele order is the reverse of
    // (pos, ref, alt) order, so a merge that walks file order drops G:T.
    let dir = TempDir::new().unwrap();
    let a_path = dir.path().join("cohort_a.bgen");
    let b_path = dir.path().join("cohort_b.bgen");
    let output = dir.path().join("merged.roar");
    write_named_bgen(
        &a_path.to_string_lossy(),
        &["A0".to_string()],
        &[
            (
                "chr1",
                100,
                "G",
                "T",
                Calls {
                    hets: vec![0],
                    alt_homs: vec![],
                    missings: vec![],
                },
            ),
            (
                "chr1",
                100,
                "G",
                "A",
                Calls {
                    hets: vec![],
                    alt_homs: vec![0],
                    missings: vec![],
                },
            ),
        ],
    );
    write_named_bgen(
        &b_path.to_string_lossy(),
        &["B0".to_string()],
        &[(
            "chr1",
            100,
            "G",
            "A",
            Calls {
                hets: vec![0],
                alt_homs: vec![],
                missings: vec![],
            },
        )],
    );

    let mut config = ingest_config(
        &a_path.to_string_lossy(),
        &output.to_string_lossy(),
        &dir.path().join("work").to_string_lossy(),
    );
    config.concat_samples = vec![b_path.to_string_lossy().into_owned()];
    config.concat_outer = true;
    run_convert(config).expect("outer join with reversed allele order");

    let rows = decoded_alt_calls(output.to_str().unwrap());
    assert_eq!(rows.len(), 2, "both alleles at position 100 must survive");
    // G:A is shared. A's hom-alt stays at 0. B's het shifts to 1.
    assert_eq!(rows["chr1:100:G:A"].1, vec![0]);
    assert_eq!(rows["chr1:100:G:A"].0, vec![1]);
    assert!(rows["chr1:100:G:A"].2.is_empty());
    // G:T is private to A. B's sample is the missing span [1, 2).
    assert_eq!(rows["chr1:100:G:T"].0, vec![0]);
    assert_eq!(rows["chr1:100:G:T"].2, vec![1]);
}

#[test]
fn bgen_concat_refuses_a_glob_of_one_cohort() {
    let dir = TempDir::new().unwrap();
    let mut config = ingest_config(
        &dir.path().join("a.bgen").to_string_lossy(),
        &dir.path().join("out.roar").to_string_lossy(),
        &dir.path().join("work").to_string_lossy(),
    );
    config.concat_samples = vec![dir.path().join("b.bgen").to_string_lossy().into_owned()];
    config.bgen.glob = Some(
        dir.path()
            .join("shards/*.bgen")
            .to_string_lossy()
            .into_owned(),
    );
    let err = run_convert(config)
        .expect_err("glob with concat")
        .to_string();
    assert!(err.contains("--bgen-glob"), "{err}");
}

#[test]
fn bgen_concat_refuses_a_shared_sample_file() {
    let dir = TempDir::new().unwrap();
    let mut config = ingest_config(
        &dir.path().join("a.bgen").to_string_lossy(),
        &dir.path().join("out.roar").to_string_lossy(),
        &dir.path().join("work").to_string_lossy(),
    );
    config.concat_samples = vec![dir.path().join("b.bgen").to_string_lossy().into_owned()];
    config.bgen.sample_file = Some(
        dir.path()
            .join("shared.sample")
            .to_string_lossy()
            .into_owned(),
    );
    let err = run_convert(config)
        .expect_err("shared sample file")
        .to_string();
    assert!(err.contains("--bgen-sample"), "{err}");
}

/// A subset export writes the cohort it was asked for, and re-ingesting it
/// renumbers the calls to match.
#[test]
fn an_export_sample_filter_narrows_the_written_cohort() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("cohort.bgen");
    let roar = dir.path().join("all.roar");
    let exported = dir.path().join("subset.bgen");
    let reingested = dir.path().join("subset.roar");
    write_input_bgen(&input.to_string_lossy(), &fixture_variants());

    run_convert(ingest_config(
        &input.to_string_lossy(),
        &roar.to_string_lossy(),
        &dir.path().join("w1").to_string_lossy(),
    ))
    .unwrap();

    let keep = dir.path().join("keep.txt");
    std::fs::write(&keep, "S1\nS3\n").unwrap();

    let mut export = ingest_config(
        &input.to_string_lossy(),
        &exported.to_string_lossy(),
        &dir.path().join("w2").to_string_lossy(),
    );
    export.from = ConvertInputFormat::Roar;
    export.to = ConvertOutputFormat::Bgen;
    export.input_path = Some(roar.to_string_lossy().into_owned());
    export.filter_sample_set_file = Some(keep.to_string_lossy().into_owned());
    export.bgen = Default::default();
    export.hard_calls = None;
    run_convert(export).expect("subset export");

    run_convert(ingest_config(
        &exported.to_string_lossy(),
        &reingested.to_string_lossy(),
        &dir.path().join("w3").to_string_lossy(),
    ))
    .unwrap();

    let repo = ParquetGenotypeRepository::new(reingested.to_str().unwrap()).unwrap();
    assert_eq!(
        repo.metadata.sample_ids,
        vec!["S1".to_string(), "S3".to_string()],
        "only the requested samples may be written, in dataset order"
    );

    // chr1:100 had S1 het, S2 hom-alt, S3 missing. Keeping S1 and S3 renumbers
    // them to 0 and 1, and S2's hom-alt must not survive.
    let rows = read_back(reingested.to_str().unwrap());
    assert_eq!(rows["chr1:100:A:G"], (vec![0], vec![], vec![1]));
}
