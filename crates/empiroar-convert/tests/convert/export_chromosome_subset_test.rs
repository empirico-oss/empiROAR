//! `convert --chromosomes` on the export directions (`--to plink|vcf|bgen|pgen|tsv`).
//!
//! The fixture holds two chr1 variants and one each on chr2 and chr3, one
//! parquet file per variant, so chr1 spans several partitions. Each export is
//! driven through `ConvertArgs` -> `convert_config_from_args` -> `run_convert`,
//! the path the CLI takes.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use empiroar::cli::args::{ConvertArgs, InputFormat, OutputFormat};
use empiroar::cli::commands::convert_config_from_args;
use empiroar::cli::{Source, Sourced};
use empiroar_bgen::plan::{BgenIngestPlan, BgenPlanOptions};
use empiroar_convert::run_convert;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_genotype_io::sidecar::SidecarPolicy;
use empiroar_storage::{LocalStorageBackend, StorageBackend, WriteMode};

/// Each export direction, with the output name it writes to. PLINK and PGEN
/// take a prefix; the others a file whose extension picks the encoding.
const DIRECTIONS: [(OutputFormat, &str); 5] = [
    (OutputFormat::Plink, "out"),
    (OutputFormat::Vcf, "out.vcf"),
    (OutputFormat::Bgen, "out.bgen"),
    (OutputFormat::Pgen, "out"),
    (OutputFormat::Tsv, "out.tsv"),
];

/// An explicit-tier resolved thread budget: `convert_config_from_args` takes
/// the resolved `runtime.threads` shape.
fn budget(count: u32) -> Sourced<u32> {
    Sourced::new(count, Source::Explicit)
}

fn genotype(variant_id: &str, het: &[u32]) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(variant_id.to_string());
    for &i in het {
        g.hets.add(i);
    }
    g
}

fn build_dataset(dir: &Path) -> String {
    build_roar(
        dir,
        "three_chrom.roar",
        &["chr1:100:A:G", "chr1:200:C:T", "chr2:50:G:A", "chr3:10:T:C"],
    )
}

/// One roar dataset holding `variant_ids`, one parquet file per variant. Variant
/// `i` is het in sample `i % 4`.
fn build_roar(dir: &Path, name: &str, variant_ids: &[&str]) -> String {
    let roar_dir = dir.join(name);
    let sample_ids: Vec<String> = (0..4).map(|i| format!("S{i}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = variant_ids
        .iter()
        .enumerate()
        .map(|(i, id)| genotype(id, &[(i % 4) as u32]))
        .collect();
    let n = ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().unwrap())
        .description("export chromosome subset test")
        .rows_per_batch(1)
        .batches_per_file(1)
        .build()
        .expect("build roar dataset");
    assert_eq!(n, variant_ids.len());
    roar_dir.to_str().unwrap().to_string()
}

/// Overwrite every parquet file of `chrom` with bytes no reader accepts, so an
/// export that opens one fails instead of passing by filtering rows afterwards.
fn corrupt_chromosome_files(roar: &str, chrom: &str) {
    let repo = ParquetGenotypeRepository::new(roar).expect("open roar");
    let mut corrupted = 0;
    for mapping in repo
        .metadata
        .file_mappings
        .iter()
        .filter(|m| m.chrom == chrom)
    {
        fs::write(Path::new(roar).join(&mapping.file_path), b"not parquet").unwrap();
        corrupted += 1;
    }
    assert!(corrupted > 0, "fixture has no {chrom} files to corrupt");
}

struct Export<'a> {
    to: OutputFormat,
    input: &'a str,
    output: &'a str,
    chromosomes: Option<&'a str>,
    variant_list: Option<&'a str>,
}

fn run(export: Export, working_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut args = ConvertArgs::for_plink_bed_triplet("placeholder", "b", "i", "f");
    args.to = export.to;
    args.from = InputFormat::Roar;
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.input = Some(export.input.to_string());
    args.output = export.output.to_string();
    args.chromosomes = export.chromosomes.map(str::to_string);
    args.variant_list = export.variant_list.map(str::to_string);
    args.optimize_layout = false;
    args.working_dir = working_dir.to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;
    run_convert(convert_config_from_args(args, &budget(1))?)
}

/// Export `chromosomes` of a fresh fixture in direction `to` and return the
/// chromosome of every variant the output holds, in output order.
fn exported_chromosomes(
    to: OutputFormat,
    output_name: &str,
    chromosomes: Option<&str>,
) -> Vec<String> {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_dataset(tmp.path());
    let out = tmp.path().join(output_name);
    let out = out.to_str().unwrap();
    run(
        Export {
            to,
            input: &input,
            output: out,
            chromosomes,
            variant_list: None,
        },
        tmp.path(),
    )
    .unwrap_or_else(|e| panic!("{to:?} export failed: {e}"));
    read_chromosomes(to, out)
}

fn read_chromosomes(to: OutputFormat, out: &str) -> Vec<String> {
    match to {
        // `.bim` strips the `chr` prefix.
        OutputFormat::Plink => text_column(&format!("{out}.bim"), 0)
            .into_iter()
            .map(|c| format!("chr{c}"))
            .collect(),
        OutputFormat::Vcf => text_column(out, 0),
        OutputFormat::Pgen => text_column(&format!("{out}.pvar"), 0),
        OutputFormat::Bgen => {
            let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
            let options = BgenPlanOptions {
                decode: empiroar_bgen::BgenDecodeOptions {
                    hard_calls: Some(
                        empiroar_bgen::semantics::resolve_hard_calls(
                            out,
                            Some(empiroar_core::hard_call_rule::HardCallChoice::Probability {
                                min_probability: 0.9,
                            }),
                        )
                        .unwrap(),
                    ),
                    ..Default::default()
                },
                sidecar: SidecarPolicy::Off,
                ..BgenPlanOptions::default()
            };
            let plan = BgenIngestPlan::build(out, &options, &storage).expect("plan exported bgen");
            plan.chromosomes()
                .iter()
                .flat_map(|c| std::iter::repeat_n(c.to_string(), plan.rows_per_chrom(c)))
                .collect()
        }
        // One row per (variant, sample): the first column is the variant id.
        OutputFormat::Tsv => {
            let mut ids = text_column(out, 0);
            ids.remove(0); // header
            ids.dedup();
            ids.iter()
                .map(|id| id.split(':').next().unwrap().to_string())
                .collect()
        }
        other => panic!("{other:?} is not an export direction"),
    }
}

/// Column `index` of every non-`#` line of a tab-separated file.
fn text_column(path: &str, index: usize) -> Vec<String> {
    fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {path}: {e}"))
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split('\t').nth(index).unwrap().to_string())
        .collect()
}

#[test]
fn every_export_writes_only_the_requested_chromosome() {
    for (to, name) in DIRECTIONS {
        assert_eq!(
            exported_chromosomes(to, name, Some("chr1")),
            vec!["chr1", "chr1"],
            "{to:?}: both chr1 partitions and nothing else"
        );
    }
}

#[test]
fn every_export_writes_each_of_several_requested_chromosomes() {
    for (to, name) in DIRECTIONS {
        assert_eq!(
            exported_chromosomes(to, name, Some("chr1,chr3")),
            vec!["chr1", "chr1", "chr3"],
            "{to:?}"
        );
    }
}

#[test]
fn every_export_without_a_subset_writes_every_chromosome() {
    for (to, name) in DIRECTIONS {
        assert_eq!(
            exported_chromosomes(to, name, None),
            vec!["chr1", "chr1", "chr2", "chr3"],
            "{to:?}"
        );
    }
}

/// The issue's cost: a chromosome-sized export must not read the rest of the
/// genome. VCF is checked in all three encodings its extension selects.
#[test]
fn no_export_opens_an_unrequested_chromosome() {
    let vcf_encodings = [
        (OutputFormat::Vcf, "out.vcf.gz"),
        (OutputFormat::Vcf, "out.bcf"),
    ];
    for (to, name) in DIRECTIONS.into_iter().chain(vcf_encodings) {
        let tmp = tempfile::tempdir().unwrap();
        let input = build_dataset(tmp.path());
        corrupt_chromosome_files(&input, "chr2");
        let out = tmp.path().join(name);
        run(
            Export {
                to,
                input: &input,
                output: out.to_str().unwrap(),
                chromosomes: Some("chr1,chr3"),
                variant_list: None,
            },
            tmp.path(),
        )
        .unwrap_or_else(|e| panic!("{to:?} {name} read an unrequested chromosome: {e}"));
    }
}

/// A variant list naming a chr2 variant must not make an export open chr2 when
/// `--chromosomes` leaves it out; TSV reads a list by key rather than by scan.
#[test]
fn a_variant_list_does_not_reopen_an_unrequested_chromosome() {
    for (to, name) in DIRECTIONS {
        let tmp = tempfile::tempdir().unwrap();
        let input = build_dataset(tmp.path());
        corrupt_chromosome_files(&input, "chr2");
        let list = tmp.path().join("variants.txt");
        fs::write(&list, "chr1:200:C:T\nchr2:50:G:A\n").unwrap();
        let out = tmp.path().join(name);
        run(
            Export {
                to,
                input: &input,
                output: out.to_str().unwrap(),
                chromosomes: Some("chr1"),
                variant_list: Some(list.to_str().unwrap()),
            },
            tmp.path(),
        )
        .unwrap_or_else(|e| panic!("{to:?} read an unrequested chromosome: {e}"));
    }
}

#[test]
fn an_export_matching_no_chromosome_fails_before_writing_anything() {
    for (to, name) in DIRECTIONS {
        let tmp = tempfile::tempdir().unwrap();
        let input = build_dataset(tmp.path());
        let out_dir = tmp.path().join("out_dir");
        fs::create_dir(&out_dir).unwrap();
        let out = out_dir.join(name);

        let err = run(
            Export {
                to,
                input: &input,
                output: out.to_str().unwrap(),
                chromosomes: Some("chr9"),
                variant_list: None,
            },
            tmp.path(),
        )
        .expect_err("chr9 is not in the dataset")
        .to_string();

        assert!(
            err.contains("chr9") && err.contains("chr1"),
            "{to:?}: {err}"
        );
        let written: Vec<_> = fs::read_dir(&out_dir).unwrap().collect();
        assert!(written.is_empty(), "{to:?} wrote {written:?}");
    }
}

#[test]
fn a_variant_list_and_a_chromosome_subset_intersect() {
    for (to, name) in DIRECTIONS {
        let tmp = tempfile::tempdir().unwrap();
        let input = build_dataset(tmp.path());
        let list = tmp.path().join("variants.txt");
        fs::write(&list, "chr1:200:C:T\nchr2:50:G:A\n").unwrap();
        let out = tmp.path().join(name);
        let out = out.to_str().unwrap();

        run(
            Export {
                to,
                input: &input,
                output: out,
                chromosomes: Some("chr1"),
                variant_list: Some(list.to_str().unwrap()),
            },
            tmp.path(),
        )
        .unwrap_or_else(|e| panic!("{to:?} export failed: {e}"));

        assert_eq!(read_chromosomes(to, out), vec!["chr1"], "{to:?}");
    }
}

/// A chromosome-subset VCF must not declare the chromosomes it left out.
#[test]
fn a_vcf_export_declares_only_the_requested_contigs() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_dataset(tmp.path());
    let out = tmp.path().join("out.vcf");
    let out = out.to_str().unwrap();
    run(
        Export {
            to: OutputFormat::Vcf,
            input: &input,
            output: out,
            chromosomes: Some("chr1,chr3"),
            variant_list: None,
        },
        tmp.path(),
    )
    .expect("export");

    let contigs: Vec<String> = fs::read_to_string(out)
        .unwrap()
        .lines()
        .filter(|l| l.starts_with("##contig="))
        .map(str::to_string)
        .collect();
    assert_eq!(contigs, vec!["##contig=<ID=chr1>", "##contig=<ID=chr3>"]);
}

/// The TSV size cap applies to the selected chromosomes, not the dataset: a
/// small chromosome of a dataset over the cap exports.
#[test]
fn a_tsv_export_sizes_its_cap_against_the_requested_chromosomes() {
    let tmp = tempfile::tempdir().unwrap();
    let roar_dir = tmp.path().join("large.roar");
    let mut genotypes = vec![genotype("chr1:100:A:G", &[0])];
    genotypes.extend((1..=25).map(|pos| genotype(&format!("chr2:{pos}:A:G"), &[1])));
    let sample_ids: Vec<String> = (0..4).map(|i| format!("S{i}")).collect();
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().unwrap())
        .description("tsv cap test")
        .build()
        .expect("build roar dataset");
    let input = roar_dir.to_str().unwrap();
    let out = tmp.path().join("out.tsv");
    let out = out.to_str().unwrap();
    let whole_dataset = |chromosomes| Export {
        to: OutputFormat::Tsv,
        input,
        output: out,
        chromosomes,
        variant_list: None,
    };

    run(whole_dataset(None), tmp.path()).expect_err("26 variants are over the cap");
    run(
        Export {
            to: OutputFormat::Tsv,
            input,
            output: out,
            chromosomes: Some("chr1"),
            variant_list: None,
        },
        tmp.path(),
    )
    .expect("one chr1 variant is under the cap");

    assert_eq!(read_chromosomes(OutputFormat::Tsv, out), vec!["chr1"]);
}

#[test]
fn an_export_with_one_absent_chromosome_fails_before_writing_anything() {
    for (to, name) in DIRECTIONS {
        let tmp = tempfile::tempdir().unwrap();
        let input = build_dataset(tmp.path());
        let out_dir = tmp.path().join("out_dir");
        fs::create_dir(&out_dir).unwrap();
        let out = out_dir.join(name);

        let err = run(
            Export {
                to,
                input: &input,
                output: out.to_str().unwrap(),
                chromosomes: Some("chr1,chrY"),
                variant_list: None,
            },
            tmp.path(),
        )
        .expect_err("chrY is not in the dataset")
        .to_string();

        assert!(err.contains("'chrY'"), "{to:?}: {err}");
        let written: Vec<_> = fs::read_dir(&out_dir).unwrap().collect();
        assert!(written.is_empty(), "{to:?} wrote {written:?}");
    }
}

/// Convert the PLINK fileset at `prefix` into a roar dataset under `dir`,
/// keeping `chromosomes`, and return the chromosomes it holds.
fn reconvert_plink(
    dir: &Path,
    prefix: &str,
    chromosomes: &str,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let output = dir.join("round_trip.roar");
    let mut args = ConvertArgs::for_plink_bed_triplet(
        output.to_str().unwrap(),
        &format!("{prefix}.bed"),
        &format!("{prefix}.bim"),
        &format!("{prefix}.fam"),
    );
    args.chromosomes = Some(chromosomes.to_string());
    args.optimize_layout = false;
    args.working_dir = dir.to_str().unwrap().to_string();
    run_convert(convert_config_from_args(args, &budget(1))?)?;
    let repo = ParquetGenotypeRepository::new(output.to_str().unwrap())?;
    let mut chroms: Vec<String> = repo
        .metadata
        .file_mappings
        .iter()
        .map(|m| m.chrom.clone())
        .collect();
    chroms.dedup();
    Ok(chroms)
}

/// An exported PLINK fileset writes bare `.bim` codes by design, so it is the
/// natural input for a `--chromosomes` request that must accept both spellings.
fn exported_plink_prefix(dir: &Path, variant_ids: &[&str]) -> String {
    let input = build_roar(dir, "source.roar", variant_ids);
    let prefix = dir.join("exported");
    run(
        Export {
            to: OutputFormat::Plink,
            input: &input,
            output: prefix.to_str().unwrap(),
            chromosomes: None,
            variant_list: None,
        },
        dir,
    )
    .expect("export to plink");
    prefix.to_str().unwrap().to_string()
}

#[test]
fn a_plink_round_trip_accepts_a_bare_chromosome_request() {
    let tmp = tempfile::tempdir().unwrap();
    let prefix = exported_plink_prefix(tmp.path(), &["chr21:100:A:G", "chr21:200:C:T"]);
    let bim = fs::read_to_string(format!("{prefix}.bim")).unwrap();
    assert!(bim.starts_with("21\t"), "export writes bare codes: {bim}");

    for request in ["21", "chr21"] {
        let work = tempfile::tempdir().unwrap();
        let chroms = reconvert_plink(work.path(), &prefix, request)
            .unwrap_or_else(|e| panic!("--chromosomes {request}: {e}"));
        assert_eq!(chroms, vec!["chr21"], "--chromosomes {request}");
    }
}

#[test]
fn a_plink_round_trip_accepts_a_mixed_spelling_list() {
    let tmp = tempfile::tempdir().unwrap();
    let prefix = exported_plink_prefix(
        tmp.path(),
        &[
            "chr1:100:A:G",
            "chr1:200:C:T",
            "chr21:50:G:A",
            "chr22:10:T:C",
        ],
    );

    let work = tempfile::tempdir().unwrap();
    let chroms = reconvert_plink(work.path(), &prefix, "chr1,21").expect("mixed list");
    assert_eq!(chroms, vec!["chr1", "chr21"]);
}

#[test]
fn a_plink_round_trip_with_an_absent_chromosome_writes_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let prefix = exported_plink_prefix(tmp.path(), &["chr21:100:A:G", "chr21:200:C:T"]);

    for request in ["22", "chr21,22"] {
        let work = tempfile::tempdir().unwrap();
        let err = reconvert_plink(work.path(), &prefix, request)
            .expect_err("chr22 is not in the fileset")
            .to_string();
        assert!(
            err.contains("--chromosomes: 'chr22'") && err.contains("chr21"),
            "--chromosomes {request}: {err}"
        );
        assert!(
            !work.path().join("round_trip.roar").exists(),
            "--chromosomes {request} wrote an output"
        );
    }
}
