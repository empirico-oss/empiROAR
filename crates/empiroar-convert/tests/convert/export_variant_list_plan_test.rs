//! `convert --variant-list` on the row exports (`--to vcf|plink|bgen|pgen`)
//! plans its read from the list instead of scanning every partition.
//!
//! The fixture holds one variant per parquet file, so a listed variant lives in
//! exactly one file and every other file is a partition the export has no
//! reason to open. Those files are overwritten with bytes no reader accepts: an
//! export that opens one fails, where a scan that filtered rows afterwards would
//! have passed. Each export is driven through `ConvertArgs` ->
//! `convert_config_from_args` -> `run_convert`, the path the CLI takes.

use std::fs;
use std::path::Path;

use empiroar::cli::args::{ConvertArgs, InputFormat, OutputFormat};
use empiroar::cli::commands::{convert_config_from_args, execute_plink_conversion};
use empiroar::cli::{Source, Sourced};
use empiroar_convert::optimize_layout::LayoutOptimization;
use empiroar_convert::run_convert;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_storage::WriteMode;

/// The row exports a list used to scan for. TSV already read by key.
const ROW_EXPORTS: [(OutputFormat, &str); 4] = [
    (OutputFormat::Vcf, "out.vcf"),
    (OutputFormat::Plink, "out"),
    (OutputFormat::Pgen, "out"),
    (OutputFormat::Bgen, "out.bgen"),
];

const VARIANTS: [&str; 6] = [
    "chr1:100:A:G",
    "chr1:200:C:T",
    "chr1:300:G:A",
    "chr2:50:G:A",
    "chr2:60:T:C",
    "chr3:10:T:C",
];

fn budget(count: u32) -> Sourced<u32> {
    Sourced::new(count, Source::Explicit)
}

/// One roar dataset, one parquet file per variant. Variant `i` is het in sample
/// `i % 4`, so a record's genotypes identify the variant it belongs to.
fn build_dataset(dir: &Path) -> String {
    let roar = dir.join("planned.roar");
    let genotypes: Vec<ETXRoaringGenotype> = VARIANTS
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let mut genotype = ETXRoaringGenotype::new(id.to_string());
            genotype.hets.add((i % 4) as u32);
            genotype
        })
        .collect();
    ParquetGenotypeRepository::build_dataset(&genotypes, (0..4).map(|i| format!("S{i}")).collect())
        .output_path(roar.to_str().unwrap())
        .description("variant list plan test")
        .rows_per_batch(1)
        .batches_per_file(1)
        .build()
        .expect("build roar dataset");
    roar.to_str().unwrap().to_string()
}

/// Overwrite every parquet file that does not hold one of `keep`.
fn corrupt_files_without(roar: &str, keep: &[&str]) {
    let repo = ParquetGenotypeRepository::new(roar).expect("open roar");
    let mut corrupted = 0;
    for mapping in &repo.metadata.file_mappings {
        let holds_listed = keep.iter().any(|id| {
            let (chrom, pos) = {
                let mut parts = id.split(':');
                (
                    parts.next().unwrap(),
                    parts.next().unwrap().parse::<u32>().unwrap(),
                )
            };
            mapping.chrom == chrom && mapping.min_pos <= pos && pos <= mapping.max_pos
        });
        if !holds_listed {
            fs::write(Path::new(roar).join(&mapping.file_path), b"not parquet").unwrap();
            corrupted += 1;
        }
    }
    assert_eq!(
        corrupted,
        VARIANTS.len() - keep.len(),
        "the fixture is one file per variant"
    );
}

fn run(
    to: OutputFormat,
    input: &str,
    output: &str,
    variant_list: Option<&str>,
    working_dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    run_with_samples(to, input, output, variant_list, None, working_dir)
}

fn run_with_samples(
    to: OutputFormat,
    input: &str,
    output: &str,
    variant_list: Option<&str>,
    filter_samples: Option<&str>,
    working_dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut args = ConvertArgs::for_plink_bed_triplet("placeholder", "b", "i", "f");
    args.to = to;
    args.from = InputFormat::Roar;
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.input = Some(input.to_string());
    args.output = output.to_string();
    args.variant_list = variant_list.map(str::to_string);
    args.filter_samples = filter_samples.map(str::to_string);
    args.optimize_layout = false;
    args.working_dir = working_dir.to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;
    run_convert(convert_config_from_args(args, &budget(1))?)
}

fn write_list(dir: &Path, ids: &[&str]) -> String {
    let path = dir.join("variants.txt");
    fs::write(&path, ids.join("\n") + "\n").unwrap();
    path.to_str().unwrap().to_string()
}

/// Variant ids of an export, in output order.
fn exported_ids(to: OutputFormat, out: &str) -> Vec<String> {
    let column = |path: &str, index: usize| -> Vec<String> {
        fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("read {path}: {e}"))
            .lines()
            .filter(|line| !line.starts_with('#'))
            .map(|line| line.split('\t').nth(index).unwrap().to_string())
            .collect()
    };
    match to {
        OutputFormat::Vcf => column(out, 2),
        OutputFormat::Plink => column(&format!("{out}.bim"), 1),
        OutputFormat::Pgen => column(&format!("{out}.pvar"), 2),
        OutputFormat::Bgen => {
            // A BGEN variant record opens with its id, so the byte offset of
            // each fixture id in the file gives the order the records were
            // written in, not just which ones are present.
            let bytes = fs::read(out).unwrap();
            let mut found: Vec<(usize, &str)> = VARIANTS
                .iter()
                .filter_map(|id| {
                    bytes
                        .windows(id.len())
                        .position(|window| window == id.as_bytes())
                        .map(|offset| (offset, *id))
                })
                .collect();
            found.sort();
            found.into_iter().map(|(_, id)| id.to_string()).collect()
        }
        other => panic!("{other:?} is not a row export"),
    }
}

/// The issue's cost: a lone lead variant must not open the rest of the dataset.
#[test]
fn a_single_listed_variant_opens_only_its_own_partition() {
    for (to, name) in ROW_EXPORTS {
        let tmp = tempfile::tempdir().unwrap();
        let input = build_dataset(tmp.path());
        corrupt_files_without(&input, &["chr2:60:T:C"]);
        let list = write_list(tmp.path(), &["chr2:60:T:C"]);
        let out = tmp.path().join(name);
        let out = out.to_str().unwrap();

        run(to, &input, out, Some(&list), tmp.path())
            .unwrap_or_else(|e| panic!("{to:?} opened an unlisted partition: {e}"));

        assert_eq!(exported_ids(to, out), vec!["chr2:60:T:C"], "{to:?}");
    }
}

/// Pruning inside a chromosome: chr1 spans three files and the list names the
/// outer two, so the middle one is skipped although its chromosome is read.
#[test]
fn a_list_skips_the_unlisted_partitions_of_a_chromosome_it_reads() {
    let listed = ["chr1:100:A:G", "chr1:300:G:A", "chr3:10:T:C"];
    for (to, name) in ROW_EXPORTS {
        let tmp = tempfile::tempdir().unwrap();
        let input = build_dataset(tmp.path());
        corrupt_files_without(&input, &listed);
        let list = write_list(tmp.path(), &["chr3:10:T:C", "chr1:300:G:A", "chr1:100:A:G"]);
        let out = tmp.path().join(name);
        let out = out.to_str().unwrap();

        run(to, &input, out, Some(&list), tmp.path())
            .unwrap_or_else(|e| panic!("{to:?} opened an unlisted partition: {e}"));

        // Dataset order, whatever order the list names them in.
        assert_eq!(exported_ids(to, out), listed, "{to:?}");
    }
}

/// A planned read must write what the scan wrote: same variants, same order,
/// same genotypes. The unplanned export of the whole dataset is the oracle.
#[test]
fn a_listed_vcf_matches_the_same_rows_of_the_full_export() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_dataset(tmp.path());
    let full = tmp.path().join("full.vcf");
    run(
        OutputFormat::Vcf,
        &input,
        full.to_str().unwrap(),
        None,
        tmp.path(),
    )
    .unwrap();
    let listed_ids = ["chr3:10:T:C", "chr1:200:C:T", "chr2:60:T:C"];
    let list = write_list(tmp.path(), &listed_ids);
    let planned = tmp.path().join("planned.vcf");
    run(
        OutputFormat::Vcf,
        &input,
        planned.to_str().unwrap(),
        Some(&list),
        tmp.path(),
    )
    .unwrap();

    let records = |path: &Path| -> Vec<String> {
        fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter(|line| !line.starts_with('#'))
            .map(str::to_string)
            .collect()
    };
    let expected: Vec<String> = records(&full)
        .into_iter()
        .filter(|line| {
            listed_ids
                .iter()
                .any(|id| line.split('\t').nth(2) == Some(id))
        })
        .collect();
    assert_eq!(expected.len(), listed_ids.len());
    assert_eq!(records(&planned), expected);
}

/// `.bim` and `.bed` carry one record per variant, in step. Each listed record
/// must equal the full export's record for that variant.
#[test]
fn a_listed_plink_matches_the_same_rows_of_the_full_export() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_dataset(tmp.path());
    let full = tmp.path().join("full");
    run(
        OutputFormat::Plink,
        &input,
        full.to_str().unwrap(),
        None,
        tmp.path(),
    )
    .unwrap();
    let listed_ids = ["chr3:10:T:C", "chr1:200:C:T", "chr2:60:T:C"];
    let list = write_list(tmp.path(), &listed_ids);
    let planned = tmp.path().join("planned");
    run(
        OutputFormat::Plink,
        &input,
        planned.to_str().unwrap(),
        Some(&list),
        tmp.path(),
    )
    .unwrap();

    // Four samples pack into one byte per variant after the 3-byte magic.
    let records = |prefix: &Path| -> Vec<(String, u8)> {
        let bim = fs::read_to_string(format!("{}.bim", prefix.display())).unwrap();
        let bed = fs::read(format!("{}.bed", prefix.display())).unwrap();
        bim.lines()
            .zip(&bed[3..])
            .map(|(line, byte)| (line.to_string(), *byte))
            .collect()
    };
    let expected: Vec<(String, u8)> = records(&full)
        .into_iter()
        .filter(|(line, _)| {
            listed_ids
                .iter()
                .any(|id| line.split('\t').nth(1) == Some(id))
        })
        .collect();
    assert_eq!(expected.len(), listed_ids.len());
    assert_eq!(records(&planned), expected);
}

/// The wrong id spelling prunes every partition. PLINK refuses a list that
/// matches nothing and must still quote an id from the input, which it can no
/// longer take from rows it never read.
#[test]
fn a_plink_list_in_the_wrong_spelling_is_refused_quoting_an_input_id() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_dataset(tmp.path());
    let list = write_list(tmp.path(), &["1:100:A:G"]);
    let out = tmp.path().join("out");

    let err = run(
        OutputFormat::Plink,
        &input,
        out.to_str().unwrap(),
        Some(&list),
        tmp.path(),
    )
    .expect_err("no listed id is in the input")
    .to_string();

    assert!(
        err.contains("matches none of the input's 6 variants")
            && err.contains("`1:100:A:G`")
            && err.contains("look like `chr1:100:A:G`"),
        "{err}"
    );
    assert!(!tmp.path().join("out.bed").exists(), "no half-written bed");
}

/// PLINK ingest of a few variants gives a Tier-A (minor-allele-encoded)
/// dataset, whose genotypes are complemented on export. The planned read must
/// hand the exporters the same decoded rows the scan did, including under a
/// sample subset, which re-indexes the bitmaps after the decode.
#[test]
fn a_listed_export_of_a_minor_encoded_dataset_with_a_sample_filter_matches_the_full_export() {
    let tmp = tempfile::tempdir().unwrap();
    let bim = [
        "1\t1:10:G:A\t0\t10\tG\tA",
        "1\t1:20:C:T\t0\t20\tC\tT",
        "2\t2:30:A:G\t0\t30\tA\tG",
    ];
    // Four samples per byte; the patterns mix hom-ref, het, hom-alt and missing,
    // with an alt-major site so a flip is stored.
    let bed_bytes: [u8; 3] = [0b00_10_10_01, 0b11_00_10_01, 0b10_10_11_00];
    let input = build_plink_roar(tmp.path(), &bim, &bed_bytes);
    assert!(
        ParquetGenotypeRepository::new(&input)
            .unwrap()
            .metadata
            .minor_allele_encoded,
        "the fixture must be Tier A for this test to mean anything"
    );
    let samples = tmp.path().join("keep.txt");
    fs::write(&samples, "s1\ns3\n").unwrap();
    let listed_ids = ["chr2:30:A:G", "chr1:20:C:T"];
    let list = write_list(tmp.path(), &listed_ids);

    let vcf = |name: &str, list: Option<&str>| -> Vec<String> {
        let out = tmp.path().join(name);
        run_with_samples(
            OutputFormat::Vcf,
            &input,
            out.to_str().unwrap(),
            list,
            Some(samples.to_str().unwrap()),
            tmp.path(),
        )
        .unwrap();
        fs::read_to_string(&out)
            .unwrap()
            .lines()
            .filter(|line| !line.starts_with('#'))
            .map(str::to_string)
            .collect()
    };
    let expected: Vec<String> = vcf("full.vcf", None)
        .into_iter()
        .filter(|line| {
            listed_ids
                .iter()
                .any(|id| line.split('\t').nth(2) == Some(id))
        })
        .collect();
    assert_eq!(expected.len(), 2);
    assert_eq!(vcf("planned.vcf", Some(&list)), expected);

    // `.bim` and `.bed` for the same subset.
    let plink = |name: &str, list: Option<&str>| -> Vec<(String, u8)> {
        let out = tmp.path().join(name);
        run_with_samples(
            OutputFormat::Plink,
            &input,
            out.to_str().unwrap(),
            list,
            Some(samples.to_str().unwrap()),
            tmp.path(),
        )
        .unwrap();
        let bim = fs::read_to_string(format!("{}.bim", out.display())).unwrap();
        let bed = fs::read(format!("{}.bed", out.display())).unwrap();
        bim.lines()
            .zip(&bed[3..])
            .map(|(line, byte)| (line.to_string(), *byte))
            .collect()
    };
    let expected: Vec<(String, u8)> = plink("full_plink", None)
        .into_iter()
        .filter(|(line, _)| {
            listed_ids
                .iter()
                .any(|id| line.split('\t').nth(1) == Some(id))
        })
        .collect();
    assert_eq!(expected.len(), 2);
    assert_eq!(plink("planned_plink", Some(&list)), expected);
}

/// A PLINK fileset of four samples (`s0`..`s3`) as a roar dataset.
fn build_plink_roar(dir: &Path, bim_lines: &[&str], bed_bytes: &[u8]) -> String {
    use std::io::Write;

    let bed = dir.join("in.bed");
    let bim = dir.join("in.bim");
    let fam = dir.join("in.fam");
    fs::write(&bim, bim_lines.join("\n") + "\n").unwrap();
    let mut fam_file = fs::File::create(&fam).unwrap();
    for i in 0..4 {
        writeln!(fam_file, "0\ts{i}\t0\t0\t0\t-9").unwrap();
    }
    let mut bed_file = fs::File::create(&bed).unwrap();
    bed_file.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    bed_file.write_all(bed_bytes).unwrap();

    let output = dir.join("plink_in.roar");
    let mut args = ConvertArgs::for_plink_bed_triplet(
        output.to_str().unwrap(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    args.optimize_layout = false;
    args.working_dir = dir.to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;
    let mut config = convert_config_from_args(args, &budget(1)).expect("config");
    config.layout_optimization = LayoutOptimization::Disabled;
    execute_plink_conversion(config).expect("ingest plink");
    output.to_str().unwrap().to_string()
}
