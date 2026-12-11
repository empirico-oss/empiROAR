//! The PLINK filters of `convert`: `--filter-samples` and `--variant-list` on
//! ingest, and `--variant-list` on `--to plink`.
//!
//! The `--filter-samples` oracle is `variant-filter --include-samples` over the
//! unfiltered conversion: the two must agree on the cohort, the rows that pass QC, and
//! every genotype. Datasets are compared through `--to plink`, which decodes
//! the stored orientation, so a difference in minor-allele encoding between
//! the two cannot mask or fake a genotype difference.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use arrow::array::{BooleanArray, StringArray};
use empiroar::cli::args::{ConvertArgs, InputFormat, OutputFormat};
use empiroar::cli::commands::convert_config_from_args;
use empiroar::cli::{Source, Sourced};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_storage::WriteMode;
use empiroar_variant_ops::variant_filter::{VariantFilterConfig, VariantFilterRunner};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use tempfile::TempDir;

const SAMPLES: usize = 8;

/// Alt dosage per sample; `None` is missing. The kept cohort is s1, s3, s4, s6.
const DOSAGES: [[Option<u8>; SAMPLES]; 5] = [
    // Carried only by dropped samples: monomorphic in the kept cohort.
    [
        Some(1),
        Some(0),
        Some(2),
        Some(0),
        Some(0),
        Some(1),
        Some(0),
        Some(0),
    ],
    // Alt-minor in the full cohort, alt-major in the kept one.
    [
        Some(0),
        Some(2),
        Some(0),
        Some(2),
        Some(2),
        Some(0),
        Some(1),
        Some(0),
    ],
    [
        Some(1),
        Some(1),
        None,
        Some(0),
        Some(1),
        Some(0),
        Some(0),
        Some(2),
    ],
    [
        Some(0),
        Some(0),
        Some(0),
        Some(1),
        None,
        Some(0),
        Some(0),
        Some(0),
    ],
    [
        None,
        Some(1),
        Some(1),
        Some(0),
        Some(0),
        Some(2),
        Some(1),
        Some(0),
    ],
];
const KEEP: [&str; 4] = ["s1", "s3", "s4", "s6"];

fn budget() -> Sourced<u32> {
    Sourced::new(1, Source::Explicit)
}

/// Variants no sample carries, on a second chromosome: `--min-mac 1` rejects
/// every one of them and none of `DOSAGES`.
const MONOMORPHIC: [[Option<u8>; SAMPLES]; 2] = [[Some(0); SAMPLES]; 2];

struct Fixture {
    dir: TempDir,
}

impl Fixture {
    /// `DOSAGES` on chr1.
    fn new() -> Self {
        Self::with_chromosomes(&[("1", &DOSAGES)])
    }

    /// `DOSAGES` on chr1 and `MONOMORPHIC` on chr2.
    fn two_chromosomes() -> Self {
        Self::with_chromosomes(&[("1", &DOSAGES), ("2", &MONOMORPHIC)])
    }

    /// One PLINK triplet holding each chromosome's rows at positions 100, 200, ...
    fn with_chromosomes(chromosomes: &[(&str, &[[Option<u8>; SAMPLES]])]) -> Self {
        let fixture = Self {
            dir: TempDir::new().expect("tempdir"),
        };
        let fam: String = (0..SAMPLES)
            .map(|i| format!("s{i} s{i} 0 0 0 -9\n"))
            .collect();
        let mut bim = String::new();
        let mut bed = vec![0x6c, 0x1b, 0x01];
        for (chrom, rows) in chromosomes {
            for (v, row) in rows.iter().enumerate() {
                let pos = (v + 1) * 100;
                bim.push_str(&format!("{chrom}\tchr{chrom}:{pos}:G:A\t0\t{pos}\tA\tG\n"));
                for quad in row.chunks(4) {
                    bed.push(quad.iter().enumerate().fold(0u8, |byte, (i, dosage)| {
                        byte | (plink_code(*dosage) << (2 * i))
                    }));
                }
            }
        }
        fs::write(fixture.path("in.fam"), fam).unwrap();
        fs::write(fixture.path("in.bim"), bim).unwrap();
        fs::write(fixture.path("in.bed"), bed).unwrap();
        fs::write(fixture.path("keep.txt"), KEEP.join("\n")).unwrap();
        fixture
    }

    fn path(&self, name: &str) -> String {
        self.dir.path().join(name).to_str().unwrap().to_owned()
    }

    fn ingest_args(&self, output: &str) -> ConvertArgs {
        let mut args = ConvertArgs::for_plink_bed_triplet(
            self.path(output),
            self.path("in.bed"),
            self.path("in.bim"),
            self.path("in.fam"),
        );
        args.optimize_layout = false;
        args.working_dir = self.path("work");
        args.write_mode = WriteMode::Overwrite;
        args
    }

    /// `variant-filter --include-samples keep.txt` over the unfiltered ingest.
    fn oracle(&self, min_mac: Option<u32>) -> String {
        convert(self.ingest_args("full.roar"));
        VariantFilterRunner::new(VariantFilterConfig {
            input_path: self.path("full.roar"),
            output_path: self.path("oracle.roar"),
            include_samples_file: Some(self.path("keep.txt")),
            min_mac,
            num_threads: 1,
            ..Default::default()
        })
        .execute()
        .expect("variant-filter");
        self.path("oracle.roar")
    }
}

fn plink_code(alt_dosage: Option<u8>) -> u8 {
    match alt_dosage {
        Some(2) => 0b00,
        Some(1) => 0b10,
        Some(_) => 0b11,
        None => 0b01,
    }
}

fn convert(args: ConvertArgs) {
    empiroar_convert::run_convert(convert_config_from_args(args, &budget()).expect("config"))
        .expect("convert");
}

/// Sample id -> per-variant `(variant id, alt dosage)`, read back through a
/// `--to plink` export of `roar`.
fn genotypes(roar: &str, dir: &Path) -> BTreeMap<String, Vec<(String, Option<u8>)>> {
    let prefix = dir.join("export").to_str().unwrap().to_owned();
    convert(export_args(roar, &prefix));
    read_plink(&prefix)
}

/// `convert --to plink -i roar -o prefix`.
fn export_args(roar: &str, prefix: &str) -> ConvertArgs {
    let mut args = ConvertArgs::for_plink_bed_triplet(prefix, "b", "i", "f");
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.from = InputFormat::Roar;
    args.to = OutputFormat::Plink;
    args.input = Some(roar.to_owned());
    args.optimize_layout = false;
    args
}

/// Sample id -> per-variant `(variant id, alt dosage)` of a PLINK fileset.
fn read_plink(prefix: &str) -> BTreeMap<String, Vec<(String, Option<u8>)>> {
    let samples: Vec<String> = fs::read_to_string(format!("{prefix}.fam"))
        .unwrap()
        .lines()
        .map(|line| line.split_whitespace().nth(1).unwrap().to_owned())
        .collect();
    let variants: Vec<(String, String)> = fs::read_to_string(format!("{prefix}.bim"))
        .unwrap()
        .lines()
        .map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            (fields[1].to_owned(), fields[4].to_owned())
        })
        .collect();
    let bed = fs::read(format!("{prefix}.bed")).unwrap();
    let stride = samples.len().div_ceil(4);
    samples
        .iter()
        .enumerate()
        .map(|(s, id)| {
            let calls = variants
                .iter()
                .enumerate()
                .map(|(v, (variant_id, a1))| {
                    let code = (bed[3 + v * stride + s / 4] >> (2 * (s % 4))) & 0b11;
                    let a1_count = match code {
                        0b00 => Some(2),
                        0b10 => Some(1),
                        0b11 => Some(0),
                        _ => None,
                    };
                    let alt = variant_id.rsplit(':').next().unwrap();
                    let alt_dosage = a1_count.map(|n| if a1 == alt { n } else { 2 - n });
                    (variant_id.clone(), alt_dosage)
                })
                .collect();
            (id.clone(), calls)
        })
        .collect()
}

fn sample_ids(roar: &str) -> Vec<String> {
    ParquetGenotypeRepository::new(roar)
        .expect("open roar")
        .metadata
        .sample_ids
        .clone()
}

/// The stored `encoded_allele_flip` of `variant_id`: whether minor-allele
/// encoding found ALT to be the major allele in the written cohort.
fn encoded_allele_flip(roar: &str, variant_id: &str) -> bool {
    let repo = ParquetGenotypeRepository::new(roar).expect("open roar");
    for mapping in &repo.metadata.file_mappings {
        let file = fs::File::open(repo.resolve_file_path(&mapping.file_path)).expect("part");
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .expect("parquet")
            .build()
            .expect("reader");
        for batch in reader {
            let batch = batch.expect("batch");
            let column = |name: &str| batch.column_by_name(name).expect(name).clone();
            let ids = column("genetic_entity_id");
            let ids = ids.as_any().downcast_ref::<StringArray>().unwrap();
            let flips = column("encoded_allele_flip");
            let flips = flips.as_any().downcast_ref::<BooleanArray>().unwrap();
            if let Some(row) = (0..batch.num_rows()).find(|&r| ids.value(r) == variant_id) {
                return flips.value(row);
            }
        }
    }
    panic!("{variant_id} is not in {roar}")
}

#[test]
fn filter_samples_writes_what_variant_filter_include_samples_writes() {
    let fixture = Fixture::new();
    let oracle = fixture.oracle(Some(1));

    let mut args = fixture.ingest_args("subject.roar");
    args.filter_samples = Some(fixture.path("keep.txt"));
    args.variant_qc.min_mac = Some(1);
    convert(args);
    let subject = fixture.path("subject.roar");

    assert_eq!(sample_ids(&subject), KEEP);
    let written = genotypes(&subject, &fixture.dir.path().join("subject_export"));
    assert_eq!(
        written,
        genotypes(&oracle, &fixture.dir.path().join("oracle_export"))
    );
    assert_eq!(
        written["s1"].len(),
        DOSAGES.len() - 1,
        "--min-mac 1 must count over the kept cohort, where the first variant is monomorphic"
    );
}

#[test]
fn minor_allele_encoding_counts_over_the_kept_cohort() {
    let fixture = Fixture::new();
    convert(fixture.ingest_args("full.roar"));
    let mut args = fixture.ingest_args("subject.roar");
    args.filter_samples = Some(fixture.path("keep.txt"));
    convert(args);

    assert!(!encoded_allele_flip(
        &fixture.path("full.roar"),
        "chr1:200:G:A"
    ));
    assert!(
        encoded_allele_flip(&fixture.path("subject.roar"), "chr1:200:G:A"),
        "ALT is the major allele among the kept samples"
    );
}

#[test]
fn filter_samples_orders_only_the_kept_cohort_under_optimize_layout() {
    let fixture = Fixture::new();
    let oracle = fixture.oracle(None);

    let groups = [("A", ["s6", "s3"]), ("B", ["s4", "s1"])];
    let jsonl: String = groups
        .iter()
        .map(|(name, ids)| {
            let path = fixture.path(&format!("{name}.ids"));
            fs::write(&path, ids.join("\n")).unwrap();
            format!("{{\"sample_set_id\":\"{name}\",\"sample_set_ids\":\"{path}\"}}\n")
        })
        .collect();
    fs::write(fixture.path("groups.jsonl"), jsonl).unwrap();

    let mut args = fixture.ingest_args("subject.roar");
    args.filter_samples = Some(fixture.path("keep.txt"));
    args.optimize_layout = true;
    args.sample_set_config = Some(fixture.path("groups.jsonl"));
    convert(args);
    let subject = fixture.path("subject.roar");

    assert_eq!(sample_ids(&subject), ["s6", "s3", "s4", "s1"]);
    assert_eq!(
        genotypes(&subject, &fixture.dir.path().join("subject_export")),
        genotypes(&oracle, &fixture.dir.path().join("oracle_export"))
    );
}

#[test]
fn a_variant_list_that_matches_nothing_is_refused_before_commit() {
    let fixture = Fixture::new();
    fs::write(fixture.path("bim_style.txt"), "1:100:G:A\n").unwrap();
    let mut args = fixture.ingest_args("subject.roar");
    args.variant_list = Some(fixture.path("bim_style.txt"));

    let err = empiroar_convert::run_convert(convert_config_from_args(args, &budget()).unwrap())
        .expect_err("an empty result must not exit 0");
    assert_eq!(
        err.to_string(),
        format!(
            "--variant-list {} matches none of the input's 5 variants. It lists ids such as \
             `1:100:G:A`; the input's ids look like `chr1:100:G:A`.",
            fixture.path("bim_style.txt")
        )
    );
    assert!(
        !Path::new(&fixture.path("subject.roar")).exists(),
        "the list is checked before anything is written"
    );
}

/// Every PLINK fileset in `prefix`, as `(variant id, alt dosage)` per sample,
/// read back through `--to plink`.
fn dataset_genotypes(
    fixture: &Fixture,
    roar: &str,
    export: &str,
) -> BTreeMap<String, Vec<(String, Option<u8>)>> {
    genotypes(&fixture.path(roar), &fixture.dir.path().join(export))
}

fn chrom_dir(fixture: &Fixture, roar: &str, chrom: &str) -> std::path::PathBuf {
    Path::new(&fixture.path(roar)).join(format!("chrom={chrom}"))
}

/// The part files under `chrom=<chrom>/`, sorted. None once the directory is gone.
fn parts(fixture: &Fixture, roar: &str, chrom: &str) -> Vec<String> {
    let Ok(entries) = fs::read_dir(chrom_dir(fixture, roar, chrom)) else {
        return Vec::new();
    };
    let mut parts: Vec<String> = entries
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.starts_with("part-"))
        .collect();
    parts.sort();
    parts
}

/// The part files the committed metadata names under `chrom=<chrom>/`, sorted.
fn referenced_parts(fixture: &Fixture, roar: &str, chrom: &str) -> Vec<String> {
    let repo = ParquetGenotypeRepository::new(fixture.path(roar)).expect("readable");
    let mut parts: Vec<String> = repo
        .metadata
        .file_mappings
        .iter()
        .filter(|mapping| mapping.chrom == chrom)
        .map(|mapping| {
            Path::new(&mapping.file_path)
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    parts.sort();
    parts
}

/// The chromosomes the committed metadata names, sorted and deduplicated.
fn committed_chromosomes(fixture: &Fixture, roar: &str) -> Vec<String> {
    let repo = ParquetGenotypeRepository::new(fixture.path(roar)).expect("readable");
    let mut chromosomes: Vec<String> = repo
        .metadata
        .file_mappings
        .iter()
        .map(|mapping| mapping.chrom.clone())
        .collect();
    chromosomes.sort();
    chromosomes.dedup();
    chromosomes
}

/// Everything about a two-chromosome dataset an overwrite could disturb: the
/// committed `metadata.json`, the part files on disk, and the genotypes a
/// reader decodes.
#[derive(Debug, PartialEq)]
struct Snapshot {
    metadata: String,
    chr1_parts: Vec<String>,
    chr2_parts: Vec<String>,
    genotypes: BTreeMap<String, Vec<(String, Option<u8>)>>,
}

impl Snapshot {
    fn of(fixture: &Fixture, roar: &str, export: &str) -> Self {
        Self {
            metadata: fs::read_to_string(Path::new(&fixture.path(roar)).join("metadata.json"))
                .expect("metadata.json"),
            chr1_parts: parts(fixture, roar, "chr1"),
            chr2_parts: parts(fixture, roar, "chr2"),
            genotypes: dataset_genotypes(fixture, roar, export),
        }
    }
}

/// An overwrite whose filters keep nothing commits nothing, and the old parts
/// are deleted only after a commit, so the previous dataset is untouched.
#[test]
fn an_overwrite_that_keeps_nothing_leaves_the_previous_dataset() {
    let fixture = Fixture::new();
    convert(fixture.ingest_args("subject.roar"));
    let before = dataset_genotypes(&fixture, "subject.roar", "before");
    let mut args = fixture.ingest_args("subject.roar");
    args.variant_qc.min_mac = Some(100);

    let err = empiroar_convert::run_convert(convert_config_from_args(args, &budget()).unwrap())
        .expect_err("an empty result must not exit 0");
    assert_eq!(
        err.to_string(),
        "No variants remain after filtering: all 5 input variants were rejected (--min-mac \
         rejected 5)."
    );
    assert_eq!(dataset_genotypes(&fixture, "subject.roar", "after"), before);
}

/// An overwrite that fails part-way through decoding leaves the previous
/// dataset readable: nothing was deleted before the commit it never reached.
#[test]
fn an_overwrite_that_fails_mid_run_leaves_the_previous_dataset() {
    let fixture = Fixture::new();
    convert(fixture.ingest_args("subject.roar"));
    let before = dataset_genotypes(&fixture, "subject.roar", "before");
    let bed = fs::read(fixture.path("in.bed")).unwrap();
    fs::write(fixture.path("in.bed"), &bed[..bed.len() - 2]).unwrap();

    empiroar_convert::run_convert(
        convert_config_from_args(fixture.ingest_args("subject.roar"), &budget()).unwrap(),
    )
    .expect_err("a truncated .bed must fail the run");
    assert_eq!(dataset_genotypes(&fixture, "subject.roar", "after"), before);
}

/// A successful overwrite writes its parts after the old ones and then removes
/// the old ones, so the directory holds exactly what the metadata references.
#[test]
fn a_successful_overwrite_keeps_only_the_parts_it_committed() {
    let fixture = Fixture::new();
    convert(fixture.ingest_args("subject.roar"));
    let first = parts(&fixture, "subject.roar", "chr1");
    let mut args = fixture.ingest_args("subject.roar");
    args.variant_qc.min_mac = Some(2);
    convert(args);

    let parts = parts(&fixture, "subject.roar", "chr1");
    assert_eq!(parts, referenced_parts(&fixture, "subject.roar", "chr1"));
    assert!(
        parts.iter().all(|part| !first.contains(part)),
        "the old parts are gone: before {first:?}, after {parts:?}"
    );
    let repo = ParquetGenotypeRepository::new(fixture.path("subject.roar")).expect("readable");
    assert!(repo.metadata.total_entity_count < DOSAGES.len());
}

/// An overwrite replaces the whole metadata, not only the chromosomes it
/// reads, so an overwrite of chr1 whose filters keep nothing would commit an
/// empty dataset although chr2 holds variants. It is refused, and neither
/// chromosome changes.
#[test]
fn an_overwrite_of_one_chromosome_that_keeps_nothing_leaves_every_chromosome() {
    let fixture = Fixture::two_chromosomes();
    convert(fixture.ingest_args("subject.roar"));
    let before = Snapshot::of(&fixture, "subject.roar", "before");
    let mut args = fixture.ingest_args("subject.roar");
    args.chromosomes = Some("chr1".to_owned());
    args.variant_qc.min_mac = Some(100);

    let err = empiroar_convert::run_convert(convert_config_from_args(args, &budget()).unwrap())
        .expect_err("an overwrite that commits no variants must not exit 0");
    assert_eq!(
        err.to_string(),
        "No variants remain after filtering: all 5 input variants were rejected (--min-mac \
         rejected 5)."
    );
    assert_eq!(Snapshot::of(&fixture, "subject.roar", "after"), before);
}

/// An overwrite of chr1 that keeps some of its variants succeeds, and the
/// metadata it commits names chr1 alone: an overwrite replaces the whole
/// metadata, so chr2 is not part of the dataset.
#[test]
fn an_overwrite_of_one_chromosome_commits_metadata_naming_only_that_chromosome() {
    let fixture = Fixture::two_chromosomes();
    convert(fixture.ingest_args("subject.roar"));
    let mut args = fixture.ingest_args("subject.roar");
    args.chromosomes = Some("chr1".to_owned());
    args.variant_qc.min_mac = Some(2);
    convert(args);

    assert_eq!(committed_chromosomes(&fixture, "subject.roar"), ["chr1"]);
    assert_eq!(
        parts(&fixture, "subject.roar", "chr1"),
        referenced_parts(&fixture, "subject.roar", "chr1")
    );
    let written: Vec<String> = dataset_genotypes(&fixture, "subject.roar", "after")["s0"]
        .iter()
        .map(|(id, _)| id.clone())
        .collect();
    assert_eq!(
        written,
        [
            "chr1:100:G:A",
            "chr1:200:G:A",
            "chr1:300:G:A",
            "chr1:500:G:A"
        ],
        "--min-mac 2 rejects chr1:400, whose MAC is 1"
    );
}

/// A full overwrite whose filters empty chr2 but not chr1 succeeds. chr2's old
/// parts are removed with nothing written in their place, and the metadata
/// names only chr1.
#[test]
fn an_overwrite_that_empties_one_chromosome_removes_its_old_parts() {
    let fixture = Fixture::two_chromosomes();
    convert(fixture.ingest_args("subject.roar"));
    assert!(!parts(&fixture, "subject.roar", "chr2").is_empty());
    let mut args = fixture.ingest_args("subject.roar");
    args.variant_qc.min_mac = Some(1);
    convert(args);

    assert_eq!(
        parts(&fixture, "subject.roar", "chr2"),
        Vec::<String>::new()
    );
    assert_eq!(committed_chromosomes(&fixture, "subject.roar"), ["chr1"]);
    assert_eq!(
        parts(&fixture, "subject.roar", "chr1"),
        referenced_parts(&fixture, "subject.roar", "chr1")
    );
    let repo = ParquetGenotypeRepository::new(fixture.path("subject.roar")).expect("readable");
    assert_eq!(repo.metadata.total_entity_count, DOSAGES.len());
}

/// With no dataset to keep, a run whose filters keep nothing is refused in
/// every write mode and leaves no `metadata.json`.
#[test]
fn a_first_write_that_keeps_nothing_is_refused_in_every_write_mode() {
    let fixture = Fixture::two_chromosomes();
    for mode in [
        WriteMode::ErrorIfExists,
        WriteMode::AppendSkipExisting,
        WriteMode::Overwrite,
    ] {
        let output = format!("{mode}.roar");
        let mut args = fixture.ingest_args(&output);
        args.write_mode = mode;
        args.variant_qc.min_mac = Some(100);

        let err = empiroar_convert::run_convert(convert_config_from_args(args, &budget()).unwrap())
            .expect_err("an empty result must not exit 0");
        assert_eq!(
            err.to_string(),
            "No variants remain after filtering: all 7 input variants were rejected (--min-mac \
             rejected 7).",
            "{mode}"
        );
        assert!(
            !Path::new(&fixture.path(&output))
                .join("metadata.json")
                .exists(),
            "{mode}"
        );
    }
}

/// An error-if-exists run that adds a chromosome, and rejects every variant on
/// it, keeps the chromosome already committed, as an append does.
#[test]
fn an_error_if_exists_run_that_rejects_a_new_chromosome_keeps_the_committed_one() {
    let fixture = Fixture::two_chromosomes();
    let run = |chromosome: &str| {
        let mut args = fixture.ingest_args("subject.roar");
        args.write_mode = WriteMode::ErrorIfExists;
        args.chromosomes = Some(chromosome.to_owned());
        args.variant_qc.min_mac = Some(1);
        empiroar_convert::run_convert(convert_config_from_args(args, &budget()).unwrap())
    };
    run("chr1").expect("chr1 passes --min-mac 1");
    let before = Snapshot::of(&fixture, "subject.roar", "before");

    run("chr2").expect("chr2 is rejected, but chr1 is already committed");
    let after = Snapshot::of(&fixture, "subject.roar", "after");
    assert_eq!(committed_chromosomes(&fixture, "subject.roar"), ["chr1"]);
    assert_eq!(after.chr1_parts, before.chr1_parts);
    assert_eq!(after.chr2_parts, Vec::<String>::new());
    assert_eq!(after.genotypes, before.genotypes);
}

/// A crash between an overwrite's commit and its cleanup leaves part files the
/// metadata does not name. The next overwrite of that chromosome removes them,
/// and the dataset reads as before.
#[test]
fn an_overwrite_removes_parts_an_interrupted_cleanup_left_behind() {
    let fixture = Fixture::two_chromosomes();
    convert(fixture.ingest_args("subject.roar"));
    let before = dataset_genotypes(&fixture, "subject.roar", "before");
    let chr1 = chrom_dir(&fixture, "subject.roar", "chr1");
    let committed = referenced_parts(&fixture, "subject.roar", "chr1");
    fs::copy(chr1.join(&committed[0]), chr1.join("part-7.parquet")).unwrap();

    convert(fixture.ingest_args("subject.roar"));

    assert!(!chr1.join("part-7.parquet").exists());
    assert_eq!(
        parts(&fixture, "subject.roar", "chr1"),
        referenced_parts(&fixture, "subject.roar", "chr1")
    );
    assert_eq!(dataset_genotypes(&fixture, "subject.roar", "after"), before);
}

#[test]
fn thresholds_that_reject_everything_name_the_flag_and_the_cohort() {
    let fixture = Fixture::new();
    let mut args = fixture.ingest_args("subject.roar");
    args.filter_samples = Some(fixture.path("keep.txt"));
    args.variant_qc.min_mac = Some(100);

    let err = empiroar_convert::run_convert(convert_config_from_args(args, &budget()).unwrap())
        .expect_err("an empty result must not exit 0");
    assert_eq!(
        err.to_string(),
        "No variants remain after filtering: all 5 input variants were rejected (--min-mac \
         rejected 5). The thresholds are counted over the 4 --filter-samples samples."
    );
    assert!(!Path::new(&fixture.path("subject.roar"))
        .join("metadata.json")
        .exists());
}

fn export_with_list(fixture: &Fixture, ids: &[&str]) -> (Result<(), String>, String) {
    convert(fixture.ingest_args("full.roar"));
    fs::write(fixture.path("export_list.txt"), ids.join("\n")).unwrap();
    let prefix = fixture.path("export");
    let mut args = export_args(&fixture.path("full.roar"), &prefix);
    args.variant_list = Some(fixture.path("export_list.txt"));
    let result = empiroar_convert::run_convert(convert_config_from_args(args, &budget()).unwrap())
        .map_err(|err| err.to_string());
    (result, prefix)
}

#[test]
fn to_plink_refuses_a_variant_list_that_matches_nothing_and_leaves_no_files() {
    let fixture = Fixture::new();
    let (result, prefix) = export_with_list(&fixture, &["1:100:G:A", "1:200:G:A"]);
    assert_eq!(
        result.expect_err("an empty export must not exit 0"),
        format!(
            "--variant-list {} matches none of the input's 5 variants. It lists ids such as \
             `1:100:G:A`; the input's ids look like `chr1:100:G:A`.",
            fixture.path("export_list.txt")
        )
    );
    for extension in ["bed", "bim", "fam"] {
        assert!(!Path::new(&format!("{prefix}.{extension}")).exists());
    }
}

#[test]
fn to_plink_exports_only_the_listed_ids_a_partial_list_matches() {
    let fixture = Fixture::new();
    let (result, prefix) =
        export_with_list(&fixture, &["chr1:100:G:A", "chr1:300:G:A", "1:500:G:A"]);
    result.expect("two listed ids are in the dataset");
    let written: Vec<String> = read_plink(&prefix)["s0"]
        .iter()
        .map(|(id, _)| id.clone())
        .collect();
    assert_eq!(written, ["chr1:100:G:A", "chr1:300:G:A"]);
}

#[test]
fn to_plink_applies_the_list_and_the_thresholds_together() {
    let fixture = Fixture::new();
    convert(fixture.ingest_args("full.roar"));
    fs::write(fixture.path("pair.txt"), "chr1:100:G:A\nchr1:200:G:A\n").unwrap();
    let prefix = fixture.path("export");
    let mut args = export_args(&fixture.path("full.roar"), &prefix);
    args.variant_list = Some(fixture.path("pair.txt"));
    // MAC 4 for chr1:100, 7 for chr1:200 over all eight samples.
    args.variant_qc.min_mac = Some(5);
    convert(args);
    let written: Vec<String> = read_plink(&prefix)["s0"]
        .iter()
        .map(|(id, _)| id.clone())
        .collect();
    assert_eq!(written, ["chr1:200:G:A"]);
}

/// A resumed `append-skip-existing` run whose chunks are all present reads no
/// rows, so the filter sees nothing; that is not "every variant rejected".
#[test]
fn a_resumed_append_with_filters_and_nothing_left_to_write_succeeds() {
    let fixture = Fixture::new();
    let run = || {
        let mut args = fixture.ingest_args("subject.roar");
        args.write_mode = WriteMode::AppendSkipExisting;
        args.variant_qc.min_mac = Some(1);
        empiroar_convert::run_convert(convert_config_from_args(args, &budget()).unwrap())
    };
    run().expect("first run");
    run().expect("the resumed run has nothing left to write and must not fail");
    let repo = ParquetGenotypeRepository::new(fixture.path("subject.roar")).expect("readable");
    assert_eq!(repo.metadata.total_entity_count, DOSAGES.len());
}

/// An append that reads a new chromosome and rejects every variant on it keeps
/// the variants already committed. The refusal is for a dataset that would hold
/// nothing, not for a run that added nothing.
#[test]
fn an_append_that_rejects_every_new_variant_keeps_the_committed_dataset() {
    let fixture = Fixture::two_chromosomes();
    let run = |chromosomes: Option<&str>| {
        let mut args = fixture.ingest_args("subject.roar");
        args.write_mode = WriteMode::AppendSkipExisting;
        args.variant_qc.min_mac = Some(1);
        args.chromosomes = chromosomes.map(str::to_owned);
        empiroar_convert::run_convert(convert_config_from_args(args, &budget()).unwrap())
    };

    run(Some("chr1")).expect("chr1 passes --min-mac 1");
    let repo = ParquetGenotypeRepository::new(fixture.path("subject.roar")).expect("readable");
    assert_eq!(repo.metadata.total_entity_count, DOSAGES.len());

    run(None).expect("chr2 is rejected, but chr1 is already committed");
    let repo = ParquetGenotypeRepository::new(fixture.path("subject.roar")).expect("readable");
    assert_eq!(repo.metadata.total_entity_count, DOSAGES.len());
    assert!(
        repo.metadata
            .file_mappings
            .iter()
            .all(|mapping| mapping.chrom != "chr2"),
        "a chromosome whose variants were all rejected must not gain a part: {:?}",
        repo.metadata
            .file_mappings
            .iter()
            .map(|mapping| &mapping.chrom)
            .collect::<Vec<_>>()
    );
    let chr2 = Path::new(&fixture.path("subject.roar")).join("chrom=chr2");
    if chr2.exists() {
        let parts: Vec<String> = fs::read_dir(&chr2)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name.starts_with("part-"))
            .collect();
        assert!(parts.is_empty(), "chr2 part files: {parts:?}");
    }
    run(None).expect("the same claim owner can retry the append");
}

/// An overwrite replaces the metadata outright, so refusing one chromosome
/// must not commit: that would drop the chromosomes this run never touched.
#[test]
fn an_overwrite_of_a_rejected_chromosome_keeps_the_others() {
    let fixture = Fixture::new();
    write_split_mac_triplet(&fixture);
    let mut first = fixture.ingest_args("subject.roar");
    first.variant_qc.min_mac = Some(1);
    convert(first);
    let before = dataset_genotypes(&fixture, "subject.roar", "before");

    let mut args = fixture.ingest_args("subject.roar");
    args.variant_qc.min_mac = Some(1);
    args.chromosomes = Some("chr2".to_owned());
    let err = empiroar_convert::run_convert(convert_config_from_args(args, &budget()).unwrap())
        .expect_err("an overwrite that adds nothing must not exit 0");
    assert!(
        err.to_string()
            .starts_with("No variants remain after filtering:"),
        "{err}"
    );
    assert_eq!(dataset_genotypes(&fixture, "subject.roar", "after"), before);
}

/// chr1 has two variants with MAC 1; chr2 has one monomorphic variant.
fn write_split_mac_triplet(fixture: &Fixture) {
    let fam: String = (0..SAMPLES)
        .map(|i| format!("s{i} s{i} 0 0 0 -9\n"))
        .collect();
    let rows: [(&str, &str, u32, bool); 3] = [
        ("1", "chr1", 100, true),
        ("1", "chr1", 200, true),
        ("2", "chr2", 300, false),
    ];
    let bim: String = rows
        .iter()
        .map(|(col, chrom, pos, _)| format!("{col}\t{chrom}:{pos}:G:A\t0\t{pos}\tA\tG\n"))
        .collect();
    let mut bed = vec![0x6c, 0x1b, 0x01];
    for (_, _, _, polymorphic) in rows {
        let dosages: [Option<u8>; SAMPLES] = if polymorphic {
            [
                Some(1),
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                Some(0),
            ]
        } else {
            [Some(0); SAMPLES]
        };
        for quad in dosages.chunks(4) {
            bed.push(quad.iter().enumerate().fold(0u8, |byte, (i, dosage)| {
                byte | (plink_code(*dosage) << (2 * i))
            }));
        }
    }
    fs::write(fixture.path("in.fam"), fam).unwrap();
    fs::write(fixture.path("in.bim"), bim).unwrap();
    fs::write(fixture.path("in.bed"), bed).unwrap();
}

/// An overwrite replaces the metadata, so rejecting a chromosome that is not
/// yet in the dataset must not commit: that would drop the chromosomes already
/// written.
#[test]
fn an_overwrite_of_a_new_chromosome_that_is_rejected_keeps_the_dataset() {
    let fixture = Fixture::new();
    write_split_mac_triplet(&fixture);
    let run = |chromosomes: &str| {
        let mut args = fixture.ingest_args("subject.roar");
        args.variant_qc.min_mac = Some(1);
        args.chromosomes = Some(chromosomes.to_owned());
        empiroar_convert::run_convert(convert_config_from_args(args, &budget()).unwrap())
    };

    run("chr1").expect("chr1 passes --min-mac 1");
    let err = run("chr2").expect_err("chr2 is rejected and overwrite must not commit");
    assert!(
        err.to_string()
            .starts_with("No variants remain after filtering:"),
        "{err}"
    );
    let repo = ParquetGenotypeRepository::new(fixture.path("subject.roar")).expect("readable");
    assert_eq!(repo.metadata.total_entity_count, 2);
    assert!(repo
        .metadata
        .file_mappings
        .iter()
        .all(|mapping| mapping.chrom == "chr1"));
}

/// A library caller that asks `--from roar` for a layout and a filter is told
/// the filter belongs to `variant-filter` and the layout to a second pass.
#[test]
fn a_roar_rewrite_given_a_filter_and_a_layout_names_the_second_pass() {
    let fixture = Fixture::new();
    convert(fixture.ingest_args("full.roar"));
    let ids = (0..SAMPLES).map(|i| format!("s{i}")).collect::<Vec<_>>();
    fs::write(fixture.path("all.ids"), ids.join("\n")).unwrap();
    fs::write(
        fixture.path("sets.jsonl"),
        format!(
            "{{\"sample_set_id\":\"all\",\"sample_set_ids\":\"{}\"}}\n",
            fixture.path("all.ids")
        ),
    )
    .unwrap();
    let mut args = export_args(&fixture.path("full.roar"), &fixture.path("out.roar"));
    args.to = OutputFormat::Roar;
    args.optimize_layout = true;
    args.sample_set_config = Some(fixture.path("sets.jsonl"));
    let mut config = convert_config_from_args(args, &budget()).expect("no filter yet");
    config.min_mac = Some(2);

    let err = empiroar_convert::run_convert(config)
        .expect_err("filters are refused")
        .to_string();
    assert!(
        err.contains(&format!(
            "empiroar variant-filter -i {} -o {} --min-mac 2",
            fixture.path("full.roar"),
            fixture.path("out.roar")
        )),
        "{err}"
    );
    assert!(
        err.ends_with("run `convert --from roar` on its output to apply --optimize-layout."),
        "{err}"
    );
}
