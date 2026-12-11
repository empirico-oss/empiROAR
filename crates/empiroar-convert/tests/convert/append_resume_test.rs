//! `--write-mode append-skip-existing` rerun after a run that never committed
//! `metadata.json`.
//!
//! The catalog is committed once, after every chromosome is written, so a run
//! killed before that leaves `chrom=<C>/part-*.parquet` and `.claim` markers
//! with no catalog. The skip decision must come from the catalog: parts it does
//! not reference are not "already present".
//!
//! `rm metadata.json` after a successful first run is the deterministic
//! stand-in for the crash. Both runs share this test process, so they share
//! the default claim owner (host + pid): the rerun is the same logical run.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use empiroar::cli::args::{ConvertArgs, InputFormat};
use empiroar::cli::commands::convert_config_from_args;
use empiroar::cli::{Source, Sourced};
use empiroar_genotype_io::parquet_utils::read_existing_metadata;
use empiroar_storage::WriteMode;
use empiroar_vcf::SidecarPolicy;
use tempfile::TempDir;

const SAMPLES: usize = 4;

/// Two chromosomes, two variants each.
const BIM: &str = "\
1\tchr1:100:G:A\t0\t100\tA\tG
1\tchr1:200:G:A\t0\t200\tA\tG
2\tchr2:100:G:A\t0\t100\tA\tG
2\tchr2:200:G:A\t0\t200\tA\tG
";

const VCF: &str = "##fileformat=VCFv4.3
##contig=<ID=chr1,length=1000>
##contig=<ID=chr2,length=1000>
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\ts1\ts2\ts3
chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/0\t0/1\t1/1\t0/0
chr1\t200\t.\tC\tT\t.\t.\t.\tGT\t0/1\t0/1\t0/0\t1/1
chr2\t100\t.\tG\tA\t.\t.\t.\tGT\t1/1\t0/0\t0/1\t0/0
chr2\t200\t.\tT\tC\t.\t.\t.\tGT\t0/0\t0/0\t0/1\t0/1
";

#[derive(Clone, Copy)]
enum Format {
    Plink,
    Vcf,
}

struct Fixture {
    dir: TempDir,
    format: Format,
}

impl Fixture {
    fn new(format: Format) -> Self {
        let fixture = Self {
            dir: TempDir::new().unwrap(),
            format,
        };
        match format {
            Format::Plink => {
                let fam: String = (0..SAMPLES)
                    .map(|i| format!("s{i} s{i} 0 0 0 -9\n"))
                    .collect();
                // Four variants, one byte each: 0b10 (het) for sample 0 and
                // 0b00 (hom alt) for the rest keeps every row polymorphic.
                let mut bed = vec![0x6c, 0x1b, 0x01];
                bed.extend([0b0000_0010u8; 4]);
                fs::write(fixture.path("in.fam"), fam).unwrap();
                fs::write(fixture.path("in.bim"), BIM).unwrap();
                fs::write(fixture.path("in.bed"), bed).unwrap();
            }
            Format::Vcf => fs::write(fixture.path("in.vcf"), VCF).unwrap(),
        }
        fixture
    }

    fn path(&self, name: &str) -> String {
        self.dir.path().join(name).to_str().unwrap().to_owned()
    }

    fn output(&self) -> std::path::PathBuf {
        self.dir.path().join("out.roar")
    }

    /// `convert --write-mode append-skip-existing` into `out.roar`.
    fn append(&self) -> Result<(), String> {
        let mut args = match self.format {
            Format::Plink => ConvertArgs::for_plink_bed_triplet(
                self.path("out.roar"),
                self.path("in.bed"),
                self.path("in.bim"),
                self.path("in.fam"),
            ),
            Format::Vcf => {
                let mut args =
                    ConvertArgs::for_plink_bed_triplet(self.path("out.roar"), "b", "i", "f");
                args.bed = None;
                args.bim = None;
                args.fam = None;
                args.from = InputFormat::Vcf;
                args.vcf = Some(self.path("in.vcf"));
                args.vcf_index_cache = SidecarPolicy::Off;
                args
            }
        };
        args.optimize_layout = false;
        args.working_dir = self.path("work");
        args.write_mode = WriteMode::AppendSkipExisting;
        let config = convert_config_from_args(args, &Sourced::new(1, Source::Explicit))
            .map_err(|e| e.to_string())?;
        empiroar_convert::run_convert(config)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    /// The state a run killed after its parts and before its commit leaves.
    fn interrupted_run(&self) {
        self.append().expect("first run");
        fs::remove_file(self.output().join("metadata.json")).unwrap();
    }
}

/// Every file under `root` with its bytes, by relative path.
fn snapshot(root: &Path) -> std::collections::BTreeMap<String, Vec<u8>> {
    fn walk(root: &Path, dir: &Path, out: &mut std::collections::BTreeMap<String, Vec<u8>>) {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, out);
            } else {
                let relative = path.strip_prefix(root).unwrap().to_string_lossy();
                out.insert(relative.into_owned(), fs::read(&path).unwrap());
            }
        }
    }
    let mut out = std::collections::BTreeMap::new();
    walk(root, root, &mut out);
    out
}

fn parts_on_disk(root: &Path) -> BTreeSet<String> {
    snapshot(root)
        .into_keys()
        .filter(|path| path.ends_with(".parquet"))
        .collect()
}

fn committed_parts(root: &Path) -> BTreeSet<String> {
    read_existing_metadata(root.to_str().unwrap())
        .unwrap()
        .expect("the rerun must commit metadata.json")
        .file_mappings
        .into_iter()
        .map(|mapping| mapping.file_path)
        .collect()
}

fn committed_chromosomes(root: &Path) -> BTreeSet<String> {
    read_existing_metadata(root.to_str().unwrap())
        .unwrap()
        .expect("the rerun must commit metadata.json")
        .file_mappings
        .into_iter()
        .map(|mapping| mapping.chrom)
        .collect()
}

fn every_chromosome() -> BTreeSet<String> {
    ["chr1", "chr2"].map(str::to_owned).into()
}

fn rerun_commits_every_chromosome(format: Format) {
    let fixture = Fixture::new(format);
    fixture.interrupted_run();
    let first_parts = parts_on_disk(&fixture.output());
    assert!(!first_parts.is_empty());

    fixture.append().expect("the rerun resumes its own claims");

    let root = fixture.output();
    assert_eq!(committed_chromosomes(&root), every_chromosome());
    assert_eq!(
        parts_on_disk(&root),
        committed_parts(&root),
        "a resumed chromosome keeps no part the catalog does not reference"
    );
}

#[test]
fn a_plink_rerun_after_an_uncommitted_run_commits_every_chromosome() {
    rerun_commits_every_chromosome(Format::Plink);
}

#[test]
fn a_vcf_rerun_after_an_uncommitted_run_commits_every_chromosome() {
    rerun_commits_every_chromosome(Format::Vcf);
}

/// Parts of an interrupted attempt that the rerun does not overwrite by name
/// (an attempt that got further than the rerun's first write) are cleared too.
#[test]
fn a_rerun_clears_the_extra_parts_an_interrupted_attempt_left() {
    let fixture = Fixture::new(Format::Plink);
    fixture.interrupted_run();
    let stray = fixture.output().join("chrom=chr1/part-7.parquet");
    fs::write(&stray, b"half a part").unwrap();

    fixture.append().expect("resumed");

    let root = fixture.output();
    assert!(!stray.exists());
    assert_eq!(committed_chromosomes(&root), every_chromosome());
    assert_eq!(parts_on_disk(&root), committed_parts(&root));
}

fn foreign_claim(fixture: &Fixture, chrom: &str) {
    fs::write(
        fixture.output().join(format!("chrom={chrom}/.claim")),
        r#"{"chrom":"x","owner":"run:somebody-else","claimed_at_utc":"2026-01-01T00:00:00Z"}"#,
    )
    .unwrap();
}

#[test]
fn a_rerun_over_a_foreign_claim_is_refused_naming_the_owner_before_any_write() {
    let fixture = Fixture::new(Format::Plink);
    fixture.interrupted_run();
    foreign_claim(&fixture, "chr2");
    let before = snapshot(&fixture.output());

    let err = fixture.append().expect_err("a foreign claim must refuse");

    assert!(
        err.contains("chr2") && err.contains("run:somebody-else"),
        "{err}"
    );
    assert_eq!(snapshot(&fixture.output()), before, "nothing is written");
}

#[test]
fn a_rerun_over_parts_no_claim_attributes_is_refused_naming_them() {
    for format in [Format::Plink, Format::Vcf] {
        let fixture = Fixture::new(format);
        fixture.interrupted_run();
        fs::remove_file(fixture.output().join("chrom=chr1/.claim")).unwrap();
        let before = snapshot(&fixture.output());

        let err = fixture
            .append()
            .expect_err("unattributable parts must be refused, not skipped");

        assert!(
            err.contains("chr1") && err.contains("part-0.parquet") && err.contains("claim"),
            "{err}"
        );
        assert_eq!(snapshot(&fixture.output()), before, "nothing is written");
    }
}

/// The recipe the user guide gives: a rerun after a successful run changes
/// nothing, because the catalog maps every chromosome.
#[test]
fn a_rerun_after_a_committed_run_skips_every_chromosome() {
    let fixture = Fixture::new(Format::Plink);
    fixture.append().expect("first run");
    let before = snapshot(&fixture.output());

    fixture.append().expect("rerun");

    let after = snapshot(&fixture.output());
    let parts = |files: &std::collections::BTreeMap<String, Vec<u8>>| {
        files
            .iter()
            .filter(|(name, _)| name.ends_with(".parquet"))
            .map(|(name, bytes)| (name.clone(), bytes.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(parts(&after), parts(&before));
    assert_eq!(committed_chromosomes(&fixture.output()), every_chromosome());
}
