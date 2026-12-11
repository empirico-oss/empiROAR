//! Every row filter a mode declares in `honours` changes what that mode writes.
//!
//! The table refuses only what a mode leaves out. A mode that declares a group
//! and then ignores it passes validation and writes an unfiltered dataset with
//! a zero exit, so each declared group is run here against a fixture where one
//! of its flags must change the output.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use clap::{Parser, ValueEnum};
use tempfile::TempDir;

use super::{lookup, FlagGroup, InputSpelling};
use crate::cli::args::{ConvertArgs, InputFormat, OutputFormat};
use crate::cli::{Source, Sourced};

const ROW_FILTERS: [FlagGroup; 4] = [
    FlagGroup::QcFilters,
    FlagGroup::VariantList,
    FlagGroup::FilterSamples,
    FlagGroup::ExcludeSamples,
];

/// Alt-allele dosage per sample. `--min-maf 0.2` keeps the first two rows.
const DOSAGES: [[u8; 6]; 4] = [
    [1, 1, 1, 0, 0, 0],
    [2, 1, 0, 1, 0, 0],
    [1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1],
];

#[derive(Parser)]
struct ConvertCli {
    #[command(flatten)]
    args: ConvertArgs,
}

/// A six-sample, four-variant cohort as a PLINK triplet and as the roar
/// dataset `--from plink` writes from it, plus one list per filter flag.
struct Fixture {
    dir: TempDir,
}

impl Fixture {
    fn new() -> Self {
        let fixture = Self {
            dir: TempDir::new().expect("tempdir"),
        };
        fixture.write_plink();
        fs::write(fixture.path("variants.txt"), "chr1:100:G:A\n").expect("variant list");
        fs::write(fixture.path("keep.txt"), "s0\ns1\ns2\n").expect("keep list");
        fs::write(fixture.path("drop.txt"), "s0\n").expect("exclude list");
        let roar = fixture.path("cohort.roar");
        convert(&fixture.plink_input(&["-o", &roar]));
        fixture
    }

    fn path(&self, name: &str) -> String {
        self.dir
            .path()
            .join(name)
            .to_str()
            .expect("utf8")
            .to_owned()
    }

    fn write_plink(&self) {
        let fam: String = (0..6).map(|i| format!("s{i} s{i} 0 0 0 -9\n")).collect();
        let bim: String = (1..=DOSAGES.len())
            .map(|v| format!("1\tchr1:{p}:G:A\t0\t{p}\tA\tG\n", p = v * 100))
            .collect();
        let mut bed = vec![0x6c, 0x1b, 0x01];
        for row in DOSAGES {
            for quad in row.chunks(4) {
                bed.push(quad.iter().enumerate().fold(0u8, |byte, (i, dosage)| {
                    byte | (plink_code(*dosage) << (2 * i))
                }));
            }
        }
        fs::write(self.path("cohort.fam"), fam).expect("fam");
        fs::write(self.path("cohort.bim"), bim).expect("bim");
        fs::write(self.path("cohort.bed"), bed).expect("bed");
    }

    fn plink_input(&self, rest: &[&str]) -> Vec<String> {
        let mut argv = vec![
            "--bed".to_owned(),
            self.path("cohort.bed"),
            "--bim".to_owned(),
            self.path("cohort.bim"),
            "--fam".to_owned(),
            self.path("cohort.fam"),
            "--working-dir".to_owned(),
            self.path("work"),
        ];
        argv.extend(rest.iter().map(|s| s.to_string()));
        argv
    }

    /// One flag from `group`, chosen so honouring it must change the output.
    fn flag(&self, group: FlagGroup) -> [String; 2] {
        match group {
            FlagGroup::QcFilters => ["--min-maf".to_owned(), "0.2".to_owned()],
            FlagGroup::VariantList => ["--variant-list".to_owned(), self.path("variants.txt")],
            FlagGroup::FilterSamples => ["--filter-samples".to_owned(), self.path("keep.txt")],
            FlagGroup::ExcludeSamples => ["--exclude-samples".to_owned(), self.path("drop.txt")],
            other => panic!("{other:?} is not a row filter"),
        }
    }
}

/// PLINK 1 two-bit code for an A1 (alt) dosage.
fn plink_code(alt_dosage: u8) -> u8 {
    match alt_dosage {
        2 => 0b00,
        1 => 0b10,
        _ => 0b11,
    }
}

fn convert(argv: &[String]) {
    let args = ConvertCli::try_parse_from(
        std::iter::once("convert".to_owned()).chain(argv.iter().cloned()),
    )
    .expect("convert clap")
    .args;
    let config = super::super::convert_config_from_args(args, &Sourced::new(1, Source::Explicit))
        .expect("convert config");
    empiroar_convert::run_convert(config).expect("convert run");
}

/// What a run wrote: the cohort and row count of a roar dataset, whose
/// metadata carries timings, or the bytes of every exported file.
#[derive(Debug, PartialEq, Eq)]
enum Written {
    Roar {
        sample_ids: Vec<String>,
        variants: u64,
    },
    Files(BTreeMap<String, Vec<u8>>),
}

fn written(to: OutputFormat, dir: &Path) -> Written {
    if to == OutputFormat::Roar {
        let metadata: serde_json::Value = serde_json::from_slice(
            &fs::read(dir.join("out.roar").join("metadata.json")).expect("metadata"),
        )
        .expect("metadata json");
        return Written::Roar {
            sample_ids: serde_json::from_value(metadata["sample_ids"].clone()).expect("ids"),
            variants: metadata["total_entity_count"].as_u64().expect("count"),
        };
    }
    Written::Files(
        fs::read_dir(dir)
            .expect("run dir")
            .map(|entry| entry.expect("entry").path())
            .filter(|path| path.is_file())
            .map(|path| {
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                (name, fs::read(&path).expect("output"))
            })
            .collect(),
    )
}

fn output_name(to: OutputFormat) -> &'static str {
    match to {
        OutputFormat::Roar => "out.roar",
        OutputFormat::Plink | OutputFormat::Pgen => "out",
        OutputFormat::Vcf => "out.vcf",
        OutputFormat::Bgen => "out.bgen",
        OutputFormat::Tsv => "out.tsv",
    }
}

fn run(fixture: &Fixture, from: InputFormat, to: OutputFormat, flag: Option<&[String]>) -> Written {
    let label = lookup(from, to).label;
    let dir = TempDir::new().expect("run dir");
    let output = dir
        .path()
        .join(output_name(to))
        .to_str()
        .unwrap()
        .to_owned();
    let mut rest = vec![
        "--from".to_owned(),
        from.to_possible_value().unwrap().get_name().to_owned(),
        "--to".to_owned(),
        to.to_possible_value().unwrap().get_name().to_owned(),
        "-o".to_owned(),
        output,
    ];
    rest.extend(flag.into_iter().flatten().cloned());
    let argv = match lookup(from, to).input {
        InputSpelling::RoarDataset => {
            let mut argv = vec!["-i".to_owned(), fixture.path("cohort.roar")];
            argv.extend(rest);
            argv
        }
        InputSpelling::PlinkTriplet => {
            fixture.plink_input(&rest.iter().map(String::as_str).collect::<Vec<_>>())
        }
        _ => panic!("{label} declares a row filter but this test has no fixture for its input"),
    };
    convert(&argv);
    written(to, dir.path())
}

#[test]
fn every_declared_row_filter_changes_what_the_mode_writes() {
    // The lib tests share one process-wide cancel flag that dispatch tests set.
    let _cancel = empiroar_core::cancel::cancel_test_lock();
    empiroar_core::cancel::reset_cancel();
    let fixture = Fixture::new();
    let mut checked = 0;
    for &to in OutputFormat::value_variants() {
        for &from in InputFormat::value_variants() {
            // An export reads `--input` whatever `--from` says, so its row is one
            // mode however many `--from` values reach it.
            if to != OutputFormat::Roar && from != InputFormat::Plink {
                continue;
            }
            let spec = lookup(from, to);
            let declared: Vec<FlagGroup> = ROW_FILTERS
                .into_iter()
                .filter(|group| spec.honours.contains(group))
                .collect();
            if declared.is_empty() {
                continue;
            }
            let unfiltered = run(&fixture, from, to, None);
            assert_eq!(
                unfiltered,
                run(&fixture, from, to, None),
                "{from:?} -> {to:?} must write the same bytes twice for this check to mean anything"
            );
            for group in declared {
                let flag = fixture.flag(group);
                assert_ne!(
                    run(&fixture, from, to, Some(&flag)),
                    unfiltered,
                    "{from:?} -> {to:?} declares {group:?} but {} {} did not change its output",
                    flag[0],
                    flag[1]
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 0, "no mode declares a row filter");
}
