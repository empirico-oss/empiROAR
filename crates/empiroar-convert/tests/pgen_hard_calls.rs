//! `--hard-calls` against PGEN filesets that carry dosage tracks, through
//! `run_convert`.
//!
//! A dosage track sits after a record's main track. `file` decodes the main
//! track and skips the rest by record length, so a fileset with dosage tracks
//! must convert to exactly the dataset its dosage-free twin converts to: same
//! records, same main tracks, no trailing bytes. The PGEN reference oracle
//! asserts the same equality on externally written filesets; this asserts it
//! on hand-built records that put an LD-compressed record on a base carrying a
//! dosage track, including a base on the previous chromosome.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use empiroar_convert::run::{ConvertConfig, ConvertInputFormat, ConvertOutputFormat};
use empiroar_convert::{run_convert, PgenIngestSettings};
use empiroar_core::hard_call_rule::HardCallChoice;
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use empiroar_genotype_io::genotype_parquet_write::GenotypeColumnCompression;
use empiroar_storage::WriteMode;
use serde_json::{json, Value};
use tempfile::TempDir;

const SAMPLES: usize = 8;
const DOSAGE_BITS: u8 = 0b0110_0000;

/// `0` hom-REF, `1` het, `2` hom-ALT, `.` missing, as PGEN codes.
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

fn inverted(codes: &[u8]) -> Vec<u8> {
    codes
        .iter()
        .map(|code| match code {
            0 => 2,
            2 => 0,
            other => *other,
        })
        .collect()
}

#[derive(Clone)]
struct Record {
    record_type: u8,
    body: Vec<u8>,
}

impl Record {
    fn raw(codes: &[u8]) -> Self {
        let mut body = vec![0u8; codes.len().div_ceil(4)];
        for (index, code) in codes.iter().enumerate() {
            body[index / 4] |= code << ((index % 4) * 2);
        }
        Self {
            record_type: 0,
            body,
        }
    }

    /// Encoding 4: every sample outside hom-REF in a difflist.
    fn difflist_outside_hom_ref(codes: &[u8]) -> Self {
        let entries: Vec<(u8, u8)> = (0..codes.len() as u8)
            .zip(codes.iter().copied())
            .filter(|(_, code)| *code != 0)
            .collect();
        Self {
            record_type: 4,
            body: difflist(&entries),
        }
    }

    /// Encoding 2, or 3 when `invert`: the differences from `base`, which for
    /// encoding 3 are taken before the inversion the decoder applies after.
    fn ld(base: &[u8], target: &[u8], invert: bool) -> Self {
        let patched = if invert {
            inverted(target)
        } else {
            target.to_vec()
        };
        let entries: Vec<(u8, u8)> = (0..base.len() as u8)
            .zip(base.iter().zip(&patched))
            .filter(|(_, (b, t))| b != t)
            .map(|(sample, (_, t))| (sample, *t))
            .collect();
        Self {
            record_type: if invert { 3 } else { 2 },
            body: difflist(&entries),
        }
    }

    fn with_type_bits(mut self, bits: u8) -> Self {
        self.record_type |= bits;
        self
    }

    /// Opaque, never-zero trailing bytes behind the main track.
    fn with_dosage_track(self, bytes: usize) -> Self {
        let mut this = self.with_type_bits(DOSAGE_BITS);
        this.body
            .extend((0..bytes).map(|i| (i as u8).wrapping_mul(37).wrapping_add(11) | 1));
        this
    }
}

/// One difflist group, as the specification lays it out for at most 63 entries
/// over at most 256 samples: the count, a one-byte leader, no group size table,
/// the packed codes, then one-byte deltas.
fn difflist(entries: &[(u8, u8)]) -> Vec<u8> {
    assert!(entries.len() < 64);
    let mut out = vec![entries.len() as u8];
    let Some(&(leader, _)) = entries.first() else {
        return out;
    };
    out.push(leader);
    let mut codes = vec![0u8; entries.len().div_ceil(4)];
    for (index, (_, code)) in entries.iter().enumerate() {
        codes[index / 4] |= code << ((index % 4) * 2);
    }
    out.extend_from_slice(&codes);
    out.extend(entries.windows(2).map(|pair| pair[1].0 - pair[0].0));
    out
}

/// Storage mode `0x10` with 8-bit record types and 4-byte record lengths.
fn pgen_bytes(records: &[Record]) -> Vec<u8> {
    let variants = records.len();
    let header_len = 12 + 8 + variants + 4 * variants;
    let mut out = vec![0x6c, 0x1b, 0x10];
    out.extend_from_slice(&(variants as u32).to_le_bytes());
    out.extend_from_slice(&(SAMPLES as u32).to_le_bytes());
    // 8-bit types, 4-byte lengths, no reference allele provisional.
    out.push(0b0100_0111);
    out.extend_from_slice(&(header_len as u64).to_le_bytes());
    out.extend(records.iter().map(|record| record.record_type));
    for record in records {
        out.extend_from_slice(&(record.body.len() as u32).to_le_bytes());
    }
    for record in records {
        out.extend_from_slice(&record.body);
    }
    out
}

fn write_fileset(dir: &Path, stem: &str, loci: &[(&str, u32)], records: &[Record]) -> String {
    let mut pvar = String::from("#CHROM\tPOS\tID\tREF\tALT\n");
    for (chrom, pos) in loci {
        pvar.push_str(&format!("{chrom}\t{pos}\t{chrom}:{pos}\tA\tG\n"));
    }
    let mut psam = String::from("#FID\tIID\tSEX\n");
    for sample in 0..SAMPLES {
        psam.push_str(&format!("0\tS{sample}\tNA\n"));
    }
    let base = dir.join(stem);
    std::fs::write(base.with_extension("pgen"), pgen_bytes(records)).unwrap();
    std::fs::write(base.with_extension("pvar"), pvar).unwrap();
    std::fs::write(base.with_extension("psam"), psam).unwrap();
    base.with_extension("pgen").to_string_lossy().into_owned()
}

const LOCI: [(&str, u32); 6] = [
    ("chr1", 100),
    ("chr1", 200),
    ("chr2", 300),
    ("chr2", 400),
    ("chr2", 500),
    ("chr2", 600),
];

/// The calls every record decodes to, all four classes in each.
fn truth() -> [Vec<u8>; 6] {
    [
        calls("012.0012"),
        calls("012..012"),
        calls("2.100210"),
        calls("1.020011"),
        calls("0010.200"),
        calls("1010.200"),
    ]
}

/// The records with their main tracks only. `#1` and `#2` patch `#0`, the
/// second from the next chromosome; `#5` patches `#4`.
fn hard_call_records() -> Vec<Record> {
    let t = truth();
    vec![
        Record::raw(&t[0]),
        Record::ld(&t[0], &t[1], false),
        Record::ld(&t[0], &t[2], true),
        Record::raw(&t[3]),
        Record::difflist_outside_hom_ref(&t[4]),
        Record::ld(&t[4], &t[5], false),
    ]
}

/// The same records with a dosage track behind every main track but `#3`'s,
/// so every LD base carries one.
fn dosage_records() -> Vec<Record> {
    hard_call_records()
        .into_iter()
        .enumerate()
        .map(|(index, record)| {
            if index == 3 {
                record
            } else {
                record.with_dosage_track(5 + 2 * index)
            }
        })
        .collect()
}

struct Case {
    _dir: TempDir,
    root: PathBuf,
}

impl Case {
    fn new() -> Self {
        let dir = TempDir::new().unwrap();
        Self {
            root: dir.path().to_path_buf(),
            _dir: dir,
        }
    }

    fn fileset(&self, stem: &str, records: &[Record]) -> String {
        write_fileset(&self.root, stem, &LOCI, records)
    }

    fn output(&self, name: &str) -> String {
        self.root.join(name).to_string_lossy().into_owned()
    }

    fn convert(
        &self,
        input: &str,
        output: &str,
        hard_calls: Option<HardCallChoice>,
    ) -> Result<(), String> {
        run_convert(ingest_config(
            input,
            output,
            &self.output("work"),
            hard_calls,
        ))
        .map(|_| ())
        .map_err(|error| error.to_string())
    }
}

fn ingest_config(
    input: &str,
    output: &str,
    working: &str,
    hard_calls: Option<HardCallChoice>,
) -> ConvertConfig {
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
        description: "pgen hard calls".to_string(),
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
        hard_calls,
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

/// Every variant's calls read back through the production repository, as PGEN
/// codes per sample.
fn read_back(path: &str) -> BTreeMap<String, Vec<u8>> {
    let repo = ParquetGenotypeRepository::new(path).expect("the dataset must open");
    let mut out = BTreeMap::new();
    for chunk in repo
        .stream_variants(64, None)
        .expect("the dataset must stream")
    {
        for genotype in chunk.expect("every chunk must decode") {
            let mut codes = vec![0u8; SAMPLES];
            for sample in genotype.hets.iter() {
                codes[sample as usize] = 1;
            }
            for sample in genotype.encoded_homs.iter() {
                codes[sample as usize] = 2;
            }
            for sample in genotype.missings.iter() {
                codes[sample as usize] = 3;
            }
            out.insert(genotype.variant_id.clone(), codes);
        }
    }
    out
}

fn json_file(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// Every part file under `root`, by path relative to it.
fn part_files(root: &str) -> BTreeMap<PathBuf, Vec<u8>> {
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, out);
            } else if path.extension().is_some_and(|ext| ext == "parquet") {
                let bytes = std::fs::read(&path).unwrap();
                out.insert(path.strip_prefix(root).unwrap().to_path_buf(), bytes);
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(Path::new(root), Path::new(root), &mut out);
    out
}

fn file_rule() -> Value {
    json!({"rule": "file", "field": "hard-call track"})
}

#[test]
fn file_over_dosage_tracks_writes_the_dataset_of_the_same_fileset_without_them() {
    let case = Case::new();
    let with_dosages = case.fileset("imputed", &dosage_records());
    let without = case.fileset("erased", &hard_call_records());
    let chosen = case.output("chosen.roar");
    let erased = case.output("erased.roar");

    case.convert(&with_dosages, &chosen, Some(HardCallChoice::File))
        .expect("--hard-calls file reads the hard-call track");
    case.convert(&without, &erased, None)
        .expect("a fileset without dosage tracks implies file");

    let expected: BTreeMap<String, Vec<u8>> = LOCI
        .iter()
        .zip(truth())
        .map(|((chrom, pos), codes)| (format!("{chrom}:{pos}:A:G"), codes))
        .collect();
    assert_eq!(read_back(&chosen), expected);
    assert_eq!(read_back(&erased), expected);

    let chosen_parts = part_files(&chosen);
    assert!(!chosen_parts.is_empty());
    assert_eq!(chosen_parts, part_files(&erased));

    for dataset in [&chosen, &erased] {
        assert_eq!(
            json_file(format!("{dataset}/metadata.json"))["hard_calls"],
            file_rule()
        );
        assert_eq!(
            json_file(format!("{dataset}/pgen_ingest_report.json"))["hard_calls"],
            file_rule()
        );
    }
}

#[test]
fn a_fileset_with_dosage_tracks_requires_a_choice_before_any_write() {
    let case = Case::new();
    let input = case.fileset("imputed", &dosage_records());
    let output = case.output("out.roar");

    let error = case.convert(&input, &output, None).unwrap_err();

    assert_eq!(
        error,
        format!(
            "{input} stores dosages as well as hard calls. Choose how hard calls are made:\n  \
             --hard-calls file          use the hard-call track as written; the dosages are \
             ignored\nempiroar analyses hard calls only; the dosages stay in {input} and are not \
             copied.\nTo call genotypes from the dosages instead, re-call them with a threshold \
             of your choosing and drop the dosage track, then convert the result: `plink2 \
             --pfile <in> --hard-call-threshold <t> --make-pgen erase-dosage --out <out>`"
        )
    );
    assert!(!Path::new(&output).exists(), "nothing may be written");
}

#[test]
fn probability_and_dosage_are_refused_before_any_write() {
    let case = Case::new();
    let with_dosages = case.fileset("imputed", &dosage_records());
    let without = case.fileset("erased", &hard_call_records());
    let output = case.output("out.roar");

    for choice in [
        HardCallChoice::Probability {
            min_probability: 0.9,
        },
        HardCallChoice::Dosage {
            max_dosage_distance: 0.1,
        },
    ] {
        let rule = choice.name();
        for (input, recall) in [(&with_dosages, true), (&without, false)] {
            let error = case.convert(input, &output, Some(choice)).unwrap_err();
            assert!(
                error.starts_with(&format!(
                    "--hard-calls {rule} cannot be used with {input}: "
                )),
                "{error}"
            );
            assert!(error.contains("--hard-calls file"), "{error}");
            assert_eq!(
                error.contains("--hard-call-threshold <t> --make-pgen erase-dosage"),
                recall,
                "the re-call remedy applies only to a fileset with dosages: {error}"
            );
            assert!(!Path::new(&output).exists(), "nothing may be written");
        }
    }
}

#[test]
fn hard_call_phase_stays_refused_under_file() {
    let case = Case::new();
    let mut records = dosage_records();
    records[3] = records[3].clone().with_type_bits(0b0001_0000);
    let input = case.fileset("phased", &records);
    let output = case.output("out.roar");

    let error = case
        .convert(&input, &output, Some(HardCallChoice::File))
        .unwrap_err();

    assert!(
        error.contains("variant #3 carries hard-call phase"),
        "{error}"
    );
    assert!(error.contains("erase-phase"), "{error}");
    assert!(!Path::new(&output).exists(), "nothing may be written");
}
