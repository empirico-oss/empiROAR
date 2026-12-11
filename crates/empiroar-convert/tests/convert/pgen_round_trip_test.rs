//! PGEN out of the convert pipeline, and back in again.
//!
//! `pgen_ingest_test.rs` proves a fileset becomes a usable ROAR dataset. This
//! file proves the other direction and the loop: that `--to pgen` writes a
//! fileset this pipeline reads back to the same genotypes, that the fileset is
//! published as a set rather than file by file, and that sample and variant
//! filters land where they should.
//!
//! What it deliberately does **not** assert is byte identity across the loop.
//! A fileset written by `plink2` uses LD compression; this writer emits
//! fixed-width records. The same genotypes therefore have different bytes by
//! construction, and equivalence is semantic. `tests/pgen_reference_oracle/`
//! is where that is checked against real `plink2` with `--pgen-diff`.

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

const SAMPLES: usize = 8;

/// Genotypes that look like data rather than a demonstration: every variant has
/// all four call classes, missingness is spread unevenly, and one variant is
/// entirely missing.
fn fixture() -> Vec<(&'static str, u32, Vec<u8>)> {
    vec![
        ("chr1", 100, calls("012.0011")),
        ("chr1", 200, calls("2.100122")),
        ("chr1", 300, calls("........")),
        ("chr1", 400, calls("0.0.0.12")),
        ("chr2", 500, calls("101.2201")),
        ("chr2", 600, calls("21..0012")),
    ]
}

fn write_input_fileset(dir: &std::path::Path, stem: &str) -> String {
    let variants = fixture();
    let mut pgen = vec![0x6c, 0x1b, 0x02];
    pgen.extend_from_slice(&(variants.len() as u32).to_le_bytes());
    pgen.extend_from_slice(&(SAMPLES as u32).to_le_bytes());
    pgen.push(0b0100_0000);
    for (_, _, codes) in &variants {
        let mut packed = vec![0u8; SAMPLES.div_ceil(4)];
        for (index, code) in codes.iter().enumerate() {
            packed[index / 4] |= code << ((index % 4) * 2);
        }
        pgen.extend_from_slice(&packed);
    }

    let mut pvar = String::from("#CHROM\tPOS\tID\tREF\tALT\n");
    for (chrom, pos, _) in &variants {
        pvar.push_str(&format!("{chrom}\t{pos}\t{chrom}:{pos}\tA\tG\n"));
    }
    let mut psam = String::from("#FID\tIID\tSEX\n");
    for i in 0..SAMPLES {
        psam.push_str(&format!("0\tS{i}\tNA\n"));
    }

    let base = dir.join(stem);
    std::fs::write(base.with_extension("pgen"), &pgen).unwrap();
    std::fs::write(base.with_extension("pvar"), pvar).unwrap();
    std::fs::write(base.with_extension("psam"), psam).unwrap();
    base.with_extension("pgen").to_string_lossy().into_owned()
}

fn base_config(output: &str, working: &str) -> ConvertConfig {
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
        description: "round trip".to_string(),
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
        pgen: Default::default(),
        trees: Default::default(),
    }
}

/// Read an exported fileset back **by hand**, without this repository's own
/// reader.
///
/// Parsing the header, the record index and every record encoding here rather
/// than calling `empiroar-pgen` is the point: a round trip checked through the
/// same decoder that wrote it passes with both halves wrong about the same
/// thing. The `.pvar` supplies the identity, and the calls come out of the
/// two-bit codes.
///
/// It is a second decoder rather than a simpler one on purpose. The export
/// writes storage mode `0x10`, so a reader that only understood fixed-width
/// records would have to be met halfway by a writer that stopped compressing.
///
/// These are canonical ALT-coded calls, unlike [`genotypes`] below, which
/// reports whatever orientation the storage tier chose.
fn read_exported_fileset(prefix: &str) -> HashMap<String, String> {
    let pgen = std::fs::read(format!("{prefix}.pgen")).expect("the .pgen must exist");
    assert_eq!(&pgen[0..3], &[0x6c, 0x1b, 0x10], "storage mode");
    let variants = u32::from_le_bytes(pgen[3..7].try_into().unwrap()) as usize;
    let samples = u32::from_le_bytes(pgen[7..11].try_into().unwrap()) as usize;
    let formatting = pgen[11];
    let type_bits = if formatting & 0b100 != 0 { 8 } else { 4 };
    let length_bytes = (formatting & 0b11) as usize + 1;

    // The block offset table, then a packed type array and a length array per
    // 65,536-variant block.
    let blocks = variants.div_ceil(1 << 16);
    let mut at = 12;
    let block_offsets: Vec<usize> = (0..blocks)
        .map(|block| {
            let start = at + block * 8;
            u64::from_le_bytes(pgen[start..start + 8].try_into().unwrap()) as usize
        })
        .collect();
    at += blocks * 8;

    let (mut types, mut lengths) = (Vec::new(), Vec::new());
    let mut remaining = variants;
    for _ in 0..blocks {
        let in_block = remaining.min(1 << 16);
        remaining -= in_block;
        let type_bytes = if type_bits == 4 {
            in_block.div_ceil(2)
        } else {
            in_block
        };
        for i in 0..in_block {
            types.push(if type_bits == 4 {
                (pgen[at + i / 2] >> ((i % 2) * 4)) & 0x0f
            } else {
                pgen[at + i]
            });
        }
        at += type_bytes;
        for i in 0..in_block {
            let start = at + i * length_bytes;
            let mut value = 0usize;
            for (shift, byte) in pgen[start..start + length_bytes].iter().enumerate() {
                value |= (*byte as usize) << (8 * shift);
            }
            lengths.push(value);
        }
        at += in_block * length_bytes;
    }

    let pvar = std::fs::read_to_string(format!("{prefix}.pvar")).expect("the .pvar must exist");
    let ids: Vec<String> = pvar
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.split('\t').nth(2).expect("an ID column").to_string())
        .collect();
    assert_eq!(ids.len(), variants, "the .pvar must describe every record");

    let mut out = HashMap::new();
    let mut offset = block_offsets.first().copied().unwrap_or(at);
    let mut base: Option<Vec<u8>> = None;
    for index in 0..variants {
        if index % (1 << 16) == 0 {
            offset = block_offsets[index / (1 << 16)];
        }
        let body = &pgen[offset..offset + lengths[index]];
        offset += lengths[index];

        let codes = decode_record(types[index], body, samples, base.as_deref());
        if types[index] != 2 && types[index] != 3 {
            base = Some(codes.clone());
        }
        let line: String = codes
            .iter()
            .map(|code| match code {
                0 => '0',
                1 => '1',
                2 => '2',
                _ => '.',
            })
            .collect();
        out.insert(ids[index].clone(), line);
    }
    out
}

/// One record's main data track, as two-bit codes. A second implementation of
/// every encoding the writer emits.
fn decode_record(record_type: u8, body: &[u8], samples: usize, base: Option<&[u8]>) -> Vec<u8> {
    match record_type {
        // Uncompressed: a packed array of two-bit codes, low-order bits first.
        0 => (0..samples)
            .map(|s| (body[s / 4] >> ((s % 4) * 2)) & 0b11)
            .collect(),
        // A bitarray over two categories, then a difflist for everything else.
        1 => {
            let (low, high) = match body[0] {
                1 => (0, 1),
                2 => (0, 2),
                3 => (0, 3),
                5 => (1, 2),
                6 => (1, 3),
                9 => (2, 3),
                other => panic!("selector {other} names no pair of categories"),
            };
            let bits = samples.div_ceil(8);
            let mut codes: Vec<u8> = (0..samples)
                .map(|s| {
                    if body[1 + s / 8] & (1 << (s % 8)) != 0 {
                        high
                    } else {
                        low
                    }
                })
                .collect();
            apply_difflist(body, 1 + bits, samples, &mut codes);
            codes
        }
        // Differences from the most recent non-LD record, inverted afterwards
        // for type 3 -- after patching, not before.
        2 | 3 => {
            let mut codes = base.expect("an LD record needs a base").to_vec();
            apply_difflist(body, 0, samples, &mut codes);
            if record_type == 3 {
                for code in codes.iter_mut() {
                    *code = match *code {
                        0 => 2,
                        2 => 0,
                        other => other,
                    };
                }
            }
            codes
        }
        // Everything outside one category, which every other sample is in.
        4 | 6 | 7 => {
            let default = match record_type {
                4 => 0,
                6 => 2,
                _ => 3,
            };
            let mut codes = vec![default; samples];
            apply_difflist(body, 0, samples, &mut codes);
            codes
        }
        other => panic!("record type {other} is not one the writer emits"),
    }
}

/// Patch a difflist's entries into `codes`, ascending by sample.
fn apply_difflist(body: &[u8], at: usize, samples: usize, codes: &mut [u8]) {
    let (length, used) = read_varint(body, at);
    let length = length as usize;
    if length == 0 {
        return;
    }
    let groups = length.div_ceil(64);
    let id_bytes = match samples {
        0..=0x100 => 1,
        0x101..=0x1_0000 => 2,
        0x1_0001..=0x100_0000 => 3,
        _ => 4,
    };

    let leaders_at = at + used;
    // Each group but the last records its delta bytes, biased by 63; the
    // categories follow, then the deltas themselves.
    let categories_at = leaders_at + groups * id_bytes + (groups - 1);
    let mut delta_at = categories_at + length.div_ceil(4);

    for group in 0..groups {
        let start = group * 64;
        let in_group = (length - start).min(64);
        let mut sample = 0u32;
        for (shift, byte) in body[leaders_at + group * id_bytes..][..id_bytes]
            .iter()
            .enumerate()
        {
            sample |= u32::from(*byte) << (8 * shift);
        }
        for entry in start..start + in_group {
            if entry != start {
                let (delta, used) = read_varint(body, delta_at);
                delta_at += used;
                sample += delta as u32;
            }
            codes[sample as usize] = (body[categories_at + entry / 4] >> ((entry % 4) * 2)) & 0b11;
        }
    }
}

fn read_varint(body: &[u8], at: usize) -> (u64, usize) {
    let (mut value, mut shift, mut used) = (0u64, 0u32, 0usize);
    loop {
        let byte = body[at + used];
        value |= u64::from(byte & 0x7f) << shift;
        used += 1;
        if byte & 0x80 == 0 {
            return (value, used);
        }
        shift += 7;
    }
}

/// Every variant's calls as the dataset *stores* them, which is not necessarily
/// ALT-coded: the storage tier minor-encodes a variant whose ALT allele is the
/// major one. Useful for comparing two datasets built the same way, and not for
/// comparing against an exported fileset.
fn genotypes(dataset: &str, sample_count: usize) -> HashMap<String, String> {
    let repo = ParquetGenotypeRepository::new(dataset).expect("the dataset must open");
    let mut out = HashMap::new();
    for chunk in repo
        .stream_variants(64, None)
        .expect("the dataset must stream")
    {
        for genotype in chunk.expect("every chunk must decode") {
            let line: String = (0..sample_count as u32)
                .map(|sample| {
                    if genotype.missings.contains(sample) {
                        '.'
                    } else if genotype.hets.contains(sample) {
                        '1'
                    } else if genotype.encoded_homs.contains(sample) {
                        '2'
                    } else {
                        '0'
                    }
                })
                .collect();
            out.insert(genotype.variant_id.clone(), line);
        }
    }
    out
}

/// Ingest, export, and ingest again.
fn round_trip(dir: &std::path::Path) -> (HashMap<String, String>, HashMap<String, String>, String) {
    let input = write_input_fileset(dir, "source");
    let first = dir.join("first.roar").to_string_lossy().into_owned();
    let exported = dir.join("exported").to_string_lossy().into_owned();
    let second = dir.join("second.roar").to_string_lossy().into_owned();
    let working = dir.join("work").to_string_lossy().into_owned();

    let mut ingest = base_config(&first, &working);
    ingest.pgen = PgenIngestSettings {
        input: Some(input),
        ..Default::default()
    };
    run_convert(ingest).expect("the first ingest must succeed");

    let mut export = base_config(&exported, &working);
    export.to = ConvertOutputFormat::Pgen;
    export.input_path = Some(first.clone());
    run_convert(export).expect("the export must succeed");

    let mut reingest = base_config(&second, &working);
    reingest.pgen = PgenIngestSettings {
        input: Some(format!("{exported}.pgen")),
        ..Default::default()
    };
    run_convert(reingest).expect("the second ingest must succeed");

    (
        genotypes(&first, SAMPLES),
        genotypes(&second, SAMPLES),
        exported,
    )
}

#[test]
fn a_pgen_survives_a_round_trip_through_roar_unchanged() {
    let dir = TempDir::new().unwrap();
    let (before, after, _) = round_trip(dir.path());

    assert_eq!(
        before.len(),
        fixture().len(),
        "every fixture variant must reach the first dataset"
    );
    assert_eq!(
        before, after,
        "a PGEN -> roar -> PGEN -> roar loop must preserve every genotype, including the \
         missing calls: a call that went missing in one direction and not the other is the bug \
         class this test exists for"
    );

    // The assertion above would also pass on an all-hom-ref dataset, so pin
    // that the fixture really does exercise every class.
    let all: String = before.values().cloned().collect();
    for class in ['0', '1', '2', '.'] {
        assert!(
            all.contains(class),
            "class {class} must be present, or the inversion traps go unchecked"
        );
    }
}

/// The exported bytes must hold the genotypes the fixture started with —
/// checked without this repository's reader, so a decoder and an encoder that
/// agreed on the same mistake would still fail.
#[test]
fn the_exported_fileset_holds_the_original_genotypes() {
    let dir = TempDir::new().unwrap();
    let (_, _, exported) = round_trip(dir.path());

    let written = read_exported_fileset(&exported);
    let expected: HashMap<String, String> = fixture()
        .into_iter()
        .map(|(chrom, pos, codes)| {
            let line: String = codes
                .iter()
                .map(|c| match c {
                    0 => '0',
                    1 => '1',
                    2 => '2',
                    _ => '.',
                })
                .collect();
            (format!("{chrom}:{pos}:A:G"), line)
        })
        .collect();

    assert_eq!(
        written, expected,
        "the exported fileset must carry the fixture's own calls, missing ones included"
    );
}

#[test]
fn the_export_writes_all_three_members_of_the_fileset() {
    let dir = TempDir::new().unwrap();
    let (_, _, exported) = round_trip(dir.path());

    for extension in ["pgen", "pvar", "psam"] {
        let path = format!("{exported}.{extension}");
        assert!(
            std::path::Path::new(&path).exists(),
            "{path} must exist: two of the three are useless alone"
        );
    }
    // The publisher's own staging and claim must be gone.
    let leftovers: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.contains("publishing") || name.contains("partial"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "publication must leave no scaffolding behind: {leftovers:?}"
    );
}

#[test]
fn exporting_over_an_existing_fileset_is_refused_rather_than_half_overwritten() {
    let dir = TempDir::new().unwrap();
    let (_, _, exported) = round_trip(dir.path());
    let original = std::fs::read(format!("{exported}.pvar")).unwrap();

    let first = dir.path().join("first.roar").to_string_lossy().into_owned();
    let working = dir.path().join("work2").to_string_lossy().into_owned();
    let mut again = base_config(&exported, &working);
    again.to = ConvertOutputFormat::Pgen;
    again.input_path = Some(first);

    let error = run_convert(again)
        .map(|_| String::new())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("existing fileset"),
        "the refusal must say what is in the way: {error}"
    );
    assert_eq!(
        std::fs::read(format!("{exported}.pvar")).unwrap(),
        original,
        "the existing members must be untouched: replacing them one at a time would briefly mix \
         two generations"
    );
}

/// Naming a member rather than the prefix is the mistake a user makes once,
/// having just written `--to bgen --output cohort.bgen`.
#[test]
fn naming_the_pgen_instead_of_the_prefix_is_refused_with_the_correction() {
    let dir = TempDir::new().unwrap();
    let input = write_input_fileset(dir.path(), "source");
    let first = dir.path().join("first.roar").to_string_lossy().into_owned();
    let working = dir.path().join("work").to_string_lossy().into_owned();

    let mut ingest = base_config(&first, &working);
    ingest.pgen = PgenIngestSettings {
        input: Some(input),
        ..Default::default()
    };
    run_convert(ingest).expect("the ingest must succeed");

    let target = dir.path().join("out.pgen").to_string_lossy().into_owned();
    let mut export = base_config(&target, &working);
    export.to = ConvertOutputFormat::Pgen;
    export.input_path = Some(first);

    let error = run_convert(export)
        .map(|_| String::new())
        .unwrap_err()
        .to_string();
    assert!(error.contains("names the prefix"), "{error}");
    assert!(
        error.contains(".pvar") && error.contains(".psam"),
        "the correction must list what it will write: {error}"
    );
}

#[test]
fn a_sample_filter_subsets_the_exported_cohort_and_reindexes_its_genotypes() {
    let dir = TempDir::new().unwrap();
    let input = write_input_fileset(dir.path(), "source");
    let first = dir.path().join("first.roar").to_string_lossy().into_owned();
    let full = dir.path().join("full").to_string_lossy().into_owned();
    let subset = dir.path().join("subset").to_string_lossy().into_owned();
    let working = dir.path().join("work").to_string_lossy().into_owned();

    let mut ingest = base_config(&first, &working);
    ingest.pgen = PgenIngestSettings {
        input: Some(input),
        ..Default::default()
    };
    run_convert(ingest).expect("the ingest must succeed");

    let mut export_all = base_config(&full, &working);
    export_all.to = ConvertOutputFormat::Pgen;
    export_all.input_path = Some(first.clone());
    run_convert(export_all).expect("the unfiltered export must succeed");

    // Deliberately not a prefix of the cohort: a reindex bug that merely
    // truncated would pass against S0..S2.
    let kept = ["S1", "S4", "S7"];
    let kept_indices = [1usize, 4, 7];
    let list = dir.path().join("keep.txt");
    std::fs::write(&list, kept.join("\n")).unwrap();

    let mut export_subset = base_config(&subset, &working);
    export_subset.to = ConvertOutputFormat::Pgen;
    export_subset.input_path = Some(first);
    export_subset.filter_sample_set_file = Some(list.to_string_lossy().into_owned());
    run_convert(export_subset).expect("the filtered export must succeed");

    assert_eq!(
        std::fs::read_to_string(format!("{subset}.psam")).unwrap(),
        "#FID\tIID\tSEX\n0\tS1\tNA\n0\tS4\tNA\n0\tS7\tNA\n",
        "the .psam must name exactly the kept cohort, in order"
    );

    // Both filesets are canonical ALT-coded, so the comparison is meaningful in
    // a way that comparing two roar datasets is not: the storage tier
    // minor-encodes per dataset, and which allele is major differs between a
    // cohort and a subset of it.
    let all = read_exported_fileset(&full);
    let some = read_exported_fileset(&subset);
    assert_eq!(some.len(), all.len(), "no variant may be dropped");
    for (id, full_calls) in &all {
        let expected: String = kept_indices
            .iter()
            .map(|i| full_calls.chars().nth(*i).unwrap())
            .collect();
        assert_eq!(
            some.get(id),
            Some(&expected),
            "variant {id}: the kept samples' calls must appear at their new positions"
        );
    }
}

#[test]
fn a_variant_list_subsets_the_exported_fileset() {
    let dir = TempDir::new().unwrap();
    let input = write_input_fileset(dir.path(), "source");
    let first = dir.path().join("first.roar").to_string_lossy().into_owned();
    let exported = dir.path().join("subset").to_string_lossy().into_owned();
    let second = dir
        .path()
        .join("second.roar")
        .to_string_lossy()
        .into_owned();
    let working = dir.path().join("work").to_string_lossy().into_owned();

    let mut ingest = base_config(&first, &working);
    ingest.pgen = PgenIngestSettings {
        input: Some(input),
        ..Default::default()
    };
    run_convert(ingest).expect("the ingest must succeed");

    let wanted = ["chr1:100:A:G", "chr2:600:A:G"];
    let list = dir.path().join("variants.txt");
    std::fs::write(&list, wanted.join("\n")).unwrap();

    let mut export = base_config(&exported, &working);
    export.to = ConvertOutputFormat::Pgen;
    export.input_path = Some(first.clone());
    export.variant_list_file = Some(list.to_string_lossy().into_owned());
    run_convert(export).expect("the filtered export must succeed");

    let mut reingest = base_config(&second, &working);
    reingest.pgen = PgenIngestSettings {
        input: Some(format!("{exported}.pgen")),
        ..Default::default()
    };
    run_convert(reingest).expect("the subset must re-ingest");

    let before = genotypes(&first, SAMPLES);
    let after = genotypes(&second, SAMPLES);
    assert_eq!(after.len(), 2);
    for id in wanted {
        assert_eq!(after.get(id), before.get(id), "{id} must survive verbatim");
    }
}
