//! Hand-built PGEN bytes, assembled from the specification.
//!
//! # Why the fixtures are not written by the writer
//!
//! An encoder cannot author its own oracle. If these bytes came from
//! `crate::write`, every test would prove only that the reader and the writer
//! agree, which they would even if both were wrong about, say, whether a
//! difflist's group-size bytes are biased by 63. So every byte here is laid out
//! against `pgen_spec.tex` (plink-ng `946e0a6c`) with the field names in
//! comments, and the external oracle checks the same cases against real
//! `plink2`.
//!
//! # Why every fixture carries missing calls
//!
//! Real genotype data is missing at a few percent, unevenly, and the whole
//! class of bugs this crate can have — an off-by-one in a difflist, a
//! sample-index mix-up in an LD patch — shows up as a genotype landing on the
//! wrong sample. A fixture of clean hom-ref calls hides all of it. So the
//! builders below take explicit per-sample categories and the cases use all
//! four.

#![allow(dead_code)]

use empiroar_pgen::spec::{packed_2bit_bytes, IndexWidths};
use empiroar_pgen::HardCallCategory;

/// Shorthand for writing a variant's calls in a test.
///
/// `0` hom-REF, `1` het, `2` hom-ALT, `.` missing — the PGEN numbering, spelled
/// the way the specification spells it.
pub fn calls(spec: &str) -> Vec<HardCallCategory> {
    spec.chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| match c {
            '0' => HardCallCategory::HomRef,
            '1' => HardCallCategory::Het,
            '2' => HardCallCategory::HomAlt,
            '.' => HardCallCategory::Missing,
            other => panic!("unknown call '{other}': use 0, 1, 2 or ."),
        })
        .collect()
}

/// All four call classes, in a fixed order.
///
/// Both known inversion traps swap hom-REF with hom-ALT, so a fixture that only
/// contained homozygotes would pass with either bug present. Every case uses
/// this, or something that contains it.
pub fn four_call_classes() -> Vec<HardCallCategory> {
    calls("012.")
}

/// Genotypes that look like real data rather than a demonstration.
///
/// Deterministic, and deliberately not uniform: missingness clusters on a few
/// samples the way a failed array does, the ALT allele is rare enough that most
/// samples are hom-REF, and every variant still lands calls in all four
/// classes. A fixture of clean genotypes hides exactly the bugs this crate can
/// have — a difflist entry landing on the neighbouring sample looks like
/// nothing at all when every neighbour holds the same call.
pub fn realistic_calls(sample_count: usize, variant_seed: u64) -> Vec<HardCallCategory> {
    let mut state = variant_seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut out = Vec::with_capacity(sample_count);
    for sample in 0..sample_count {
        let draw = next() % 1000;
        // A handful of samples are bad across the board, as in a real cohort
        // where a few arrays underperform.
        let chronic = sample % 37 == 3;
        out.push(match draw {
            d if chronic && d < 400 => HardCallCategory::Missing,
            d if d < 30 => HardCallCategory::Missing,
            d if d < 130 => HardCallCategory::Het,
            d if d < 160 => HardCallCategory::HomAlt,
            _ => HardCallCategory::HomRef,
        });
    }
    // Never let the generator produce a variant that happens to miss a class:
    // the four-class guarantee is what catches the inversion traps.
    for (index, category) in [
        HardCallCategory::HomRef,
        HardCallCategory::Het,
        HardCallCategory::HomAlt,
        HardCallCategory::Missing,
    ]
    .into_iter()
    .enumerate()
    {
        if index < out.len() {
            out[index] = category;
        }
    }
    out
}

/// One variant's calls as the three bitmaps the encoder consumes.
///
/// Test plumbing rather than an oracle: it converts between the two shapes the
/// crate uses for the same thing, and asserts nothing about the format.
pub struct CallBitmaps {
    pub hets: croaring::Bitmap,
    pub alt_homs: croaring::Bitmap,
    pub missings: croaring::Bitmap,
    pub sample_count: u32,
}

impl CallBitmaps {
    pub fn of(categories: &[HardCallCategory]) -> Self {
        let mut this = Self {
            hets: croaring::Bitmap::new(),
            alt_homs: croaring::Bitmap::new(),
            missings: croaring::Bitmap::new(),
            sample_count: categories.len() as u32,
        };
        for (index, category) in categories.iter().enumerate() {
            let sample = index as u32;
            match category {
                HardCallCategory::HomRef => {}
                HardCallCategory::Het => this.hets.add(sample),
                HardCallCategory::HomAlt => this.alt_homs.add(sample),
                HardCallCategory::Missing => this.missings.add(sample),
            }
        }
        this
    }

    pub fn view(&self) -> empiroar_pgen::encode::VariantCalls<'_> {
        empiroar_pgen::encode::VariantCalls {
            hets: &self.hets,
            alt_homs: &self.alt_homs,
            missings: &self.missings,
            sample_count: self.sample_count,
        }
    }
}

/// One variant record: its type byte and its already-encoded body.
#[derive(Debug, Clone)]
pub struct Record {
    pub record_type: u8,
    pub body: Vec<u8>,
}

impl Record {
    /// Main data track encoding `0`: a packed array of two-bit PGEN codes.
    pub fn raw(categories: &[HardCallCategory]) -> Self {
        Self {
            record_type: 0,
            body: pack_pgen_codes(categories),
        }
    }

    /// Main data track encoding `1`: a bitarray over `low` and `high`, then a
    /// difflist for every sample in neither.
    pub fn one_bit(
        categories: &[HardCallCategory],
        low: HardCallCategory,
        high: HardCallCategory,
    ) -> Self {
        let selector = match (low.to_pgen_code(), high.to_pgen_code()) {
            (0, 1) => 1u8,
            (0, 2) => 2,
            (0, 3) => 3,
            (1, 2) => 5,
            (1, 3) => 6,
            (2, 3) => 9,
            (l, h) => panic!("{l} and {h} are not a legal 1-bit category pair"),
        };
        let mut body = vec![selector];
        let mut bits = vec![0u8; categories.len().div_ceil(8)];
        let mut rare = Vec::new();
        for (index, category) in categories.iter().enumerate() {
            if *category == high {
                bits[index / 8] |= 1 << (index % 8);
            } else if *category != low {
                // Left clear in the bitarray and corrected by the difflist,
                // which is what makes the difflist's override semantics
                // load-bearing rather than decorative.
                rare.push((index as u32, *category));
            }
        }
        body.extend_from_slice(&bits);
        body.extend_from_slice(&encode_difflist(&rare, categories.len() as u32));
        Self {
            record_type: 1,
            body,
        }
    }

    /// Main data track encodings `4`, `6`, `7`: everything outside `default` in
    /// a difflist.
    pub fn difflist_outside(categories: &[HardCallCategory], default: HardCallCategory) -> Self {
        let record_type = match default {
            HardCallCategory::HomRef => 4u8,
            HardCallCategory::HomAlt => 6,
            HardCallCategory::Missing => 7,
            HardCallCategory::Het => panic!("encoding 5 is reserved by the specification"),
        };
        let entries: Vec<(u32, HardCallCategory)> = categories
            .iter()
            .enumerate()
            .filter(|(_, category)| **category != default)
            .map(|(index, category)| (index as u32, *category))
            .collect();
        Self {
            record_type,
            body: encode_difflist(&entries, categories.len() as u32),
        }
    }

    /// Main data track encoding `2`: the differences from `base`.
    pub fn ld(base: &[HardCallCategory], target: &[HardCallCategory]) -> Self {
        Self {
            record_type: 2,
            body: encode_difflist(&differences(base, target), base.len() as u32),
        }
    }

    /// Main data track encoding `3`: patched like encoding `2`, then hom-REF
    /// and double-ALT swapped.
    ///
    /// The difflist therefore has to carry the *pre-inversion* calls, which is
    /// the detail a reader that inverts first would get wrong.
    pub fn ld_inverted(base: &[HardCallCategory], target: &[HardCallCategory]) -> Self {
        let pre_inversion: Vec<HardCallCategory> =
            target.iter().map(|category| category.inverted()).collect();
        Self {
            record_type: 3,
            body: encode_difflist(&differences(base, &pre_inversion), base.len() as u32),
        }
    }

    /// A record with a type byte the reader is expected to refuse.
    pub fn with_type(record_type: u8, body: Vec<u8>) -> Self {
        Self { record_type, body }
    }

    /// This record with a dosage track after its main track: `bits` set in the
    /// type byte (some of bits 5-7) and `bytes` of track appended.
    ///
    /// The track bytes are opaque and never zero, so a reader that kept parsing
    /// past the main track, or that required a record to be consumed whole,
    /// fails rather than passing on padding.
    pub fn with_dosage_track(mut self, bits: u8, bytes: usize) -> Self {
        assert_eq!(bits & !0b1110_0000, 0, "dosage tracks are bits 5-7");
        self.record_type |= bits;
        self.body
            .extend((0..bytes).map(|i| (i as u8).wrapping_mul(37).wrapping_add(11) | 1));
        self
    }
}

/// The category pair a 1-bit selector byte names.
///
/// Spelled out again here rather than borrowed from the crate: these fixtures
/// are the crate's oracle, and an oracle that asks the implementation what the
/// answer is has stopped being one.
pub fn one_bit_pair_of(selector: u8) -> (HardCallCategory, HardCallCategory) {
    let (low, high) = match selector {
        1 => (0, 1),
        2 => (0, 2),
        3 => (0, 3),
        5 => (1, 2),
        6 => (1, 3),
        9 => (2, 3),
        other => panic!("{other} names no pair of genotype categories"),
    };
    (
        HardCallCategory::from_pgen_code(low),
        HardCallCategory::from_pgen_code(high),
    )
}

fn differences(
    base: &[HardCallCategory],
    target: &[HardCallCategory],
) -> Vec<(u32, HardCallCategory)> {
    base.iter()
        .zip(target.iter())
        .enumerate()
        .filter(|(_, (b, t))| b != t)
        .map(|(index, (_, t))| (index as u32, *t))
        .collect()
}

/// Encode a difflist exactly as the specification lays it out.
///
/// Entries must be in ascending sample order. The two components worth watching
/// are the group size table, which is biased by 63 and omits the last group,
/// and the delta list, which has no entry for a group leader.
pub fn encode_difflist(entries: &[(u32, HardCallCategory)], sample_count: u32) -> Vec<u8> {
    let mut out = Vec::new();
    write_varint(&mut out, entries.len() as u64);
    if entries.is_empty() {
        return out;
    }
    assert!(
        entries.windows(2).all(|w| w[0].0 < w[1].0),
        "difflist entries must be strictly ascending"
    );

    let groups = entries.len().div_ceil(64);
    let id_bytes = empiroar_pgen::spec::difflist_id_bytes(sample_count);

    for group in 0..groups {
        let leader = entries[group * 64].0;
        out.extend_from_slice(&leader.to_le_bytes()[..id_bytes]);
    }

    // Build each group's deltas first so their byte sizes are known.
    let mut per_group: Vec<Vec<u8>> = Vec::with_capacity(groups);
    for group in 0..groups {
        let start = group * 64;
        let end = (start + 64).min(entries.len());
        let mut bytes = Vec::new();
        for index in start + 1..end {
            write_varint(
                &mut bytes,
                u64::from(entries[index].0 - entries[index - 1].0),
            );
        }
        per_group.push(bytes);
    }

    for group in per_group.iter().take(groups - 1) {
        let size = group.len();
        assert!(
            (63..=63 + 255).contains(&size),
            "a full group's delta bytes must fit the biased single-byte size field"
        );
        out.push((size - 63) as u8);
    }

    let mut categories = vec![0u8; entries.len().div_ceil(4)];
    for (index, (_, category)) in entries.iter().enumerate() {
        categories[index / 4] |= category.to_pgen_code() << ((index % 4) * 2);
    }
    out.extend_from_slice(&categories);

    for group in per_group {
        out.extend_from_slice(&group);
    }
    out
}

pub fn write_varint(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

/// Pack categories into PGEN's own two-bit table, low-order bits first.
pub fn pack_pgen_codes(categories: &[HardCallCategory]) -> Vec<u8> {
    let mut out = vec![0u8; packed_2bit_bytes(categories.len())];
    for (index, category) in categories.iter().enumerate() {
        out[index / 4] |= category.to_pgen_code() << ((index % 4) * 2);
    }
    out
}

/// Pack categories into PLINK 1's two-bit table, which is *not* PGEN's.
///
/// `0` double-ALT, `1` missing, `2` het, `3` hom-REF.
pub fn pack_plink1_codes(categories: &[HardCallCategory]) -> Vec<u8> {
    let mut out = vec![0u8; packed_2bit_bytes(categories.len())];
    for (index, category) in categories.iter().enumerate() {
        let code = match category {
            HardCallCategory::HomAlt => 0u8,
            HardCallCategory::Missing => 1,
            HardCallCategory::Het => 2,
            HardCallCategory::HomRef => 3,
        };
        out[index / 4] |= code << ((index % 4) * 2);
    }
    out
}

/// Storage mode `0x10`: variable-width records with the index in this file.
pub struct StandardBuilder {
    sample_count: u32,
    records: Vec<Record>,
    provisional_ref: u8,
    force_eight_bit_types: bool,
    length_bytes: u8,
}

impl StandardBuilder {
    pub fn new(sample_count: u32) -> Self {
        Self {
            sample_count,
            records: Vec::new(),
            provisional_ref: 1,
            force_eight_bit_types: false,
            length_bytes: 4,
        }
    }

    pub fn push(mut self, record: Record) -> Self {
        self.records.push(record);
        self
    }

    pub fn push_raw(self, categories: &[HardCallCategory]) -> Self {
        self.push(Record::raw(categories))
    }

    /// Bits 6-7 of the formatting byte.
    pub fn provisional_ref(mut self, bits: u8) -> Self {
        self.provisional_ref = bits;
        self
    }

    pub fn length_bytes(mut self, bytes: u8) -> Self {
        self.length_bytes = bytes;
        self
    }

    pub fn eight_bit_types(mut self) -> Self {
        self.force_eight_bit_types = true;
        self
    }

    /// Also set bits 4-5, which claim per-variant allele counts are stored.
    pub fn build_with_allele_counts(self) -> Vec<u8> {
        self.build_inner(true, 0x11)
    }

    pub fn build(self) -> Vec<u8> {
        self.build_inner(false, 0x10)
    }

    pub fn build_with_extensions(self) -> Vec<u8> {
        self.build_inner(false, 0x11)
    }

    fn build_inner(&self, allele_counts: bool, mode: u8) -> Vec<u8> {
        let eight_bit =
            self.force_eight_bit_types || self.records.iter().any(|r| r.record_type > 15);
        let widths = IndexWidths {
            type_bits: if eight_bit { 8 } else { 4 },
            length_bytes: self.length_bytes,
        };
        let encoding = (if eight_bit { 0b100u8 } else { 0 }) | (self.length_bytes - 1);
        let formatting =
            encoding | (if allele_counts { 0b0001_0000 } else { 0 }) | (self.provisional_ref << 6);

        let variant_count = self.records.len();
        let header_len = empiroar_pgen::spec::variable_header_len(widths, variant_count);

        let mut out = Vec::new();
        out.extend_from_slice(&[0x6c, 0x1b, mode]);
        out.extend_from_slice(&(variant_count as u32).to_le_bytes());
        out.extend_from_slice(&self.sample_count.to_le_bytes());
        out.push(formatting);

        // One block offset per 2^16 variants. Every fixture here is far smaller
        // than one block, so the table has a single entry pointing at the first
        // record; the multi-block case is built by `multi_block` below.
        let blocks = variant_count.div_ceil(1 << 16);
        let mut offset = header_len as u64;
        for block in 0..blocks {
            out.extend_from_slice(&offset.to_le_bytes());
            let start = block * (1 << 16);
            let end = ((block + 1) * (1 << 16)).min(variant_count);
            offset += self.records[start..end]
                .iter()
                .map(|r| r.body.len() as u64)
                .sum::<u64>();
        }

        for block in 0..blocks {
            let start = block * (1 << 16);
            let end = ((block + 1) * (1 << 16)).min(variant_count);
            let slice = &self.records[start..end];

            let mut types = vec![0u8; widths.type_array_bytes(slice.len())];
            for (i, record) in slice.iter().enumerate() {
                match widths.type_bits {
                    4 => types[i / 2] |= (record.record_type & 0x0f) << ((i % 2) * 4),
                    _ => types[i] = record.record_type,
                }
            }
            out.extend_from_slice(&types);

            for record in slice {
                let length = record.body.len() as u32;
                out.extend_from_slice(&length.to_le_bytes()[..self.length_bytes as usize]);
            }
        }

        assert_eq!(
            out.len(),
            header_len,
            "the builder and `variable_header_len` must agree on the header size"
        );

        for record in &self.records {
            out.extend_from_slice(&record.body);
        }
        out
    }
}

/// Storage mode `0x02`: fixed-width, every record type `0`.
pub fn fixed_width(sample_count: u32, variants: &[Vec<HardCallCategory>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&[0x6c, 0x1b, 0x02]);
    out.extend_from_slice(&(variants.len() as u32).to_le_bytes());
    out.extend_from_slice(&sample_count.to_le_bytes());
    // Encoding bits zeroed, as the specification requires for a fixed-width
    // mode; bits 6-7 = 1, no reference allele provisional.
    out.push(0b0100_0000);
    for categories in variants {
        out.extend_from_slice(&pack_pgen_codes(categories));
    }
    out
}

/// Storage mode `0x01`: a PLINK 1 variant-major body behind a PGEN magic
/// number, using PLINK 1's inverted two-bit table.
pub fn plink1_bed(variants: &[Vec<HardCallCategory>]) -> Vec<u8> {
    let mut out = vec![0x6c, 0x1b, 0x01];
    for categories in variants {
        out.extend_from_slice(&pack_plink1_codes(categories));
    }
    out
}

/// One variant's `.pvar` row.
#[derive(Debug, Clone)]
pub struct Locus {
    pub chrom: &'static str,
    pub pos: u32,
    pub ref_allele: &'static str,
    pub alt_allele: &'static str,
}

impl Locus {
    pub fn new(chrom: &'static str, pos: u32) -> Self {
        Self {
            chrom,
            pos,
            ref_allele: "A",
            alt_allele: "G",
        }
    }

    pub fn alleles(mut self, ref_allele: &'static str, alt_allele: &'static str) -> Self {
        self.ref_allele = ref_allele;
        self.alt_allele = alt_allele;
        self
    }

    pub fn roar_id(&self) -> String {
        format!(
            "{}:{}:{}:{}",
            self.chrom, self.pos, self.ref_allele, self.alt_allele
        )
    }
}

/// Render a `.pvar` with the modern header.
pub fn pvar_text(loci: &[Locus]) -> String {
    let mut out = String::from("##fileformat=PVARv1.0\n#CHROM\tPOS\tID\tREF\tALT\n");
    for locus in loci {
        out.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\n",
            locus.chrom,
            locus.pos,
            locus.roar_id(),
            locus.ref_allele,
            locus.alt_allele
        ));
    }
    out
}

/// Render a `.pvar` in headerless PLINK 1 `.bim` form, where ALT precedes REF.
pub fn bim_text(loci: &[Locus]) -> String {
    let mut out = String::new();
    for locus in loci {
        out.push_str(&format!(
            "{}\t{}\t0\t{}\t{}\t{}\n",
            locus.chrom,
            locus.roar_id(),
            locus.pos,
            locus.alt_allele,
            locus.ref_allele
        ));
    }
    out
}

/// Render a `.psam` with the modern header.
pub fn psam_text(sample_ids: &[String]) -> String {
    let mut out = String::from("#FID\tIID\tSEX\n");
    for id in sample_ids {
        out.push_str(&format!("0\t{id}\tNA\n"));
    }
    out
}

pub fn sample_ids(count: usize) -> Vec<String> {
    (0..count).map(|i| format!("S{i:04}")).collect()
}

/// A complete three-file fileset on disk, ready for the planner.
pub struct Fileset {
    pub pgen: std::path::PathBuf,
}

/// Write `stem.pgen`, `stem.pvar` and `stem.psam` into `dir`.
pub fn write_fileset(
    dir: &std::path::Path,
    stem: &str,
    pgen: &[u8],
    loci: &[Locus],
    samples: &[String],
) -> Fileset {
    write_fileset_with_pvar(dir, stem, pgen, &pvar_text(loci), samples)
}

pub fn write_fileset_with_pvar(
    dir: &std::path::Path,
    stem: &str,
    pgen: &[u8],
    pvar: &str,
    samples: &[String],
) -> Fileset {
    let base = dir.join(stem);
    std::fs::write(base.with_extension("pgen"), pgen).unwrap();
    std::fs::write(base.with_extension("pvar"), pvar).unwrap();
    std::fs::write(base.with_extension("psam"), psam_text(samples)).unwrap();
    Fileset {
        pgen: base.with_extension("pgen"),
    }
}
