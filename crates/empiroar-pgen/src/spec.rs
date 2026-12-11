//! The PGEN container: magic, storage modes, record types, and the two-bit
//! hard-call tables.
//!
//! Every literal here comes from the PLINK 2 specification
//! (`plink-ng` `946e0a6c1027675ea057712e54346e2e947cf788`,
//! `pgen_spec/pgen_spec.tex`), not from this implementation, and the tests
//! assert against the specification's own worked examples.
//!
//! # The one thing that will bite you
//!
//! **PLINK 1 and PLINK 2 number the same four hard calls in opposite
//! directions.** A `.bed` reads `0b00` as double-ALT and `0b11` as
//! homozygous-REF; a PGEN record reads `0` as homozygous-REF and `2` as
//! double-ALT. A PGEN file may be *either*: storage mode `0x01` means the
//! remainder of the file is a PLINK 1 variant-major body and the PLINK 1 table
//! applies. Sharing one packing routine between the two is how every genotype
//! in a file comes to be inverted with nothing raising an error, which is why
//! [`HardCallCategory`] is decoded through two explicitly separate tables and
//! why every fixture pins all four classes rather than only the homozygotes.

use crate::error::{PgenError, PgenResult, UnsupportedTrack};

/// Every PGEN and PGEN index begins with these two bytes.
pub const PGEN_MAGIC: [u8; 2] = [0x6c, 0x1b];

/// Variants per variant block. The block is the unit the header indexes, and
/// the unit an LD chain may not cross backwards.
pub const VARIANTS_PER_BLOCK: usize = 1 << 16;

/// How the file as a whole is laid out. The third byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageMode {
    /// `0x01`: the rest of the file is a PLINK 1 variant-major `.bed` body.
    /// Dimensions are not stored and must come from the companions.
    Plink1Bed,
    /// `0x02`: fixed-width, every record type `0`.
    FixedWidth,
    /// `0x10`: variable-width records, index in this file.
    Standard,
    /// `0x11`: [`Self::Standard`] plus ignorable header/footer extensions.
    StandardWithExtensions,
}

impl StorageMode {
    /// Classify the mode byte, refusing the ones this reader does not implement
    /// with the `plink2` invocation that avoids them.
    pub fn parse(mode: u8) -> PgenResult<Self> {
        match mode {
            0x01 => Ok(Self::Plink1Bed),
            0x02 => Ok(Self::FixedWidth),
            0x10 => Ok(Self::Standard),
            0x11 => Ok(Self::StandardWithExtensions),
            0x03 | 0x04 => Err(PgenError::UnsupportedStorageMode {
                mode,
                detail: "it is a fixed-width dosage format, and every record in it carries a \
                         dosage track roar has no slot for. Re-export hard calls with \
                         `plink2 --pfile <in> --make-pgen erase-dosage erase-phase --out <out>`"
                    .to_string(),
            }),
            0x20 | 0x21 => Err(PgenError::UnsupportedStorageMode {
                mode,
                detail: "its index lives in a separate .pgi file, which this reader does not \
                         read. Re-export with an embedded index: `plink2 --pfile <in> \
                         --make-pgen --out <out>`"
                    .to_string(),
            }),
            0x00 => Err(PgenError::UnsupportedStorageMode {
                mode,
                detail: "0x00 is a PLINK 1 *sample*-major .bed, which stores samples down the \
                         file rather than variants. Convert it first: `plink2 --bfile <in> \
                         --make-pgen --out <out>`"
                    .to_string(),
            }),
            _ => Err(PgenError::UnsupportedStorageMode {
                mode,
                detail: "this reader implements modes 0x01, 0x02, 0x10 and 0x11".to_string(),
            }),
        }
    }

    /// Whether records are all the same length, with no type or length arrays.
    pub fn is_fixed_width(self) -> bool {
        matches!(self, Self::Plink1Bed | Self::FixedWidth)
    }

    /// Whether the two-bit codes follow PLINK 1's table rather than PGEN's.
    pub fn uses_plink1_codes(self) -> bool {
        matches!(self, Self::Plink1Bed)
    }
}

/// One of the four hard calls the main data track distinguishes.
///
/// These are the only four states ROAR stores, which is why the biallelic
/// hard-call subset of PGEN maps onto it exactly and everything else does not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardCallCategory {
    HomRef,
    Het,
    HomAlt,
    Missing,
}

impl HardCallCategory {
    /// PGEN's own numbering: `0` hom-REF, `1` het, `2` double-ALT, `3` missing.
    #[inline]
    pub fn from_pgen_code(code: u8) -> Self {
        match code & 0b11 {
            0 => Self::HomRef,
            1 => Self::Het,
            2 => Self::HomAlt,
            _ => Self::Missing,
        }
    }

    /// PLINK 1's numbering, which applies only in storage mode `0x01`:
    /// `0` double-ALT, `1` missing, `2` het, `3` hom-REF.
    ///
    /// Note that this is *not* PGEN's table with the ends swapped — `1` and `2`
    /// also differ in meaning — so it cannot be expressed as an inversion of
    /// [`Self::from_pgen_code`].
    #[inline]
    pub fn from_plink1_code(code: u8) -> Self {
        match code & 0b11 {
            0 => Self::HomAlt,
            1 => Self::Missing,
            2 => Self::Het,
            _ => Self::HomRef,
        }
    }

    /// PGEN's numbering, for the writer.
    #[inline]
    pub fn to_pgen_code(self) -> u8 {
        match self {
            Self::HomRef => 0,
            Self::Het => 1,
            Self::HomAlt => 2,
            Self::Missing => 3,
        }
    }

    /// Swap hom-REF and double-ALT, leaving het and missing alone.
    ///
    /// This is what record type `3` applies after patching, for sites where the
    /// reference allele is "wrong" for the population.
    #[inline]
    pub fn inverted(self) -> Self {
        match self {
            Self::HomRef => Self::HomAlt,
            Self::HomAlt => Self::HomRef,
            other => other,
        }
    }
}

/// How the main data track of one record is stored: bits 0-2 of its type byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MainTrack {
    /// `0`: an uncompressed packed array of two-bit codes.
    Raw,
    /// `1`: a bitarray over the two commonest categories plus a difflist for
    /// the rest.
    OneBit,
    /// `2`: differences from the most recent non-LD record.
    LdDiff,
    /// `3`: [`Self::LdDiff`], then hom-REF and double-ALT swapped.
    LdDiffInverted,
    /// `4`, `6`, `7`: a difflist of everything outside the named category, which
    /// every other sample is assumed to be in.
    DifflistOutside(HardCallCategory),
}

impl MainTrack {
    /// The bits 0-2 value naming this encoding, the inverse of [`Self::parse`].
    ///
    /// Paired with `parse` in one `impl` so the two tables cannot drift: a
    /// writer that emitted `6` where the reader expects `7` would produce a
    /// file whose every hom-ALT and missing call are exchanged, with nothing
    /// raising an error.
    pub(crate) fn to_type_byte(self) -> u8 {
        match self {
            Self::Raw => 0,
            Self::OneBit => 1,
            Self::LdDiff => 2,
            Self::LdDiffInverted => 3,
            Self::DifflistOutside(HardCallCategory::HomRef) => 4,
            Self::DifflistOutside(HardCallCategory::HomAlt) => 6,
            Self::DifflistOutside(HardCallCategory::Missing) => 7,
            // Unreachable through the public constructors: `parse` refuses 5
            // rather than producing this, and the encoder never asks for it.
            Self::DifflistOutside(HardCallCategory::Het) => {
                unreachable!("encoding 5 is reserved by the specification")
            }
        }
    }

    fn parse(bits: u8) -> PgenResult<Self> {
        match bits & 0b111 {
            0 => Ok(Self::Raw),
            1 => Ok(Self::OneBit),
            2 => Ok(Self::LdDiff),
            3 => Ok(Self::LdDiffInverted),
            4 => Ok(Self::DifflistOutside(HardCallCategory::HomRef)),
            // The specification reserves 5: an all-heterozygous variant usually
            // means a calling problem, so no encoder emits one.
            5 => Err(PgenError::malformed(
                "main data track encoding 5 is reserved by the PGEN specification and no \
                 encoder emits it; this file is corrupt or was written by a newer format version",
            )),
            6 => Ok(Self::DifflistOutside(HardCallCategory::HomAlt)),
            _ => Ok(Self::DifflistOutside(HardCallCategory::Missing)),
        }
    }

    /// Whether decoding this record needs the most recent non-LD record.
    pub fn is_ld_compressed(self) -> bool {
        matches!(self, Self::LdDiff | Self::LdDiffInverted)
    }
}

/// One record's type byte, decomposed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordType {
    raw: u8,
}

impl RecordType {
    pub const fn new(raw: u8) -> Self {
        Self { raw }
    }

    pub const fn raw(self) -> u8 {
        self.raw
    }

    /// How the main data track is stored.
    pub fn main_track(self) -> PgenResult<MainTrack> {
        MainTrack::parse(self.raw)
    }

    /// The first auxiliary track this record carries that ROAR cannot hold.
    ///
    /// Returned rather than refused here so the caller can name the variant
    /// index, which is what makes the error findable in a 40-million-variant
    /// file. Dosage tracks are not among them: they follow the main track, so
    /// a reader of the hard-call track skips them by record length.
    pub fn unsupported_track(self) -> Option<UnsupportedTrack> {
        if self.raw & 0b0000_1000 != 0 {
            return Some(UnsupportedTrack::MultiallelicHardCalls);
        }
        if self.raw & 0b0001_0000 != 0 {
            return Some(UnsupportedTrack::HardCallPhase);
        }
        None
    }

    /// Whether the record carries dosages (bits 5-6) or phased dosages (bit 7).
    pub(crate) fn carries_dosage(self) -> bool {
        self.raw & 0b1110_0000 != 0
    }
}

/// How "provisional reference allele" information is carried: bits 6-7 of the
/// header-formatting byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProvisionalRef {
    /// `0`: not in the PGEN; the `.pvar`'s `PR` INFO flag is authoritative.
    InPvar,
    /// `1`: no reference allele is provisional.
    NoneProvisional,
    /// `2`: every reference allele is provisional, which is what a PGEN made
    /// from a PLINK 1 fileset looks like.
    AllProvisional,
}

impl ProvisionalRef {
    pub(crate) fn parse(bits: u8) -> PgenResult<Self> {
        match bits {
            0 => Ok(Self::InPvar),
            1 => Ok(Self::NoneProvisional),
            2 => Ok(Self::AllProvisional),
            // Mode 3 stores per-variant bitarrays in the header body. ROAR
            // records one coding decision for a whole dataset, so there is
            // nowhere to put "these rows are trusted and those are not", and
            // reading it would mean silently flattening the distinction.
            _ => Err(PgenError::Unrepresentable {
                what: "this PGEN marks only *some* reference alleles as provisional".to_string(),
                remedy: "roar records one allele-coding decision per dataset, so a mixture \
                         cannot be carried through. Settle it first with `plink2 --pfile <in> \
                         --make-pgen --out <out>` after either `--ref-allele` or \
                         `--real-ref-alleles`"
                    .to_string(),
            }),
        }
    }
}

/// Bytes per element in the record-type and record-length arrays: bits 0-3 of
/// the header-formatting byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexWidths {
    /// 4 or 8.
    pub type_bits: u8,
    /// 1 to 4.
    pub length_bytes: u8,
}

impl IndexWidths {
    /// Decode bits 0-3 of the header-formatting byte.
    pub fn parse(bits: u8) -> PgenResult<Self> {
        if bits > 7 {
            return Err(PgenError::UnsupportedHeaderLayout {
                detail: format!(
                    "record type/length encoding {bits} is reserved for a future version of the \
                     PGEN specification; this reader implements 0 through 7"
                ),
            });
        }
        Ok(Self {
            type_bits: if bits & 0b100 == 0 { 4 } else { 8 },
            length_bytes: (bits & 0b11) + 1,
        })
    }

    /// Bytes the packed type array occupies for `count` records.
    pub fn type_array_bytes(self, count: usize) -> usize {
        match self.type_bits {
            4 => count.div_ceil(2),
            _ => count,
        }
    }

    /// Bytes the packed length array occupies for `count` records.
    pub fn length_array_bytes(self, count: usize) -> usize {
        count * self.length_bytes as usize
    }
}

/// Byte offset of the first variant record in a variable-width PGEN.
///
/// Equivalently, the total header size: the fixed prefix, the block offset
/// table, and one type array plus one length array per block. Exposed as pure
/// arithmetic so it can be checked against the specification's own worked
/// example without materialising a 99 MB header.
pub fn variable_header_len(widths: IndexWidths, variant_count: usize) -> usize {
    // Magic, mode, variant count, sample count, formatting byte.
    const PREFIX: usize = 12;
    let blocks = variant_count.div_ceil(VARIANTS_PER_BLOCK);
    let mut total = PREFIX + blocks * 8;
    let mut remaining = variant_count;
    for _ in 0..blocks {
        let in_block = remaining.min(VARIANTS_PER_BLOCK);
        remaining -= in_block;
        total += widths.type_array_bytes(in_block) + widths.length_array_bytes(in_block);
    }
    total
}

/// The pair of categories a 1-bit record's bitarray distinguishes, named by its
/// leading selector byte.
///
/// Written as the specification's own enumeration rather than as the arithmetic
/// that happens to reproduce it: the six legal values are not a contiguous
/// range, and a formula would silently accept the illegal ones in between.
pub(crate) fn one_bit_categories(selector: u8) -> PgenResult<(u8, u8)> {
    match selector {
        1 => Ok((0, 1)),
        2 => Ok((0, 2)),
        3 => Ok((0, 3)),
        5 => Ok((1, 2)),
        6 => Ok((1, 3)),
        9 => Ok((2, 3)),
        other => Err(PgenError::malformed(format!(
            "a 1-bit record's leading byte is {other}, which names no pair of genotype \
             categories; the specification defines 1, 2, 3, 5, 6 and 9"
        ))),
    }
}

/// The selector byte naming `low` and `high`, for the writer.
///
/// The inverse of [`one_bit_categories`], and deliberately in the same module
/// as it: two copies of a six-entry table in different files is how an encoder
/// comes to write a selector the decoder reads as a different pair, which
/// inverts calls rather than failing. `low` must be the smaller code.
pub(crate) fn one_bit_selector(low: u8, high: u8) -> Option<u8> {
    match (low, high) {
        (0, 1) => Some(1),
        (0, 2) => Some(2),
        (0, 3) => Some(3),
        (1, 2) => Some(5),
        (1, 3) => Some(6),
        (2, 3) => Some(9),
        _ => None,
    }
}

/// Read a base-128 varint, returning the value and how many bytes it consumed.
///
/// Used by difflists and by the header extension block. Bounded at ten bytes:
/// a `u64` cannot need more, and an unbounded loop over corrupt input would
/// walk the whole file.
pub fn read_varint(bytes: &[u8], at: usize) -> PgenResult<(u64, usize)> {
    let mut value: u64 = 0;
    let mut shift = 0u32;
    let mut consumed = 0usize;
    loop {
        let byte = *bytes.get(at + consumed).ok_or_else(|| {
            PgenError::truncated(
                "a base-128 varint",
                format!("no byte at offset {}", at + consumed),
            )
        })?;
        if shift >= 64 {
            return Err(PgenError::malformed(format!(
                "a base-128 varint at offset {at} does not fit in 64 bits"
            )));
        }
        value |= u64::from(byte & 0x7f) << shift;
        consumed += 1;
        if byte & 0x80 == 0 {
            return Ok((value, consumed));
        }
        shift += 7;
    }
}

/// Append a base-128 varint, the inverse of [`read_varint`].
pub(crate) fn write_varint(out: &mut Vec<u8>, mut value: u64) {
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

/// Bytes a base-128 varint of `value` occupies, without encoding it.
///
/// The record-size lower bounds need this for a difflist's length prefix, and
/// encoding into a throwaway buffer to measure it would allocate per candidate
/// per variant.
#[inline]
pub(crate) fn varint_len(value: u64) -> usize {
    // 7 payload bits per byte, and zero still needs one byte.
    match value {
        0 => 1,
        v => (64 - v.leading_zeros() as usize).div_ceil(7),
    }
}

/// Bytes a packed array of `count` two-bit values occupies.
#[inline]
pub fn packed_2bit_bytes(count: usize) -> usize {
    count.div_ceil(4)
}

/// Read the two-bit value at `index` from a packed array, low-order bits first.
#[inline]
pub fn packed_2bit_at(bytes: &[u8], index: usize) -> u8 {
    let byte = bytes[index / 4];
    (byte >> ((index % 4) * 2)) & 0b11
}

/// Bytes a bitarray of `count` bits occupies.
#[inline]
pub fn bitarray_bytes(count: usize) -> usize {
    count.div_ceil(8)
}

/// Read the bit at `index` from a bitarray, low-order bits first.
#[inline]
pub fn bit_at(bytes: &[u8], index: usize) -> bool {
    bytes[index / 8] & (1u8 << (index % 8)) != 0
}

/// Width of a difflist's group-leader sample IDs, which depends only on `N`.
///
/// The specification states the thresholds as `N <= 2^8` for one byte and so
/// on, so a cohort of exactly 256 uses one byte and 257 uses two.
pub fn difflist_id_bytes(sample_count: u32) -> usize {
    match sample_count {
        0..=0x100 => 1,
        0x101..=0x1_0000 => 2,
        0x1_0001..=0x100_0000 => 3,
        _ => 4,
    }
}
