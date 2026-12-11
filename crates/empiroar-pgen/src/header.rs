//! The PGEN header, and the record index it carries.
//!
//! # Why there is no sidecar here
//!
//! Every other sharded format this pipeline reads needs a `.roaridx`: a VCF or
//! a BGEN is a stream of variable-length records whose byte offsets exist
//! nowhere but in the bytes themselves, so the only way to answer "where does
//! variant 31,000,000 start" is to have scanned the file once and written the
//! answer down.
//!
//! A PGEN already ships that answer. The header carries the byte offset of
//! every 65,536-variant block, plus the type and length of every record. So
//! this module builds the index by *reading the header*, and there is nothing
//! to cache that the file does not already contain. That is the one structural
//! difference between this crate and `empiroar-bgen`, and it is why nothing
//! here mentions [`empiroar_genotype_io::sidecar`].
//!
//! # Why offsets are summed rather than stored
//!
//! Storing an absolute offset per variant would cost eight bytes each — 320 MB
//! for the 40-million-variant file the specification uses as its example. The
//! types and lengths cost five. So a record's offset is computed by summing
//! lengths from the start of its own block, which is at most 65,535 additions
//! and is bounded because the block offsets are stored. Sequential reads, which
//! is what the ingest actually does, carry the running offset forward and pay
//! nothing; see [`RecordIndex::walk_from`].

use std::io::{Read, Seek, SeekFrom};

use empiroar_core::hard_call_rule::{
    resolve_hard_call_rule, DosageEvidence, HardCallChoice, HardCallRule, HardCallRuleError,
    RuleSupport, SourceField,
};

use crate::error::{PgenError, PgenResult};
use crate::spec::{
    packed_2bit_bytes, IndexWidths, ProvisionalRef, RecordType, StorageMode, PGEN_MAGIC,
    VARIANTS_PER_BLOCK,
};

/// What a PGEN can supply: the hard-call track, and nothing a rule could
/// compute calls from.
const HARD_CALL_RULES: RuleSupport = RuleSupport {
    file: Ok(SourceField::HardCallTrack),
    probability: Err("a PGEN fileset stores no genotype probabilities"),
    dosage: Err("empiroar reads only the hard-call track of a PGEN fileset"),
};

/// The dimensions the companions describe.
///
/// Required rather than optional: storage mode `0x01` does not record them at
/// all, and for every other mode they are what the header is checked against. A
/// `.pvar` with one row too many is otherwise indistinguishable from a correct
/// one until every variant past the discrepancy is silently mislabelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DatasetDimensions {
    pub samples: u32,
    pub variants: u32,
}

/// Where one variant record lives, and how its main track is encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordLocation {
    pub offset: u64,
    pub length: u64,
    pub record_type: RecordType,
}

/// The record type and length arrays, or the constant that replaces them.
#[derive(Debug, Clone, PartialEq, Eq)]
enum RecordIndex {
    /// Modes `0x01` and `0x02`: every record is type `0` and the same length.
    FixedWidth {
        first_record: u64,
        record_bytes: u64,
    },
    /// Modes `0x10` and `0x11`.
    Variable {
        block_offsets: Vec<u64>,
        /// One byte per variant, unpacked from the 4-bit form when that is what
        /// the file used. One byte per variant is 40 MB for the specification's
        /// own example; the 4-bit form would halve that and cost a shift on
        /// every access on the hot path.
        types: Vec<u8>,
        lengths: Vec<u32>,
    },
}

impl RecordIndex {
    /// Whether any record carries a dosage track. A fixed-width mode stores
    /// none: its records are all type `0`.
    fn carries_dosages(&self) -> bool {
        match self {
            Self::FixedWidth { .. } => false,
            Self::Variable { types, .. } => types
                .iter()
                .any(|raw| RecordType::new(*raw).carries_dosage()),
        }
    }
}

/// A parsed PGEN header: dimensions, allele-coding provenance, and the index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PgenHeader {
    mode: StorageMode,
    variant_count: u32,
    sample_count: u32,
    provisional_ref: ProvisionalRef,
    index: RecordIndex,
    carries_dosages: bool,
}

impl PgenHeader {
    /// Read the header, validate it against the companions, and refuse anything
    /// this reader cannot represent.
    ///
    /// A dosage track is not refused but noted, because whether it may be read
    /// past depends on the hard-call rule, which [`Self::resolve_hard_calls`]
    /// resolves once the header is known.
    ///
    /// `file_len` is used only for bounds checks, which are worth the one `stat`
    /// they cost: a record whose length runs past the end of the object is the
    /// signature of a truncated upload, and catching it here names the file
    /// rather than failing mid-decode on a worker thread.
    pub fn parse<R: Read + Seek>(
        reader: &mut R,
        file_len: u64,
        companions: DatasetDimensions,
    ) -> PgenResult<Self> {
        reader
            .seek(SeekFrom::Start(0))
            .map_err(|e| PgenError::truncated("the PGEN header", e))?;

        let mut prefix = [0u8; 3];
        read_exact(reader, &mut prefix, "the magic number and storage mode")?;
        if prefix[..2] != PGEN_MAGIC {
            return Err(PgenError::NotPgen {
                magic: prefix[..2].to_vec(),
            });
        }

        let mode = StorageMode::parse(prefix[2])?;
        if mode == StorageMode::Plink1Bed {
            return Self::plink1_bed(file_len, companions);
        }

        let mut dimensions = [0u8; 9];
        read_exact(
            reader,
            &mut dimensions,
            "the variant count, sample count, and header formatting byte",
        )?;
        let variant_count = u32::from_le_bytes(dimensions[0..4].try_into().expect("4 bytes"));
        let sample_count = u32::from_le_bytes(dimensions[4..8].try_into().expect("4 bytes"));
        let formatting = dimensions[8];

        check_dimensions(variant_count, sample_count, companions)?;

        // Bits 4-5: allele counts. Anything but zero means the file carries
        // multiallelic variants, whose extra alleles roar has no row for.
        if formatting & 0b0011_0000 != 0 {
            return Err(PgenError::Unrepresentable {
                what: "this PGEN stores per-variant allele counts, which means it carries \
                       multiallelic variants"
                    .to_string(),
                remedy: "roar stores one ALT per row. Split the sites first: `plink2 --pfile \
                         <in> --make-pgen multiallelics=- --out <out>`"
                    .to_string(),
            });
        }
        let provisional_ref = ProvisionalRef::parse((formatting >> 6) & 0b11)?;

        let index = if mode.is_fixed_width() {
            if formatting & 0b0000_1111 != 0 {
                return Err(PgenError::UnsupportedHeaderLayout {
                    detail: format!(
                        "storage mode 0x{:02x} is fixed-width, so the record type and length \
                         encoding bits must be zero, but the formatting byte is 0x{formatting:02x}",
                        prefix[2]
                    ),
                });
            }
            RecordIndex::FixedWidth {
                // Magic, mode, both counts, and the formatting byte. No block
                // offset table and no per-record arrays, which is the whole
                // point of a fixed-width mode.
                first_record: 12,
                record_bytes: packed_2bit_bytes(sample_count as usize) as u64,
            }
        } else {
            read_variable_index(
                reader,
                IndexWidths::parse(formatting & 0b0000_1111)?,
                variant_count,
            )?
        };

        let carries_dosages = index.carries_dosages();
        let header = Self {
            mode,
            variant_count,
            sample_count,
            provisional_ref,
            index,
            carries_dosages,
        };
        header.validate_records(file_len)?;
        Ok(header)
    }

    /// The rule `choice` resolves to for this file, which a refusal names as
    /// `input`.
    ///
    /// Only `file` can be supplied: it reads the hard-call track, and a dosage
    /// track behind it is skipped by record length. A file carrying dosages has
    /// no default, so no choice is refused there; any other file holds hard
    /// calls only and implies `file`.
    pub fn resolve_hard_calls(
        &self,
        input: &str,
        choice: Option<HardCallChoice>,
    ) -> Result<HardCallRule, HardCallRuleError> {
        let evidence = self.carries_dosages.then(|| DosageEvidence::new("dosages"));
        resolve_hard_call_rule(input, evidence.as_ref(), &HARD_CALL_RULES, choice)
    }

    /// Storage mode `0x01`: a PLINK 1 body with a PGEN magic number.
    ///
    /// Nothing but the three prefix bytes is stored, so both dimensions come
    /// from the companions and the file length is the only cross-check
    /// available. It is a real one: a `.psam` with the wrong sample count makes
    /// every record the wrong width, and that shows up here as a length that
    /// does not divide evenly.
    fn plink1_bed(file_len: u64, companions: DatasetDimensions) -> PgenResult<Self> {
        let record_bytes = packed_2bit_bytes(companions.samples as usize) as u64;
        let expected = 3 + record_bytes * u64::from(companions.variants);
        if expected != file_len {
            return Err(PgenError::malformed(format!(
                "this PGEN is a PLINK 1 variant-major body, which stores no dimensions of its \
                 own, so they come from the companions: {} sample(s) and {} variant(s) imply a \
                 {expected}-byte file, but it is {file_len} bytes. The .pvar or .psam does not \
                 belong to this .pgen",
                companions.samples, companions.variants
            )));
        }
        Ok(Self {
            mode: StorageMode::Plink1Bed,
            variant_count: companions.variants,
            sample_count: companions.samples,
            // A PLINK 1 fileset does not track REF versus ALT at all, which is
            // exactly what "all provisional" means.
            provisional_ref: ProvisionalRef::AllProvisional,
            index: RecordIndex::FixedWidth {
                first_record: 3,
                record_bytes,
            },
            carries_dosages: false,
        })
    }

    /// Refuse every record carrying a track ROAR has no slot for and no reader
    /// skips, and every record that runs past the end of the file.
    ///
    /// Done once, up front, over an array already in memory: the alternative is
    /// discovering an unsupported track on a rayon worker after the ingest has
    /// already written part files for other chromosomes.
    fn validate_records(&self, file_len: u64) -> PgenResult<()> {
        let RecordIndex::Variable {
            block_offsets,
            types,
            ..
        } = &self.index
        else {
            // A fixed-width mode has one record type by definition, and its
            // extent is checked arithmetically above.
            return Ok(());
        };

        for (index, raw) in types.iter().enumerate() {
            let record_type = RecordType::new(*raw);
            if let Some(track) = record_type.unsupported_track() {
                return Err(PgenError::UnsupportedTrack {
                    variant_index: index as u32,
                    track,
                });
            }
            // Surfaces the reserved encoding 5 here rather than mid-decode.
            record_type.main_track()?;
        }

        let mut previous = 0u64;
        for (block, offset) in block_offsets.iter().enumerate() {
            if *offset > file_len {
                return Err(PgenError::malformed(format!(
                    "variant block {block} claims to start at byte {offset}, past the end of a \
                     {file_len}-byte file. The file is truncated"
                )));
            }
            if block > 0 && *offset <= previous {
                return Err(PgenError::malformed(format!(
                    "variant block {block} starts at byte {offset}, at or before block {} at \
                     {previous}. Block offsets must increase",
                    block - 1
                )));
            }
            previous = *offset;
        }

        if self.variant_count > 0 {
            let last = self.record_location(self.variant_count - 1)?;
            let end = last.offset.saturating_add(last.length);
            if end > file_len {
                return Err(PgenError::malformed(format!(
                    "the last variant record ends at byte {end}, past the end of a {file_len}-byte \
                     file. The file is truncated or its header belongs to a different one"
                )));
            }
        }
        Ok(())
    }

    pub fn mode(&self) -> StorageMode {
        self.mode
    }

    pub fn variant_count(&self) -> u32 {
        self.variant_count
    }

    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }

    pub fn provisional_ref(&self) -> ProvisionalRef {
        self.provisional_ref
    }

    /// Whether the main data track uses PLINK 1's two-bit table.
    pub fn uses_plink1_codes(&self) -> bool {
        self.mode.uses_plink1_codes()
    }

    /// Where variant `index` lives.
    ///
    /// O(1) for the fixed-width modes; for the variable-width ones it sums at
    /// most one block's worth of record lengths. Prefer [`Self::walk_from`] when
    /// reading a run of consecutive variants, which is what a batch does.
    pub fn record_location(&self, index: u32) -> PgenResult<RecordLocation> {
        if index >= self.variant_count {
            return Err(PgenError::malformed(format!(
                "variant #{index} was requested but this PGEN holds {}",
                self.variant_count
            )));
        }
        match &self.index {
            RecordIndex::FixedWidth {
                first_record,
                record_bytes,
            } => Ok(RecordLocation {
                offset: first_record + record_bytes * u64::from(index),
                length: *record_bytes,
                record_type: RecordType::new(0),
            }),
            RecordIndex::Variable {
                block_offsets,
                types,
                lengths,
            } => {
                let block = index as usize / VARIANTS_PER_BLOCK;
                let block_start = index as usize - (index as usize % VARIANTS_PER_BLOCK);
                let mut offset = block_offsets[block];
                for length in &lengths[block_start..index as usize] {
                    offset += u64::from(*length);
                }
                Ok(RecordLocation {
                    offset,
                    length: u64::from(lengths[index as usize]),
                    record_type: RecordType::new(types[index as usize]),
                })
            }
        }
    }

    /// Locations of consecutive variants starting at `index`, carrying the
    /// running offset forward so a batch pays one block scan rather than one
    /// per variant.
    pub fn walk_from(&self, index: u32) -> PgenResult<RecordWalk<'_>> {
        let first = self.record_location(index)?;
        Ok(RecordWalk {
            header: self,
            next_index: index,
            next_offset: first.offset,
        })
    }

    /// Index of the most recent record at or before `index` that is not
    /// LD-compressed.
    ///
    /// This is the record an LD-compressed one patches, and resolving it is the
    /// single subtlety of PGEN random access. Two things make the naive answer
    /// wrong. It is **not** `index - 1`: a run of LD records all reference the
    /// same base, not each other. And it is **not** "the most recent type 0":
    /// types 1, 4, 6 and 7 are self-contained too, so a scan looking only for
    /// type 0 walks straight past a valid base — possibly out of the variant
    /// block, and possibly onto the previous chromosome.
    ///
    /// The scan terminates because the specification forbids the first record
    /// of a variant block from being LD-compressed.
    pub fn ld_base_of(&self, index: u32) -> PgenResult<Option<u32>> {
        let location = self.record_location(index)?;
        if !location.record_type.main_track()?.is_ld_compressed() {
            return Ok(None);
        }
        let block_start = (index as usize - (index as usize % VARIANTS_PER_BLOCK)) as u32;
        let mut candidate = index;
        while candidate > block_start {
            candidate -= 1;
            let record = self.record_location(candidate)?;
            if !record.record_type.main_track()?.is_ld_compressed() {
                return Ok(Some(candidate));
            }
        }
        Err(PgenError::malformed(format!(
            "variant #{index} is LD-compressed but every record back to the start of its variant \
             block (#{block_start}) is too. The specification forbids the first record of a block \
             from being LD-compressed, so this file is corrupt"
        )))
    }
}

/// Consecutive record locations, without re-summing a block per variant.
pub struct RecordWalk<'a> {
    header: &'a PgenHeader,
    next_index: u32,
    next_offset: u64,
}

impl Iterator for RecordWalk<'_> {
    type Item = PgenResult<RecordLocation>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_index >= self.header.variant_count {
            return None;
        }
        let index = self.next_index;
        let location = match &self.header.index {
            RecordIndex::FixedWidth { record_bytes, .. } => RecordLocation {
                offset: self.next_offset,
                length: *record_bytes,
                record_type: RecordType::new(0),
            },
            RecordIndex::Variable { types, lengths, .. } => RecordLocation {
                offset: self.next_offset,
                length: u64::from(lengths[index as usize]),
                record_type: RecordType::new(types[index as usize]),
            },
        };
        self.next_index += 1;
        // A block boundary restarts from the stored offset rather than from the
        // running total: the specification does not promise blocks are
        // contiguous, and mode 0x11 may put bytes between them.
        if self.next_index as usize % VARIANTS_PER_BLOCK == 0 {
            match self.header.record_location(self.next_index) {
                Ok(next) => self.next_offset = next.offset,
                // Past the end; `next` will stop on the bound above.
                Err(_) => self.next_offset = 0,
            }
        } else {
            self.next_offset = location.offset + location.length;
        }
        Some(Ok(location))
    }
}

fn check_dimensions(
    variant_count: u32,
    sample_count: u32,
    companions: DatasetDimensions,
) -> PgenResult<()> {
    if sample_count != companions.samples {
        return Err(PgenError::DimensionMismatch {
            what: "sample(s)",
            in_pgen: u64::from(sample_count),
            in_companion: u64::from(companions.samples),
            companion: "the .psam".to_string(),
        });
    }
    if variant_count != companions.variants {
        return Err(PgenError::DimensionMismatch {
            what: "variant(s)",
            in_pgen: u64::from(variant_count),
            in_companion: u64::from(companions.variants),
            companion: "the .pvar".to_string(),
        });
    }
    Ok(())
}

/// Read the block offset table and the per-block type and length arrays.
fn read_variable_index<R: Read + Seek>(
    reader: &mut R,
    widths: IndexWidths,
    variant_count: u32,
) -> PgenResult<RecordIndex> {
    let blocks = (variant_count as usize).div_ceil(VARIANTS_PER_BLOCK);
    let mut offset_bytes = vec![0u8; blocks * 8];
    read_exact(reader, &mut offset_bytes, "the variant block offset table")?;
    let block_offsets: Vec<u64> = offset_bytes
        .chunks_exact(8)
        .map(|chunk| u64::from_le_bytes(chunk.try_into().expect("8 bytes")))
        .collect();

    let mut types = Vec::with_capacity(variant_count as usize);
    let mut lengths = Vec::with_capacity(variant_count as usize);
    let mut remaining = variant_count as usize;
    for block in 0..blocks {
        let in_block = remaining.min(VARIANTS_PER_BLOCK);
        remaining -= in_block;

        let mut packed_types = vec![0u8; widths.type_array_bytes(in_block)];
        read_exact(
            reader,
            &mut packed_types,
            &format!("the record types of variant block {block}"),
        )?;
        for i in 0..in_block {
            types.push(match widths.type_bits {
                4 => (packed_types[i / 2] >> ((i % 2) * 4)) & 0x0f,
                _ => packed_types[i],
            });
        }

        let mut packed_lengths = vec![0u8; widths.length_array_bytes(in_block)];
        read_exact(
            reader,
            &mut packed_lengths,
            &format!("the record lengths of variant block {block}"),
        )?;
        let stride = widths.length_bytes as usize;
        for i in 0..in_block {
            let mut value = 0u32;
            for (shift, byte) in packed_lengths[i * stride..(i + 1) * stride]
                .iter()
                .enumerate()
            {
                value |= u32::from(*byte) << (8 * shift);
            }
            lengths.push(value);
        }
    }

    Ok(RecordIndex::Variable {
        block_offsets,
        types,
        lengths,
    })
}

fn read_exact<R: Read>(reader: &mut R, buffer: &mut [u8], what: &str) -> PgenResult<()> {
    reader
        .read_exact(buffer)
        .map_err(|e| PgenError::truncated(what, e))
}
