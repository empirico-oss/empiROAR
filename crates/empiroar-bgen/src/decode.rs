//! Genotype blocks: bytes in, ROAR bitmaps out.
//!
//! One pass per variant per target ALT, writing calls straight into the three
//! roaring bitmaps. Nothing here allocates per sample: the probability buffer
//! and the colex ALT-copy table live in [`DecodeBuffers`] and are reused across
//! every variant in a batch.
//!
//! # Missing samples still occupy the bit stream
//!
//! A layout-2 sample flagged missing has its probabilities *stored as zeroes*
//! rather than omitted, so the reader must consume them to stay aligned. Skipping
//! the read for a missing sample shifts every later sample's probabilities by one
//! genotype, which produces plausible calls for the wrong people.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_calling::HardCall;

use crate::error::{BgenError, BgenResult};
use crate::semantics::{
    call_phased, call_unphased, call_unphased_complete, BitReader, CallRule, DecodeScratch,
};
use crate::spec::Layout;

/// The largest ploidy BGEN can express (6 bits).
const MAX_PLOIDY: u8 = 63;

/// Layout 1's fixed probability scale: values are `u16` over 32768.
const LAYOUT1_SCALE: f32 = 32768.0;

/// Reusable buffers for a decode pass.
#[derive(Debug, Default)]
pub struct DecodeBuffers {
    /// One sample's probabilities, as read.
    pub values: Vec<f32>,
    /// The colex table and the argmax buffer.
    pub scratch: DecodeScratch,
}

impl DecodeBuffers {
    pub fn new() -> Self {
        Self::default()
    }
}

/// A parsed layout-2 genotype block, borrowing the decompressed bytes.
#[derive(Debug, Clone, Copy)]
pub struct Layout2Block<'a> {
    pub sample_count: u32,
    pub allele_count: u16,
    pub min_ploidy: u8,
    pub max_ploidy: u8,
    pub phased: bool,
    pub bits: u8,
    /// One byte per sample: ploidy in bits 0-5, missingness in bit 7.
    pub ploidy_missing: &'a [u8],
    /// The packed probability payload.
    pub payload: &'a [u8],
}

impl<'a> Layout2Block<'a> {
    /// Parse the fixed preamble and split off the packed payload.
    pub fn parse(
        bytes: &'a [u8],
        expected_samples: u32,
        expected_alleles: u16,
    ) -> BgenResult<Self> {
        // 4 (N) + 2 (K) + 1 (Pmin) + 1 (Pmax) + N + 1 (phased) + 1 (B)
        let fixed = 10usize;
        if bytes.len() < fixed {
            return Err(BgenError::Malformed(format!(
                "a layout-2 genotype block is {} byte(s); its fixed preamble alone needs {fixed}",
                bytes.len()
            )));
        }
        let sample_count = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let allele_count = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
        let min_ploidy = bytes[6];
        let max_ploidy = bytes[7];

        if sample_count != expected_samples {
            return Err(BgenError::Malformed(format!(
                "a genotype block declares {sample_count} samples but the header declares \
                 {expected_samples}"
            )));
        }
        if allele_count != expected_alleles {
            return Err(BgenError::Malformed(format!(
                "a genotype block declares {allele_count} alleles but its identifying data \
                 declares {expected_alleles}"
            )));
        }

        let ploidy_end = 8usize
            .checked_add(sample_count as usize)
            .ok_or_else(|| BgenError::Malformed("sample count overflows the block".into()))?;
        if bytes.len() < ploidy_end + 2 {
            return Err(BgenError::Malformed(format!(
                "a layout-2 genotype block ends inside its ploidy array: {} byte(s) for \
                 {sample_count} sample(s)",
                bytes.len()
            )));
        }
        let ploidy_missing = &bytes[8..ploidy_end];
        let phased_byte = bytes[ploidy_end];
        let bits = bytes[ploidy_end + 1];

        let phased = match phased_byte {
            0 => false,
            1 => true,
            other => {
                return Err(BgenError::Malformed(format!(
                    "the phased flag is {other}; the specification allows only 0 or 1"
                )))
            }
        };
        if bits == 0 || bits > 32 {
            return Err(BgenError::Malformed(format!(
                "a genotype block stores {bits} bits per probability; the specification allows \
                 1 to 32"
            )));
        }
        if max_ploidy > MAX_PLOIDY {
            return Err(BgenError::Malformed(format!(
                "a genotype block declares maximum ploidy {max_ploidy}; the specification \
                 allows at most {MAX_PLOIDY}"
            )));
        }

        Ok(Self {
            sample_count,
            allele_count,
            min_ploidy,
            max_ploidy,
            phased,
            bits,
            ploidy_missing,
            payload: &bytes[ploidy_end + 2..],
        })
    }
}

/// Decode one layout-2 block into calls for a single ALT.
///
/// `target_alt` is a zero-based ALT index: `0` is allele 1, the first ALT.
pub fn decode_layout2_into(
    block: &Layout2Block<'_>,
    rule: CallRule,
    buffers: &mut DecodeBuffers,
    target_alt: usize,
    out: &mut ETXRoaringGenotype,
) -> BgenResult<()> {
    let DecodeBuffers { values, scratch } = buffers;
    let alleles = block.allele_count as usize;
    // The colex table counts copies of an *allele*; ALT 0 is allele 1.
    let target_allele = target_alt + 1;

    let mut reader = BitReader::new(block.payload);
    let denominator = if block.bits == 32 {
        u32::MAX as f32
    } else {
        ((1u64 << block.bits) - 1) as f32
    };

    out.hets.clear();
    out.encoded_homs.clear();
    out.missings.clear();

    for (sample, byte) in block.ploidy_missing.iter().enumerate() {
        let ploidy = (byte & 0b0011_1111) as usize;
        let missing = byte & 0b1000_0000 != 0;

        let stored = if block.phased {
            ploidy * (alleles - 1)
        } else {
            crate::semantics::unphased_genotype_count(ploidy, alleles)
                .and_then(|count| count.checked_sub(1))
                .ok_or_else(|| {
                    BgenError::Malformed(format!(
                        "sample {sample} has ploidy {ploidy} over {alleles} alleles, whose \
                         genotype space is too large to decode"
                    ))
                })?
        };

        values.clear();
        values.reserve(stored);
        for index in 0..stored {
            let raw = reader.read(block.bits).ok_or_else(|| {
                BgenError::Malformed(format!(
                    "the probability payload ran out at value {index} of sample {sample}; the \
                     block's bit depth, ploidy array, or allele count disagree with its length"
                ))
            })?;
            values.push(raw as f32 / denominator);
        }

        // Read first, decide after: a missing sample's probabilities are stored
        // as zeroes and still occupy the stream.
        let call = if missing {
            HardCall::Missing
        } else if block.phased {
            call_phased(rule, scratch, values, ploidy, alleles, target_allele)?
        } else {
            call_unphased(rule, scratch, values, ploidy, alleles, target_allele)?
        };

        record_call(out, sample as u32, call);
    }

    Ok(())
}

/// Decode one layout-1 block into calls for its single ALT.
///
/// Layout 1 is biallelic and stores every sample as diploid, with three explicit
/// `u16` probabilities scaled by 32768. Three zeroes means missing.
pub fn decode_layout1_into(
    bytes: &[u8],
    sample_count: u32,
    rule: CallRule,
    buffers: &mut DecodeBuffers,
    out: &mut ETXRoaringGenotype,
) -> BgenResult<()> {
    let DecodeBuffers { values, scratch } = buffers;
    let expected = sample_count as usize * 6;
    if bytes.len() != expected {
        return Err(BgenError::Malformed(format!(
            "a layout-1 genotype block is {} byte(s); {sample_count} diploid samples need \
             exactly {expected}",
            bytes.len()
        )));
    }

    out.hets.clear();
    out.encoded_homs.clear();
    out.missings.clear();

    for sample in 0..sample_count as usize {
        let base = sample * 6;
        let aa = u16::from_le_bytes(bytes[base..base + 2].try_into().unwrap());
        let ab = u16::from_le_bytes(bytes[base + 2..base + 4].try_into().unwrap());
        let bb = u16::from_le_bytes(bytes[base + 4..base + 6].try_into().unwrap());

        let call = if aa == 0 && ab == 0 && bb == 0 {
            // The layout-1 spelling of a no-call: there is no missingness bit.
            HardCall::Missing
        } else {
            values.clear();
            values.push(aa as f32 / LAYOUT1_SCALE);
            values.push(ab as f32 / LAYOUT1_SCALE);
            values.push(bb as f32 / LAYOUT1_SCALE);
            call_unphased_complete(rule, scratch, values, 2, 2, 1)?
        };

        record_call(out, sample as u32, call);
    }

    Ok(())
}

/// Write one call into the three bitmaps. Hom-ref is the absence of an entry.
#[inline]
fn record_call(out: &mut ETXRoaringGenotype, sample: u32, call: HardCall) {
    match call {
        HardCall::HomRef => {}
        HardCall::Het => out.hets.add(sample),
        HardCall::HomAlt => out.encoded_homs.add(sample),
        HardCall::Missing => out.missings.add(sample),
    }
}

/// How many ROAR rows a variant with these alleles yields, and which ALTs.
///
/// A `K`-allele site becomes `K - 1` rows, one per ALT, exactly as VCF's split
/// policy does. This is the function the anchor table's row accounting depends
/// on, so it must stay a pure function of the identifying data: if it ever
/// disagreed with what the scanner counted, ordinals would resolve to the wrong
/// variants with nothing raising an error.
pub fn emitted_alt_count(layout: Layout, allele_count: usize) -> usize {
    debug_assert!(layout == Layout::V2 || allele_count == 2);
    allele_count.saturating_sub(1)
}
