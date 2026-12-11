//! Turning one variant record's main data track into four-state hard calls.
//!
//! **This is the module where a wrong answer is a silently wrong scientific
//! result.** Every encoding below produces a plausible-looking genotype vector
//! when decoded incorrectly: an off-by-one in a difflist moves a call to the
//! neighbouring sample, a missed inversion turns every hom-REF into a hom-ALT,
//! and a base resolved one record early gives an entire variant the genotypes
//! of a different one. None of it raises an error. The test table is the
//! specification, and the external oracle re-checks the same cases against real
//! `plink2`.
//!
//! # Why decoding produces categories rather than bitmaps
//!
//! ROAR wants three roaring bitmaps, but an LD-compressed record needs the
//! *full* call vector of its base to patch against, so the base has to exist as
//! a dense vector regardless. Producing that vector and converting once is
//! therefore strictly cheaper than producing bitmaps and reconstructing a
//! vector whenever a later record turns out to reference them.

use crate::difflist::walk_difflist;
use crate::error::{PgenError, PgenResult};
use crate::spec::{bit_at, bitarray_bytes, one_bit_categories, packed_2bit_at, packed_2bit_bytes};
use crate::{HardCallCategory, MainTrack};

/// How one record's main data track is encoded.
///
/// A separate type from [`MainTrack`] because storage mode `0x01` has no record
/// type byte at all — its records are "PLINK 1's type", which the specification
/// gives no numeric code — and because its two-bit table is a different table.
/// Threading a `bool` through the decoder instead would put the single most
/// consequential decision in the crate behind an unnamed parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MainTrackEncoding {
    /// Storage mode `0x01`: a PLINK 1 variant-major record.
    Plink1,
    /// Every other mode.
    Pgen(MainTrack),
}

impl MainTrackEncoding {
    /// Whether decoding needs the most recent non-LD record's calls.
    pub fn needs_base(self) -> bool {
        matches!(self, Self::Pgen(track) if track.is_ld_compressed())
    }

    fn decode_code(self) -> fn(u8) -> HardCallCategory {
        match self {
            Self::Plink1 => HardCallCategory::from_plink1_code,
            Self::Pgen(_) => HardCallCategory::from_pgen_code,
        }
    }
}

/// Decode one record's main data track into `out`.
///
/// `out` is resized to `sample_count` and fully overwritten, so a caller can
/// hand the same buffer back on every variant and allocate nothing per row.
///
/// `base` is the decoded calls of the most recent non-LD-compressed record, and
/// is required exactly when [`MainTrackEncoding::needs_base`] says so.
pub fn decode_main_track(
    body: &[u8],
    encoding: MainTrackEncoding,
    sample_count: u32,
    base: Option<&[HardCallCategory]>,
    out: &mut Vec<HardCallCategory>,
) -> PgenResult<()> {
    let samples = sample_count as usize;
    let decode_code = encoding.decode_code();

    match encoding {
        MainTrackEncoding::Plink1 => decode_packed(body, samples, decode_code, out),
        MainTrackEncoding::Pgen(MainTrack::Raw) => decode_packed(body, samples, decode_code, out),
        MainTrackEncoding::Pgen(MainTrack::OneBit) => {
            decode_one_bit(body, samples, sample_count, decode_code, out)
        }
        MainTrackEncoding::Pgen(MainTrack::DifflistOutside(default)) => {
            out.clear();
            out.resize(samples, default);
            apply_difflist(body, 0, sample_count, decode_code, out)?;
            Ok(())
        }
        MainTrackEncoding::Pgen(track @ (MainTrack::LdDiff | MainTrack::LdDiffInverted)) => {
            let base = base.ok_or_else(|| {
                PgenError::malformed(
                    "an LD-compressed record was decoded without its base; the base is the most \
                     recent record whose main track is not LD-compressed, which may sit in the \
                     previous variant block or on the previous chromosome",
                )
            })?;
            if base.len() != samples {
                return Err(PgenError::malformed(format!(
                    "an LD-compressed record's base holds {} call(s) but the cohort has \
                     {samples}",
                    base.len()
                )));
            }
            out.clear();
            out.extend_from_slice(base);
            apply_difflist(body, 0, sample_count, decode_code, out)?;
            // "decoding can be handled in the same way as for variant record
            // type 2, except for a final inversion step applied *after* the
            // difflist contents have been patched in". Inverting first would
            // give a different answer for every sample the difflist touches.
            if track == MainTrack::LdDiffInverted {
                for call in out.iter_mut() {
                    *call = call.inverted();
                }
            }
            Ok(())
        }
    }
}

/// Main track encoding `0`, and every storage-mode-`0x01` record: a packed
/// array of two-bit values, low-order bits first.
fn decode_packed(
    body: &[u8],
    samples: usize,
    decode_code: fn(u8) -> HardCallCategory,
    out: &mut Vec<HardCallCategory>,
) -> PgenResult<()> {
    let needed = packed_2bit_bytes(samples);
    if body.len() < needed {
        return Err(PgenError::truncated(
            "an uncompressed main data track",
            format!(
                "{samples} sample(s) need {needed} byte(s) but the record holds {}",
                body.len()
            ),
        ));
    }
    out.clear();
    out.reserve(samples);
    for index in 0..samples {
        out.push(decode_code(packed_2bit_at(body, index)));
    }
    Ok(())
}

/// Main track encoding `1`: a bitarray over the two commonest categories, then
/// a difflist for everything else.
fn decode_one_bit(
    body: &[u8],
    samples: usize,
    sample_count: u32,
    decode_code: fn(u8) -> HardCallCategory,
    out: &mut Vec<HardCallCategory>,
) -> PgenResult<()> {
    let selector = *body.first().ok_or_else(|| {
        PgenError::truncated("a 1-bit record's category selector", "the record is empty")
    })?;
    let (low, high) = one_bit_categories(selector)?;

    let bits_at = 1usize;
    let bits_len = bitarray_bytes(samples);
    if body.len() < bits_at + bits_len {
        return Err(PgenError::truncated(
            "a 1-bit record's category bitarray",
            format!(
                "{samples} sample(s) need {bits_len} byte(s) but the record holds {}",
                body.len().saturating_sub(bits_at)
            ),
        ));
    }
    let bits = &body[bits_at..bits_at + bits_len];

    out.clear();
    out.reserve(samples);
    for index in 0..samples {
        out.push(if bit_at(bits, index) {
            decode_code(high)
        } else {
            decode_code(low)
        });
    }

    // The two less common categories are patched in afterwards, so a sample
    // named here overrides whatever the bitarray said about it.
    apply_difflist(body, bits_at + bits_len, sample_count, decode_code, out)?;
    Ok(())
}

fn apply_difflist(
    body: &[u8],
    at: usize,
    sample_count: u32,
    decode_code: fn(u8) -> HardCallCategory,
    out: &mut [HardCallCategory],
) -> PgenResult<()> {
    walk_difflist(body, at, sample_count, decode_code, |sample, category| {
        out[sample as usize] = category;
        Ok(())
    })?;
    Ok(())
}
