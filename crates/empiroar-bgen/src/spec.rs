//! BGEN container framing: the header, the sample-identifier block, and the
//! per-variant identifying data.
//!
//! Everything here is byte layout, and every field is read against the v1.2
//! specification (<https://www.chg.ox.ac.uk/~gav/bgen_format/spec/v1.2.html>).
//! The parts most worth reading twice are [`Layout`] and
//! [`GenotypeBlockFraming`], because the block-length rules differ between
//! layouts in a way that desynchronises a scanner rather than failing it.

use std::io::{self, Read};

use serde::{Deserialize, Serialize};

use crate::error::{BgenError, BgenResult};

/// The four magic bytes at offset 16.
pub const BGEN_MAGIC: [u8; 4] = *b"bgen";

/// Which variant-block layout a file uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Layout {
    /// v1.1 blocks: biallelic only, all samples diploid, 16-bit probabilities
    /// scaled by 32768.
    V1,
    /// v1.2 blocks: arbitrary alleles, explicit ploidy and missingness,
    /// configurable bit depth, phased or unphased.
    V2,
}

/// How the probability payload is compressed.
///
/// Carries `clap::ValueEnum` so `--bgen-compression` is defined beside the
/// semantics it selects rather than duplicated in `args.rs` and mapped back,
/// following the convention `empiroar-core` sets for `BimRefAllele`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Compression {
    /// Stored directly.
    None,
    /// An RFC 1950 zlib stream — 2-byte header and Adler-32 trailer, **not** a
    /// raw deflate stream. Reading it as raw deflate fails immediately, which is
    /// the good case; writing raw deflate produces a file every other tool
    /// rejects.
    ///
    /// The writer's default, because it is what the ecosystem reads most widely.
    /// It is *not* what a reader assumes: the header's flags say which codec a
    /// file uses, and this default never influences that.
    #[default]
    Zlib,
    /// A zstd frame.
    Zstd,
}

/// The file header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BgenHeader {
    /// Absolute byte offset of the first variant block: `4 + offset`.
    pub first_variant_offset: u64,
    /// Length of the header block itself.
    pub header_length: u32,
    /// `M`, the variant count the header claims.
    pub variant_count: u32,
    /// `N`, the sample count every variant block must agree with.
    pub sample_count: u32,
    pub layout: Layout,
    pub compression: Compression,
    /// Whether a sample-identifier block follows the header.
    pub has_sample_identifiers: bool,
}

impl BgenHeader {
    /// Read and validate the header from the start of the stream.
    pub fn parse(reader: &mut dyn Read) -> BgenResult<Self> {
        let mut prefix = [0u8; 20];
        reader
            .read_exact(&mut prefix)
            .map_err(|e| BgenError::Truncated {
                what: "file header".into(),
                source: e.to_string(),
            })?;

        let offset = u32::from_le_bytes(prefix[0..4].try_into().unwrap());
        let header_length = u32::from_le_bytes(prefix[4..8].try_into().unwrap());
        let variant_count = u32::from_le_bytes(prefix[8..12].try_into().unwrap());
        let sample_count = u32::from_le_bytes(prefix[12..16].try_into().unwrap());
        let magic: [u8; 4] = prefix[16..20].try_into().unwrap();

        // Four zero bytes are explicitly permitted for backwards compatibility,
        // so refusing them would reject legal files.
        if magic != BGEN_MAGIC && magic != [0u8; 4] {
            return Err(BgenError::NotBgen { magic });
        }
        if header_length < 20 {
            return Err(BgenError::Malformed(format!(
                "header length {header_length} is below the 20-byte minimum"
            )));
        }
        if u64::from(header_length) > u64::from(offset) {
            return Err(BgenError::Malformed(format!(
                "header length {header_length} exceeds the first-variant offset {offset}"
            )));
        }

        // The header *block* is `LH` bytes starting at file byte 4, and it is
        // laid out as LH(4) + M(4) + N(4) + magic(4) + free(LH-20) + flags(4).
        // So `LH == 20` is the legal minimum with an empty free-data area, and
        // the flags still follow — an off-by-four here refuses every file a
        // conforming writer produces.
        let free_area = header_length as usize - 20;
        if free_area > 0 {
            let mut discard = vec![0u8; free_area];
            reader
                .read_exact(&mut discard)
                .map_err(|e| BgenError::Truncated {
                    what: "header free data area".into(),
                    source: e.to_string(),
                })?;
        }
        let mut flag_bytes = [0u8; 4];
        reader
            .read_exact(&mut flag_bytes)
            .map_err(|e| BgenError::Truncated {
                what: "header flags".into(),
                source: e.to_string(),
            })?;
        let flags = u32::from_le_bytes(flag_bytes);

        let compression = match flags & 0b11 {
            0 => Compression::None,
            1 => Compression::Zlib,
            2 => Compression::Zstd,
            other => return Err(BgenError::UnsupportedCompression(other)),
        };
        let layout = match (flags >> 2) & 0b1111 {
            1 => Layout::V1,
            2 => Layout::V2,
            other => return Err(BgenError::UnsupportedLayout(other)),
        };
        // Bits 6-30 are reserved and "should" be zero, but real writers have set
        // stray bits and the file is otherwise readable. Ignored rather than
        // refused; only bit 31 carries meaning here.
        let has_sample_identifiers = (flags >> 31) & 1 == 1;

        Ok(Self {
            first_variant_offset: u64::from(offset) + 4,
            header_length,
            variant_count,
            sample_count,
            layout,
            compression,
            has_sample_identifiers,
        })
    }
}

/// Read the sample-identifier block that follows the header when bit 31 is set.
///
/// Identifiers are arbitrary bytes per the spec. Invalid UTF-8 is refused rather
/// than replaced, because a mangled sample ID silently mis-joins a cohort and a
/// replacement character is indistinguishable from a real one downstream.
pub fn read_sample_identifiers(reader: &mut dyn Read, expected: u32) -> BgenResult<Vec<String>> {
    let block_length = read_u32(reader, "sample identifier block length")?;
    let count = read_u32(reader, "sample identifier block count")?;
    if count != expected {
        return Err(BgenError::Malformed(format!(
            "the sample-identifier block declares {count} samples but the header declares \
             {expected}"
        )));
    }
    // Sanity bound before allocating: the declared block length caps how many
    // bytes of identifiers can legitimately follow.
    if u64::from(block_length) < 8 {
        return Err(BgenError::Malformed(format!(
            "sample identifier block length {block_length} is below its own 8-byte preamble"
        )));
    }

    let mut ids = Vec::with_capacity(count as usize);
    for index in 0..count {
        let len = read_u16(reader, "sample identifier length")?;
        let mut bytes = vec![0u8; len as usize];
        reader
            .read_exact(&mut bytes)
            .map_err(|e| BgenError::Truncated {
                what: format!("identifier of sample {index}"),
                source: e.to_string(),
            })?;
        let id = String::from_utf8(bytes).map_err(|_| {
            BgenError::Malformed(format!(
                "the identifier of sample {index} is not valid UTF-8"
            ))
        })?;
        ids.push(id);
    }
    Ok(ids)
}

/// One variant's identifying data, before its genotype block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantIdentity {
    /// The BGEN variant ID field. Does not survive ingest — ROAR row identity is
    /// always rewritten as `chrom:pos:REF:ALT`.
    pub variant_id: String,
    /// The rsID field. Also does not survive ingest.
    pub rsid: String,
    /// The chromosome as spelled in the file, before canonicalization.
    pub chromosome: String,
    /// 1-based position.
    pub position: u32,
    /// Allele 0 is REF; alleles 1.. are ALT.
    pub alleles: Vec<String>,
}

impl VariantIdentity {
    /// Read one variant's identifying data.
    ///
    /// `leading_sample_count` says whether this file writes the v1.1 per-variant
    /// sample-count field. It is in the v1.1 spec but not every writer emits it,
    /// so the scanner probes once per shard and then applies the answer
    /// consistently — switching mid-file would desynchronise the scan.
    pub fn parse(
        reader: &mut dyn Read,
        layout: Layout,
        leading_sample_count: bool,
        expected_samples: u32,
    ) -> BgenResult<Self> {
        if leading_sample_count {
            let n = read_u32(reader, "per-variant sample count")?;
            if n != expected_samples {
                return Err(BgenError::Malformed(format!(
                    "a variant block declares {n} samples but the header declares \
                     {expected_samples}"
                )));
            }
        }

        let variant_id = read_short_string(reader, "variant id")?;
        let rsid = read_short_string(reader, "rsid")?;
        let chromosome = read_short_string(reader, "chromosome")?;
        let position = read_u32(reader, "position")?;

        let allele_count = match layout {
            // Layout 1 is biallelic by definition and omits the count field.
            Layout::V1 => 2u16,
            Layout::V2 => read_u16(reader, "allele count")?,
        };
        if allele_count < 2 {
            return Err(BgenError::Malformed(format!(
                "variant '{variant_id}' declares {allele_count} allele(s); at least a REF and \
                 one ALT are required"
            )));
        }

        let mut alleles = Vec::with_capacity(allele_count as usize);
        for index in 0..allele_count {
            let len = read_u32(reader, "allele length")?;
            let mut bytes = vec![0u8; len as usize];
            reader
                .read_exact(&mut bytes)
                .map_err(|e| BgenError::Truncated {
                    what: format!("allele {index} of variant '{variant_id}'"),
                    source: e.to_string(),
                })?;
            alleles.push(String::from_utf8(bytes).map_err(|_| {
                BgenError::Malformed(format!(
                    "allele {index} of variant '{variant_id}' is not valid UTF-8"
                ))
            })?);
        }

        Ok(Self {
            variant_id,
            rsid,
            chromosome,
            position,
            alleles,
        })
    }
}

/// The lengths in front of a genotype block, and how far the block extends.
///
/// The four cases differ in ways that are easy to conflate and impossible to
/// detect afterwards, so they are resolved in one place:
///
/// | Compression | Layout | Leading fields | Payload |
/// |---|---|---|---|
/// | none | 1 | *none* | exactly `6N` bytes |
/// | zlib/zstd | 1 | `u32 C` | `C` bytes, inflating to `6N` |
/// | none | 2 | `u32 C` | `C` bytes, used directly |
/// | zlib/zstd | 2 | `u32 C`, `u32 D` | `C - 4` bytes, inflating to `D` |
///
/// **Layout 1 uncompressed has no length prefix at all.** A scanner written to
/// "read a length, then skip it" desynchronises on the commonest legacy case and
/// then reads probability bytes as lengths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenotypeBlockFraming {
    /// Bytes to read after the framing fields.
    pub compressed_len: usize,
    /// Expected length after decompression; equals `compressed_len` when stored.
    pub uncompressed_len: usize,
}

impl GenotypeBlockFraming {
    /// Read the framing fields for one genotype block.
    pub fn parse(
        reader: &mut dyn Read,
        layout: Layout,
        compression: Compression,
        sample_count: u32,
    ) -> BgenResult<Self> {
        // 3 probabilities x 2 bytes per sample, all samples stored as diploid.
        let layout1_len = (sample_count as usize).checked_mul(6).ok_or_else(|| {
            BgenError::Malformed("sample count overflows a layout-1 block".into())
        })?;

        match (layout, compression) {
            (Layout::V1, Compression::None) => Ok(Self {
                compressed_len: layout1_len,
                uncompressed_len: layout1_len,
            }),
            (Layout::V1, _) => {
                let c = read_u32(reader, "compressed block length")? as usize;
                Ok(Self {
                    compressed_len: c,
                    uncompressed_len: layout1_len,
                })
            }
            (Layout::V2, Compression::None) => {
                let c = read_u32(reader, "block length")? as usize;
                Ok(Self {
                    compressed_len: c,
                    uncompressed_len: c,
                })
            }
            (Layout::V2, _) => {
                let c = read_u32(reader, "compressed block length")? as usize;
                let d = read_u32(reader, "uncompressed block length")? as usize;
                // `C` counts the 4-byte `D` field it precedes, so the payload is
                // `C - 4`. Getting this wrong puts every block boundary off by
                // four.
                let payload = c.checked_sub(4).ok_or_else(|| {
                    BgenError::Malformed(format!(
                        "compressed block length {c} is shorter than the 4-byte uncompressed \
                         length field it contains"
                    ))
                })?;
                Ok(Self {
                    compressed_len: payload,
                    uncompressed_len: d,
                })
            }
        }
    }

    /// Bytes occupied by the framing fields themselves.
    pub fn field_bytes(layout: Layout, compression: Compression) -> u64 {
        match (layout, compression) {
            (Layout::V1, Compression::None) => 0,
            (Layout::V2, Compression::None) | (Layout::V1, _) => 4,
            (Layout::V2, _) => 8,
        }
    }
}

fn read_u16(reader: &mut dyn Read, what: &str) -> BgenResult<u16> {
    let mut bytes = [0u8; 2];
    reader
        .read_exact(&mut bytes)
        .map_err(|e| BgenError::Truncated {
            what: what.to_string(),
            source: e.to_string(),
        })?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32(reader: &mut dyn Read, what: &str) -> BgenResult<u32> {
    let mut bytes = [0u8; 4];
    reader
        .read_exact(&mut bytes)
        .map_err(|e| BgenError::Truncated {
            what: what.to_string(),
            source: e.to_string(),
        })?;
    Ok(u32::from_le_bytes(bytes))
}

/// A `u16`-length-prefixed string.
fn read_short_string(reader: &mut dyn Read, what: &str) -> BgenResult<String> {
    let len = read_u16(reader, what)?;
    let mut bytes = vec![0u8; len as usize];
    reader
        .read_exact(&mut bytes)
        .map_err(|e| BgenError::Truncated {
            what: what.to_string(),
            source: e.to_string(),
        })?;
    String::from_utf8(bytes).map_err(|_| BgenError::Malformed(format!("{what} is not valid UTF-8")))
}

/// Decompress one genotype payload into `out`, which is reused across variants.
///
/// The declared uncompressed length is checked against what actually came out: a
/// short inflate would otherwise be read as a block of missing calls rather than
/// as the corruption it is.
pub fn decompress_into(
    compression: Compression,
    payload: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
) -> BgenResult<()> {
    out.clear();
    match compression {
        Compression::None => out.extend_from_slice(payload),
        Compression::Zlib => {
            out.reserve(expected_len);
            flate2::read::ZlibDecoder::new(payload)
                .read_to_end(out)
                .map_err(|e| BgenError::Decompress {
                    codec: "zlib",
                    source: e.to_string(),
                })?;
        }
        Compression::Zstd => {
            out.reserve(expected_len);
            zstd::stream::read::Decoder::new(payload)
                .and_then(|mut d| d.read_to_end(out))
                .map_err(|e| BgenError::Decompress {
                    codec: "zstd",
                    source: e.to_string(),
                })?;
        }
    }
    if out.len() != expected_len {
        return Err(BgenError::Malformed(format!(
            "a genotype block declared {expected_len} uncompressed byte(s) but yielded {}",
            out.len()
        )));
    }
    Ok(())
}

/// Read exactly `len` bytes into `out`, reusing its allocation.
pub fn read_exact_into(reader: &mut dyn Read, len: usize, out: &mut Vec<u8>) -> io::Result<()> {
    out.clear();
    out.resize(len, 0);
    reader.read_exact(out)
}
