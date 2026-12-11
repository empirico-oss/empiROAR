//! The ROAR → BGEN encoder and container writer.
//!
//! # What a ROAR-derived BGEN is
//!
//! ROAR stores hard calls. BGEN stores probability distributions. So every
//! variant written here carries a probability of 1.0 on the called genotype and
//! 0.0 elsewhere — **hard calls in dosage clothing**. Round-tripping an imputed
//! BGEN through ROAR and back does not recover the original posteriors; they
//! were discarded at ingest and nothing can reconstruct them. A missing call is
//! written with the missingness bit set and zero probabilities, which is what
//! the specification asks for.
//!
//! # The header has to be patched
//!
//! A BGEN header carries `M`, the variant count, at byte 8. A writer streaming
//! variants does not know it until the last one is written, so it seeks back and
//! patches the field on finish. That is why the sink is
//! [`empiroar_storage::output_spool::OutputSpool`] rather than a plain writer:
//! an object store cannot be seeked, so a remote destination is staged locally
//! and uploaded once complete.

use std::io::{self, Seek, SeekFrom, Write};
use std::sync::Arc;

use croaring::Bitmap;
use empiroar_storage::output_spool::OutputSpool;
use empiroar_storage::StorageBackend;

use crate::spec::{Compression, BGEN_MAGIC};

/// Byte offset of the variant-count field, patched on finish.
const VARIANT_COUNT_OFFSET: u64 = 8;

/// Default probability precision. Eight bits is what UK Biobank ships and what
/// `plink2 --export bgen-1.2` writes unless told otherwise; for hard calls it is
/// exact, because 0 and 255 represent 0.0 and 1.0 with no rounding at all.
pub const DEFAULT_BITS: u8 = 8;

/// How the exporter writes a BGEN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BgenWriteOptions {
    /// Payload compression. zlib by default, matching what the ecosystem reads
    /// most widely; zstd is smaller and faster where readers support it.
    pub compression: Compression,
    /// Bits per stored probability, `1..=32`.
    pub bits: u8,
}

impl Default for BgenWriteOptions {
    fn default() -> Self {
        Self {
            compression: Compression::Zlib,
            bits: DEFAULT_BITS,
        }
    }
}

impl BgenWriteOptions {
    fn validate(&self) -> io::Result<()> {
        if self.bits == 0 || self.bits > 32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "--bgen-bits must be between 1 and 32, got {}; the specification stores each \
                     probability in that many bits",
                    self.bits
                ),
            ));
        }
        Ok(())
    }
}

/// Writes a layout-2 BGEN with embedded sample identifiers.
pub struct BgenWriter {
    sink: OutputSpool,
    options: BgenWriteOptions,
    sample_count: u32,
    variants_written: u32,
    /// Reused across variants so a whole-genome export allocates nothing per row.
    payload: Vec<u8>,
    compressed: Vec<u8>,
}

impl BgenWriter {
    /// Create the container and write its header and sample block.
    ///
    /// Sample identifiers are always embedded: a BGEN that carries them needs no
    /// sibling file, and inventing a second output path from the caller's single
    /// `--output` would break a `--output s3://…` pipeline.
    pub fn create(
        uri: &str,
        sample_ids: &[String],
        options: BgenWriteOptions,
        storage: Arc<dyn StorageBackend>,
    ) -> io::Result<Self> {
        options.validate()?;
        let sample_count = u32::try_from(sample_ids.len()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "a BGEN cannot hold more than u32::MAX samples",
            )
        })?;

        let mut sink = OutputSpool::create(uri, storage)?;

        // Sample-identifier block: 4 (LSI) + 4 (N) + per sample 2 + len.
        let sample_block_len: usize = 8 + sample_ids.iter().map(|id| 2 + id.len()).sum::<usize>();
        let header_len: u32 = 20;
        let offset = header_len as usize + sample_block_len;

        sink.write_all(&(offset as u32).to_le_bytes())?;
        sink.write_all(&header_len.to_le_bytes())?;
        // Patched by `finish`; a reader that saw this value would believe the
        // file is empty, which is the safe way to be wrong about an unfinished
        // write.
        sink.write_all(&0u32.to_le_bytes())?;
        sink.write_all(&sample_count.to_le_bytes())?;
        sink.write_all(&BGEN_MAGIC)?;

        let compression_bits = match options.compression {
            Compression::None => 0u32,
            Compression::Zlib => 1,
            Compression::Zstd => 2,
        };
        // Layout 2 in bits 2-5, SampleIdentifiers in bit 31.
        let flags = compression_bits | (2u32 << 2) | (1u32 << 31);
        sink.write_all(&flags.to_le_bytes())?;

        sink.write_all(&(sample_block_len as u32).to_le_bytes())?;
        sink.write_all(&sample_count.to_le_bytes())?;
        for id in sample_ids {
            let len = u16::try_from(id.len()).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("sample identifier '{id}' is longer than 65535 bytes"),
                )
            })?;
            sink.write_all(&len.to_le_bytes())?;
            sink.write_all(id.as_bytes())?;
        }

        Ok(Self {
            sink,
            options,
            sample_count,
            variants_written: 0,
            payload: Vec::new(),
            compressed: Vec::new(),
        })
    }

    /// Append one biallelic variant from ROAR hard calls.
    ///
    /// The three bitmaps must already be in parquet-ALT orientation; the caller
    /// obtains that from `ExportCalls`, whose constructors run the decode.
    ///
    /// The parameters stay flat rather than being folded into a struct: every
    /// one is a distinct BGEN field with a distinct type, and a record type here
    /// would be constructed at exactly one call site and destructured at exactly
    /// one other.
    #[allow(clippy::too_many_arguments)]
    pub fn write_variant(
        &mut self,
        chrom: &str,
        position: u32,
        variant_id: &str,
        ref_allele: &str,
        alt_allele: &str,
        hets: &Bitmap,
        alt_homs: &Bitmap,
        missings: &Bitmap,
    ) -> io::Result<()> {
        write_short(&mut self.sink, variant_id)?;
        // The rsID slot repeats the canonical id: a zero-length rsID is legal but
        // some readers surface it as an empty column, and the canonical id is the
        // most useful thing we still know about the row.
        write_short(&mut self.sink, variant_id)?;
        write_short(&mut self.sink, chrom)?;
        self.sink.write_all(&position.to_le_bytes())?;
        self.sink.write_all(&2u16.to_le_bytes())?;
        write_long(&mut self.sink, ref_allele)?;
        write_long(&mut self.sink, alt_allele)?;

        self.encode_probabilities(hets, alt_homs, missings);

        match self.options.compression {
            Compression::None => {
                self.sink
                    .write_all(&(self.payload.len() as u32).to_le_bytes())?;
                self.sink.write_all(&self.payload)?;
            }
            codec => {
                self.compressed.clear();
                match codec {
                    Compression::Zlib => {
                        let mut encoder = flate2::write::ZlibEncoder::new(
                            &mut self.compressed,
                            flate2::Compression::default(),
                        );
                        encoder.write_all(&self.payload)?;
                        encoder.finish()?;
                    }
                    Compression::Zstd => {
                        self.compressed = zstd::stream::encode_all(self.payload.as_slice(), 3)?;
                    }
                    Compression::None => unreachable!("handled above"),
                }
                // `C` counts the 4-byte `D` field that follows it, so it is the
                // payload length plus four. Off-by-four here puts every block
                // boundary wrong for every reader.
                let c = self.compressed.len() as u32 + 4;
                self.sink.write_all(&c.to_le_bytes())?;
                self.sink
                    .write_all(&(self.payload.len() as u32).to_le_bytes())?;
                self.sink.write_all(&self.compressed)?;
            }
        }

        self.variants_written = self
            .variants_written
            .checked_add(1)
            .ok_or_else(|| io::Error::other("a BGEN cannot hold more than u32::MAX variants"))?;
        Ok(())
    }

    /// Build the layout-2 probability block for one biallelic diploid variant.
    ///
    /// Every sample is written as diploid, which is what ROAR's three-bitmap
    /// model means: it has no slot recording that a call came from a haploid
    /// source, so inventing one on export would be a guess.
    fn encode_probabilities(&mut self, hets: &Bitmap, alt_homs: &Bitmap, missings: &Bitmap) {
        let n = self.sample_count as usize;
        let bits = self.options.bits;
        let max = if bits == 32 {
            u32::MAX as u64
        } else {
            (1u64 << bits) - 1
        };

        self.payload.clear();
        self.payload
            .extend_from_slice(&self.sample_count.to_le_bytes());
        self.payload.extend_from_slice(&2u16.to_le_bytes());
        self.payload.push(2); // min ploidy
        self.payload.push(2); // max ploidy

        let ploidy_start = self.payload.len();
        self.payload.resize(ploidy_start + n, 2u8);
        for sample in missings.iter() {
            if (sample as usize) < n {
                self.payload[ploidy_start + sample as usize] = 2 | 0b1000_0000;
            }
        }
        self.payload.push(0); // unphased
        self.payload.push(bits);

        // Two stored probabilities per sample for diploid biallelic unphased;
        // the third is inferred by the reader as one minus their sum.
        let mut writer = BitWriter::new(&mut self.payload);
        let het_set = hets;
        let hom_set = alt_homs;
        for sample in 0..n as u32 {
            let (p_hom_ref, p_het) = if missings.contains(sample) {
                // The specification asks for zeroes; the missingness bit above is
                // what carries the meaning.
                (0, 0)
            } else if hom_set.contains(sample) {
                (0, 0)
            } else if het_set.contains(sample) {
                (0, max)
            } else {
                (max, 0)
            };
            writer.write(p_hom_ref, bits);
            writer.write(p_het, bits);
        }
        writer.finish();
    }

    /// Patch the variant count and close the container.
    ///
    /// Returns where the output landed, which differs from the requested URI for
    /// nothing today but is what a caller should report.
    pub fn finish(mut self) -> io::Result<(String, u32)> {
        let written = self.variants_written;
        self.sink.seek(SeekFrom::Start(VARIANT_COUNT_OFFSET))?;
        self.sink.write_all(&written.to_le_bytes())?;
        let path = self.sink.finish()?;
        Ok((path, written))
    }
}

/// Packs values least-significant-bit first, contiguously, with no per-value
/// alignment — the layout [`crate::semantics::BitReader`] reads back.
struct BitWriter<'a> {
    out: &'a mut Vec<u8>,
    accumulator: u64,
    bits_held: u32,
}

impl<'a> BitWriter<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            accumulator: 0,
            bits_held: 0,
        }
    }

    fn write(&mut self, value: u64, bits: u8) {
        self.accumulator |= value << self.bits_held;
        self.bits_held += u32::from(bits);
        while self.bits_held >= 8 {
            self.out.push((self.accumulator & 0xFF) as u8);
            self.accumulator >>= 8;
            self.bits_held -= 8;
        }
    }

    /// Flush the partial trailing byte. Padding bits are zero, which the reader
    /// ignores.
    fn finish(self) {
        if self.bits_held > 0 {
            self.out.push((self.accumulator & 0xFF) as u8);
        }
    }
}

fn write_short(sink: &mut OutputSpool, value: &str) -> io::Result<()> {
    let len = u16::try_from(value.len()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("'{value}' is longer than the 65535 bytes this field allows"),
        )
    })?;
    sink.write_all(&len.to_le_bytes())?;
    sink.write_all(value.as_bytes())
}

fn write_long(sink: &mut OutputSpool, value: &str) -> io::Result<()> {
    sink.write_all(&(value.len() as u32).to_le_bytes())?;
    sink.write_all(value.as_bytes())
}
