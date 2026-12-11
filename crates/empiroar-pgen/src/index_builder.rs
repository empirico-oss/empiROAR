//! The variable-width record index, from the writer's side.
//!
//! The mirror of the `RecordIndex::Variable` half of [`crate::header`]: that
//! reads a block offset table plus a packed type array and a length array per
//! variant block, and this writes them.
//!
//! # Why the index is spooled rather than kept
//!
//! A mode `0x10` header stores the type and length of *every* record, and it
//! sits at the front of the file. Neither the values nor the header's own size
//! are known until the last variant is written, and holding them costs five
//! bytes a variant -- for the specification's own 40-million-variant example
//! that is a 200 MB resident buffer, which is not a coincidence: it is exactly
//! the header being built.
//!
//! So each block's arrays are written to a spool file as the block fills, and
//! streamed back when the header is finally assembled. Only one block's worth
//! of entries is ever resident, plus one `u64` per block for the offset table.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::error::{PgenError, PgenResult};
use crate::spec::{variable_header_len, IndexWidths, PGEN_MAGIC, VARIANTS_PER_BLOCK};

/// Storage mode `0x10`: variable-width records, index in this file.
const STORAGE_MODE: u8 = 0x10;

/// Accumulates one `(record type, length)` pair per variant and writes the
/// header they imply.
#[derive(Debug)]
pub(crate) struct RecordIndexBuilder {
    widths: IndexWidths,
    /// The block being filled, one entry per variant rather than packed:
    /// packing happens once when the block is flushed.
    types: Vec<u8>,
    lengths: Vec<u32>,
    /// Record bytes in each block, which is what turns into the offset table.
    block_bytes: Vec<u64>,
    spool: BufWriter<File>,
    spool_path: PathBuf,
    variant_count: u32,
}

impl RecordIndexBuilder {
    pub(crate) fn create(widths: IndexWidths, spool_path: &Path) -> PgenResult<Self> {
        Ok(Self {
            widths,
            types: Vec::with_capacity(VARIANTS_PER_BLOCK.min(4096)),
            lengths: Vec::with_capacity(VARIANTS_PER_BLOCK.min(4096)),
            block_bytes: Vec::new(),
            spool: BufWriter::new(create_file(spool_path)?),
            spool_path: spool_path.to_path_buf(),
            variant_count: 0,
        })
    }

    /// Whether the next record would be the first of a variant block.
    ///
    /// The caller needs this before encoding, not after: the specification
    /// forbids the first record of a block from being LD-compressed, and
    /// [`crate::header::PgenHeader::ld_base_of`] scans backwards only as far as
    /// the block start, so a block opening with an LD record is a file whose
    /// base cannot be resolved at all.
    pub(crate) fn starts_new_block(&self) -> bool {
        self.variant_count as usize % VARIANTS_PER_BLOCK == 0
    }

    pub(crate) fn variant_count(&self) -> u32 {
        self.variant_count
    }

    /// Record one variant's type and length.
    ///
    /// Every refusal is decided before anything is mutated, so a rejected
    /// record leaves the builder exactly as it was. Ordering matters more here
    /// than it looks: opening a block first would leave `starts_new_block()`
    /// still true with `types` empty, and the next `push` would open a second
    /// block for the same variant -- an offset table one entry longer than
    /// `variable_header_len` accounts for, which puts every record in the file
    /// eight bytes from where the header says it is.
    ///
    /// The one mutation that can still fail partway is the spool write, which
    /// the owning [`crate::write::PgenWriter`] treats as fatal rather than
    /// recoverable.
    pub(crate) fn push(&mut self, record_type: u8, length: usize) -> PgenResult<()> {
        let length = u32::try_from(length).map_err(|_| {
            PgenError::malformed(format!(
                "a variant record of {length} bytes does not fit a u32"
            ))
        })?;
        // The header reserves a fixed width for every length, chosen at create
        // time from the raw record size. The encoder never returns anything
        // larger than a raw record, so this cannot trip; it is checked because
        // the failure mode if it ever did would be a header whose lengths are
        // silently truncated, which decodes as garbage rather than an error.
        let ceiling = match self.widths.length_bytes {
            1 => 0xFF,
            2 => 0xFFFF,
            3 => 0x00FF_FFFF,
            _ => u32::MAX,
        };
        if length > ceiling {
            return Err(PgenError::malformed(format!(
                "a {length} byte record does not fit the {} byte length field this header \
                 reserved",
                self.widths.length_bytes
            )));
        }
        let next_count = self.variant_count.checked_add(1).ok_or_else(|| {
            PgenError::malformed("a PGEN cannot hold more than u32::MAX variants".to_string())
        })?;

        if self.starts_new_block() {
            if !self.types.is_empty() {
                self.flush_block()?;
            }
            self.block_bytes.push(0);
        }

        self.types.push(record_type);
        self.lengths.push(length);
        *self.block_bytes.last_mut().expect("a block was opened") += u64::from(length);
        self.variant_count = next_count;
        Ok(())
    }

    /// Write the whole header: prefix, block offset table, and every block's
    /// type and length arrays.
    ///
    /// Takes `&mut self` rather than `self` so the spool can be removed by
    /// [`Drop`] on every path, including the error ones. Moving a field out
    /// here would make the type undroppable and put the cleanup back on the
    /// success path only.
    pub(crate) fn write_header(
        &mut self,
        out: &mut impl Write,
        sample_count: u32,
        provisional_ref: u8,
    ) -> PgenResult<()> {
        if !self.types.is_empty() {
            self.flush_block()?;
        }
        self.spool
            .flush()
            .map_err(|e| PgenError::truncated("the record index spool", e))?;

        let header_len = variable_header_len(self.widths, self.variant_count as usize) as u64;

        let mut prefix = Vec::with_capacity(12);
        prefix.extend_from_slice(&PGEN_MAGIC);
        prefix.push(STORAGE_MODE);
        prefix.extend_from_slice(&self.variant_count.to_le_bytes());
        prefix.extend_from_slice(&sample_count.to_le_bytes());
        // Bits 0-2 are the index widths; bit 3 must be zero. Bits 4-5 are
        // zeroed because every row here is biallelic, and bits 6-7 carry
        // whether the reference alleles are to be trusted.
        let encoding =
            (if self.widths.type_bits == 8 { 0b100 } else { 0 }) | (self.widths.length_bytes - 1);
        prefix.push(encoding | (provisional_ref << 6));
        out.write_all(&prefix)
            .map_err(|e| PgenError::truncated("the .pgen header prefix", e))?;

        // Each block's first record, as an absolute file offset. Summed here
        // rather than stored per variant: eight bytes each would be 320 MB for
        // the specification's 40-million-variant example against five for the
        // types and lengths.
        let mut offset = header_len;
        for bytes in &self.block_bytes {
            out.write_all(&offset.to_le_bytes())
                .map_err(|e| PgenError::truncated("the variant block offset table", e))?;
            offset += bytes;
        }

        // Reopened rather than recovered from the `BufWriter`, which would be a
        // move out of `self` and so incompatible with the `Drop` that cleans
        // the spool up.
        let mut spool = File::open(&self.spool_path)
            .map_err(|e| PgenError::truncated("the record index spool", e))?;
        let copied = std::io::copy(&mut spool, out)
            .map_err(|e| PgenError::truncated("the record type and length arrays", e))?;

        let assembled = prefix.len() as u64 + self.block_bytes.len() as u64 * 8 + copied;
        if assembled != header_len {
            // Not a debug assertion: every record offset in the file is
            // computed from `header_len`, so a header of a different size
            // silently shifts the whole body and the file decodes into other
            // variants' genotypes.
            return Err(PgenError::malformed(format!(
                "the assembled header is {assembled} bytes but the block offsets were computed \
                 for {header_len}; every record offset in the file would be wrong"
            )));
        }
        Ok(())
    }

    /// Pack the block in hand and append it to the spool.
    fn flush_block(&mut self) -> PgenResult<()> {
        let count = self.types.len();
        let mut packed = vec![0u8; self.widths.type_array_bytes(count)];
        match self.widths.type_bits {
            4 => {
                for (index, record_type) in self.types.iter().enumerate() {
                    packed[index / 2] |= (record_type & 0x0f) << ((index % 2) * 4);
                }
            }
            _ => packed.copy_from_slice(&self.types),
        }
        self.spool
            .write_all(&packed)
            .map_err(|e| PgenError::truncated("a block's record type array", e))?;

        let stride = self.widths.length_bytes as usize;
        let mut lengths = vec![0u8; self.lengths.len() * stride];
        for (index, length) in self.lengths.iter().enumerate() {
            lengths[index * stride..(index + 1) * stride]
                .copy_from_slice(&length.to_le_bytes()[..stride]);
        }
        self.spool
            .write_all(&lengths)
            .map_err(|e| PgenError::truncated("a block's record length array", e))?;

        self.types.clear();
        self.lengths.clear();
        Ok(())
    }
}

impl Drop for RecordIndexBuilder {
    /// Remove the spool however the write ended.
    ///
    /// Best-effort, and on every path rather than only the successful one: a
    /// local export stages beside the target, so a spool left behind after an
    /// error appears in the user's own output directory next to the fileset
    /// they asked for.
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.spool_path);
    }
}

/// The index widths a cohort of this size needs.
///
/// Four-bit record types, because every encoding this writer emits is below 16.
/// The length field is sized from the raw record, which the encoder guarantees
/// is the largest record it will ever produce.
pub(crate) fn widths_for(sample_count: u32) -> IndexWidths {
    let raw = crate::spec::packed_2bit_bytes(sample_count as usize);
    let length_bytes = match raw {
        0..=0xFF => 1,
        0x100..=0xFFFF => 2,
        0x1_0000..=0x00FF_FFFF => 3,
        _ => 4,
    };
    IndexWidths {
        type_bits: 4,
        length_bytes,
    }
}

fn create_file(path: &Path) -> PgenResult<File> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| PgenError::truncated(format!("{}", parent.display()), e))?;
        }
    }
    File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .map_err(|e| PgenError::truncated(format!("{}", path.display()), e))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A refused record must leave the builder as it found it.
    ///
    /// What this pins is not the refusal but what follows it: the block
    /// was opened before the length was validated, so a refusal left
    /// `starts_new_block()` true with nothing in hand and the next record
    /// opened a second block for itself. The offset table then holds one entry
    /// more than [`variable_header_len`] accounts for, and every record in the
    /// file sits eight bytes from where the header says it does -- which
    /// decodes into the neighbouring variants' genotypes rather than failing.
    #[test]
    fn a_refused_record_leaves_no_block_open_behind_it() {
        let dir = tempfile::TempDir::new().unwrap();
        let widths = widths_for(4);
        let mut index = RecordIndexBuilder::create(widths, &dir.path().join("index")).unwrap();

        // Four samples pack into one byte, so the header reserved a single byte
        // per record length and 256 is one past what it can express.
        index
            .push(0, 0x100)
            .expect_err("a record too long for the reserved length field must be refused");
        assert_eq!(index.variant_count(), 0);
        assert!(index.starts_new_block(), "no block may have been opened");

        index.push(0, 2).unwrap();
        let mut header = Vec::new();
        index.write_header(&mut header, 4, 1).unwrap();
        assert_eq!(
            header.len(),
            variable_header_len(widths, 1),
            "one variant is one block, so the offset table holds exactly one entry"
        );
    }
}
