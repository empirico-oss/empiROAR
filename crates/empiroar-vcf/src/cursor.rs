//! Positioned record reading over a shard, in the three encodings a shard can
//! arrive in: plain VCF text, bgzip-compressed VCF, and BCF.
//!
//! # Why this exists
//!
//! Two callers need the same two capabilities and nothing else: read the next
//! record, and note where a record starts so it can be returned to later.
//! [`crate::index`] uses them on one sequential pass to build a row-anchor
//! table; [`crate::source`] uses them to serve the writer's random-access
//! requests. Putting them here keeps both callers ignorant of whether the bytes
//! are compressed, and keeps the encoding branch in one place instead of two.
//!
//! # The one anchor space
//!
//! A position is a single `u64` for all three encodings, so the persisted
//! sidecar carries no noodles types and no per-encoding variant:
//!
//! - For bgzip and BCF it is a `bgzf::VirtualPosition` — the compressed block
//!   offset in the high 48 bits, the offset within the decompressed block in the
//!   low 16.
//! - For plain text it is the plain byte offset, which is exactly the same
//!   number a `VirtualPosition` would carry for a single-block file, so the two
//!   spellings never need to be told apart at the sidecar layer.
//!
//! A position always names the **start of a record line**, never the middle of
//! one, so seeking to it and reading yields that whole record.

use std::io::{self, BufRead, Read, Seek, SeekFrom};
use std::sync::Arc;

use noodles::bgzf;
use noodles::vcf::variant::RecordBuf;
use noodles::vcf::Header;

use empiroar_storage::shard_reader::{ReadSeek, ShardHandle};

/// Buffer size for the plain-text reader.
///
/// Small on purpose: underneath it is either a local `File` or a
/// [`empiroar_storage::shard_reader::RangeReader`] that already caches a multi-megabyte block, so
/// a large buffer here would only duplicate that cache.
const TEXT_BUFFER_BYTES: usize = 64 * 1024;

/// How a shard's bytes are encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShardFormat {
    /// Uncompressed VCF text.
    Vcf,
    /// bgzip-compressed VCF text.
    VcfBgzf,
    /// BCF, which is always bgzip-framed.
    Bcf,
}

impl ShardFormat {
    /// Whether positions in this encoding are bgzf virtual positions.
    fn is_bgzf(&self) -> bool {
        matches!(self, Self::VcfBgzf | Self::Bcf)
    }
}

/// Detect a shard's encoding from its bytes, not its file name.
///
/// Extensions lie — `.vcf.gz` files that are plain gzip rather than bgzip are
/// common, and a bgzipped file named `.vcf` is not rare either. Detection reads
/// at most one bgzf block.
///
/// A plain-gzip stream is **refused**, not read. bgzip's `BC` extra subfield is
/// what makes a gzip stream randomly addressable, and every anchor in this crate
/// is a bgzf virtual position, so a plain-gzip file has nothing this crate can
/// seek to. Refusing it here names the fix; letting it through produces a
/// mid-decode failure at whatever offset the first ordinal seek landed on.
pub fn detect_format(shard: &ShardHandle) -> io::Result<ShardFormat> {
    let mut reader = shard.open()?;
    let mut header = [0u8; GZIP_HEADER_BYTES];
    let read = read_up_to(&mut reader, &mut header)?;
    if read < 2 || header[..2] != [0x1f, 0x8b] {
        return Ok(ShardFormat::Vcf);
    }

    if !has_bgzf_extra(&header[..read], &mut reader)? {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{}: gzip-compressed but not bgzip-compressed. Random access needs bgzip's \
                 block framing, which plain gzip does not have, so this file cannot be indexed \
                 by variant ordinal. Re-compress it: `bcftools view -Oz -o out.vcf.gz \
                 in.vcf.gz`, or `gunzip -c in.vcf.gz | bgzip > out.vcf.gz`",
                shard.uri()
            ),
        ));
    }

    // bgzip framing confirmed. BCF puts its own magic in the first decompressed
    // bytes; a bgzipped VCF starts with the `##fileformat` header line.
    let mut bgzf_reader = bgzf::io::Reader::new(shard.open()?);
    let mut magic = [0u8; 3];
    let read = read_up_to(&mut bgzf_reader, &mut magic)?;
    if read == 3 && &magic == b"BCF" {
        Ok(ShardFormat::Bcf)
    } else {
        Ok(ShardFormat::VcfBgzf)
    }
}

/// Fixed part of a gzip member header: magic, method, flags, mtime, XFL, OS, and
/// the two `XLEN` bytes that follow when `FEXTRA` is set.
const GZIP_HEADER_BYTES: usize = 12;

/// `FEXTRA`: the gzip flag bit saying an extra field follows the fixed header.
const GZIP_FLAG_FEXTRA: u8 = 0x04;

/// Whether the first gzip member carries bgzip's `BC` extra subfield.
///
/// RFC 1952 §2.3.1.1: the extra field is a run of `SI1 SI2 LEN<2> data<LEN>`
/// subfields filling `XLEN` bytes. bgzip's is `SI1 = 'B'`, `SI2 = 'C'`, holding
/// the compressed block size, and it is what a bgzf reader needs to walk block to
/// block. `head` is however much of the fixed header was already read; `rest`
/// continues from there.
fn has_bgzf_extra<R: Read>(head: &[u8], rest: &mut R) -> io::Result<bool> {
    if head.len() < GZIP_HEADER_BYTES || head[3] & GZIP_FLAG_FEXTRA == 0 {
        return Ok(false);
    }
    let xlen = u16::from_le_bytes([head[10], head[11]]) as usize;
    let mut extra = vec![0u8; xlen];
    if read_up_to(rest, &mut extra)? < xlen {
        return Ok(false);
    }

    let mut offset = 0usize;
    // Every subfield is 4 bytes of preamble plus its payload, so a run that would
    // read past `xlen` is a malformed header rather than a bgzf one.
    while offset + 4 <= xlen {
        let len = u16::from_le_bytes([extra[offset + 2], extra[offset + 3]]) as usize;
        if extra[offset] == b'B' && extra[offset + 1] == b'C' {
            return Ok(true);
        }
        offset += 4 + len;
    }
    Ok(false)
}

/// Fill as much of `buf` as the stream has, returning how many bytes that was.
///
/// `Read::read` may return a short read for reasons other than end of stream —
/// notably a [`empiroar_storage::shard_reader::RangeReader`] serving the tail of a cached block —
/// so a single `read` call is not enough to conclude the file is short.
fn read_up_to<R: Read>(reader: &mut R, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// A `BufRead` over a seekable stream that tracks the exact byte offset of the
/// next unconsumed byte.
///
/// `BufReader` cannot serve here: it reads ahead, so its inner stream position
/// runs past what the parser has consumed and there is no way to ask it for the
/// logical offset. Exact offsets are the whole point — an anchor that is off by
/// one byte lands mid-record.
struct TrackedBufReader {
    inner: Box<dyn ReadSeek>,
    buffer: Vec<u8>,
    /// Bytes of `buffer` already handed out.
    consumed: usize,
    /// Bytes of `buffer` that hold data.
    filled: usize,
    /// Offset in the stream of `buffer[consumed]`.
    position: u64,
}

impl TrackedBufReader {
    fn new(inner: Box<dyn ReadSeek>) -> Self {
        Self {
            inner,
            buffer: vec![0; TEXT_BUFFER_BYTES],
            consumed: 0,
            filled: 0,
            position: 0,
        }
    }

    /// Offset of the next byte the parser will see.
    fn position(&self) -> u64 {
        self.position
    }

    fn seek_to(&mut self, position: u64) -> io::Result<()> {
        self.inner.seek(SeekFrom::Start(position))?;
        self.consumed = 0;
        self.filled = 0;
        self.position = position;
        Ok(())
    }
}

impl Read for TrackedBufReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let available = self.fill_buf()?;
        let take = available.len().min(out.len());
        out[..take].copy_from_slice(&available[..take]);
        self.consume(take);
        Ok(take)
    }
}

impl BufRead for TrackedBufReader {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.consumed == self.filled {
            self.consumed = 0;
            self.filled = self.inner.read(&mut self.buffer)?;
        }
        Ok(&self.buffer[self.consumed..self.filled])
    }

    fn consume(&mut self, amount: usize) {
        let amount = amount.min(self.filled - self.consumed);
        self.consumed += amount;
        self.position += amount as u64;
    }
}

/// Fixed columns every VCF record line carries: `CHROM` through `INFO`.
const FIXED_COLUMNS: usize = 8;

/// A `BufRead` decorator that counts tab bytes as they are consumed.
///
/// # Why a decorator rather than a check after parsing
///
/// noodles normalises a text record's sample columns to the header's sample
/// count — `parse_samples` resizes its value vector to `sample_names().len()` and
/// then consumes exactly that many tab-separated fields, with no check that the
/// line ended there. So a record with *extra* sample columns parses cleanly and
/// the surplus is discarded, and nothing downstream of the parser can tell: the
/// parsed sample count always equals the header's. The realistic cause is a
/// `#CHROM` line that lost a sample name, and then every column from that point
/// on is attributed to the wrong person for every variant in the shard while the
/// last sample's genotypes vanish. htslib rejects this input; so must we.
///
/// The only evidence left is the raw line, and the cheapest sufficient summary of
/// it is its tab count. `read_record_buf` pulls the line through
/// `BufRead::read_line`, which goes through `fill_buf`/`consume`, so counting in
/// `consume` sees exactly the bytes of the record and nothing else.
///
/// The BCF path needs none of this: there the sample count comes from the record
/// itself, so the parsed-count check in
/// [`crate::semantics::VcfGenotypeDecoder::decode`] is live and sufficient.
struct TabCounter<R> {
    inner: R,
    tabs: usize,
}

impl<R> TabCounter<R> {
    fn new(inner: R) -> Self {
        Self { inner, tabs: 0 }
    }

    fn get_ref(&self) -> &R {
        &self.inner
    }

    fn get_mut(&mut self) -> &mut R {
        &mut self.inner
    }

    /// Tabs counted since the last [`Self::reset_tabs`].
    fn tabs(&self) -> usize {
        self.tabs
    }

    fn reset_tabs(&mut self) {
        self.tabs = 0;
    }
}

/// Count tab bytes in `bytes`.
///
/// A plain filter-count: it autovectorises, and it runs over record lines the
/// parser is about to walk character by character anyway, so it is not the term
/// that decides ingest throughput.
fn count_tabs(bytes: &[u8]) -> usize {
    bytes.iter().filter(|b| **b == b'\t').count()
}

impl<R: Read> Read for TabCounter<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        // Delegates rather than going through `fill_buf`/`consume`, so a byte is
        // counted on exactly one of the two paths whichever the caller uses.
        let read = self.inner.read(out)?;
        self.tabs += count_tabs(&out[..read]);
        Ok(read)
    }
}

impl<R: BufRead> BufRead for TabCounter<R> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        self.inner.fill_buf()
    }

    fn consume(&mut self, amount: usize) {
        // The bytes must be counted before they are consumed, since `consume`
        // is what makes them unreachable.
        let counted = match self.inner.fill_buf() {
            Ok(available) => count_tabs(&available[..amount.min(available.len())]),
            // A failure here will resurface on the caller's next read; dropping
            // the count is the only option and it can only under-count, which
            // the column check reports as a mismatch rather than a silent pass.
            Err(_) => 0,
        };
        self.tabs += counted;
        self.inner.consume(amount);
    }
}

/// The encoding-specific half of a cursor.
enum Inner {
    Text(noodles::vcf::io::Reader<TabCounter<TrackedBufReader>>),
    TextBgzf(noodles::vcf::io::Reader<TabCounter<bgzf::io::Reader<Box<dyn ReadSeek>>>>),
    Bcf(noodles::bcf::io::Reader<bgzf::io::Reader<Box<dyn ReadSeek>>>),
}

/// A record reader over one shard that can report and resume positions.
///
/// Not `Sync`: it holds a live decompressor and a stream cursor. Concurrency is
/// achieved by holding one cursor per worker thread, not by sharing one.
pub struct RecordCursor {
    uri: String,
    format: ShardFormat,
    header: Arc<Header>,
    inner: Inner,
    /// Count of records read since the last seek or open, for error messages.
    records_read: u64,
}

impl RecordCursor {
    /// Open a shard and read its header, leaving the cursor at the first record.
    pub fn open(shard: &ShardHandle) -> io::Result<Self> {
        let format = detect_format(shard)?;
        Self::open_as(shard, format)
    }

    /// Open a shard whose encoding is already known, skipping re-detection.
    ///
    /// Detection costs a second open and one block decompression, which matters
    /// when every worker thread opens its own cursor over the same shard.
    pub fn open_as(shard: &ShardHandle, format: ShardFormat) -> io::Result<Self> {
        let stream = shard.open()?;
        let (header, inner) = match format {
            ShardFormat::Vcf => {
                let mut reader =
                    noodles::vcf::io::Reader::new(TabCounter::new(TrackedBufReader::new(stream)));
                let header = reader.read_header()?;
                (header, Inner::Text(reader))
            }
            ShardFormat::VcfBgzf => {
                let mut reader =
                    noodles::vcf::io::Reader::new(TabCounter::new(bgzf::io::Reader::new(stream)));
                let header = reader.read_header()?;
                (header, Inner::TextBgzf(reader))
            }
            ShardFormat::Bcf => {
                let mut reader = noodles::bcf::io::Reader::from(bgzf::io::Reader::new(stream));
                let header = reader.read_header()?;
                (header, Inner::Bcf(reader))
            }
        };
        Ok(Self {
            uri: shard.uri().to_string(),
            format,
            header: Arc::new(header),
            inner,
            records_read: 0,
        })
    }

    /// The shard's URI, for error messages.
    pub fn uri(&self) -> &str {
        &self.uri
    }

    /// The detected encoding.
    pub fn format(&self) -> ShardFormat {
        self.format
    }

    /// The shard's header, shared cheaply with callers that need sample names.
    pub fn header(&self) -> &Arc<Header> {
        &self.header
    }

    /// How many records have been read since the last [`Self::seek`] or open.
    ///
    /// Only meaningful for error messages when the cursor has not been seeked;
    /// a caller that seeks must supply its own absolute record numbering.
    pub fn records_read(&self) -> u64 {
        self.records_read
    }

    /// Position of the next record, in the single anchor space described in the
    /// module docs.
    ///
    /// Call this **before** [`Self::read`] to get the position of the record
    /// that call will return.
    pub fn position(&self) -> u64 {
        match &self.inner {
            Inner::Text(reader) => reader.get_ref().get_ref().position(),
            Inner::TextBgzf(reader) => u64::from(reader.get_ref().get_ref().virtual_position()),
            Inner::Bcf(reader) => u64::from(reader.get_ref().virtual_position()),
        }
    }

    /// Resume at a position previously reported by [`Self::position`].
    ///
    /// Seeking to any other value is a programming error: the parser will read
    /// from the middle of a record and either fail or, worse, mis-parse.
    pub fn seek(&mut self, position: u64) -> io::Result<()> {
        match &mut self.inner {
            Inner::Text(reader) => reader.get_mut().get_mut().seek_to(position)?,
            Inner::TextBgzf(reader) => {
                reader
                    .get_mut()
                    .get_mut()
                    .seek(bgzf::VirtualPosition::from(position))?;
            }
            Inner::Bcf(reader) => {
                reader
                    .get_mut()
                    .seek(bgzf::VirtualPosition::from(position))?;
            }
        }
        self.records_read = 0;
        Ok(())
    }

    /// Read the next record into `record`, returning `false` at end of stream.
    ///
    /// `record` is reused across calls; noodles clears it, so no stale field
    /// survives.
    pub fn read(&mut self, record: &mut RecordBuf) -> io::Result<bool> {
        let (read, columns) = match &mut self.inner {
            Inner::Text(reader) => {
                reader.get_mut().reset_tabs();
                let read = reader.read_record_buf(&self.header, record)?;
                (read, Some(reader.get_mut().tabs() + 1))
            }
            Inner::TextBgzf(reader) => {
                reader.get_mut().reset_tabs();
                let read = reader.read_record_buf(&self.header, record)?;
                (read, Some(reader.get_mut().tabs() + 1))
            }
            // BCF carries its own sample count, which the decoder checks.
            Inner::Bcf(reader) => (reader.read_record_buf(&self.header, record)?, None),
        };
        if read == 0 {
            return Ok(false);
        }
        self.records_read += 1;
        if let Some(columns) = columns {
            self.check_column_count(columns)?;
        }
        Ok(true)
    }

    /// Refuse a text record whose column count disagrees with the header.
    ///
    /// See [`TabCounter`] for why this cannot be done after parsing. The record
    /// number is the cursor's own count, which is absolute only when the cursor
    /// has not been seeked — enough for the sequential indexing pass, where this
    /// realistically fires, and the message says which number it is either way.
    fn check_column_count(&self, columns: usize) -> io::Result<()> {
        let samples = self.header.sample_names().len();
        // A file with samples carries a FORMAT column before them; a sites-only
        // file carries neither.
        let expected = if samples == 0 {
            FIXED_COLUMNS
        } else {
            FIXED_COLUMNS + 1 + samples
        };
        if columns == expected {
            return Ok(());
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{}: record {} (counting from the last seek) has {} tab-separated \
                 column(s), but the header declares {} sample(s) and so requires {}. \
                 Sample columns are positional against the #CHROM line: with the two \
                 out of step, every genotype would be attributed to the wrong sample. \
                 The usual cause is a #CHROM line missing a sample name",
                self.uri, self.records_read, columns, samples, expected
            ),
        ))
    }

    /// Read and discard `count` records.
    ///
    /// Used to honour a coarse anchor: see
    /// [`crate::index::RowAnchor::lines_to_skip`].
    pub fn skip_records(&mut self, count: u32) -> io::Result<()> {
        let mut scratch = RecordBuf::default();
        for skipped in 0..count {
            if !self.read(&mut scratch)? {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!(
                        "{}: ran out of records after skipping {} of {} from an anchor; \
                         the shard has changed since its index was built",
                        self.uri, skipped, count
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Whether positions from this cursor are bgzf virtual positions.
    pub fn positions_are_virtual(&self) -> bool {
        self.format.is_bgzf()
    }
}
