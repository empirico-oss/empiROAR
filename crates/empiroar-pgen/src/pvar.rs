//! The `.pvar` companion: variant identity, read without holding it all.
//!
//! # Why this is indexed rather than loaded
//!
//! A `.pgen` stores genotypes and nothing else — no chromosome, no position, no
//! alleles. All of that is in the `.pvar`, and ROAR needs it for every row,
//! because a ROAR variant id is `chrom:pos:REF:ALT`.
//!
//! The obvious implementation loads the file into a `Vec<PvarVariant>`. At
//! whole-genome scale that is several gigabytes of `String` before a single
//! genotype has been read — the ids alone dominate — which would make the
//! memory ceiling of a PGEN ingest the size of its variant metadata rather than
//! the size of a batch. That is precisely the trade this pipeline exists to
//! avoid making.
//!
//! So the planning pass streams the file once and keeps only what is small: a
//! byte offset every [`ANCHOR_STRIDE`] variants, the chromosome layout, and the
//! per-chromosome position spans. Reading variant *n* seeks to the nearest
//! anchor and scans forward at most `ANCHOR_STRIDE` lines. Batches are
//! sequential, so in practice the cursor is already where it needs to be and
//! the scan is zero lines long.
//!
//! One anchor per 1,024 variants is 8 KB per million variants. The same file
//! held as parsed structs is roughly four thousand times that.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Seek, SeekFrom};

use empiroar_core::chromosome;
use empiroar_storage::shard_reader::{ReadSeek, ShardHandle};

use crate::error::{PgenError, PgenResult};

/// Variants between byte anchors.
///
/// Small enough that a cold random access scans a bounded number of lines,
/// large enough that the anchor table is noise next to everything else.
pub const ANCHOR_STRIDE: usize = 1024;

/// One variant's identity, as ROAR needs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PvarVariant {
    /// Canonicalised, so the rest of the pipeline never re-normalises.
    pub chrom: String,
    pub pos: u32,
    pub ref_allele: String,
    pub alt_allele: String,
}

impl PvarVariant {
    /// The canonical ROAR identity for this row.
    ///
    /// Always rebuilt from the locus and alleles rather than carried over from
    /// the `.pvar`'s own ID column: a `.pvar` ID may be an rsID, a dot, or
    /// duplicated across rows, and every downstream join keys on this form.
    pub fn roar_id(&self) -> String {
        format!(
            "{}:{}:{}:{}",
            self.chrom, self.pos, self.ref_allele, self.alt_allele
        )
    }
}

/// Which column holds what, resolved from the header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Columns {
    chrom: usize,
    pos: usize,
    ref_allele: usize,
    alt_allele: usize,
    required: usize,
}

impl Columns {
    /// A headerless `.pvar` is a PLINK 1 `.bim`, whose column order is
    /// `CHROM ID CM POS ALT REF` — note that ALT precedes REF, the opposite of
    /// every other spelling, because PLINK 1 called them A1 and A2.
    fn bim(fields: usize) -> PgenResult<Self> {
        match fields {
            n if n >= 6 => Ok(Self {
                chrom: 0,
                pos: 3,
                alt_allele: 4,
                ref_allele: 5,
                required: 6,
            }),
            5 => Ok(Self {
                chrom: 0,
                pos: 2,
                alt_allele: 3,
                ref_allele: 4,
                required: 5,
            }),
            n => Err(PgenError::malformed(format!(
                "a .pvar with no header is read as a PLINK 1 .bim, which needs five or six \
                 columns, but the first line has {n}"
            ))),
        }
    }

    fn from_header(line: &str) -> PgenResult<Self> {
        let mut chrom = None;
        let mut pos = None;
        let mut ref_allele = None;
        let mut alt_allele = None;
        let mut count = 0usize;
        for (index, name) in line.split_whitespace().enumerate() {
            // "FORMAT causes parsing of the last header line to end", which is
            // what lets a sites-only VCF be read as a .pvar unchanged.
            if name == "FORMAT" {
                break;
            }
            count = index + 1;
            match name {
                "#CHROM" => chrom = Some(index),
                "POS" => pos = Some(index),
                "REF" => ref_allele = Some(index),
                "ALT" => alt_allele = Some(index),
                _ => {}
            }
        }
        let missing = |name: &str| {
            PgenError::malformed(format!(
                "the .pvar header names no {name} column: '{}'. A .pvar needs #CHROM, POS, REF \
                 and ALT to identify a variant",
                line.trim()
            ))
        };
        Ok(Self {
            chrom: chrom.ok_or_else(|| missing("#CHROM"))?,
            pos: pos.ok_or_else(|| missing("POS"))?,
            ref_allele: ref_allele.ok_or_else(|| missing("REF"))?,
            alt_allele: alt_allele.ok_or_else(|| missing("ALT"))?,
            required: count,
        })
    }

    fn parse_line(&self, line: &str, index: u32, uri: &str) -> PgenResult<PvarVariant> {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < self.required {
            return Err(PgenError::malformed(format!(
                "{uri}: variant #{index} has {} field(s) but the header declares {}",
                fields.len(),
                self.required
            )));
        }
        let raw_chrom = fields[self.chrom];
        let chrom = chromosome::canonical(raw_chrom)
            .map(|c| c.into_owned())
            .ok_or_else(|| {
                PgenError::malformed(format!(
                    "{uri}: variant #{index} is on chromosome '{raw_chrom}', which roar cannot \
                     partition on"
                ))
            })?;
        let pos: u32 = fields[self.pos].parse().map_err(|_| {
            PgenError::malformed(format!(
                "{uri}: variant #{index} has position '{}', which is not a base-pair coordinate",
                fields[self.pos]
            ))
        })?;
        let alt = fields[self.alt_allele];
        if alt.contains(',') {
            return Err(PgenError::Unrepresentable {
                what: format!(
                    "{uri}: variant #{index} at {chrom}:{pos} has several ALT alleles ('{alt}')"
                ),
                remedy: "roar stores one ALT per row. Split the sites first: `plink2 --pfile \
                         <in> --make-pgen multiallelics=- --out <out>`"
                    .to_string(),
            });
        }
        Ok(PvarVariant {
            chrom,
            pos,
            ref_allele: fields[self.ref_allele].to_string(),
            alt_allele: alt.to_string(),
        })
    }
}

/// A contiguous run of variants on one chromosome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChromRun {
    /// First variant index in the run.
    pub start: u32,
    pub len: u32,
}

/// What the planning pass keeps from a `.pvar`.
#[derive(Debug, Clone)]
pub struct PvarIndex {
    uri: String,
    variant_count: u32,
    /// Byte offset of variant `i * ANCHOR_STRIDE`.
    anchors: Vec<u64>,
    columns: Columns,
    /// Runs per chromosome, in file order. Usually exactly one.
    runs: HashMap<String, Vec<ChromRun>>,
    /// Chromosomes in the order the file first presents them.
    chroms: Vec<String>,
    pos_spans: HashMap<String, (u32, u32)>,
}

impl PvarIndex {
    /// Stream the file once, keeping only the anchors and the layout.
    pub fn build(handle: &ShardHandle) -> PgenResult<Self> {
        let uri = handle.uri();
        if uri.ends_with(".zst") {
            return Err(PgenError::Unrepresentable {
                what: format!("{uri} is Zstandard-compressed"),
                remedy: "a compressed .pvar cannot be read at an offset, so it would have to be \
                         decompressed whole. Re-export it plain: `plink2 --pfile <in> vzs \
                         --make-just-pvar --out <out>`"
                    .to_string(),
            });
        }

        let reader = handle
            .open()
            .map_err(|e| PgenError::truncated(uri.clone(), e))?;
        let mut reader = BufReader::new(reader);

        let mut offset = 0u64;
        let mut line = String::new();
        let mut columns: Option<Columns> = None;
        let mut first_data_line: Option<(u64, String)> = None;

        // Header: every leading '#' line, of which the last names the columns.
        loop {
            line.clear();
            let read = reader
                .read_line(&mut line)
                .map_err(|e| PgenError::truncated(format!("the header of {uri}"), e))?;
            if read == 0 {
                break;
            }
            if let Some(rest) = line.strip_prefix('#') {
                offset += read as u64;
                // "The last header line must start with #CHROM"; earlier ones
                // are metadata this reader has no use for.
                if rest.starts_with("CHROM") {
                    columns = Some(Columns::from_header(line.trim_end())?);
                }
                continue;
            }
            first_data_line = Some((offset, line.clone()));
            offset += read as u64;
            break;
        }

        let Some((first_offset, first_line)) = first_data_line else {
            return Err(PgenError::malformed(format!(
                "{uri} contains no variants. A .pvar must describe every row of its .pgen"
            )));
        };
        let columns = match columns {
            Some(columns) => columns,
            None => Columns::bim(first_line.split_whitespace().count())?,
        };

        let mut index = Self {
            uri: uri.clone(),
            variant_count: 0,
            anchors: vec![first_offset],
            columns,
            runs: HashMap::new(),
            chroms: Vec::new(),
            pos_spans: HashMap::new(),
        };
        index.observe(&columns.parse_line(&first_line, 0, &uri)?);

        loop {
            line.clear();
            let read = reader
                .read_line(&mut line)
                .map_err(|e| PgenError::truncated(uri.clone(), e))?;
            if read == 0 {
                break;
            }
            if line.trim().is_empty() {
                offset += read as u64;
                continue;
            }
            if index.variant_count as usize % ANCHOR_STRIDE == 0 {
                index.anchors.push(offset);
            }
            let variant = columns.parse_line(&line, index.variant_count, &uri)?;
            index.observe(&variant);
            offset += read as u64;
        }

        Ok(index)
    }

    /// Fold one parsed variant into the layout, then count it.
    fn observe(&mut self, variant: &PvarVariant) {
        let position = self.variant_count;
        let runs = self.runs.entry(variant.chrom.clone()).or_insert_with(|| {
            self.chroms.push(variant.chrom.clone());
            Vec::new()
        });
        match runs.last_mut() {
            Some(run) if run.start + run.len == position => run.len += 1,
            _ => runs.push(ChromRun {
                start: position,
                len: 1,
            }),
        }
        self.pos_spans
            .entry(variant.chrom.clone())
            .and_modify(|(lo, hi)| {
                *lo = (*lo).min(variant.pos);
                *hi = (*hi).max(variant.pos);
            })
            .or_insert((variant.pos, variant.pos));
        self.variant_count += 1;
    }

    pub fn uri(&self) -> &str {
        &self.uri
    }

    pub fn variant_count(&self) -> u32 {
        self.variant_count
    }

    /// Chromosomes in the order the file presents them.
    pub fn chromosomes(&self) -> &[String] {
        &self.chroms
    }

    pub fn rows_for(&self, chrom: &str) -> usize {
        self.runs
            .get(chrom)
            .map(|runs| runs.iter().map(|run| run.len as usize).sum())
            .unwrap_or(0)
    }

    pub fn pos_span(&self, chrom: &str) -> Option<(u32, u32)> {
        self.pos_spans.get(chrom).copied()
    }

    /// The `.pgen` variant index answering for a chromosome-local ordinal.
    ///
    /// Usually one run per chromosome, so this is one comparison; a `.pvar`
    /// that interleaves chromosomes still resolves correctly rather than being
    /// refused, at the cost of a walk over that chromosome's runs.
    pub fn variant_index_for(&self, chrom: &str, ordinal: usize) -> Option<u32> {
        let runs = self.runs.get(chrom)?;
        let mut remaining = ordinal;
        for run in runs {
            if remaining < run.len as usize {
                return Some(run.start + remaining as u32);
            }
            remaining -= run.len as usize;
        }
        None
    }

    /// How many further variants of `chrom` follow `ordinal` without a break in
    /// the underlying variant indices.
    ///
    /// A reader uses this to know how far it can walk records sequentially
    /// before it has to resolve another ordinal, which is what keeps a batch to
    /// one pass over the file.
    pub fn contiguous_from(&self, chrom: &str, ordinal: usize) -> usize {
        let Some(runs) = self.runs.get(chrom) else {
            return 0;
        };
        let mut remaining = ordinal;
        for run in runs {
            if remaining < run.len as usize {
                return run.len as usize - remaining;
            }
            remaining -= run.len as usize;
        }
        0
    }

    /// Open a cursor that reads variant metadata from this file.
    pub fn open_cursor(&self, handle: &ShardHandle) -> PgenResult<PvarCursor> {
        let reader = handle
            .open()
            .map_err(|e| PgenError::truncated(self.uri.clone(), e))?;
        Ok(PvarCursor {
            reader: BufReader::new(reader),
            // No line has been read, so nothing is buffered at any position.
            next_variant: None,
            columns: self.columns,
            uri: self.uri.clone(),
        })
    }

    fn anchor_for(&self, index: u32) -> (u32, u64) {
        let slot = index as usize / ANCHOR_STRIDE;
        (
            (slot * ANCHOR_STRIDE) as u32,
            self.anchors[slot.min(self.anchors.len() - 1)],
        )
    }
}

/// A positioned reader over a `.pvar`.
///
/// Kept per worker thread in the same pool as the `.pgen` readers, so a
/// sequential batch neither reopens the file nor re-seeks: the common case is
/// that the next variant wanted is the next line.
pub struct PvarCursor {
    reader: BufReader<Box<dyn ReadSeek>>,
    /// Variant index the reader is positioned at, if known.
    next_variant: Option<u32>,
    columns: Columns,
    uri: String,
}

impl PvarCursor {
    /// Read `count` consecutive variants starting at `index`.
    ///
    /// Seeks to the nearest anchor only when the cursor is not already in the
    /// right place, which for a sequential ingest is almost never.
    pub fn read(
        &mut self,
        index: &PvarIndex,
        start: u32,
        count: usize,
        out: &mut Vec<PvarVariant>,
    ) -> PgenResult<()> {
        if self.next_variant != Some(start) {
            let (anchor_variant, offset) = index.anchor_for(start);
            self.reader
                .seek(SeekFrom::Start(offset))
                .map_err(|e| PgenError::truncated(self.uri.clone(), e))?;
            self.next_variant = Some(anchor_variant);
            let skip = start - anchor_variant;
            for _ in 0..skip {
                self.skip_line()?;
            }
            self.next_variant = Some(start);
        }

        out.clear();
        out.reserve(count);
        let mut line = String::new();
        for offset in 0..count {
            line.clear();
            let read = self
                .reader
                .read_line(&mut line)
                .map_err(|e| PgenError::truncated(self.uri.clone(), e))?;
            if read == 0 {
                // The cursor's position is no longer known, so the next read
                // must re-seek rather than trust it.
                self.next_variant = None;
                return Err(PgenError::malformed(format!(
                    "{}: ran out of variants while reading #{} onwards; the .pvar is shorter \
                     than its .pgen",
                    self.uri,
                    start as usize + offset
                )));
            }
            if line.trim().is_empty() {
                continue;
            }
            out.push(
                self.columns
                    .parse_line(&line, start + offset as u32, &self.uri)?,
            );
        }
        self.next_variant = Some(start + count as u32);
        Ok(())
    }

    fn skip_line(&mut self) -> PgenResult<()> {
        let mut sink = String::new();
        self.reader
            .read_line(&mut sink)
            .map_err(|e| PgenError::truncated(self.uri.clone(), e))?;
        Ok(())
    }
}
