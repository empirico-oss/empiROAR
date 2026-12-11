//! The ROAR → PGEN encoder: a compressed fileset and its two companions.
//!
//! # What this writes
//!
//! Storage mode `0x10`: variable-width records with the index in the file, the
//! mode `plink2 --make-pgen` itself emits. Each record is stored in whichever
//! of the specification's encodings is smallest for it -- see [`crate::encode`],
//! which owns that decision and the bytes. This module owns everything around
//! it: the three files, the header, and the order the pieces are assembled in.
//!
//! An earlier version of this writer emitted mode `0x02`, fixed-width, one raw
//! record per variant. It was the right first writer -- a wrong compressed
//! record produces *plausible* genotypes rather than an error, so it had to
//! wait for the external oracle -- but it cost roughly what a PLINK 1 `.bed`
//! takes, measured at 2.95x plink2's output on the size cohort. Nothing writes
//! it now; the reader still accepts it, since files in that mode exist.
//!
//! # Why the header cannot be written first
//!
//! A mode `0x10` header carries the type and length of every record, so its
//! size depends on the final variant count -- which a streaming export under
//! `--variant-list` does not know until the last row. Both the records and the
//! index are therefore spooled to files beside the target as they are produced,
//! and `finish` writes the header and copies them in. The `.pgen` is a
//! *staged* path in every case (see [`empiroar_storage::fileset`]), so those
//! spools are local files next to a local file, even when the destination is an
//! object store.
//!
//! # Responsibilities
//!
//! Deliberately not all in one type, because compression would have made a
//! four-job god object out of the old one:
//!
//! - [`crate::encode`] decides how a record is stored and produces its bytes.
//! - [`crate::index_builder`] accumulates the type and length pairs and writes
//!   the header they imply. It never sees a genotype.
//! - `PvarWriter` below writes variant identity rows.
//! - `PgenWriter` owns the files and the order, and nothing else.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::encode::{choose_record, EncodeScratch, VariantCalls};
use crate::error::{PgenError, PgenResult};
use crate::index_builder::{widths_for, RecordIndexBuilder};

/// One variant's identity, as the `.pvar` needs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantIdentity<'a> {
    pub chrom: &'a str,
    pub pos: u32,
    /// The ROAR id, written to the `.pvar` ID column.
    pub id: &'a str,
    pub ref_allele: &'a str,
    pub alt_allele: &'a str,
}

/// Writes a PLINK 2 fileset: `.pgen` in storage mode `0x10`, plus `.pvar` and
/// `.psam`.
///
/// All three are written to local paths. Publishing them -- to a directory or
/// an object store, commit member last -- is [`empiroar_storage::fileset`]'s
/// job, and keeping it out of here is what lets this stay a plain synchronous
/// writer.
#[derive(Debug)]
pub struct PgenWriter {
    /// The target, which stays empty until `finish` writes the header into it.
    pgen: BufWriter<File>,
    /// Record bodies, in order, awaiting a header to sit behind.
    body: BufWriter<File>,
    body_path: PathBuf,
    pvar: PvarWriter,
    index: RecordIndexBuilder,
    encode: EncodeScratch,
    sample_count: u32,
    /// Bits 6-7 of the header formatting byte.
    provisional_ref: u8,
    /// The first failure [`Self::write_variant`] returned, if there was one.
    ///
    /// A variant lands in two places that have to agree -- the record spool and
    /// the index -- and a failure between them, or partway through the index's
    /// own spool, leaves them describing different files. Nothing about the
    /// result would look wrong: the records are all well formed, they are
    /// simply not where the header says they are, so the fileset decodes into
    /// other variants' genotypes. There is no way back from that, so the first
    /// error is kept and every later call refuses rather than compounding it.
    failure: Option<String>,
}

impl PgenWriter {
    /// Create the three files and write everything that is known up front.
    ///
    /// `reference_trusted` decides the header's provisional-REF field: a ROAR
    /// dataset built from a PLINK 1 triplet with no `--reference` never
    /// established which allele is the reference, and saying otherwise here
    /// would tell the next tool the alleles are authoritative when they are not.
    pub fn create(
        pgen_path: &Path,
        pvar_path: &Path,
        psam_path: &Path,
        sample_ids: &[String],
        reference_trusted: bool,
    ) -> PgenResult<Self> {
        let sample_count = u32::try_from(sample_ids.len()).map_err(|_| {
            PgenError::malformed("a PGEN cannot hold more than u32::MAX samples".to_string())
        })?;
        if sample_count == 0 {
            return Err(PgenError::malformed(
                "a PGEN cannot be written for an empty cohort; every genotype record would be \
                 zero bytes wide"
                    .to_string(),
            ));
        }

        write_psam(psam_path, sample_ids)?;

        Ok(Self {
            pgen: BufWriter::new(create_file(pgen_path)?),
            body: BufWriter::new(create_file(&spool_path(pgen_path, "records"))?),
            body_path: spool_path(pgen_path, "records"),
            pvar: PvarWriter::create(pvar_path)?,
            index: RecordIndexBuilder::create(
                widths_for(sample_count),
                &spool_path(pgen_path, "index"),
            )?,
            encode: EncodeScratch::new(),
            sample_count,
            provisional_ref: if reference_trusted { 1 } else { 2 },
            failure: None,
        })
    }

    /// Append one biallelic variant.
    ///
    /// `calls` must be indexed in the *exported* cohort's space and hold no
    /// index at or beyond its sample count -- see [`VariantCalls`]. The caller
    /// obtains them from `ExportCalls`, whose constructors run the storage-tier
    /// decode, which is what stops a minor-encoded dataset being written out
    /// with every homozygote inverted.
    ///
    /// A writer that has already refused a variant refuses this one too, and
    /// says which failure it is still carrying. Recovering by skipping the
    /// offending row is not available: see [`Self::failure`].
    pub fn write_variant(
        &mut self,
        variant: VariantIdentity<'_>,
        calls: VariantCalls<'_>,
    ) -> PgenResult<()> {
        if let Some(first) = &self.failure {
            return Err(PgenError::malformed(format!(
                "variant {} was offered to a writer that already failed on an earlier variant \
                 ({first}); the record spool and the index no longer describe the same file",
                variant.id
            )));
        }
        let outcome = self.append(variant, calls);
        if let Err(error) = &outcome {
            self.failure = Some(error.to_string());
        }
        outcome
    }

    fn append(&mut self, variant: VariantIdentity<'_>, calls: VariantCalls<'_>) -> PgenResult<()> {
        if calls.sample_count != self.sample_count {
            return Err(PgenError::malformed(format!(
                "variant {} was given {} sample(s) but the cohort has {}",
                variant.id, calls.sample_count, self.sample_count
            )));
        }

        // Asked before encoding, not after: a block may not open with an
        // LD-compressed record, because a reader resolving its base scans back
        // only as far as the block start.
        if self.index.starts_new_block() {
            self.encode.drop_ld_base();
        }

        let (record_type, body) = choose_record(&calls, &mut self.encode);
        // Indexed before the bytes are committed, because the index is the half
        // that can refuse. Spooling first and validating after would leave an
        // unindexed record in the body and shift every offset behind it.
        self.index.push(record_type, body.len())?;
        self.body
            .write_all(body)
            .map_err(|e| PgenError::truncated("a variant record", e))?;
        self.pvar.write_row(&variant)?;
        Ok(())
    }

    /// Assemble the `.pgen` and close all three files.
    pub fn finish(mut self) -> PgenResult<u32> {
        if let Some(first) = self.failure.take() {
            return Err(PgenError::malformed(format!(
                "the .pgen cannot be assembled: an earlier variant failed to be written \
                 ({first}), so the record spool and the index describe different files and the \
                 fileset would decode into the wrong variants' genotypes"
            )));
        }

        self.pvar.finish()?;

        let written = self.index.variant_count();
        self.body
            .flush()
            .map_err(|e| PgenError::truncated("the record spool", e))?;

        self.index
            .write_header(&mut self.pgen, self.sample_count, self.provisional_ref)?;

        // Reopened rather than recovered from the `BufWriter`: taking the file
        // out of `self` would be a move, and this type has a `Drop` that
        // removes the spool on the paths where `finish` never completes.
        let mut body =
            File::open(&self.body_path).map_err(|e| PgenError::truncated("the record spool", e))?;
        std::io::copy(&mut body, &mut self.pgen)
            .map_err(|e| PgenError::truncated("the variant records", e))?;

        self.pgen
            .flush()
            .map_err(|e| PgenError::truncated("the .pgen", e))?;
        Ok(written)
    }
}

impl Drop for PgenWriter {
    /// Remove the record spool however the write ended.
    ///
    /// The staged `.pgen`, `.pvar` and `.psam` are
    /// [`empiroar_storage::fileset::FilesetPublisher`]'s to clean up, and it
    /// does so in its own destructor. The spools are not members of the
    /// fileset, so it does not know about them and this is the only thing that
    /// does. Without it, an export that failed partway would leave them beside
    /// the user's output directory.
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.body_path);
    }
}

/// The `.pvar`: one row per variant, naming what each record is.
#[derive(Debug)]
struct PvarWriter {
    out: BufWriter<File>,
}

impl PvarWriter {
    fn create(path: &Path) -> PgenResult<Self> {
        let mut out = BufWriter::new(create_file(path)?);
        writeln!(out, "##fileformat=PVARv1.0").map_err(pvar_error(path))?;
        writeln!(out, "#CHROM\tPOS\tID\tREF\tALT").map_err(pvar_error(path))?;
        Ok(Self { out })
    }

    fn write_row(&mut self, variant: &VariantIdentity<'_>) -> PgenResult<()> {
        writeln!(
            self.out,
            "{}\t{}\t{}\t{}\t{}",
            variant.chrom, variant.pos, variant.id, variant.ref_allele, variant.alt_allele
        )
        .map_err(|e| PgenError::truncated("a .pvar row", e))
    }

    fn finish(&mut self) -> PgenResult<()> {
        self.out
            .flush()
            .map_err(|e| PgenError::truncated("the .pvar", e))
    }
}

/// A `.psam` naming the cohort.
///
/// Written with an explicit header rather than in PLINK 1 `.fam` shape, so the
/// IID column is labelled rather than positional. FID is `0` throughout and SEX
/// is `NA`, because a ROAR dataset carries neither: inventing a family
/// structure would be a claim about the cohort that nothing in the data
/// supports.
fn write_psam(path: &Path, sample_ids: &[String]) -> PgenResult<()> {
    let mut psam = BufWriter::new(create_file(path)?);
    writeln!(psam, "#FID\tIID\tSEX").map_err(psam_error(path))?;
    for id in sample_ids {
        if id.contains(char::is_whitespace) {
            return Err(PgenError::malformed(format!(
                "sample '{id}' contains whitespace, which a .psam cannot represent: its columns \
                 are whitespace-delimited, so the row would be read as having extra fields"
            )));
        }
        if id == "0" {
            return Err(PgenError::malformed(
                "a sample is named '0', which the PSAM specification reserves for an unknown \
                 parent"
                    .to_string(),
            ));
        }
        writeln!(psam, "0\t{id}\tNA").map_err(psam_error(path))?;
    }
    psam.flush().map_err(psam_error(path))?;
    Ok(())
}

/// A scratch file beside the `.pgen` being staged.
///
/// Beside it rather than in a temp directory, so the spool shares a filesystem
/// with the file it feeds and the two cannot end up on different volumes with a
/// cross-device copy between them.
fn spool_path(pgen_path: &Path, what: &str) -> PathBuf {
    let mut name = pgen_path.as_os_str().to_os_string();
    name.push(".");
    name.push(what);
    PathBuf::from(name)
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

fn pvar_error(path: &Path) -> impl Fn(std::io::Error) -> PgenError + '_ {
    move |e| PgenError::truncated(format!("{}", path.display()), e)
}

fn psam_error(path: &Path) -> impl Fn(std::io::Error) -> PgenError + '_ {
    move |e| PgenError::truncated(format!("{}", path.display()), e)
}
