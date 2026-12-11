//! The write half: ROAR → VCF/BCF.
//!
//! Two pieces, deliberately separate.
//!
//! [`header_from_dataset`] turns a `metadata.json` plus a sample list into a
//! [`Header`]. It is where the two defects of the hand-rolled writer this
//! replaces are fixed: that writer emitted `##fileformat` and one `##FORMAT`
//! line and nothing else, so its output carried **no `##contig` lines** — which
//! makes it unusable as BCF and unverifiable against `bcftools`, whose first act
//! on an unindexed file is to look for the contigs it was told about.
//!
//! [`create_variant_sink`] picks the byte encoding from the output URI's
//! extension and the destination from its scheme. The local arm stages beside
//! the target and renames onto it in [`VariantSink::finish`], so a failed export
//! leaves no partial file. The remote arm spools to a temp file and uploads once
//! on [`VariantSink::finish`]; the writer it replaces grew a single `Vec<u8>`
//! holding the **entire** VCF, so exporting a cohort to `s3://` was bounded by
//! RAM rather than by disk.
//!
//! # What this module does not decide
//!
//! Nothing here knows about ROAR bitmaps, storage tiers, or sample filtering.
//! [`crate::export`] owns the decode and hands finished [`RecordBuf`]s over. The
//! split is what lets the VCF and BCF spellings share one exporter, and what
//! keeps `bcftools`-visible header policy in a file small enough to read.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use noodles::bcf;
use noodles::bgzf;
use noodles::vcf::header::record::value::map::format::{
    Number as FormatNumber, Type as FormatType,
};
use noodles::vcf::header::record::value::map::{Contig, Format as FormatMap};
use noodles::vcf::header::record::value::Map;
use noodles::vcf::header::{record, FileFormat};
use noodles::vcf::variant::io::Write as VariantWrite;
use noodles::vcf::variant::RecordBuf;
use noodles::vcf::{self as vcf, Header};

use empiroar_genotype_io::parquet_utils::ParquetDatasetMetadata;
use empiroar_storage::backend::create_storage_backend;

/// The `fileformat` this crate writes.
///
/// noodles' own default is 4.5, which is newer than much of the tooling that
/// will read these files; the writer being replaced emitted 4.2. Held at 4.2 so
/// retiring the old writer changes the header only by *adding* the lines it
/// should always have had, and so a `bcftools` old enough to be in a pipeline
/// somewhere still reads it.
const FILE_FORMAT: FileFormat = FileFormat::new(4, 2);

/// The byte encoding of a sink's output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SinkFormat {
    /// Uncompressed VCF text.
    Vcf,
    /// VCF text in a BGZF container — the only spelling `tabix` can index.
    VcfBgzf,
    /// Binary BCF, itself BGZF-framed.
    Bcf,
}

impl SinkFormat {
    /// The encoding implied by a URI's extension, or `None` when it implies none.
    ///
    /// Deliberately *not* defaulting to plain VCF for an unrecognised extension:
    /// a caller that writes `cohort.vcf.zst` expecting compression and silently
    /// gets 40 GB of text has been failed by the tool. [`create_variant_sink`]
    /// turns `None` into an error naming what it does accept.
    pub fn from_uri(uri: &str) -> Option<Self> {
        // Compare on a lowercased copy so `.VCF.GZ` behaves; strip any query or
        // fragment an object-store URI might carry after the object name.
        let name = uri
            .split(['?', '#'])
            .next()
            .unwrap_or(uri)
            .rsplit('/')
            .next()
            .unwrap_or(uri)
            .to_ascii_lowercase();
        if name.ends_with(".vcf.gz") || name.ends_with(".vcf.bgz") {
            Some(Self::VcfBgzf)
        } else if name.ends_with(".bcf") || name.ends_with(".bcf.gz") {
            Some(Self::Bcf)
        } else if name.ends_with(".vcf") {
            Some(Self::Vcf)
        } else {
            None
        }
    }
}

/// Knobs for the write half.
#[derive(Debug, Clone, Default)]
pub struct VcfWriteOptions {
    /// Force an encoding instead of inferring one from the extension.
    pub format: Option<SinkFormat>,
    /// Value for the `##reference` header line: the FASTA the caller names as the
    /// assembly these coordinates are on.
    ///
    /// This is provenance the caller asserts, not a claim this crate verifies —
    /// the write half never compares a base against a FASTA. Verification lives on
    /// the read half (`--vcf-reference-check`), and the export path uses the same
    /// FASTA only for its `.fai` contig lengths, which are equally the caller's
    /// assertion. Leave it `None` and no `##reference` line is written, which is
    /// the honest output when the assembly is genuinely unknown.
    pub reference: Option<String>,
    /// Sequence lengths for the `##contig` lines, keyed by chromosome name.
    ///
    /// Absent lengths are omitted rather than guessed. `max_pos` from the
    /// dataset is an obvious-looking source and a wrong one: it is the last
    /// position that survived filtering, so a `##contig` length taken from it
    /// would declare the chromosome to end at the dataset's last variant and
    /// make every real length downstream disagree.
    pub contig_lengths: Option<HashMap<String, usize>>,
}

/// A destination for a header and a stream of variant records.
///
/// The header is passed to every [`write_record`](VariantSink::write_record)
/// rather than captured at [`write_header`](VariantSink::write_header) time. That
/// mirrors noodles' own [`vcf::variant::io::Write`] and avoids the alternative:
/// cloning the header into the sink and carrying a "header not written yet"
/// state that every method would have to answer for.
pub trait VariantSink: Send {
    /// Write the header. Must be called once, before any record.
    fn write_header(&mut self, header: &Header) -> io::Result<()>;

    /// Write one record against the header already written.
    fn write_record(&mut self, header: &Header, record: &RecordBuf) -> io::Result<()>;

    /// Flush, close the container, and — for a remote destination — upload.
    ///
    /// Takes `Box<Self>` because finishing consumes the encoder: a BGZF stream
    /// has to write its EOF block, and a remote sink has to hand its spool file
    /// to storage. A `&mut self` version would have to leave a half-dead writer
    /// behind and hope nobody used it.
    fn finish(self: Box<Self>) -> io::Result<()>;
}

/// Everything that can go wrong assembling a header from a dataset.
#[derive(Debug)]
pub enum VcfWriteError {
    /// The dataset has no samples, so there is no cohort to write.
    NoSamples,
    /// A chromosome name cannot be spelled as a VCF contig ID.
    UnrepresentableContig { chrom: String, reason: String },
    /// A sample ID cannot be spelled as a `#CHROM` line column.
    UnrepresentableSampleId { sample_id: String, reason: String },
    /// The same sample ID appears twice in the write order.
    DuplicateSampleId { sample_id: String },
}

impl fmt::Display for VcfWriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSamples => write!(
                f,
                "cannot write VCF: the dataset has no samples (a sites-only VCF is not what any \
                 caller of this path wants, so it is refused rather than written)"
            ),
            Self::UnrepresentableContig { chrom, reason } => write!(
                f,
                "cannot write VCF: chromosome name {chrom:?} is not a legal contig ID ({reason}); \
                 it would produce a file no VCF reader can parse"
            ),
            Self::UnrepresentableSampleId { sample_id, reason } => write!(
                f,
                "cannot write VCF: sample ID {sample_id:?} is not a legal column name ({reason}); \
                 it would shift every genotype column against its sample name"
            ),
            Self::DuplicateSampleId { sample_id } => write!(
                f,
                "cannot write VCF: sample ID {sample_id:?} appears more than once. A VCF header \
                 holds a set of sample names, so the duplicate would collapse into one column \
                 while every record still carried a genotype for each — shifting every column \
                 after it against its sample name. De-duplicate the dataset's sample IDs, or \
                 select one of them with `--filter-samples`"
            ),
        }
    }
}

impl Error for VcfWriteError {}

/// Reject a name that cannot survive the tab-and-newline framing of a VCF line.
///
/// This is not a full VCF 4.3 contig-ID grammar check. It is the subset that
/// causes *silent* corruption rather than a parse error: a tab or a newline
/// inside a field ends the field, so a chromosome called `chr1\tX` produces a
/// line with one extra column and every column after it belongs to the wrong
/// sample. Angle brackets and commas are refused too, because they terminate the
/// `##contig=<...>` structure the same way.
fn check_field_token(value: &str) -> Result<(), String> {
    if value.is_empty() {
        return Err("it is empty".to_string());
    }
    if let Some(bad) = value.chars().find(|c| c.is_whitespace()) {
        return Err(format!("it contains whitespace ({bad:?})"));
    }
    if let Some(bad) = value.chars().find(|c| matches!(c, ',' | '<' | '>' | '"')) {
        return Err(format!("it contains the reserved character {bad:?}"));
    }
    Ok(())
}

/// Build the VCF header for a ROAR dataset.
///
/// `sample_ids` is the **post-filter** order the records will be written in, not
/// `metadata.sample_ids` — the two differ whenever the caller selected a sample
/// subset, and the `#CHROM` line has to agree with the columns.
///
/// Contigs come from `metadata.file_mappings`, deduplicated and ordered by
/// [`empiroar_core::chromosome::compare`]. That is the same order
/// [`crate::export`] sorts its mappings by, which matters for BCF: its records
/// carry a contig *index* into the header, and a reader that streams the file
/// expects those indices to advance rather than jump around.
pub fn header_from_dataset(
    metadata: &ParquetDatasetMetadata,
    sample_ids: &[String],
    options: &VcfWriteOptions,
) -> Result<Header, VcfWriteError> {
    if sample_ids.is_empty() {
        return Err(VcfWriteError::NoSamples);
    }
    let mut seen: HashSet<&str> = HashSet::with_capacity(sample_ids.len());
    for sample_id in sample_ids {
        check_field_token(sample_id).map_err(|reason| VcfWriteError::UnrepresentableSampleId {
            sample_id: sample_id.clone(),
            reason,
        })?;
        // `sample_names_mut()` below is an index *set*, so a duplicate silently
        // collapses into one column while the records keep writing one genotype per
        // entry of `sample_ids` — a file whose columns are shifted against their
        // names, with nothing anywhere reporting it. Refused instead.
        if !seen.insert(sample_id.as_str()) {
            return Err(VcfWriteError::DuplicateSampleId {
                sample_id: sample_id.clone(),
            });
        }
    }

    let mut contigs: Vec<&str> = Vec::new();
    for mapping in &metadata.file_mappings {
        if !contigs.contains(&mapping.chrom.as_str()) {
            contigs.push(mapping.chrom.as_str());
        }
    }
    contigs.sort_by(|a, b| empiroar_core::chromosome::compare(a, b));
    for chrom in &contigs {
        check_field_token(chrom).map_err(|reason| VcfWriteError::UnrepresentableContig {
            chrom: (*chrom).to_string(),
            reason,
        })?;
    }

    let mut builder = Header::builder().set_file_format(FILE_FORMAT);

    if let Some(reference) = &options.reference {
        // `Key::other` returns `None` only for the keys noodles models
        // structurally (`INFO`, `contig`, ...); `reference` is not one of them, so
        // this arm is unreachable — and if a future noodles promotes it, the line
        // is dropped rather than mis-nested, which is the safe way to lose that
        // argument. Inserted here, before anything else is added, so the fallback
        // really is "this builder minus the `##reference` line": rebuilding it
        // later would silently discard every `##contig` and the `##FORMAT=<ID=GT>`
        // below, and a contig-less header cannot even encode `CHROM` in BCF.
        if let Some(key) = record::Key::other("reference") {
            builder = builder
                .insert(key, record::Value::from(reference.as_str()))
                .unwrap_or_else(|_| Header::builder().set_file_format(FILE_FORMAT));
        }
    }

    // Built field by field rather than via `Map::<FormatMap>::from((FILE_FORMAT,
    // "GT"))`: noodles only carries definition tables for VCF 4.3, 4.4 and 4.5, so
    // at our 4.2 the lookup misses and falls back to `Default`, which emits
    // `Description=""` and is right about `Number`/`Type` only by coincidence. The
    // spec makes Description a required field, so state all three outright — that
    // also keeps the header stable if a noodles upgrade changes the fallback.
    let mut gt = Map::<FormatMap>::from((FILE_FORMAT, "GT"));
    *gt.number_mut() = FormatNumber::Count(1);
    *gt.type_mut() = FormatType::String;
    *gt.description_mut() = "Genotype".to_string();
    builder = builder.add_format("GT", gt);

    for chrom in contigs {
        let mut contig = Map::<Contig>::new();
        if let Some(length) = options
            .contig_lengths
            .as_ref()
            .and_then(|lengths| lengths.get(chrom))
        {
            *contig.length_mut() = Some(*length);
        }
        builder = builder.add_contig(chrom, contig);
    }

    let mut header = builder.build();
    for sample_id in sample_ids {
        header.sample_names_mut().insert(sample_id.clone());
    }
    Ok(header)
}

/// Open a sink for `uri`, choosing the encoding and the destination.
///
/// Encoding comes from the extension (or `options.format` when forced);
/// destination from the scheme, remote meaning "spool locally, upload on
/// `finish`".
///
/// A remote destination consumes the process's accepted storage policy:
/// the spooled upload at `finish` goes through the backend factory, which
/// acquires the lazily-built runtime of the accepted policy (refused by
/// name when nothing was accepted). A local sink never consults the owner
/// and constructs no storage runtime.
pub fn create_variant_sink(
    uri: &str,
    options: &VcfWriteOptions,
) -> io::Result<Box<dyn VariantSink>> {
    let format = match options.format.or_else(|| SinkFormat::from_uri(uri)) {
        Some(format) => format,
        None => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "cannot tell what to write to '{uri}': expected an extension of .vcf, \
                     .vcf.gz, .vcf.bgz, or .bcf"
                ),
            ))
        }
    };

    if empiroar_storage::is_remote(uri) {
        let spool = tempfile::Builder::new()
            .prefix("empiroar-vcf-export-")
            .tempfile()
            .map_err(|e| {
                io::Error::other(format!(
                    "failed to create a local spool file for '{uri}': {e}"
                ))
            })?;
        let (file, path) = spool.into_parts();
        Ok(Box::new(FileVariantSink {
            encoder: Encoder::new(file, format),
            destination: Destination::Remote {
                uri: uri.to_string(),
                spool: path,
            },
        }))
    } else {
        let (file, staged) = stage_beside(uri)?;
        Ok(Box::new(FileVariantSink {
            encoder: Encoder::new(file, format),
            destination: Destination::Local {
                uri: uri.to_string(),
                staged,
            },
        }))
    }
}

/// A temp file in `uri`'s directory, renamed onto `uri` by `finish`.
///
/// A sibling rather than a file in `/tmp`, because the rename is atomic only
/// within one filesystem. Opened with mode `0o666`, so the umask applies as it
/// does for `File::create`: the rename keeps the staging file's mode, and
/// tempfile's default of `0o600` would make the output private.
///
/// The rename replaces the destination rather than writing into it: a symlink
/// at `uri` is replaced, not followed, and the output is a new file.
fn stage_beside(uri: &str) -> io::Result<(File, tempfile::TempPath)> {
    let directory = match Path::new(uri).parent() {
        Some(parent) if !parent.as_os_str().is_empty() => {
            std::fs::create_dir_all(parent).map_err(|e| {
                io::Error::other(format!(
                    "failed to create the parent directory of '{uri}': {e}"
                ))
            })?;
            parent
        }
        _ => Path::new("."),
    };
    let mut builder = tempfile::Builder::new();
    builder.prefix(".empiroar-vcf-export-");
    #[cfg(unix)]
    builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o666));
    let staged = builder.tempfile_in(directory).map_err(|e| {
        io::Error::other(format!("failed to create a staging file for '{uri}': {e}"))
    })?;
    Ok(staged.into_parts())
}

/// Where a finished spool of bytes ends up.
enum Destination {
    /// Staged beside `uri` and renamed onto it at `finish`, so an export that
    /// fails partway leaves `uri` as it was: absent, or the previous export.
    /// The [`tempfile::TempPath`] deletes the staged file on any other exit.
    Local {
        uri: String,
        staged: tempfile::TempPath,
    },
    /// The temp file is held as a [`tempfile::TempPath`] so it is deleted even
    /// if the export aborts between the last record and the upload.
    ///
    /// The upload at `finish` consumes the process's accepted storage
    /// policy — the caller's config is long gone by then.
    Remote {
        uri: String,
        spool: tempfile::TempPath,
    },
}

/// The three concrete encoder stacks, as an enum rather than a boxed trait.
///
/// `vcf::io::writer::Builder` would build any of these in one call, but it boxes
/// the inner writer as `dyn Write`, which throws away the `bgzf::io::Writer`
/// handle — and with it the ability to call `finish()` and *report* whether the
/// BGZF EOF block was written. `Drop` writes that block on a best-effort basis
/// and discards the error, which is exactly the failure that shows up later as
/// "file may be truncated" from every tool that reads it.
enum Encoder {
    Vcf(vcf::io::Writer<BufWriter<File>>),
    VcfBgzf(vcf::io::Writer<bgzf::io::Writer<BufWriter<File>>>),
    Bcf(bcf::io::Writer<bgzf::io::Writer<BufWriter<File>>>),
}

impl Encoder {
    fn new(file: File, format: SinkFormat) -> Self {
        let buffered = BufWriter::new(file);
        match format {
            SinkFormat::Vcf => Self::Vcf(vcf::io::Writer::new(buffered)),
            SinkFormat::VcfBgzf => {
                Self::VcfBgzf(vcf::io::Writer::new(bgzf::io::Writer::new(buffered)))
            }
            SinkFormat::Bcf => Self::Bcf(bcf::io::Writer::new(buffered)),
        }
    }
}

struct FileVariantSink {
    encoder: Encoder,
    destination: Destination,
}

impl VariantSink for FileVariantSink {
    fn write_header(&mut self, header: &Header) -> io::Result<()> {
        match &mut self.encoder {
            Encoder::Vcf(w) => w.write_variant_header(header),
            Encoder::VcfBgzf(w) => w.write_variant_header(header),
            Encoder::Bcf(w) => w.write_variant_header(header),
        }
    }

    fn write_record(&mut self, header: &Header, record: &RecordBuf) -> io::Result<()> {
        match &mut self.encoder {
            Encoder::Vcf(w) => w.write_variant_record(header, record),
            Encoder::VcfBgzf(w) => w.write_variant_record(header, record),
            Encoder::Bcf(w) => w.write_variant_record(header, record),
        }
    }

    fn finish(self: Box<Self>) -> io::Result<()> {
        let Self {
            encoder,
            destination,
        } = *self;

        // Close the container before touching the destination: an unflushed
        // BufWriter or a missing BGZF EOF block would otherwise be uploaded, and
        // a truncated object in a bucket is far harder to notice than a failed
        // export.
        let target = match &destination {
            Destination::Local { uri, .. } | Destination::Remote { uri, .. } => uri.clone(),
        };
        let mut file = match encoder {
            Encoder::Vcf(w) => w.into_inner(),
            Encoder::VcfBgzf(w) => w.into_inner().finish()?,
            Encoder::Bcf(mut w) => {
                w.try_finish()?;
                w.into_inner().into_inner()
            }
        };
        file.flush()
            .map_err(|e| io::Error::other(format!("failed to flush '{target}': {e}")))?;
        let file = file.into_inner().map_err(|e| {
            io::Error::other(format!("failed to flush the buffer for '{target}': {e}"))
        })?;
        file.sync_all()
            .map_err(|e| io::Error::other(format!("failed to sync '{target}': {e}")))?;
        drop(file);

        match destination {
            Destination::Local { uri, staged } => staged
                .persist(&uri)
                .map_err(|e| io::Error::other(format!("failed to publish '{uri}': {e}"))),
            Destination::Remote { uri, spool } => {
                // `StorageBackend` has no streaming upload, so the object is
                // handed over as one buffer. The gain over the writer this
                // replaces is that the bytes lived on disk while they were being
                // *produced*: peak memory is one buffer at the instant of upload
                // rather than one buffer for the whole export.
                let bytes = std::fs::read(&spool).map_err(|e| {
                    io::Error::other(format!(
                        "failed to read back the spooled VCF at {}: {e}",
                        spool.display()
                    ))
                })?;
                let backend = create_storage_backend(&uri).map_err(|e| {
                    io::Error::other(format!("failed to open storage for '{uri}': {e}"))
                })?;
                backend.write_file(&uri, bytes).map_err(|e| {
                    io::Error::other(format!("failed to upload the VCF to '{uri}': {e}"))
                })?;
                Ok(())
            }
        }
    }
}

/// Build one `RecordBuf` from decoded ROAR bitmaps.
///
/// `hets` / `encoded_homs` / `missings` must already be in **parquet-ALT**
/// orientation (see [`crate::export`]) and re-indexed to the filtered sample
/// order, because this function reads them positionally against `sample_count`
/// and has no way to tell a storage-tier inversion from a real hom-alt call.
///
/// GT is emitted unphased: ROAR stores no phase, so `0|1` would be a claim the
/// data cannot support.
#[allow(clippy::too_many_arguments)]
pub fn build_record(
    chrom: &str,
    pos: u32,
    id: &str,
    ref_allele: &str,
    alt_allele: &str,
    hets: &croaring::Bitmap,
    encoded_homs: &croaring::Bitmap,
    missings: &croaring::Bitmap,
    sample_count: usize,
) -> io::Result<RecordBuf> {
    use noodles::core::Position;
    use noodles::vcf::variant::record::samples::series::value::genotype::Phasing;
    use noodles::vcf::variant::record_buf::samples::sample::value::{genotype::Allele, Genotype};
    use noodles::vcf::variant::record_buf::samples::sample::Value;
    use noodles::vcf::variant::record_buf::samples::{Keys, Samples};

    let start = Position::try_from(pos as usize).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "variant {id} has POS {pos}, which VCF cannot represent (POS is 1-based; 0 is \
                 reserved for a telomere and this writer never emits one)"
            ),
        )
    })?;

    let values: Vec<Vec<Option<Value>>> = (0..sample_count as u32)
        .map(|i| {
            let alleles: [Option<usize>; 2] = if missings.contains(i) {
                [None, None]
            } else if hets.contains(i) {
                [Some(0), Some(1)]
            } else if encoded_homs.contains(i) {
                [Some(1), Some(1)]
            } else {
                [Some(0), Some(0)]
            };
            // Unphased throughout: ROAR keeps three bitmaps and no phase, so
            // `0|1` would be a claim the stored data cannot support. noodles
            // suppresses the separator before the first allele, so this renders
            // as `0/1`, not `/0/1`.
            let genotype: Genotype = alleles
                .into_iter()
                .map(|position| Allele::new(position, Phasing::Unphased))
                .collect();
            vec![Some(Value::from(genotype))]
        })
        .collect();

    let mut builder = RecordBuf::builder()
        .set_reference_sequence_name(chrom)
        .set_variant_start(start)
        .set_reference_bases(ref_allele)
        .set_samples(Samples::new(
            [String::from("GT")].into_iter().collect::<Keys>(),
            values,
        ));

    if id != "." && !id.is_empty() {
        builder = builder.set_ids([id.to_string()].into_iter().collect());
    }
    if alt_allele != "." && !alt_allele.is_empty() {
        builder = builder.set_alternate_bases(vec![alt_allele.to_string()].into());
    }

    Ok(builder.build())
}

/// Contig lengths read from a FASTA index (`<reference>.fai`).
///
/// Present so `##contig` lines can carry real lengths when the caller supplied
/// `--reference`: a `.fai` is a two-column-plus TSV whose first field is the
/// sequence name and second is its length, which is exactly what is missing from
/// `metadata.json`. Returns `None` when there is no `.fai` beside the FASTA —
/// omitting lengths is correct, and building one would mean indexing a
/// multi-gigabyte FASTA as a side effect of an export.
pub fn contig_lengths_from_fai(reference_path: &str) -> Option<HashMap<String, usize>> {
    let fai_path = format!("{reference_path}.fai");
    let text = std::fs::read_to_string(&fai_path).ok()?;
    let mut lengths: BTreeMap<String, usize> = BTreeMap::new();
    for line in text.lines() {
        let mut fields = line.split('\t');
        let (Some(name), Some(length)) = (fields.next(), fields.next()) else {
            continue;
        };
        if let Ok(length) = length.parse::<usize>() {
            lengths.insert(name.to_string(), length);
        }
    }
    if lengths.is_empty() {
        None
    } else {
        Some(lengths.into_iter().collect())
    }
}
