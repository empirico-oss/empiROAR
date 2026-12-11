//! Ordinal-to-byte anchors: what makes a single-pass BGEN randomly addressable.
//!
//! # The problem this solves
//!
//! `next_batch(chrom, start, count)` is stateless random access by
//! chromosome-local emitted-row ordinal, and the writer derives its whole work
//! plan from a row count it must know before writing anything. A BGEN offers
//! neither: its variant blocks are variable-length, so the only way to the
//! `n`-th one is through the first `n - 1`, and its header's `M` counts
//! *variants* while ROAR counts *rows*.
//!
//! [`BgenShardIndex`] is one sequential pass that records both — a row count per
//! chromosome, and a byte anchor every `stride` rows — after which the shard
//! answers ordinal queries like a `.bed` file does.
//!
//! # Why not `.bgi`
//!
//! `bgenix` writes a SQLite sidecar with a `Variant` table of file offsets, and
//! it looks like it should serve. It cannot, for the same reason a `.tbi` cannot
//! serve a VCF: it counts **variants**, not emitted rows, so it can never supply
//! the number the writer needs on a cohort containing a single multiallelic
//! site. It is also optional, so the scan path has to exist regardless, and its
//! fingerprint covers only the file bytes while ours has to cover the decode
//! policy — a `.bgi` written before a call-rule change is indistinguishable from
//! one written after it.
//!
//! Using a `.bgi` to *accelerate* the scan stays architecturally open. It is not
//! the index.

use std::collections::HashMap;
use std::io::{self, Read, Seek, SeekFrom};

use empiroar_core::chromosome;
use empiroar_genotype_io::sidecar::{
    load_sidecar, log_sidecar_rejected, store_sidecar, SourceFingerprint,
};
use empiroar_storage::shard_reader::ShardHandle;
use empiroar_storage::StorageBackend;
use log::debug;
use serde::{Deserialize, Serialize};

use crate::error::{BgenError, BgenResult};
use crate::semantics::BgenDecodeOptions;
use crate::spec::{BgenHeader, Compression, GenotypeBlockFraming, Layout, VariantIdentity};

/// Which format wrote a sidecar. See `empiroar_genotype_io::sidecar`.
pub const SIDECAR_FORMAT_TAG: &str = "bgen";

/// On-disk sidecar layout version.
///
/// **Bump this whenever anything changes what the anchors mean** — the row
/// accounting, the anchor field semantics, the serialized shape. A stale sidecar
/// read as current is silent corruption, and the decode policy fingerprint does
/// not catch a code change that leaves the policy string identical.
///
/// Version 2 records each emitted row's `(pos, ref, alt)` beside the anchors.
/// A version-1 sidecar has anchors and no site keys; loading it as version 2
/// would make an ordinal addressable while leaving the key list empty.
pub const SIDECAR_FORMAT_VERSION: u32 = 2;

/// A byte position a decode can restart from, plus what to discard on arrival.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BgenAnchor {
    /// Absolute byte offset of the variant block's identifying data.
    pub byte_offset: u64,
    /// Rows of the anchored variant that belong *before* this ordinal.
    ///
    /// Non-zero only when a multiallelic site straddles an anchor boundary. It
    /// is an index into the variant's emitted ALTs, not into its allele list —
    /// those differ whenever an ALT was skipped by policy.
    pub alt_to_skip: u32,
}

/// Where a decode should start, and how far past that point to fast-forward.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeekHint {
    pub anchor: BgenAnchor,
    /// Emitted rows to discard after honouring `anchor.alt_to_skip`.
    ///
    /// Zero for any ordinal that is an exact multiple of the stride, which is
    /// every ordinal the parquet writer actually requests.
    pub rows_to_advance: usize,
}

/// One emitted row's identity, recorded while the shard is indexed.
///
/// The anchor table can seek to a row, but it cannot name the row. Sample-axis
/// concat needs `(pos, ref, alt)` without decoding probabilities, and this
/// scan already parsed that identifying data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmittedSite {
    pub pos: u32,
    pub ref_allele: String,
    pub alt_allele: String,
    /// `chrom:pos:REF:ALT`, the id ingest writes. BGEN's own variant id does
    /// not survive a multiallelic split.
    pub id: String,
}

/// The anchor table for one chromosome within one shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChromAnchors {
    anchors: Vec<BgenAnchor>,
    /// Rows **after** the multiallelic split, not variants.
    emitted_rows: usize,
    min_pos: u32,
    max_pos: u32,
    /// One entry per emitted row, in ordinal order. Empty on a sidecar written
    /// before this field existed. [`BgenShardIndex::load`] rebuilds a sidecar
    /// whose site list is shorter than `emitted_rows`. A hand-built test index
    /// may leave it empty, and [`Self::sites`] says so.
    #[serde(default)]
    sites: Vec<EmittedSite>,
}

impl ChromAnchors {
    pub fn emitted_rows(&self) -> usize {
        self.emitted_rows
    }
    pub fn pos_span(&self) -> (u32, u32) {
        (self.min_pos, self.max_pos)
    }
    pub fn anchor_count(&self) -> usize {
        self.anchors.len()
    }
    pub fn sites(&self) -> &[EmittedSite] {
        &self.sites
    }
}

/// Facts about a shard that the ingest report needs and the dataset cannot keep.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanStats {
    pub variants: u64,
    pub rows: u64,
    pub multiallelic_sites: u64,
    pub alts_skipped: u64,
    /// Distinct probability bit depths seen, ascending.
    pub bit_depths: Vec<u8>,
}

/// A shard made addressable by chromosome-local emitted-row ordinal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BgenShardIndex {
    uri: String,
    layout: Layout,
    compression: Compression,
    /// Whether this shard writes the v1.1 per-variant sample-count field.
    ///
    /// Probed once, at the first variant, and then applied to every block. The
    /// field is in the v1.1 spec but not every writer emits it, and switching
    /// mid-file would desynchronise the scan.
    leading_sample_count: bool,
    sample_count: u32,
    /// Identifiers, when the shard embeds them.
    sample_ids: Option<Vec<String>>,
    stride: usize,
    chroms: HashMap<String, ChromAnchors>,
    chrom_order: Vec<String>,
    stats: ScanStats,
    fingerprint: SourceFingerprint,
}

impl BgenShardIndex {
    /// Build an index by reading the shard once, front to back.
    ///
    /// `stride` should be the run's `rows_per_batch`: the writer only ever
    /// requests ordinals that are multiples of it, so every request then lands
    /// on an exact anchor and no fast-forward is needed at all.
    pub fn build(
        shard: &ShardHandle,
        stride: usize,
        options: &BgenDecodeOptions,
    ) -> BgenResult<Self> {
        // Captured before the pass, so a shard rewritten *during* indexing
        // produces a sidecar that fails its own fingerprint next run rather than
        // one that silently describes a file that no longer exists.
        let fingerprint = capture_fingerprint(shard, options)?;
        let uri = shard.uri();
        let stride = stride.max(1);

        let mut reader = shard.open().map_err(|e| BgenError::Truncated {
            what: format!("opening {uri}"),
            source: e.to_string(),
        })?;
        let header = BgenHeader::parse(&mut reader)?;
        let sample_ids = if header.has_sample_identifiers {
            Some(crate::spec::read_sample_identifiers(
                &mut reader,
                header.sample_count,
            )?)
        } else {
            None
        };

        let total_len = shard.len().map_err(|e| BgenError::Truncated {
            what: format!("sizing {uri}"),
            source: e.to_string(),
        })?;
        let leading_sample_count = probe_leading_sample_count(&mut *reader, &header)?;

        let mut chroms: HashMap<String, ChromAnchors> = HashMap::new();
        let mut chrom_order: Vec<String> = Vec::new();
        let mut stats = ScanStats::default();
        let mut current: Option<String> = None;

        reader
            .seek(SeekFrom::Start(header.first_variant_offset))
            .map_err(|e| BgenError::Truncated {
                what: format!("seeking to the first variant of {uri}"),
                source: e.to_string(),
            })?;
        let mut offset = header.first_variant_offset;

        while offset < total_len {
            let identity = VariantIdentity::parse(
                &mut *reader,
                header.layout,
                leading_sample_count,
                header.sample_count,
            )?;
            let framing = GenotypeBlockFraming::parse(
                &mut *reader,
                header.layout,
                header.compression,
                header.sample_count,
            )?;

            // The scan does not decode probabilities, so the bit depth is only
            // observable for an *uncompressed* layout-2 block. Recorded when it
            // is free and left alone otherwise; the report says which depths were
            // seen, not which were used.
            record_bit_depth(&mut stats, &mut *reader, &header, &framing)?;

            let emitted = emitted_rows_for(&identity, options)?;
            stats.variants += 1;
            if identity.alleles.len() > 2 {
                stats.multiallelic_sites += 1;
            }
            stats.alts_skipped += (identity.alleles.len() - 1 - emitted) as u64;

            if emitted > 0 {
                let canonical = chromosome::canonical(&identity.chromosome)
                    .ok_or_else(|| {
                        BgenError::Malformed(format!(
                            "{uri}: variant '{}' at {}:{} is on chromosome '{}', which ROAR \
                             cannot partition on",
                            identity.variant_id,
                            identity.chromosome,
                            identity.position,
                            identity.chromosome
                        ))
                    })?
                    .into_owned();

                if current.as_deref() != Some(canonical.as_str()) {
                    if chroms.contains_key(&canonical) {
                        return Err(BgenError::Malformed(format!(
                            "{uri}: chromosome {canonical} reappears after the file moved on to \
                             another chromosome. Each chromosome must occupy one contiguous \
                             block, because a shard's position span is what decides whether it \
                             overlaps another shard. Re-export sorted: \
                             `plink2 --bgen <in> --sort-vars --export bgen-1.2`"
                        )));
                    }
                    chrom_order.push(canonical.clone());
                    chroms.insert(
                        canonical.clone(),
                        ChromAnchors {
                            anchors: Vec::new(),
                            emitted_rows: 0,
                            min_pos: identity.position,
                            max_pos: identity.position,
                            sites: Vec::new(),
                        },
                    );
                    current = Some(canonical.clone());
                }

                let entry = chroms
                    .get_mut(&canonical)
                    .expect("the chromosome entry was just inserted");
                if identity.position < entry.max_pos {
                    return Err(BgenError::Malformed(format!(
                        "{uri}: position {} is below the previous variant's {} on {canonical}. \
                         Positions must be non-decreasing within a chromosome, because a shard \
                         advertises one span per chromosome and an out-of-order variant would \
                         put rows outside it. Re-export sorted: \
                         `plink2 --bgen <in> --sort-vars --export bgen-1.2`",
                        identity.position, entry.max_pos
                    )));
                }
                entry.max_pos = identity.position;

                let alt_indices = emitted_alt_indices(&identity, options);
                if alt_indices.len() != emitted {
                    return Err(BgenError::Malformed(format!(
                        "{uri}: variant '{}' at {} emitted {emitted} row(s) but {} ALT index(es)",
                        identity.variant_id,
                        identity.position,
                        alt_indices.len()
                    )));
                }
                for (row_in_variant, alt_index) in alt_indices.iter().copied().enumerate() {
                    if entry.emitted_rows % stride == 0 {
                        entry.anchors.push(BgenAnchor {
                            byte_offset: offset,
                            alt_to_skip: row_in_variant as u32,
                        });
                    }
                    let ref_allele = identity.alleles[0].clone();
                    let alt_allele = identity.alleles[alt_index + 1].clone();
                    entry.sites.push(EmittedSite {
                        pos: identity.position,
                        id: format!(
                            "{canonical}:{}:{ref_allele}:{alt_allele}",
                            identity.position
                        ),
                        ref_allele,
                        alt_allele,
                    });
                    entry.emitted_rows += 1;
                    stats.rows += 1;
                }
            }

            // Advance past the genotype block to the next variant's identifying
            // data. Computed rather than tracked from the reader's position so a
            // buffered reader cannot drift.
            let block_start =
                offset + identity_bytes(&identity, header.layout, leading_sample_count);
            offset = block_start
                + GenotypeBlockFraming::field_bytes(header.layout, header.compression)
                + framing.compressed_len as u64;

            // A block whose declared length runs past the end of the file is a
            // truncated shard. Caught here rather than at read time because the
            // loop would otherwise exit normally, having already counted the
            // variant: the header's `M` would then match, the plan would succeed,
            // and the chromosome would be committed one variant short of its
            // real contents with a zero exit code.
            if offset > total_len {
                return Err(BgenError::Malformed(format!(
                    "{uri}: the genotype block for the variant at {}:{} declares {} byte(s) \
                     and would end at {offset}, past the file's {total_len}. The shard is \
                     truncated",
                    identity.chromosome, identity.position, framing.compressed_len
                )));
            }
            reader
                .seek(SeekFrom::Start(offset))
                .map_err(|e| BgenError::Truncated {
                    what: format!("seeking past a genotype block in {uri}"),
                    source: e.to_string(),
                })?;
        }

        if stats.variants != u64::from(header.variant_count) {
            return Err(BgenError::Malformed(format!(
                "{uri}: the header declares {} variant(s) but the file holds {}. It was \
                 truncated or rewritten",
                header.variant_count, stats.variants
            )));
        }

        stats.bit_depths.sort_unstable();
        stats.bit_depths.dedup();

        let index = Self {
            uri: uri.clone(),
            layout: header.layout,
            compression: header.compression,
            leading_sample_count,
            sample_count: header.sample_count,
            sample_ids,
            stride,
            chroms,
            chrom_order,
            stats,
            fingerprint,
        };
        debug!(
            "indexed {}: {} variants, {} rows across {} chromosome(s), {} anchors at stride {}",
            index.uri,
            index.stats.variants,
            index.stats.rows,
            index.chrom_order.len(),
            index.total_anchors(),
            index.stride
        );
        Ok(index)
    }

    /// Load a sidecar, returning `Ok(None)` when it cannot be reused.
    ///
    /// A sidecar is a cache, so every reason not to trust one — absent, corrupt,
    /// stale, built for another policy, built at a different stride — resolves to
    /// "rebuild it", never to a failed run.
    pub fn load(
        storage: &dyn StorageBackend,
        sidecar_uri: &str,
        shard: &ShardHandle,
        stride: usize,
        options: &BgenDecodeOptions,
    ) -> BgenResult<Option<Self>> {
        let Some(index) = load_sidecar::<Self>(storage, sidecar_uri).map_err(io_err)? else {
            return Ok(None);
        };
        let expected = capture_fingerprint(shard, options)?;
        if index.fingerprint != expected {
            log_sidecar_rejected(
                &shard.uri(),
                sidecar_uri,
                "was built for a different file, format, or decode policy",
            );
            return Ok(None);
        }
        if index.stride != stride.max(1) {
            log_sidecar_rejected(
                &shard.uri(),
                sidecar_uri,
                &format!(
                    "has stride {} but this run requested {}",
                    index.stride,
                    stride.max(1)
                ),
            );
            return Ok(None);
        }
        // A missing list is the pre-site sidecar shape and is stale. A list
        // that is present must name every emitted row. An empty chromosome
        // has both counts at zero and is not stale.
        let short_sites = index
            .chroms
            .values()
            .any(|entry| entry.sites.len() != entry.emitted_rows);
        if short_sites {
            log_sidecar_rejected(
                &shard.uri(),
                sidecar_uri,
                "has no site key for every emitted row",
            );
            return Ok(None);
        }
        Ok(Some(index))
    }

    /// Write this index as its sidecar.
    pub fn store(&self, storage: &dyn StorageBackend, sidecar_uri: &str) -> BgenResult<()> {
        store_sidecar(self, storage, sidecar_uri).map_err(io_err)
    }

    /// Where to start decoding to reach `ordinal` on `chrom`.
    pub fn seek_hint(&self, chrom: &str, ordinal: usize) -> Option<SeekHint> {
        let entry = self.chroms.get(chrom)?;
        if ordinal >= entry.emitted_rows {
            return None;
        }
        let anchor_index = ordinal / self.stride;
        let anchor = *entry.anchors.get(anchor_index)?;
        Some(SeekHint {
            anchor,
            rows_to_advance: ordinal - anchor_index * self.stride,
        })
    }

    pub fn uri(&self) -> &str {
        &self.uri
    }
    pub fn layout(&self) -> Layout {
        self.layout
    }
    pub fn compression(&self) -> Compression {
        self.compression
    }
    pub fn leading_sample_count(&self) -> bool {
        self.leading_sample_count
    }
    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }
    pub fn embedded_sample_ids(&self) -> Option<&[String]> {
        self.sample_ids.as_deref()
    }
    pub fn stride(&self) -> usize {
        self.stride
    }
    pub fn stats(&self) -> &ScanStats {
        &self.stats
    }
    pub fn fingerprint(&self) -> &SourceFingerprint {
        &self.fingerprint
    }
    pub fn chroms(&self) -> &[String] {
        &self.chrom_order
    }
    pub fn emitted_rows(&self, chrom: &str) -> usize {
        self.chroms
            .get(chrom)
            .map(ChromAnchors::emitted_rows)
            .unwrap_or(0)
    }
    /// Emitted-row identities for `chrom`, in ordinal order.
    ///
    /// `None` when the chromosome is absent. An empty slice means the
    /// chromosome was indexed with no emitted rows, or the index was built
    /// without site keys (a test fixture). A scan-built index has one site per
    /// emitted row.
    pub fn emitted_sites(&self, chrom: &str) -> Option<&[EmittedSite]> {
        self.chroms.get(chrom).map(ChromAnchors::sites)
    }
    pub fn pos_span(&self, chrom: &str) -> Option<(u32, u32)> {
        self.chroms.get(chrom).map(ChromAnchors::pos_span)
    }
    pub fn total_emitted_rows(&self) -> usize {
        self.chroms.values().map(ChromAnchors::emitted_rows).sum()
    }
    pub fn total_anchors(&self) -> usize {
        self.chroms.values().map(ChromAnchors::anchor_count).sum()
    }
}

/// How many ROAR rows a variant yields under `options`.
///
/// **This must stay a pure function of the identifying data.** The anchor table
/// counts what it returns, and a reader that disagreed would seek to
/// arithmetically valid ordinals pointing at the wrong variants, with nothing
/// anywhere reporting it.
pub fn emitted_rows_for(
    identity: &VariantIdentity,
    options: &BgenDecodeOptions,
) -> BgenResult<usize> {
    use crate::semantics::SymbolicAllelePolicy;
    use empiroar_core::genotype_calling::is_literal_bases;

    let mut emitted = 0usize;
    for (index, allele) in identity.alleles.iter().enumerate() {
        let storable = is_literal_bases(allele);
        if index == 0 {
            // A non-literal REF makes every ALT at this site unstorable, because
            // the row identity and the allele column both need it.
            if !storable {
                return match options.symbolic_allele {
                    SymbolicAllelePolicy::Skip => Ok(0),
                    SymbolicAllelePolicy::Error => Err(BgenError::Unrepresentable {
                        what: format!(
                            "variant '{}' at {}:{} has REF '{}', which is not a literal base \
                             string",
                            identity.variant_id, identity.chromosome, identity.position, allele
                        ),
                        remedy: "Pass --bgen-symbolic-allele skip to drop such sites.".to_string(),
                    }),
                };
            }
            continue;
        }
        if storable {
            emitted += 1;
        } else if options.symbolic_allele == SymbolicAllelePolicy::Error {
            return Err(BgenError::Unrepresentable {
                what: format!(
                    "variant '{}' at {}:{} has ALT '{}', which is not a literal base string",
                    identity.variant_id, identity.chromosome, identity.position, allele
                ),
                remedy: "Pass --bgen-symbolic-allele skip to drop such alleles.".to_string(),
            });
        }
    }
    Ok(emitted)
}

/// The ALT indices a variant emits, in order.
pub fn emitted_alt_indices(identity: &VariantIdentity, options: &BgenDecodeOptions) -> Vec<usize> {
    use empiroar_core::genotype_calling::is_literal_bases;
    let _ = options;
    if !is_literal_bases(&identity.alleles[0]) {
        return Vec::new();
    }
    identity
        .alleles
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, allele)| is_literal_bases(allele))
        .map(|(index, _)| index - 1)
        .collect()
}

/// Bytes the identifying data occupies, so the scan can compute the next offset
/// without trusting a buffered reader's position.
fn identity_bytes(identity: &VariantIdentity, layout: Layout, leading_sample_count: bool) -> u64 {
    let mut bytes = 0u64;
    if leading_sample_count {
        bytes += 4;
    }
    bytes += 2 + identity.variant_id.len() as u64;
    bytes += 2 + identity.rsid.len() as u64;
    bytes += 2 + identity.chromosome.len() as u64;
    bytes += 4; // position
    if layout == Layout::V2 {
        bytes += 2; // allele count
    }
    for allele in &identity.alleles {
        bytes += 4 + allele.len() as u64;
    }
    bytes
}

/// Whether this shard writes the v1.1 per-variant sample-count field.
///
/// Layout 2 never does. Layout 1 is specified to, but writers disagree, so the
/// first four bytes of the first variant are compared against `N`: a match means
/// the field is present. The probe is done once and its answer applied to every
/// block, because a per-variant guess could differ between two variants and
/// desynchronise the scan halfway through a file.
fn probe_leading_sample_count(
    reader: &mut (impl Read + Seek + ?Sized),
    header: &BgenHeader,
) -> BgenResult<bool> {
    if header.layout != Layout::V1 {
        return Ok(false);
    }
    reader
        .seek(SeekFrom::Start(header.first_variant_offset))
        .map_err(|e| BgenError::Truncated {
            what: "seeking to probe the layout-1 variant framing".into(),
            source: e.to_string(),
        })?;
    let mut bytes = [0u8; 4];
    match reader.read_exact(&mut bytes) {
        Ok(()) => Ok(u32::from_le_bytes(bytes) == header.sample_count),
        // A header-only file has no variant to probe; the answer cannot matter.
        Err(_) => Ok(false),
    }
}

/// Record an uncompressed layout-2 block's bit depth without decoding it.
fn record_bit_depth(
    stats: &mut ScanStats,
    reader: &mut (impl Read + Seek + ?Sized),
    header: &BgenHeader,
    framing: &GenotypeBlockFraming,
) -> BgenResult<()> {
    if header.layout != Layout::V2 || header.compression != Compression::None {
        return Ok(());
    }
    // 4 (N) + 2 (K) + 1 + 1 + N + 1 (phased) = the byte before `B`.
    let skip = 9u64 + u64::from(header.sample_count);
    if (framing.uncompressed_len as u64) < skip + 1 {
        return Ok(());
    }
    let here = reader.stream_position().map_err(|e| BgenError::Truncated {
        what: "reading a block's bit depth".into(),
        source: e.to_string(),
    })?;
    reader
        .seek(SeekFrom::Start(here + skip))
        .map_err(|e| BgenError::Truncated {
            what: "reading a block's bit depth".into(),
            source: e.to_string(),
        })?;
    let mut byte = [0u8; 1];
    let read = reader.read_exact(&mut byte);
    reader
        .seek(SeekFrom::Start(here))
        .map_err(|e| BgenError::Truncated {
            what: "restoring position after reading a bit depth".into(),
            source: e.to_string(),
        })?;
    if read.is_ok() {
        stats.bit_depths.push(byte[0]);
    }
    Ok(())
}

fn capture_fingerprint(
    shard: &ShardHandle,
    options: &BgenDecodeOptions,
) -> BgenResult<SourceFingerprint> {
    SourceFingerprint::capture(
        shard,
        SIDECAR_FORMAT_TAG,
        SIDECAR_FORMAT_VERSION,
        options.policy_fingerprint(),
    )
    .map_err(io_err)
}

fn io_err(error: io::Error) -> BgenError {
    BgenError::Malformed(error.to_string())
}
