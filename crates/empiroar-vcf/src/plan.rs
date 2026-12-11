//! Turning a glob of shards into one addressable cohort.
//!
//! # What a plan is for
//!
//! Everything that can be wrong about a *cohort* — rather than about one record
//! — is decided here, before a single parquet byte is written. A mismatched
//! sample list, a permuted one, two shards claiming the same positions: each is
//! a clean pre-write error naming the two files involved. The alternative is
//! discovering it at the metadata commit, after part files are already on disk
//! and a chromosome claim is already staked.
//!
//! # The contract on the input
//!
//! A glob names **shards of one cohort**: the same samples, in the same column
//! order, partitioning the genome between them. That is the shape imputation
//! pipelines and reference panels ship in. What it is *not* is a way to merge
//! two cohorts — ROAR genotypes are roaring bitmaps over one master sample
//! order, so a shard whose columns are a permutation of another's would corrupt
//! every genotype in it if concatenated blindly. Reordering samples is
//! `--optimize-layout`'s job, with its own machinery; doing it implicitly during
//! ingest would hide a malformed cohort instead of reporting it.

use std::error;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use empiroar_core::hard_call_rule::{HardCallChoice, HardCallRule, HardCallRuleError};
use empiroar_genotype_io::cohort::{self, CohortError, CohortLayout, CohortShard};
use empiroar_storage::shard_glob::expand_shard_glob;
use empiroar_storage::StorageBackend;
use log::{debug, info, warn};
use rayon::prelude::*;

use crate::index::{
    sidecar_uri_for, working_dir_sidecar_for, ShardIndex, ShardIndexError, SkipTally,
};
use crate::semantics::VcfDecodeOptions;
use empiroar_storage::shard_reader::{
    open_shard, RemoteAccess, ShardHandle, DEFAULT_READ_BLOCK_BYTES,
};

/// Suffixes a VCF glob accepts, in no significant order.
///
/// Two-part suffixes are listed explicitly because the format is decided by the
/// file's magic bytes, not by its name — these only decide what the glob *looks
/// at*. A `.vcf` that turns out to be bgzipped still reads correctly.
pub const VCF_EXTENSIONS: &[&str] = &["vcf", "vcf.gz", "vcf.bgz", "bcf", "bcf.gz"];

// The caching vocabulary and the cohort rules are format-blind and live in
// `empiroar-genotype-io`; see those modules for why. Re-exported because
// `--vcf-index-cache` is spelled `empiroar_vcf::SidecarPolicy` by `args.rs` and
// by the generated pyo3 config, and because `ShardSpan` is part of this plan's
// own published surface.
pub use empiroar_genotype_io::cohort::ShardSpan;
pub use empiroar_genotype_io::sidecar::SidecarPolicy;

/// Everything the planner needs beyond the glob itself.
#[derive(Debug, Clone)]
pub struct VcfPlanOptions {
    /// Genotype-decoding policy. Part of every sidecar fingerprint, because it
    /// changes how many rows a record yields. Its `hard_calls` is not read: the
    /// plan resolves the rule from [`Self::hard_calls`] and the shards' headers.
    pub decode: VcfDecodeOptions,
    /// The hard-call rule the user chose, if any.
    pub hard_calls: Option<HardCallChoice>,
    /// Anchor spacing. Set to the run's `rows_per_batch` so every ordinal the
    /// parquet writer requests lands on an exact anchor.
    pub stride: usize,
    /// Anchor-cache behaviour.
    pub sidecar: SidecarPolicy,
    /// How remote shard bytes are obtained.
    pub remote_access: RemoteAccess,
    /// Readahead window for ranged reads.
    pub read_block_bytes: usize,
    /// Scratch space for staged shards and for sidecars that cannot be written
    /// beside their shard. The caller owns its lifetime.
    pub working_dir: Option<PathBuf>,
}

impl Default for VcfPlanOptions {
    fn default() -> Self {
        Self {
            decode: VcfDecodeOptions::default(),
            hard_calls: None,
            stride: 1000,
            sidecar: SidecarPolicy::default(),
            remote_access: RemoteAccess::default(),
            read_block_bytes: DEFAULT_READ_BLOCK_BYTES,
            working_dir: None,
        }
    }
}

/// One shard with its anchor table.
#[derive(Debug, Clone)]
pub struct IndexedShard {
    /// How to open the shard's bytes.
    pub handle: ShardHandle,
    /// Its anchor table, either loaded from a sidecar or freshly built.
    pub index: ShardIndex,
}

impl IndexedShard {
    /// The shard's URI, as used in errors and in the deterministic ordering.
    pub fn uri(&self) -> &str {
        self.index.uri()
    }
}

/// What the shared cohort rules need to know about a VCF shard.
impl CohortShard for IndexedShard {
    fn uri(&self) -> &str {
        self.index.uri()
    }

    fn sample_ids(&self) -> &[String] {
        self.index.sample_ids()
    }

    fn chromosomes(&self) -> &[String] {
        self.index.chroms()
    }

    fn rows_for(&self, chrom: &str) -> usize {
        self.index.emitted_rows(chrom)
    }

    fn pos_span(&self, chrom: &str) -> Option<(u32, u32)> {
        self.index.pos_span(chrom)
    }
}

/// A validated, ordinal-addressable cohort.
#[derive(Debug, Clone)]
pub struct VcfIngestPlan {
    sample_ids: Vec<String>,
    shards: Vec<IndexedShard>,
    /// Per chromosome, the shards that carry it, ascending by position, with
    /// their slices of the concatenated ordinal space.
    layout: CohortLayout,
    skipped: SkipTally,
    /// The decode options every shard in this plan was indexed under, with the
    /// hard-call rule every shard resolved to.
    ///
    /// Carried so a reader cannot be constructed with different ones. The anchor
    /// table counts emitted rows, and how many rows a record emits is a function
    /// of these options, so a reader disagreeing with them seeks to arithmetically
    /// valid ordinals that point at the wrong variants — with nothing anywhere to
    /// report it.
    decode: VcfDecodeOptions,
}

impl VcfIngestPlan {
    /// Expand `pattern`, index every shard, and validate the cohort.
    ///
    /// Shards are indexed in parallel: the cost is one sequential read each, and
    /// a thousand-shard cohort would otherwise serialize the entire ingest
    /// behind its own planning phase.
    ///
    /// A remote pattern lists through `empiroar_storage::expand_shard_glob`,
    /// which consumes the process's accepted storage policy; local patterns
    /// never consult it.
    pub fn build(
        pattern: &str,
        options: &VcfPlanOptions,
        storage: &Arc<dyn StorageBackend>,
    ) -> Result<Self, VcfPlanError> {
        let uris = expand_shard_glob(pattern, VCF_EXTENSIONS).map_err(|e| VcfPlanError::Glob {
            pattern: pattern.to_string(),
            message: e.to_string(),
        })?;
        if uris.is_empty() {
            return Err(VcfPlanError::NoShards {
                pattern: pattern.to_string(),
            });
        }
        info!(
            "planning VCF ingest: {} shard(s) matched {pattern}",
            uris.len()
        );

        let shards = uris
            .par_iter()
            .map(|uri| index_one_shard(uri, options, storage))
            .collect::<Result<Vec<_>, _>>()?;

        Self::from_indexed(shards, options)
    }

    /// Validate and lay out shards that are already indexed.
    ///
    /// Separated from [`Self::build`] so the cohort invariants can be tested
    /// without a glob, a storage backend, or files on disk.
    pub fn from_indexed(
        shards: Vec<IndexedShard>,
        options: &VcfPlanOptions,
    ) -> Result<Self, VcfPlanError> {
        let sample_ids = cohort::validate_sample_sets(&shards).map_err(VcfPlanError::from)?;
        validate_decode_policy(&shards, options)?;
        let layout = CohortLayout::build(&shards).map_err(VcfPlanError::from)?;

        let total_rows = layout.total_rows();
        if total_rows == 0 {
            return Err(VcfPlanError::NoVariants {
                shard_count: shards.len(),
            });
        }
        let hard_calls = cohort_hard_calls(&shards, options.hard_calls)?;

        let mut skipped = SkipTally::default();
        for shard in &shards {
            let s = shard.index.skipped();
            skipped.not_first_alt += s.not_first_alt;
            skipped.symbolic_alt += s.symbolic_alt;
            skipped.unknown_contig += s.unknown_contig;
        }
        if skipped.total() > 0 {
            warn!(
                "{} ALT allele(s) dropped by policy: {} beyond the first ALT, {} symbolic, \
                 {} on unrecognised contigs",
                skipped.total(),
                skipped.not_first_alt,
                skipped.symbolic_alt,
                skipped.unknown_contig
            );
        }
        info!(
            "planned {} row(s) across {} chromosome(s) and {} sample(s)",
            total_rows,
            layout.chromosomes().len(),
            sample_ids.len()
        );
        debug!("stride {} anchors per chromosome block", options.stride);

        Ok(Self {
            sample_ids,
            shards,
            layout,
            skipped,
            decode: VcfDecodeOptions {
                hard_calls,
                ..options.decode.clone()
            },
        })
    }

    /// Sample IDs in VCF column order — the order every ROAR bitmap indexes.
    pub fn sample_ids(&self) -> &[String] {
        &self.sample_ids
    }

    /// Every shard, in the order the glob resolved them.
    pub fn shards(&self) -> &[IndexedShard] {
        &self.shards
    }

    /// Chromosomes present, in canonical sort order.
    pub fn chromosomes(&self) -> &[String] {
        self.layout.chromosomes()
    }

    /// Cohort-level row count for `chrom`, after the multiallelic split.
    pub fn rows_per_chrom(&self, chrom: &str) -> usize {
        self.layout.rows_per_chrom(chrom)
    }

    /// The shards carrying `chrom`, ascending by position.
    pub fn spans(&self, chrom: &str) -> &[ShardSpan] {
        self.layout.spans(chrom)
    }

    /// The span answering for a cohort-level ordinal.
    ///
    /// A batch can straddle a shard boundary, so a reader needs the span's whole
    /// extent and not merely which shard it is — which is why this is public
    /// alongside [`Self::locate`].
    pub fn locate_span(&self, chrom: &str, ordinal: usize) -> Option<ShardSpan> {
        self.layout.locate_span(chrom, ordinal)
    }

    /// Which shard answers for a cohort-level ordinal, and its shard-local
    /// ordinal.
    pub fn locate(&self, chrom: &str, ordinal: usize) -> Option<(usize, usize)> {
        let span = self.locate_span(chrom, ordinal)?;
        Some((span.shard, ordinal - span.start))
    }

    /// Position span per chromosome across the whole cohort, for the write
    /// planner's overlap check against an existing dataset.
    pub fn pos_span(&self, chrom: &str) -> Option<(u32, u32)> {
        self.layout.pos_span(&self.shards, chrom)
    }

    /// ALTs deliberately dropped across the cohort, for the conversion report.
    pub fn skipped(&self) -> SkipTally {
        self.skipped
    }

    /// The decode options every shard here was indexed under.
    ///
    /// A reader must decode with exactly these — see the field's own note.
    pub fn decode_options(&self) -> &VcfDecodeOptions {
        &self.decode
    }

    /// The rule every row of this plan is called by, and the field it reads.
    pub fn hard_calls(&self) -> HardCallRule {
        self.decode.hard_calls
    }
}

/// The one rule every shard resolves `choice` to.
///
/// A shard whose header cannot supply the choice is refused with the rules it
/// can. Shards that resolve the same choice to different fields — `dosage` read
/// from `DS` in one and from `GP` in another — are refused naming both, because
/// a dataset is made by one rule from one field.
fn cohort_hard_calls(
    shards: &[IndexedShard],
    choice: Option<HardCallChoice>,
) -> Result<HardCallRule, VcfPlanError> {
    let mut resolved: Option<(&str, HardCallRule)> = None;
    for shard in shards {
        let rule = shard
            .index
            .hard_calls(choice)
            .map_err(VcfPlanError::HardCalls)?;
        match resolved {
            None => resolved = Some((shard.uri(), rule)),
            Some((first_uri, first)) if first != rule => {
                return Err(VcfPlanError::HardCallFieldMismatch {
                    first_uri: first_uri.to_string(),
                    first,
                    second_uri: shard.uri().to_string(),
                    second: rule,
                });
            }
            Some(_) => {}
        }
    }
    resolved
        .map(|(_, rule)| rule)
        .ok_or(VcfPlanError::NoVariants { shard_count: 0 })
}

/// Index one shard, preferring a valid sidecar and writing one when allowed.
fn index_one_shard(
    uri: &str,
    options: &VcfPlanOptions,
    storage: &Arc<dyn StorageBackend>,
) -> Result<IndexedShard, VcfPlanError> {
    let handle = open_shard(
        uri,
        storage,
        options.remote_access,
        options.read_block_bytes,
        options.working_dir.as_deref(),
    )
    .map_err(|e| VcfPlanError::io(uri, e))?;

    let sidecar = sidecar_uri_for(uri);
    // Both places a sidecar can legitimately be, in preference order. The
    // working-directory copy is not an afterthought: for a read-only input mount it
    // is the *only* place one can exist, so a load that only ever looked beside the
    // shard would re-scan every run while dutifully writing a cache nobody reads.
    let fallback = options
        .working_dir
        .as_deref()
        .map(|dir| working_dir_sidecar_for(dir, uri));
    if options.sidecar.reads() {
        for candidate in std::iter::once(&sidecar).chain(fallback.iter()) {
            let cached = ShardIndex::load(
                storage.as_ref(),
                candidate,
                &handle,
                options.stride,
                &options.decode,
                options.hard_calls,
            )
            .map_err(|e| VcfPlanError::io(uri, e))?;
            if let Some(index) = cached {
                debug!("reusing index sidecar {candidate}");
                return Ok(IndexedShard { handle, index });
            }
        }
    }

    let index = ShardIndex::build(&handle, options.stride, &options.decode, options.hard_calls)
        .map_err(|e| match e {
            ShardIndexError::Io(e) => VcfPlanError::io(uri, e),
            ShardIndexError::HardCalls(e) => VcfPlanError::HardCalls(e),
        })?;

    if options.sidecar.writes() {
        store_sidecar(&index, &sidecar, options, storage)?;
    }

    Ok(IndexedShard { handle, index })
}

/// Write a sidecar beside its shard, falling back to the working directory.
///
/// A read-only input mount is the common case here, not an exception, so
/// `Auto` degrades to a warning. `Write` was asked for explicitly and errors,
/// because a pipeline that says "index once" needs to know it did not.
fn store_sidecar(
    index: &ShardIndex,
    sidecar: &str,
    options: &VcfPlanOptions,
    storage: &Arc<dyn StorageBackend>,
) -> Result<(), VcfPlanError> {
    let primary = index.store(storage.as_ref(), sidecar);
    if primary.is_ok() {
        return Ok(());
    }
    let primary_err = primary.unwrap_err();

    if let Some(dir) = options.working_dir.as_deref() {
        match store_in_working_dir(index, dir, storage) {
            Ok(fallback) => {
                debug!("wrote index sidecar to the working directory: {fallback}");
                return Ok(());
            }
            Err(fallback_err) => {
                if options.sidecar == SidecarPolicy::Write {
                    return Err(VcfPlanError::SidecarWrite {
                        uri: index.uri().to_string(),
                        message: format!(
                            "{primary_err}; working-directory fallback: {fallback_err}"
                        ),
                    });
                }
                warn!(
                    "could not cache the index for {}: {primary_err}; \
                     working-directory fallback also failed: {fallback_err}. \
                     Every run will re-scan this shard.",
                    index.uri()
                );
                return Ok(());
            }
        }
    }

    if options.sidecar == SidecarPolicy::Write {
        return Err(VcfPlanError::SidecarWrite {
            uri: index.uri().to_string(),
            message: primary_err.to_string(),
        });
    }
    warn!(
        "could not cache the index for {}: {primary_err}. Every run will re-scan this shard.",
        index.uri()
    );
    Ok(())
}

fn store_in_working_dir(
    index: &ShardIndex,
    dir: &Path,
    storage: &Arc<dyn StorageBackend>,
) -> std::io::Result<String> {
    std::fs::create_dir_all(dir)?;
    // Named by [`working_dir_sidecar_for`], which is also what `index_one_shard`
    // looks for on the way in — the two must agree or the cache is write-only.
    let fallback = working_dir_sidecar_for(dir, index.uri());
    index.store(storage.as_ref(), &fallback)?;
    Ok(fallback)
}

/// Every shard's anchors must have been counted under the plan's own policy.
///
/// [`ShardIndex::load`] already refuses a sidecar built under another policy, so
/// this only fires for an index handed straight to [`VcfIngestPlan::from_indexed`].
/// It is checked anyway because the failure it prevents is silent: the anchor
/// table counts emitted rows, and a different policy emits a different number of
/// them per record, so every ordinal past the first multiallelic site would
/// resolve to the wrong variant while every count still looked plausible.
fn validate_decode_policy(
    shards: &[IndexedShard],
    options: &VcfPlanOptions,
) -> Result<(), VcfPlanError> {
    let expected = options.decode.policy_fingerprint(options.hard_calls);
    for shard in shards {
        let found = &shard.index.fingerprint().policy;
        if *found != expected {
            return Err(VcfPlanError::DecodePolicyMismatch {
                shard_uri: shard.uri().to_string(),
                expected,
                found: found.clone(),
            });
        }
    }
    Ok(())
}

/// The shared cohort rules, re-told in this crate's vocabulary.
///
/// The facts are identical for every sharded format; only the remedy differs,
/// and it has to, because `bcftools` cannot rewrite a BGEN.
impl From<CohortError> for VcfPlanError {
    fn from(error: CohortError) -> Self {
        match error {
            CohortError::SampleSetMismatch {
                reference_uri,
                shard_uri,
                reference_count,
                shard_count,
                missing,
                extra,
            } => Self::SampleSetMismatch {
                reference_uri,
                shard_uri,
                reference_count,
                shard_count,
                missing,
                extra,
            },
            CohortError::SampleOrderMismatch {
                reference_uri,
                shard_uri,
                column,
                expected,
                found,
            } => Self::SampleOrderMismatch {
                reference_uri,
                shard_uri,
                column,
                expected,
                found,
            },
            CohortError::OverlappingSpans {
                chrom,
                first_uri,
                first_span,
                second_uri,
                second_span,
            } => Self::OverlappingSpans {
                chrom,
                first_uri,
                first_span,
                second_uri,
                second_span,
            },
        }
    }
}

/// Why a cohort could not be planned.
///
/// Each variant is distinct because each has a different fix, and the plan's
/// whole purpose is to say which one applies before anything is written.
#[derive(Debug)]
pub enum VcfPlanError {
    /// The glob itself could not be expanded.
    Glob {
        /// The pattern as given.
        pattern: String,
        /// The underlying failure.
        message: String,
    },
    /// A shard's index was built under different decode options.
    DecodePolicyMismatch {
        /// The offending shard.
        shard_uri: String,
        /// The plan's own policy fingerprint.
        expected: String,
        /// The fingerprint the index carries.
        found: String,
    },
    /// The glob expanded to nothing.
    NoShards {
        /// The pattern as given.
        pattern: String,
    },
    /// A shard could not be opened, read, or indexed.
    Io {
        /// The shard involved.
        uri: String,
        /// The underlying failure, already carrying the record number when the
        /// failure was record-level.
        message: String,
    },
    /// A sidecar could not be written under [`SidecarPolicy::Write`].
    SidecarWrite {
        /// The shard whose sidecar failed.
        uri: String,
        /// The underlying failure.
        message: String,
    },
    /// Two shards carry different samples.
    SampleSetMismatch {
        /// The shard whose sample list is treated as the cohort's.
        reference_uri: String,
        /// The disagreeing shard.
        shard_uri: String,
        /// Sample count in the reference shard.
        reference_count: usize,
        /// Sample count in the disagreeing shard.
        shard_count: usize,
        /// Up to four samples present in the reference but not the shard.
        missing: Vec<String>,
        /// Up to four samples present in the shard but not the reference.
        extra: Vec<String>,
    },
    /// Two shards carry the same samples in different column orders.
    SampleOrderMismatch {
        /// The shard whose sample order is treated as the cohort's.
        reference_uri: String,
        /// The disagreeing shard.
        shard_uri: String,
        /// 1-based sample column where they first differ.
        column: usize,
        /// The sample the reference has there.
        expected: String,
        /// The sample the shard has there.
        found: String,
    },
    /// Two shards claim overlapping positions on one chromosome.
    OverlappingSpans {
        /// The chromosome involved.
        chrom: String,
        /// The earlier shard.
        first_uri: String,
        /// Its inclusive position span.
        first_span: (u32, u32),
        /// The overlapping shard.
        second_uri: String,
        /// Its inclusive position span.
        second_span: (u32, u32),
    },
    /// The glob matched shards, but none carried a storable variant.
    NoVariants {
        /// How many shards were examined.
        shard_count: usize,
    },
    /// A shard cannot supply the hard-call choice, or none was made for a
    /// shard that needs one.
    HardCalls(HardCallRuleError),
    /// Two shards resolved one hard-call choice to different fields.
    HardCallFieldMismatch {
        /// The first shard, in glob order.
        first_uri: String,
        /// The rule it resolved to.
        first: HardCallRule,
        /// The first shard that resolved to another field.
        second_uri: String,
        /// The rule that shard resolved to.
        second: HardCallRule,
    },
}

impl VcfPlanError {
    fn io(uri: &str, source: std::io::Error) -> Self {
        Self::Io {
            uri: uri.to_string(),
            message: source.to_string(),
        }
    }
}

impl fmt::Display for VcfPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Glob { pattern, message } => {
                write!(f, "could not expand VCF pattern '{pattern}': {message}")
            }
            Self::NoShards { pattern } => write!(
                f,
                "VCF pattern '{pattern}' matched no files. Accepted suffixes: {}",
                VCF_EXTENSIONS.join(", ")
            ),
            // A record-level failure from the index pass already leads with
            // the shard, so it is not named twice.
            Self::Io { uri, message } if message.starts_with(uri.as_str()) => f.write_str(message),
            Self::Io { uri, message } => write!(f, "{uri}: {message}"),
            Self::SidecarWrite { uri, message } => write!(
                f,
                "could not write the index sidecar for {uri}: {message}. Use \
                 --vcf-index-cache read-only or off to proceed without one"
            ),
            Self::SampleSetMismatch {
                reference_uri,
                shard_uri,
                reference_count,
                shard_count,
                missing,
                extra,
            } => write!(
                f,
                "shards do not share a sample set: {reference_uri} has {reference_count} \
                 sample(s), {shard_uri} has {shard_count}{}{}. A VCF glob must name shards \
                 of one cohort, not separate cohorts to merge",
                format_ids(" — missing from the second: ", missing),
                format_ids(" — only in the second: ", extra),
            ),
            Self::SampleOrderMismatch {
                reference_uri,
                shard_uri,
                column,
                expected,
                found,
            } => write!(
                f,
                "shards carry the same samples in different column orders: at sample column \
                 {column}, {reference_uri} has '{expected}' but {shard_uri} has '{found}'. \
                 Genotypes are stored as bitmaps over one sample order, so the columns must \
                 line up exactly. Re-order with `bcftools view -S <samples.txt>`; sample \
                 re-ordering for query performance is a separate concern (--optimize-layout)"
            ),
            Self::OverlappingSpans {
                chrom,
                first_uri,
                first_span,
                second_uri,
                second_span,
            } => write!(
                f,
                "shards overlap on {chrom}: {first_uri} covers {}-{} and {second_uri} covers \
                 {}-{}. Shards must partition the genome, or the same variant would be \
                 written twice",
                first_span.0, first_span.1, second_span.0, second_span.1
            ),
            Self::DecodePolicyMismatch {
                shard_uri,
                expected,
                found,
            } => write!(
                f,
                "the index for {shard_uri} was built under decode policy '{found}' but this \
                 run's policy is '{expected}'. Anchors count rows after the multiallelic \
                 split, so a different policy makes every ordinal past the first \
                 multiallelic site resolve to the wrong variant. Delete the `.roaridx` \
                 sidecars and re-run, or re-run with the original options"
            ),
            Self::NoVariants { shard_count } => write!(
                f,
                "{shard_count} shard(s) matched but none contained a storable variant. \
                 Check that the input is not header-only and that its contigs are \
                 recognised chromosomes"
            ),
            Self::HardCalls(error) => error.fmt(f),
            Self::HardCallFieldMismatch {
                first_uri,
                first,
                second_uri,
                second,
            } => write!(
                f,
                "shards read different fields for one hard-call rule: {first_uri} is called \
                 by {first} and {second_uri} by {second}. A dataset is made by one rule from \
                 one field; give the shards the same FORMAT fields, or convert them separately"
            ),
        }
    }
}

impl error::Error for VcfPlanError {}

fn format_ids(prefix: &str, ids: &[String]) -> String {
    if ids.is_empty() {
        return String::new();
    }
    format!("{prefix}{}", ids.join(", "))
}
