//! Turning a glob of shards into one addressable cohort.
//!
//! # The contract on the input
//!
//! A glob names **shards of one cohort**: the same samples, in the same column
//! order, partitioning the genome between them. That is the shape imputation
//! pipelines and reference panels ship in. What it is *not* is a way to merge
//! two cohorts — ROAR genotypes are roaring bitmaps over one master sample
//! order, so a shard whose columns are a permutation of another's would corrupt
//! every genotype in it if concatenated blindly.
//!
//! The cohort rules themselves live in `empiroar_genotype_io::cohort`, shared
//! with VCF. What is BGEN-shaped here is the sample-identity question below and
//! the remedies the errors name.
//!
//! # Where sample identity comes from
//!
//! A BGEN may embed its sample identifiers or leave them out entirely. When they
//! are absent, a companion Oxford `.sample` supplies them — and then the
//! cross-shard order is **assumed, not verified**, because the shards carry
//! nothing to compare against. That fact is carried into the ingest report
//! rather than left implicit.

use std::error;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use empiroar_core::hard_call_rule::{HardCallRule, HardCallRuleError, SourceField};
use empiroar_genotype_io::cohort::{self, CohortError, CohortLayout, CohortShard, ShardSpan};
use empiroar_genotype_io::sidecar::{sidecar_uri_for, working_dir_sidecar_for, SidecarPolicy};
use empiroar_storage::shard_glob::expand_shard_glob;
use empiroar_storage::shard_reader::{
    open_shard, RemoteAccess, ShardHandle, DEFAULT_READ_BLOCK_BYTES,
};
use empiroar_storage::StorageBackend;
use log::{debug, info, warn};
use rayon::prelude::*;

use crate::error::BgenError;
use crate::report::SampleIdentitySource;
use crate::sample_file::parse_sample_file;
use crate::scan::{BgenShardIndex, ScanStats};
use crate::semantics::{resolve_hard_calls, BgenDecodeOptions, CallRule};

/// Suffixes a BGEN glob accepts.
pub const BGEN_EXTENSIONS: &[&str] = &["bgen"];

/// Everything the planner needs beyond the glob itself.
#[derive(Debug, Clone)]
pub struct BgenPlanOptions {
    /// Decoding policy. Part of every sidecar fingerprint, because it changes
    /// which rows come out.
    pub decode: BgenDecodeOptions,
    /// Anchor spacing. Set to the run's `rows_per_batch` so every ordinal the
    /// parquet writer requests lands on an exact anchor.
    pub stride: usize,
    pub sidecar: SidecarPolicy,
    pub remote_access: RemoteAccess,
    pub read_block_bytes: usize,
    /// Scratch space for staged shards and for sidecars that cannot be written
    /// beside their shard.
    pub working_dir: Option<PathBuf>,
    /// An Oxford `.sample` file, required when the shards embed no identifiers.
    pub sample_file: Option<String>,
}

impl Default for BgenPlanOptions {
    fn default() -> Self {
        Self {
            decode: BgenDecodeOptions::default(),
            stride: 1000,
            sidecar: SidecarPolicy::default(),
            remote_access: RemoteAccess::default(),
            read_block_bytes: DEFAULT_READ_BLOCK_BYTES,
            working_dir: None,
            sample_file: None,
        }
    }
}

/// One shard with its anchor table.
#[derive(Debug, Clone)]
pub struct IndexedShard {
    pub handle: ShardHandle,
    pub index: BgenShardIndex,
}

impl IndexedShard {
    pub fn uri(&self) -> &str {
        self.index.uri()
    }
}

impl CohortShard for IndexedShard {
    fn uri(&self) -> &str {
        self.index.uri()
    }
    fn sample_ids(&self) -> &[String] {
        // Only meaningful for shards that embed identifiers. A cohort without
        // them is validated on sample *count* instead, before this is consulted.
        self.index.embedded_sample_ids().unwrap_or(&[])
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
pub struct BgenIngestPlan {
    sample_ids: Vec<String>,
    sample_identity: SampleIdentitySource,
    shards: Vec<IndexedShard>,
    layout: CohortLayout,
    decode: BgenDecodeOptions,
    hard_calls: HardCallRule,
    call_rule: CallRule,
    stats: ScanStats,
}

impl BgenIngestPlan {
    /// Expand `pattern`, index every shard, and validate the cohort.
    ///
    /// The hard-call rule is checked first, before anything is listed or
    /// opened. Shards are indexed in parallel: the cost is one sequential read each, and
    /// a thousand-shard cohort would otherwise serialize the entire ingest
    /// behind its own planning phase.
    ///
    /// A remote pattern lists through `empiroar_storage::expand_shard_glob`,
    /// which consumes the process's accepted storage policy; local patterns
    /// never consult it.
    pub fn build(
        pattern: &str,
        options: &BgenPlanOptions,
        storage: &Arc<dyn StorageBackend>,
    ) -> Result<Self, BgenPlanError> {
        let hard_calls = configure_hard_calls(&options.decode, pattern)?;
        let uris =
            expand_shard_glob(pattern, BGEN_EXTENSIONS).map_err(|e| BgenPlanError::Glob {
                pattern: pattern.to_string(),
                message: e.to_string(),
            })?;
        if uris.is_empty() {
            return Err(BgenPlanError::NoShards {
                pattern: pattern.to_string(),
            });
        }
        info!(
            "planning BGEN ingest: {} shard(s) matched {pattern}",
            uris.len()
        );

        let shards = uris
            .par_iter()
            .map(|uri| index_one_shard(uri, options, storage))
            .collect::<Result<Vec<_>, _>>()?;

        let sample_file_ids = match options.sample_file.as_deref() {
            Some(path) => Some(read_sample_file(path, storage)?),
            None => None,
        };

        Self::from_indexed(shards, options, sample_file_ids, hard_calls)
    }

    /// Validate and lay out shards that are already indexed under `hard_calls`.
    fn from_indexed(
        shards: Vec<IndexedShard>,
        options: &BgenPlanOptions,
        sample_file_ids: Option<Vec<String>>,
        hard_calls: HardCallRule,
    ) -> Result<Self, BgenPlanError> {
        validate_decode_policy(&shards, &options.decode)?;
        let (sample_ids, sample_identity) = resolve_sample_identity(&shards, sample_file_ids)?;
        let layout = CohortLayout::build(&shards).map_err(BgenPlanError::from)?;

        let total_rows = layout.total_rows();
        if total_rows == 0 {
            return Err(BgenPlanError::NoVariants {
                shard_count: shards.len(),
            });
        }

        let mut stats = ScanStats::default();
        for shard in &shards {
            let s = shard.index.stats();
            stats.variants += s.variants;
            stats.rows += s.rows;
            stats.multiallelic_sites += s.multiallelic_sites;
            stats.alts_skipped += s.alts_skipped;
            stats.bit_depths.extend_from_slice(&s.bit_depths);
        }
        stats.bit_depths.sort_unstable();
        stats.bit_depths.dedup();

        if stats.alts_skipped > 0 {
            warn!(
                "{} ALT allele(s) were dropped because they are not literal base strings",
                stats.alts_skipped
            );
        }
        if sample_identity == SampleIdentitySource::SampleFile && shards.len() > 1 {
            warn!(
                "sample identifiers came from a .sample file and the shards embed none, so the \
                 cross-shard sample order is assumed rather than verified. If the shards were \
                 written from different sample orders, every genotype in this dataset will be \
                 wrong."
            );
        }
        info!(
            "planned {} row(s) across {} chromosome(s) and {} sample(s)",
            total_rows,
            layout.chromosomes().len(),
            sample_ids.len()
        );

        Ok(Self {
            sample_ids,
            sample_identity,
            shards,
            layout,
            decode: options.decode.clone(),
            hard_calls,
            call_rule: CallRule::of(hard_calls.choice()),
            stats,
        })
    }

    /// Sample IDs in column order — the order every ROAR bitmap indexes.
    pub fn sample_ids(&self) -> &[String] {
        &self.sample_ids
    }
    /// Where those identifiers came from.
    pub fn sample_identity(&self) -> SampleIdentitySource {
        self.sample_identity
    }
    pub fn shards(&self) -> &[IndexedShard] {
        &self.shards
    }
    pub fn chromosomes(&self) -> &[String] {
        self.layout.chromosomes()
    }
    pub fn rows_per_chrom(&self, chrom: &str) -> usize {
        self.layout.rows_per_chrom(chrom)
    }
    pub fn spans(&self, chrom: &str) -> &[ShardSpan] {
        self.layout.spans(chrom)
    }
    /// The span answering for a cohort-level ordinal. A batch can straddle a
    /// shard boundary, so a reader needs the extent and not merely the index.
    pub fn locate_span(&self, chrom: &str, ordinal: usize) -> Option<ShardSpan> {
        self.layout.locate_span(chrom, ordinal)
    }
    /// Position span per chromosome, for the write planner's overlap check.
    pub fn pos_span(&self, chrom: &str) -> Option<(u32, u32)> {
        self.layout.pos_span(&self.shards, chrom)
    }
    /// Emitted-row identities for `chrom` when this plan is a single shard.
    ///
    /// A multi-shard cohort concatenates shards on the variant axis, so a
    /// shard-local site list is not the cohort ordinal space. Sample-axis
    /// concat opens one plan per file and uses this list as the join key
    /// without decoding probabilities.
    pub fn emitted_sites(&self, chrom: &str) -> Option<&[crate::scan::EmittedSite]> {
        if self.shards.len() != 1 {
            return None;
        }
        self.shards[0].index.emitted_sites(chrom)
    }
    pub fn stats(&self) -> &ScanStats {
        &self.stats
    }
    /// The decode options every shard here was indexed under.
    ///
    /// A reader must decode with exactly these: the anchor table counts emitted
    /// rows, and how many rows a variant emits is a function of them.
    pub fn decode_options(&self) -> &BgenDecodeOptions {
        &self.decode
    }
    /// The rule every call in this cohort is made by.
    pub fn hard_calls(&self) -> HardCallRule {
        self.hard_calls
    }
    /// [`Self::hard_calls`] as the decoder applies it.
    pub fn call_rule(&self) -> CallRule {
        self.call_rule
    }
}

/// The rule `decode` names, checked once per plan before any shard is opened.
///
/// No rule is refused with the rules a BGEN can supply, `file` because a BGEN
/// stores no hard calls, and a rule read from any other field because a BGEN
/// has none.
fn configure_hard_calls(
    decode: &BgenDecodeOptions,
    input: &str,
) -> Result<HardCallRule, BgenPlanError> {
    if let Some(given) = decode.hard_calls {
        if given.read_field(input)? != SourceField::Probabilities {
            return Err(BgenPlanError::HardCallField {
                input: input.to_owned(),
                rule: given,
            });
        }
    }
    Ok(resolve_hard_calls(
        input,
        decode.hard_calls.map(|rule| rule.choice()),
    )?)
}

/// Establish the cohort's sample list, and say where it came from.
///
/// Embedded identifiers win when present and are cross-checked against a
/// supplied `.sample`; a disagreement is refused rather than resolved, because
/// there is no basis for preferring one over the other and guessing wrong
/// mislabels every sample.
fn resolve_sample_identity(
    shards: &[IndexedShard],
    sample_file_ids: Option<Vec<String>>,
) -> Result<(Vec<String>, SampleIdentitySource), BgenPlanError> {
    let embedded = shards
        .iter()
        .all(|shard| shard.index.embedded_sample_ids().is_some());

    if embedded {
        let ids = cohort::validate_sample_sets(shards).map_err(BgenPlanError::from)?;
        if let Some(from_file) = sample_file_ids {
            if from_file != ids {
                return Err(BgenPlanError::SampleFileDisagrees {
                    embedded_count: ids.len(),
                    file_count: from_file.len(),
                    first_difference: first_difference(&ids, &from_file),
                });
            }
        }
        return Ok((ids, SampleIdentitySource::Embedded));
    }

    let Some(ids) = sample_file_ids else {
        return Err(BgenPlanError::NoSampleIdentifiers {
            shard_uri: shards
                .iter()
                .find(|s| s.index.embedded_sample_ids().is_none())
                .map(|s| s.uri().to_string())
                .unwrap_or_default(),
        });
    };

    // Without embedded identifiers the only checkable invariant is the width.
    for shard in shards {
        if shard.index.sample_count() as usize != ids.len() {
            return Err(BgenPlanError::SampleCountMismatch {
                shard_uri: shard.uri().to_string(),
                shard_count: shard.index.sample_count() as usize,
                file_count: ids.len(),
            });
        }
    }
    Ok((ids, SampleIdentitySource::SampleFile))
}

fn first_difference(a: &[String], b: &[String]) -> Option<(usize, String, String)> {
    a.iter()
        .zip(b.iter())
        .position(|(x, y)| x != y)
        .map(|index| (index + 1, a[index].clone(), b[index].clone()))
}

/// Every shard's anchors must have been counted under the plan's own policy.
///
/// [`BgenShardIndex::load`] already refuses a sidecar built under another
/// policy, so this only fires for an index built some other way. It is checked
/// anyway because the failure it prevents is silent.
fn validate_decode_policy(
    shards: &[IndexedShard],
    decode: &BgenDecodeOptions,
) -> Result<(), BgenPlanError> {
    let expected = decode.policy_fingerprint();
    for shard in shards {
        let found = &shard.index.fingerprint().policy;
        if *found != expected {
            return Err(BgenPlanError::DecodePolicyMismatch {
                shard_uri: shard.uri().to_string(),
                expected,
                found: found.clone(),
            });
        }
    }
    Ok(())
}

/// Index one shard, preferring a valid sidecar and writing one when allowed.
fn index_one_shard(
    uri: &str,
    options: &BgenPlanOptions,
    storage: &Arc<dyn StorageBackend>,
) -> Result<IndexedShard, BgenPlanError> {
    let handle = open_shard(
        uri,
        storage,
        options.remote_access,
        options.read_block_bytes,
        options.working_dir.as_deref(),
    )
    .map_err(|e| BgenPlanError::io(uri, e.to_string()))?;

    let sidecar = sidecar_uri_for(uri);
    // Both places a sidecar can legitimately be, in preference order. The
    // working-directory copy is not an afterthought: for a read-only input mount
    // it is the *only* place one can exist, so a load that only looked beside the
    // shard would re-scan every run while writing a cache nobody reads.
    let fallback = options
        .working_dir
        .as_deref()
        .map(|dir| working_dir_sidecar_for(dir, uri));
    if options.sidecar.reads() {
        for candidate in std::iter::once(&sidecar).chain(fallback.iter()) {
            let cached = BgenShardIndex::load(
                storage.as_ref(),
                candidate,
                &handle,
                options.stride,
                &options.decode,
            )
            .map_err(|e| BgenPlanError::io(uri, e.to_string()))?;
            if let Some(index) = cached {
                debug!("reusing index sidecar {candidate}");
                return Ok(IndexedShard { handle, index });
            }
        }
    }

    let index = BgenShardIndex::build(&handle, options.stride, &options.decode)
        .map_err(|e| BgenPlanError::io(uri, e.to_string()))?;

    if options.sidecar.writes() {
        store_index(&index, &sidecar, options, storage)?;
    }
    Ok(IndexedShard { handle, index })
}

/// Write a sidecar beside its shard, falling back to the working directory.
///
/// A read-only input mount is the common case here, not an exception, so `Auto`
/// degrades to a warning. `Write` was asked for explicitly and errors, because a
/// pipeline that says "index once" needs to know it did not.
fn store_index(
    index: &BgenShardIndex,
    sidecar: &str,
    options: &BgenPlanOptions,
    storage: &Arc<dyn StorageBackend>,
) -> Result<(), BgenPlanError> {
    let Err(primary) = index.store(storage.as_ref(), sidecar) else {
        return Ok(());
    };

    if let Some(dir) = options.working_dir.as_deref() {
        match store_in_working_dir(index, dir, storage) {
            Ok(path) => {
                debug!("wrote index sidecar to the working directory: {path}");
                return Ok(());
            }
            Err(fallback) => {
                if options.sidecar == SidecarPolicy::Write {
                    return Err(BgenPlanError::SidecarWrite {
                        uri: index.uri().to_string(),
                        message: format!("{primary}; working-directory fallback: {fallback}"),
                    });
                }
                warn!(
                    "could not cache the index for {}: {primary}; working-directory fallback \
                     also failed: {fallback}. Every run will re-scan this shard.",
                    index.uri()
                );
                return Ok(());
            }
        }
    }

    if options.sidecar == SidecarPolicy::Write {
        return Err(BgenPlanError::SidecarWrite {
            uri: index.uri().to_string(),
            message: primary.to_string(),
        });
    }
    warn!(
        "could not cache the index for {}: {primary}. Every run will re-scan this shard.",
        index.uri()
    );
    Ok(())
}

fn store_in_working_dir(
    index: &BgenShardIndex,
    dir: &Path,
    storage: &Arc<dyn StorageBackend>,
) -> Result<String, BgenError> {
    std::fs::create_dir_all(dir)
        .map_err(|e| BgenError::Malformed(format!("could not create {}: {e}", dir.display())))?;
    let fallback = working_dir_sidecar_for(dir, index.uri());
    index.store(storage.as_ref(), &fallback)?;
    Ok(fallback)
}

fn read_sample_file(
    path: &str,
    storage: &Arc<dyn StorageBackend>,
) -> Result<Vec<String>, BgenPlanError> {
    let bytes = storage
        .read_file(path)
        .map_err(|e| BgenPlanError::io(path, e.to_string()))?;
    parse_sample_file(bytes.as_slice()).map_err(|e| BgenPlanError::SampleFile {
        path: path.to_string(),
        message: e.to_string(),
    })
}

/// Why a cohort could not be planned.
#[derive(Debug)]
pub enum BgenPlanError {
    /// The decode names no hard-call rule, or one a BGEN cannot supply.
    HardCalls(HardCallRuleError),
    /// The rule reads a field other than the probabilities.
    HardCallField {
        input: String,
        rule: HardCallRule,
    },
    Glob {
        pattern: String,
        message: String,
    },
    NoShards {
        pattern: String,
    },
    Io {
        uri: String,
        message: String,
    },
    SidecarWrite {
        uri: String,
        message: String,
    },
    SampleFile {
        path: String,
        message: String,
    },
    /// No shard embeds identifiers and no `.sample` was supplied.
    NoSampleIdentifiers {
        shard_uri: String,
    },
    /// A shard's width disagrees with the `.sample` file's.
    SampleCountMismatch {
        shard_uri: String,
        shard_count: usize,
        file_count: usize,
    },
    /// Embedded identifiers and a supplied `.sample` disagree.
    SampleFileDisagrees {
        embedded_count: usize,
        file_count: usize,
        first_difference: Option<(usize, String, String)>,
    },
    SampleSetMismatch {
        reference_uri: String,
        shard_uri: String,
        reference_count: usize,
        shard_count: usize,
        missing: Vec<String>,
        extra: Vec<String>,
    },
    SampleOrderMismatch {
        reference_uri: String,
        shard_uri: String,
        column: usize,
        expected: String,
        found: String,
    },
    OverlappingSpans {
        chrom: String,
        first_uri: String,
        first_span: (u32, u32),
        second_uri: String,
        second_span: (u32, u32),
    },
    DecodePolicyMismatch {
        shard_uri: String,
        expected: String,
        found: String,
    },
    NoVariants {
        shard_count: usize,
    },
}

impl BgenPlanError {
    fn io(uri: &str, message: String) -> Self {
        Self::Io {
            uri: uri.to_string(),
            message,
        }
    }
}

impl From<HardCallRuleError> for BgenPlanError {
    fn from(error: HardCallRuleError) -> Self {
        Self::HardCalls(error)
    }
}

/// The shared cohort rules, re-told in this crate's vocabulary.
///
/// The facts are identical for every sharded format; only the remedy differs,
/// and it has to: `bcftools sort` cannot rewrite a BGEN.
impl From<CohortError> for BgenPlanError {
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

impl fmt::Display for BgenPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HardCalls(error) => write!(f, "{error}"),
            Self::HardCallField { input, rule } => write!(
                f,
                "hard-call rule {rule} cannot decode {input}: a BGEN file stores genotype \
                 probabilities, so its rules read the probabilities"
            ),
            Self::Glob { pattern, message } => {
                write!(f, "could not expand BGEN pattern '{pattern}': {message}")
            }
            Self::NoShards { pattern } => write!(
                f,
                "BGEN pattern '{pattern}' matched no files. Accepted suffixes: {}",
                BGEN_EXTENSIONS.join(", ")
            ),
            Self::Io { uri, message } => write!(f, "{uri}: {message}"),
            Self::SidecarWrite { uri, message } => write!(
                f,
                "could not write the index sidecar for {uri}: {message}. Use \
                 --bgen-index-cache read-only or off to proceed without one"
            ),
            Self::SampleFile { path, message } => {
                write!(f, "could not read the .sample file {path}: {message}")
            }
            Self::NoSampleIdentifiers { shard_uri } => write!(
                f,
                "{shard_uri} embeds no sample identifiers and no --bgen-sample was given. A \
                 BGEN written with SampleIdentifiers=0 carries no sample names at all, so the \
                 cohort cannot be labelled without a companion Oxford .sample file"
            ),
            Self::SampleCountMismatch {
                shard_uri,
                shard_count,
                file_count,
            } => write!(
                f,
                "{shard_uri} holds {shard_count} sample(s) but the .sample file lists \
                 {file_count}. They must describe the same cohort"
            ),
            Self::SampleFileDisagrees {
                embedded_count,
                file_count,
                first_difference,
            } => {
                write!(
                    f,
                    "the shards' embedded sample identifiers ({embedded_count}) disagree with \
                     the .sample file ({file_count})"
                )?;
                if let Some((column, embedded, from_file)) = first_difference {
                    write!(
                        f,
                        ": at sample {column} the shards say '{embedded}' and the file says \
                         '{from_file}'"
                    )?;
                }
                write!(
                    f,
                    ". Drop --bgen-sample to trust the embedded identifiers, or fix the file"
                )
            }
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
                 sample(s), {shard_uri} has {shard_count}{}{}. A BGEN glob must name shards of \
                 one cohort, not separate cohorts to merge",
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
                 line up exactly. Re-export the shards from one sample order"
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
                 {}-{}. Shards must partition the genome, or the same variant would be written \
                 twice",
                first_span.0, first_span.1, second_span.0, second_span.1
            ),
            Self::DecodePolicyMismatch {
                shard_uri,
                expected,
                found,
            } => write!(
                f,
                "the index for {shard_uri} was built under decode policy '{found}' but this \
                 run's policy is '{expected}'. Anchors count rows after the multiallelic split, \
                 so a different policy makes every ordinal past the first multiallelic site \
                 resolve to the wrong variant. Delete the `.roaridx` sidecars and re-run, or \
                 re-run with the original options"
            ),
            Self::NoVariants { shard_count } => write!(
                f,
                "{shard_count} shard(s) matched but none contained a storable variant. Check \
                 that the input is not header-only and that its chromosomes are recognised"
            ),
        }
    }
}

impl error::Error for BgenPlanError {}

fn format_ids(prefix: &str, ids: &[String]) -> String {
    if ids.is_empty() {
        return String::new();
    }
    format!("{prefix}{}", ids.join(", "))
}
