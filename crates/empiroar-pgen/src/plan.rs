//! Turning a glob of `.pgen` filesets into one addressable cohort.
//!
//! # The contract on the input
//!
//! A glob names **shards of one cohort**: the same samples, in the same column
//! order, partitioning the genome between them. The cohort rules themselves are
//! shared with VCF and BGEN in `empiroar_genotype_io::cohort`; what is
//! PGEN-shaped here is that a shard is three files rather than one, and that the
//! remedies its errors name are `plink2` invocations.
//!
//! # Why there is no sidecar and no scan pass
//!
//! Planning a VCF or BGEN cohort means reading every shard end to end to find
//! out where its variants are. Planning a PGEN cohort means reading each
//! shard's header, which already says. The `.pvar` is streamed once — it is
//! text, so there is no other way to learn the chromosome layout — but only its
//! anchors and spans are kept, not its contents.

use std::error;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use empiroar_core::hard_call_rule::{HardCallChoice, HardCallRule, HardCallRuleError};
use empiroar_genotype_io::cohort::{self, CohortError, CohortLayout, CohortShard, ShardSpan};
use empiroar_storage::shard_glob::expand_shard_glob;
use empiroar_storage::shard_reader::{
    open_shard, RemoteAccess, ShardHandle, DEFAULT_READ_BLOCK_BYTES,
};
use empiroar_storage::StorageBackend;
use log::{info, warn};
use rayon::prelude::*;

use crate::error::PgenError;
use crate::header::{DatasetDimensions, PgenHeader};
use crate::psam::read_psam;
use crate::pvar::PvarIndex;

/// Suffixes a PGEN glob accepts.
pub const PGEN_EXTENSIONS: &[&str] = &["pgen"];

/// Everything the planner needs beyond the glob itself.
#[derive(Debug, Clone)]
pub struct PgenPlanOptions {
    /// How remote bytes are obtained. Ranged by default, so a cohort larger
    /// than local disk still reads.
    pub remote_access: RemoteAccess,
    /// Readahead window for ranged reads.
    pub read_block_bytes: usize,
    /// Scratch space for staged shards.
    pub working_dir: Option<PathBuf>,
    /// An explicit `.pvar`, when it is not the `.pgen`'s own stem.
    pub pvar: Option<String>,
    /// An explicit `.psam`, when it is not the `.pgen`'s own stem.
    pub psam: Option<String>,
    /// `--hard-calls`, resolved against each shard's header.
    pub hard_calls: Option<HardCallChoice>,
}

impl Default for PgenPlanOptions {
    fn default() -> Self {
        Self {
            remote_access: RemoteAccess::default(),
            read_block_bytes: DEFAULT_READ_BLOCK_BYTES,
            working_dir: None,
            pvar: None,
            psam: None,
            hard_calls: None,
        }
    }
}

/// One `.pgen` with its two companions.
#[derive(Debug, Clone)]
pub struct PgenShard {
    pub handle: ShardHandle,
    pub pvar_handle: ShardHandle,
    pub header: PgenHeader,
    pub pvar: PvarIndex,
    sample_ids: Vec<String>,
}

impl PgenShard {
    /// Open one fileset: read its `.psam`, index its `.pvar`, and parse the
    /// `.pgen` header against both.
    ///
    /// Separate from [`PgenIngestPlan::build`] so a shard can be opened over any
    /// storage backend without going through glob expansion — which is what
    /// makes the ranged-read behaviour testable against a recording backend.
    pub fn open(
        handle: ShardHandle,
        pvar_handle: ShardHandle,
        psam_handle: &ShardHandle,
    ) -> Result<Self, PgenPlanError> {
        let uri = handle.uri();
        let psam_uri = psam_handle.uri();
        let sample_ids = read_psam(psam_handle).map_err(|e| PgenPlanError::Companion {
            uri: psam_uri.clone(),
            source: e,
        })?;
        let pvar = PvarIndex::build(&pvar_handle).map_err(|e| PgenPlanError::Companion {
            uri: pvar_handle.uri(),
            source: e,
        })?;

        let file_len = handle
            .len()
            .map_err(|e| PgenPlanError::io(&uri, e.to_string()))?;
        let mut reader = handle
            .open()
            .map_err(|e| PgenPlanError::io(&uri, e.to_string()))?;
        let header = PgenHeader::parse(
            &mut reader,
            file_len,
            DatasetDimensions {
                samples: u32::try_from(sample_ids.len()).map_err(|_| {
                    PgenPlanError::io(
                        &psam_uri,
                        "more samples than a PGEN can address".to_string(),
                    )
                })?,
                variants: pvar.variant_count(),
            },
        )
        .map_err(|e| PgenPlanError::Container {
            uri: uri.clone(),
            source: e,
        })?;

        Ok(Self {
            handle,
            pvar_handle,
            header,
            pvar,
            sample_ids,
        })
    }

    pub fn uri(&self) -> String {
        self.handle.uri()
    }

    fn resolve_hard_calls(
        &self,
        choice: Option<HardCallChoice>,
    ) -> Result<HardCallRule, PgenPlanError> {
        self.header
            .resolve_hard_calls(&self.uri(), choice)
            .map_err(PgenPlanError::HardCalls)
    }
}

impl CohortShard for PgenShard {
    fn uri(&self) -> &str {
        self.pvar.uri()
    }
    fn sample_ids(&self) -> &[String] {
        &self.sample_ids
    }
    fn chromosomes(&self) -> &[String] {
        self.pvar.chromosomes()
    }
    fn rows_for(&self, chrom: &str) -> usize {
        self.pvar.rows_for(chrom)
    }
    fn pos_span(&self, chrom: &str) -> Option<(u32, u32)> {
        self.pvar.pos_span(chrom)
    }
}

/// A validated, ordinal-addressable PGEN cohort.
#[derive(Debug, Clone)]
pub struct PgenIngestPlan {
    sample_ids: Vec<String>,
    shards: Vec<PgenShard>,
    layout: CohortLayout,
    hard_calls: HardCallRule,
}

impl PgenIngestPlan {
    /// Expand `pattern`, open every shard, and validate the cohort.
    ///
    /// A remote pattern lists through `empiroar_storage::expand_shard_glob`,
    /// which consumes the process's accepted storage policy; local patterns
    /// never consult it.
    pub fn build(
        pattern: &str,
        options: &PgenPlanOptions,
        storage: &Arc<dyn StorageBackend>,
    ) -> Result<Self, PgenPlanError> {
        let uris =
            expand_shard_glob(pattern, PGEN_EXTENSIONS).map_err(|e| PgenPlanError::Glob {
                pattern: pattern.to_string(),
                message: e.to_string(),
            })?;
        if uris.is_empty() {
            return Err(PgenPlanError::NoShards {
                pattern: pattern.to_string(),
            });
        }
        if uris.len() > 1 && (options.pvar.is_some() || options.psam.is_some()) {
            return Err(PgenPlanError::ExplicitCompanionsWithGlob {
                shard_count: uris.len(),
            });
        }
        info!(
            "planning PGEN ingest: {} shard(s) matched {pattern}",
            uris.len()
        );

        let shards = uris
            .par_iter()
            .map(|uri| open_one_shard(uri, options, storage))
            .collect::<Result<Vec<_>, _>>()?;

        Self::from_shards(shards, options.hard_calls)
    }

    /// Resolve the hard-call choice against shards that are already open, then
    /// validate and lay them out.
    ///
    /// Separated from [`Self::build`] so the cohort invariants can be tested
    /// without a glob, a storage backend, or files on disk.
    pub fn from_shards(
        shards: Vec<PgenShard>,
        hard_calls: Option<HardCallChoice>,
    ) -> Result<Self, PgenPlanError> {
        // Every shard resolves a choice to the same rule, because a PGEN
        // supplies one field per rule; resolving each is what refuses a shard
        // that carries dosages when no choice was made.
        let mut resolved = None;
        for shard in &shards {
            resolved = Some(shard.resolve_hard_calls(hard_calls)?);
        }
        let hard_calls = resolved.ok_or(PgenPlanError::NoVariants { shard_count: 0 })?;
        let sample_ids = cohort::validate_sample_sets(&shards).map_err(PgenPlanError::from)?;
        let layout = CohortLayout::build(&shards).map_err(PgenPlanError::from)?;

        let total_rows = layout.total_rows();
        if total_rows == 0 {
            return Err(PgenPlanError::NoVariants {
                shard_count: shards.len(),
            });
        }
        info!(
            "planned {} row(s) across {} chromosome(s) and {} sample(s)",
            total_rows,
            layout.chromosomes().len(),
            sample_ids.len()
        );

        Ok(Self {
            sample_ids,
            shards,
            layout,
            hard_calls,
        })
    }

    pub fn sample_ids(&self) -> &[String] {
        &self.sample_ids
    }
    /// The rule every shard's calls are read under.
    pub fn hard_calls(&self) -> HardCallRule {
        self.hard_calls
    }
    pub fn shards(&self) -> &[PgenShard] {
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
    /// Whether any shard's reference alleles are untrusted, which the ingest
    /// report records because nothing in the parquet output would.
    pub fn any_provisional_ref(&self) -> bool {
        self.shards
            .iter()
            .any(|shard| shard.header.provisional_ref() == crate::ProvisionalRef::AllProvisional)
    }
}

/// Derive `X.pvar` and `X.psam` from `X.pgen`, honouring explicit overrides.
fn companion_uri(pgen_uri: &str, extension: &str, explicit: Option<&str>) -> String {
    if let Some(path) = explicit {
        return path.to_string();
    }
    match pgen_uri.strip_suffix(".pgen") {
        Some(stem) => format!("{stem}.{extension}"),
        None => format!("{pgen_uri}.{extension}"),
    }
}

fn open_one_shard(
    uri: &str,
    options: &PgenPlanOptions,
    storage: &Arc<dyn StorageBackend>,
) -> Result<PgenShard, PgenPlanError> {
    let open = |target: &str| {
        open_shard(
            target,
            storage,
            options.remote_access,
            options.read_block_bytes,
            options.working_dir.as_deref(),
        )
        .map_err(|e| PgenPlanError::io(target, e.to_string()))
    };

    let handle = open(uri)?;
    let pvar_uri = companion_uri(uri, "pvar", options.pvar.as_deref());
    let psam_uri = companion_uri(uri, "psam", options.psam.as_deref());

    for (companion, kind) in [(&pvar_uri, "pvar"), (&psam_uri, "psam")] {
        let exists = storage
            .file_exists(companion)
            .map_err(|e| PgenPlanError::io(companion, e.to_string()))?;
        if !exists {
            return Err(PgenPlanError::MissingCompanion {
                pgen_uri: uri.to_string(),
                companion: companion.clone(),
                kind,
            });
        }
    }

    let pvar_handle = open(&pvar_uri)?;
    let psam_handle = open(&psam_uri)?;
    PgenShard::open(handle, pvar_handle, &psam_handle)
}

/// Why a cohort could not be planned.
#[derive(Debug)]
pub enum PgenPlanError {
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
    /// A `.pgen` without one of its two required companions.
    MissingCompanion {
        pgen_uri: String,
        companion: String,
        kind: &'static str,
    },
    /// Naming one `.pvar` or `.psam` cannot be right for many shards.
    ExplicitCompanionsWithGlob {
        shard_count: usize,
    },
    Companion {
        uri: String,
        source: PgenError,
    },
    Container {
        uri: String,
        source: PgenError,
    },
    /// The hard-call choice cannot be resolved against a shard. The refusal
    /// names the shard itself.
    HardCalls(HardCallRuleError),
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
    NoVariants {
        shard_count: usize,
    },
}

impl PgenPlanError {
    fn io(uri: &str, message: String) -> Self {
        Self::Io {
            uri: uri.to_string(),
            message,
        }
    }
}

/// The shared cohort rules, retold in this crate's vocabulary.
///
/// The facts are identical for every sharded format; only the remedy differs,
/// and it has to: `bcftools sort` cannot rewrite a PLINK 2 fileset.
impl From<CohortError> for PgenPlanError {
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

impl fmt::Display for PgenPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Glob { pattern, message } => {
                write!(f, "could not expand PGEN pattern '{pattern}': {message}")
            }
            Self::NoShards { pattern } => write!(
                f,
                "PGEN pattern '{pattern}' matched no files. Accepted suffixes: {}",
                PGEN_EXTENSIONS.join(", ")
            ),
            Self::Io { uri, message } => write!(f, "{uri}: {message}"),
            Self::MissingCompanion {
                pgen_uri,
                companion,
                kind,
            } => write!(
                f,
                "{pgen_uri} has no .{kind}: expected {companion}. A .pgen stores genotypes and \
                 nothing else — without its .pvar nothing says which variant each record is, and \
                 without its .psam nothing says which sample each column is. Name one explicitly \
                 with --pgen-{kind} if it does not share the .pgen's stem"
            ),
            Self::ExplicitCompanionsWithGlob { shard_count } => write!(
                f,
                "--pgen-pvar and --pgen-psam name one file each, but the pattern matched \
                 {shard_count} shards. Either drop them so each shard uses its own companions, \
                 or ingest one shard at a time"
            ),
            Self::Companion { uri, source } => write!(f, "{uri}: {source}"),
            Self::Container { uri, source } => write!(f, "{uri}: {source}"),
            Self::HardCalls(source) => {
                write!(f, "{source}")?;
                // Both arms are raised only for a shard that carries dosages.
                if matches!(
                    source,
                    HardCallRuleError::ChoiceRequired { .. }
                        | HardCallRuleError::Unsupported {
                            evidence: Some(_),
                            ..
                        }
                ) {
                    write!(
                        f,
                        "\nTo call genotypes from the dosages instead, re-call them with a \
                         threshold of your choosing and drop the dosage track, then convert the \
                         result: `plink2 --pfile <in> --hard-call-threshold <t> --make-pgen \
                         erase-dosage --out <out>`"
                    )?;
                }
                Ok(())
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
                 sample(s), {shard_uri} has {shard_count}{}{}. A PGEN glob must name shards of \
                 one cohort, not separate cohorts to merge — use `plink2 --pmerge-list` for that",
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
                 Genotypes are stored as bitmaps over one sample order, so the columns must line \
                 up exactly. Re-export the shards from one .psam with `plink2 --pfile <in> \
                 --indiv-sort file <order> --make-pgen`"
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
            Self::NoVariants { shard_count } => write!(
                f,
                "{shard_count} shard(s) matched but none contained a storable variant. Check \
                 that the .pvar is not header-only and that its chromosomes are recognised"
            ),
        }
    }
}

impl error::Error for PgenPlanError {}

fn format_ids(prefix: &str, ids: &[String]) -> String {
    if ids.is_empty() {
        return String::new();
    }
    format!("{prefix}{}", ids.join(", "))
}

/// Warn once about anything the parquet output cannot record.
pub fn warn_about_provisional_reference(plan: &PgenIngestPlan) {
    if plan.any_provisional_ref() {
        warn!(
            "at least one .pgen marks every reference allele as provisional, which is what a \
             fileset converted from PLINK 1 looks like. REF and ALT are taken from the .pvar as \
             given; if they were never established against a reference genome, the ALT allele \
             this dataset counts may not be the alternate allele"
        );
    }
}
