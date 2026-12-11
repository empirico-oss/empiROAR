//! Causal inference from summary statistics and LD.
//!
//! Mendelian randomization and its relatives, reading GWAS summary statistics via
//! `empiroar-sumstats`.
//!
//! **A prototype.** This crate sits behind the `empiroar-experimental` boundary and
//! is absent from the `empiroar` library's default features; see that crate's docs
//! for what is and is not promised about its result schemas and identifiers.
//!
//! # LD is a seam, not yet a source
//!
//! The correlated-instrument and network methods need a signed LD matrix, and
//! [`ld_source::LdMatrixSource`] is where one plugs in — but the only implementor
//! is [`ld_source::IdentityLdSource`], which asserts independence rather than
//! measuring it. That is *configured-correct* rather than a stub: no method that
//! currently ships sets [`method::MethodIdentity::requires_ld`], so `runner`
//! constructs no matrix at all. Two options remain for a real one, and neither has
//! been built:
//!
//! - a genotype-backed builder **inside** `empiroar-ld`, promoting its existing
//!   signed-r pair kernels (they are `pub(crate)`, which is why the builder has to
//!   live there — reimplementing the pair math outside would duplicate it);
//! - a reader over an `ld` report run at `extended_metrics = true`, which needs no
//!   `empiroar-ld` change at all.
//!
//! Until one exists, treat a run whose method requires LD as unsupported rather
//! than as independent instruments.
//!
//! # The shape of the crate
//!
//! Methods differ in almost every way that matters — closed-form or iterative,
//! one dataset or many, one exposure or several, a pair or a whole network — so
//! the crate is organized around the few things they share:
//!
//! - [`data::HarmonizedInstruments`] owns aligned effect sizes;
//!   [`data::MrDataset`] is the borrowed view estimators read, and
//!   [`data::ExposureCandidates`] the exposure-only view selection reads.
//! - [`method::MethodIdentity`] is what every method and rule has in common: a
//!   stable identifier and whether it needs LD.
//! - [`estimator::MrEstimator`] estimates from one dataset,
//!   [`estimator::MultiEnvMrEstimator`] from several at once, and
//!   [`network::CausalNetworkEstimator`] recovers a network over many traits.
//! - [`instruments::InstrumentSelector`] narrows a candidate set from the
//!   exposure alone — once per exposure — while recording why each variant was
//!   dropped; [`instruments::PairInstrumentSelector`] is the per-pair seam for
//!   the one rule that genuinely needs both sides.
//! - [`screen::PairScreen`] decides whether a pair is worth an outcome load at
//!   all, from statistics already in hand. It is the only seam that reduces the
//!   *pair* count rather than the cost of a pair, which is what decides whether a
//!   15,000-trait run is hours or weeks — see [`fanout`] for where it sits.
//! - [`ld_source::LdMatrixSource`] and [`network::TraitCorrelationSource`] supply
//!   the two matrices the correlated-instrument and network methods need.
//! - [`runner`] drives the **pairwise** topology — one exposure, one outcome, one
//!   dataset per pair — through [`runner::run_pairwise_mr`], over whichever pairs
//!   [`runner::PairPolicy`] selects. It is one entry point of an intended several: the
//!   multi-environment and network seams are different topologies rather than methods
//!   inside this one, and each gets its own entry point beside it, sharing
//!   [`runner::CausalRunConfig`], the run session, and the staging machinery.
//!   Each identifies itself with a `RunKind` such as [`PAIRWISE_MR_STAGE`] — the
//!   constant that keeps two stages of one pipeline from colliding on one sidecar.
//!   See [`runner`]'s module docs for the table of which seam belongs where, what is
//!   shared and what is per stage, and why this is not one runner with a mode switch.
//! - `registry` maps a method identifier to a built, configured estimator.
//!   Adding a method is one new file plus one appended registry entry *when the
//!   method introduces no new parameters and no new diagnostic columns*; a method
//!   introducing either also touches the parameter struct, the diagnostics
//!   struct, and the result schema. `registry`'s module docs spell out exactly
//!   which files and the append-only rule that keeps the parallel method tracks
//!   mergeable.
//!
//! # Two invariants worth knowing before changing anything here
//!
//! **Sign conventions.** An effect size, a correlation, and an allele frequency
//! all change meaning when the effect allele flips. `SumstatRow` and
//! [`ld_source::LdMatrix::flip_signs`] each own one half of that, and they have
//! to agree: a flipped effect with an unflipped LD matrix produces a plausible
//! wrong answer rather than an error.
//!
//! **Every variant is accounted for, and so is every pair.** Selection records an
//! [`data::ExclusionReason`] for each instrument it drops, and those reasons are
//! written out per variant. An MR estimate whose instrument count cannot be
//! reconciled against its input is not auditable, and unauditable causal
//! estimates are the failure mode this crate is built to avoid.
//!
//! The same reasoning reaches one level up. A pair [`screen::PairScreen`] declined
//! is a pair with no result row, and a missing row cannot be distinguished from one
//! that was never attempted — so a decline is recorded rather than dropped, through
//! [`error::CausalErrorKind::ScreenedBeforeFitting`]. Unlike a dropped variant, the
//! recording has a scale problem of its own: declines are O(K²) and a row each
//! spends what the screen saved. `screen`'s docs give the two modes and which is
//! for which.
//!
//! **The accounting has to land somewhere, and where costs something.** All three
//! result tables partition on `outcome_id` alone, so the Hive directory count is
//! O(K) in traits rather than O(K²) in pairs. A second partition level for the
//! exposure in the per-instrument table would read well — one path per pair — but
//! writes catastrophically: one directory, one compaction task, and four
//! `Mutex`-guarded staging map entries per pair, plus one-row files by
//! construction. `exposure_id` is a file column in all three tables instead. See
//! `results::mr_instrument::PARTITION_COLUMNS` for the numbers and for what the
//! read side gives up.

mod correlation;
pub mod data;
mod error;
mod estimate;
mod estimator;
mod estimators;
pub mod fanout;
mod harmonize;
// Private like its siblings: only the type is used outside
// this crate (by the CLI's `--instrument-allowlist`), and it is re-exported below. The
// column names are the file format's, so they stay internal.
mod instrument_allowlist;
pub mod instruments;
pub mod ld_source;
mod method;
pub mod network;
// Column access shared by the two parquet *input* readers (`P` and the instrument
// allowlist). Private: it describes what a usable column is, which is this crate's
// internal business, not part of any caller's vocabulary.
mod parquet_columns;
mod registry;
mod results;
pub mod runner;
mod screen;
// Private like its siblings: only the type is used outside
// this crate (by the CLI's `--trait-correlation`), and it is re-exported below. The
// column-name constants are the file format's, so they stay internal.
mod trait_correlation_parquet;

pub use data::{
    ExclusionReason, ExposureAssociations, ExposureCandidates, HarmonizedInstruments,
    InstrumentMask, MrDataset, OutcomeAssociations,
};
pub use error::{causal_error_kind_from_name, CausalError, CausalErrorKind};
pub use estimate::{ExposureEffect, InstrumentCounts, MrDiagnostics, MrEstimate};
pub use estimator::{Environment, EnvironmentSet, MrEstimator, MultiEnvMrEstimator};
pub use fanout::{ExposureWorkUnit, HarmonizedPair, InstrumentAlignment, InstrumentHarmonizer};
pub use harmonize::AlleleHarmonizer;
pub use instrument_allowlist::InstrumentAllowlist;
pub use instruments::{InstrumentSelector, KeepAllSelector, PairInstrumentSelector, SelectorChain};
pub use ld_source::{IdentityLdSource, LdMatrix, LdMatrixSource};
pub use method::MethodIdentity;
pub use network::{
    spectral_radius_upper_bound, CausalNetworkEstimator, IndependentTraitCorrelation,
    MrEffectMatrix, NetworkEdge, NetworkEstimate, NetworkProblem, TraitCorrelation,
    TraitCorrelationSource,
};
pub use registry::{
    all_mr_method_descriptors, lookup_mr_method_descriptor, resolve_mr_method, MethodHandle,
    MethodKind, MrMethodDescriptor, MrMethodParams, MR_METHODS,
};
pub use results::{
    causal_network_results_schema, causal_write_options, causal_writer_props,
    mr_instruments_results_schema, mr_results_schema, validate_trait_id, validate_trait_ids,
    CausalNetworkRow, FailedFit, FailureCause, FitEnvironments, MrDiagnosticColumns, MrFitScope,
    MrInstrumentRow, MrResult,
};
pub use trait_correlation_parquet::ParquetTraitCorrelationSource;

pub use runner::{
    parameter_report, run_pairwise_mr, run_pairwise_mr_with_paths, AllowlistMatches, CausalCounts,
    CausalRunConfig, CausalWorkUnit, DeclineRecording, InstrumentAllowlistSummary, MrInputPaths,
    MrInvocation, PairPlan, PairPolicy, PairwiseMrConfig, PairwiseMrInputSource, PairwiseMrInputs,
    PairwiseMrSummary, ALL_STAGES, DOCUMENTED_NON_CLAP as MR_DOCUMENTED_NON_CLAP,
    PAIRWISE_MR_STAGE, REPORT_ALLOWLIST as MR_REPORT_ALLOWLIST,
};
// The pair screen is an extension seam, not an implementation detail: `PairScreen`
// exists to be implemented by terms beyond the one threshold rule shipped here, and
// `PairUnderScreen` deliberately carries facts no current term reads so that adding
// one changes a constructor rather than a trait signature. Nothing re-exported it
// before, so it was reachable only through `pub mod screen` — demoting the module
// without this would have quietly deleted the seam and left its accessors looking
// like dead code.
pub use screen::{
    ConsultedScreenTerm, PairScreen, PairScreenVerdict, PairUnderScreen, ScreenTerm,
    ThresholdPairScreen, TraitCorrelationIndex,
};
