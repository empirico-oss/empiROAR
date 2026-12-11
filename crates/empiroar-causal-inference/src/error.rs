//! Error taxonomy for causal inference.
//!
//! Two layers, as elsewhere in the workspace: [`CausalError`] is the `Result`
//! type engines return, and [`CausalErrorKind`] is the stable, countable
//! taxonomy that drains into run metadata through
//! `empiroar_runtime::run_errors`. They are separate because a single kind
//! (`WeakInstruments`, say) is reached from several distinct failures, and
//! because the ledger needs `Copy + Eq + Hash` while an error needs a message.

use std::error::Error;
use std::fmt;

use empiroar_runtime::run_errors::{Disposition, ErrorKind};
use empiroar_runtime::run_metadata::RunMetadataError;
use empiroar_storage::UnsupportedWriteMode;
use empiroar_sumstats::SumstatError;
use serde::{Deserialize, Serialize};

/// Stable, countable taxonomy of causal-inference outcomes.
///
/// Dispositions follow the contract in `empiroar_runtime::run_errors::kind`:
/// `Exception` accompanies a finite estimate, `Failure` means no estimate was
/// produced, and `Diagnostic` is a deliberate decline that still emits a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalErrorKind {
    /// Fewer instruments survived selection than the method requires. Failure.
    ///
    /// Univariable methods need at least one; the plurality condition needs at
    /// least as many valid instruments as exposures; median and mode need
    /// enough to have a meaningful distribution.
    InsufficientInstruments,
    /// Instruments were retained but jointly too weak to identify an effect
    /// (conditional F below threshold). Exception: an estimate is emitted, and
    /// it is the weak-instrument bias the caller must be told about.
    WeakInstruments,
    /// No variant survived harmonization between the exposure and the outcome.
    /// Failure, and distinct from [`Self::InsufficientInstruments`] because the
    /// remedy is different: this points at allele or variant-key mismatch, not
    /// at a significance threshold.
    NoHarmonizedInstruments,
    /// The instrument set was selected but the exposure or outcome had no
    /// variance in its effect sizes, so no ratio is identifiable. Failure.
    DegenerateInstrumentSet,
    /// An iterative estimator did not converge within its iteration budget.
    /// Failure.
    NonConvergence,
    /// A required matrix (LD `R`, trait correlation `P`, or a weight matrix) was
    /// singular or not positive definite. Failure.
    SingularMatrix,
    /// A supplied LD matrix or trait-correlation matrix did not match the
    /// instrument or trait set it was supposed to describe. Failure.
    IncompatibleMatrixDimensions,
    /// Bootstrap replicates failed often enough that the resulting interval
    /// would be untrustworthy. Failure.
    BootstrapFailed,
    /// The recovered network's spectral radius was at or above 1, violating the
    /// convergence assumption the closed-form recovery rests on. Failure: the
    /// estimate exists arithmetically but is not interpretable as a causal
    /// network, and emitting it as one would be worse than emitting nothing.
    NetworkNotContractive,
    /// A pair was declined before fitting, by [`PairScreen`](crate::screen::PairScreen)
    /// or because a screening rule removed every instrument for this direction.
    /// Diagnostic, for the same reason pheno-assoc's `preflight_screened` is:
    /// counting deliberate declines as failures would make a healthy run look
    /// catastrophic.
    ///
    /// `Disposition::Diagnostic` is also what makes a decline *countable without a
    /// row*, which matters more here than it does for pheno-assoc: declines are
    /// O(K²), so emitting a row each would spend what the screen saved. See
    /// the `screen` module for the two recording modes and which scale each is for.
    ScreenedBeforeFitting,
}

impl CausalErrorKind {
    /// Every kind, backing [`causal_error_kind_from_name`].
    ///
    /// Hand-maintained and pinned by `every_kind_is_listed_in_all_and_round_trips`
    /// against an exhaustive match, so adding a variant without listing it here
    /// fails to compile rather than silently dropping the kind from the ledger.
    const ALL: [CausalErrorKind; 10] = [
        CausalErrorKind::InsufficientInstruments,
        CausalErrorKind::WeakInstruments,
        CausalErrorKind::NoHarmonizedInstruments,
        CausalErrorKind::DegenerateInstrumentSet,
        CausalErrorKind::NonConvergence,
        CausalErrorKind::SingularMatrix,
        CausalErrorKind::IncompatibleMatrixDimensions,
        CausalErrorKind::BootstrapFailed,
        CausalErrorKind::NetworkNotContractive,
        CausalErrorKind::ScreenedBeforeFitting,
    ];
}

impl ErrorKind for CausalErrorKind {
    fn disposition(self) -> Disposition {
        match self {
            CausalErrorKind::WeakInstruments => Disposition::Exception,
            CausalErrorKind::ScreenedBeforeFitting => Disposition::Diagnostic,
            CausalErrorKind::InsufficientInstruments
            | CausalErrorKind::NoHarmonizedInstruments
            | CausalErrorKind::DegenerateInstrumentSet
            | CausalErrorKind::NonConvergence
            | CausalErrorKind::SingularMatrix
            | CausalErrorKind::IncompatibleMatrixDimensions
            | CausalErrorKind::BootstrapFailed
            | CausalErrorKind::NetworkNotContractive => Disposition::Failure,
        }
    }

    fn serde_name(self) -> &'static str {
        match self {
            CausalErrorKind::InsufficientInstruments => "insufficient_instruments",
            CausalErrorKind::WeakInstruments => "weak_instruments",
            CausalErrorKind::NoHarmonizedInstruments => "no_harmonized_instruments",
            CausalErrorKind::DegenerateInstrumentSet => "degenerate_instrument_set",
            CausalErrorKind::NonConvergence => "non_convergence",
            CausalErrorKind::SingularMatrix => "singular_matrix",
            CausalErrorKind::IncompatibleMatrixDimensions => "incompatible_matrix_dimensions",
            CausalErrorKind::BootstrapFailed => "bootstrap_failed",
            CausalErrorKind::NetworkNotContractive => "network_not_contractive",
            CausalErrorKind::ScreenedBeforeFitting => "screened_before_fitting",
        }
    }

    fn stable_prefix(self) -> &'static str {
        match self {
            CausalErrorKind::InsufficientInstruments => "Too few instruments",
            CausalErrorKind::WeakInstruments => "Instruments jointly weak",
            CausalErrorKind::NoHarmonizedInstruments => "No instrument survived harmonization",
            CausalErrorKind::DegenerateInstrumentSet => "Instrument set has no identifiable ratio",
            CausalErrorKind::NonConvergence => "Fit did not converge",
            CausalErrorKind::SingularMatrix => "Singular or non-positive-definite matrix",
            CausalErrorKind::IncompatibleMatrixDimensions => "Matrix does not match its index set",
            CausalErrorKind::BootstrapFailed => "Too many bootstrap replicates failed",
            CausalErrorKind::NetworkNotContractive => "Network spectral radius is not below 1",
            CausalErrorKind::ScreenedBeforeFitting => "Screened out before fitting",
        }
    }
}

/// Resolve a serde name back to its kind, for reading run metadata.
pub fn causal_error_kind_from_name(name: &str) -> Option<CausalErrorKind> {
    CausalErrorKind::ALL
        .into_iter()
        .find(|kind| kind.serde_name() == name)
}

/// What an engine returns.
///
/// Carries the [`CausalErrorKind`] so a caller recording the failure in the
/// ledger does not have to re-derive it from a message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CausalError {
    /// A classified analysis failure, with detail for the row's `error_details`.
    Analysis {
        kind: CausalErrorKind,
        detail: String,
    },
    /// Reading summary statistics failed.
    Sumstat(SumstatError),
    /// Building or reading an LD matrix failed.
    Ld(String),
    /// Reading the trait-correlation matrix `P` failed.
    ///
    /// A sibling of [`Self::Ld`] rather than an `Analysis` kind, for the same
    /// reason: this is the input being unavailable or malformed, not a pair whose
    /// fit failed, so it has no per-row `error_kind` and aborts the run instead of
    /// classifying one result. Note that `P` being *incomplete* is not this error —
    /// an absent pair reads as uncorrelated by design, which is what
    /// `ParquetTraitCorrelationSource`'s docs cover.
    TraitCorrelation(String),
    /// Reading the instrument allowlist failed, or the run cannot use it.
    ///
    /// A sibling of [`Self::TraitCorrelation`] for the same reason: a supplied input
    /// that is malformed, does not cover the panel, or matched nothing aborts the run
    /// rather than classifying one pair's fit, so it has no per-row `error_kind`.
    /// Unlike `P`, partial coverage *is* this error — see
    /// [`crate::InstrumentAllowlist::require_covers`] for why an unmentioned exposure
    /// is refused rather than given a reading.
    InstrumentAllowlist(String),
    /// A method parameter was outside its valid range. Names the parameter, so
    /// the operator learns which knob to change rather than that "a parameter"
    /// was wrong.
    InvalidParameter {
        method_id: &'static str,
        parameter: &'static str,
        detail: String,
    },
    /// No method is registered under this identifier.
    UnknownMethod {
        method_id: String,
        known: Vec<String>,
    },
    /// The method resolved, but this stage does not drive the seam it plugs into.
    ///
    /// Configuration rather than analysis, and a hard error rather than a skip.
    /// [`run_pairwise_mr`](crate::runner::run_pairwise_mr) supplies one dataset per
    /// pair, so it drives
    /// [`MethodKind::Univariable`](crate::registry::MethodKind::Univariable) and
    /// nothing else: a multi-environment method needs several datasets for the same
    /// pair, and a network method needs the whole K x K matrix of pairwise estimates
    /// that the pairwise stage *writes*.
    ///
    /// Silently skipping such a method would produce a run that succeeded, wrote a
    /// complete-looking output, and contained none of the estimates the operator
    /// asked for. So it refuses — and [`Self::UnsupportedMethodKind::stage`] names
    /// the entry point that will drive the seam, because "this runner cannot" sends a
    /// reader looking for a bug while "another stage does" tells them what to call.
    /// A method kind is not a defect in the runner; it is a different topology, and
    /// the crate's shape is one entry point per topology.
    UnsupportedMethodKind {
        method_id: &'static str,
        kind: &'static str,
        /// The stage that drives this seam, named as a function path. Absent from
        /// the crate until its phase lands, which the message says rather than
        /// implies.
        stage: &'static str,
        detail: &'static str,
    },
    /// A [`PairPolicy`](crate::runner::PairPolicy) named a trait no source supplied.
    ///
    /// Configuration rather than analysis. The trait panel *is* the source list — a
    /// source knows its own [`trait_id`](empiroar_sumstats::SumstatSource::trait_id)
    /// — so a policy can only name ids a source claims, and a typo would otherwise
    /// resolve to an empty grid. That failure is the one worth catching loudly: a run
    /// that fits nothing looks, from its timings, like a screen working extremely
    /// well. Same reasoning as
    /// [`CausalConfig::effective_pair_screen`](crate::runner::PairwiseMrConfig::effective_pair_screen)
    /// rejecting a floor above 1.
    ///
    /// The known ids are counted rather than listed: at the panel sizes this crate
    /// targets a listing would be 15,000 strings in an error message, which is not a
    /// diagnostic.
    TraitNotInPanel {
        /// Which side of the pair named it: `"exposure"` or `"outcome"`.
        role: &'static str,
        trait_id: String,
        /// How many traits the source list did supply.
        n_known: usize,
    },
    /// A [`PairPolicy`](crate::runner::PairPolicy) resolved to no pairs at all.
    ///
    /// An empty exposure list, an empty outcome list, or an empty explicit-pair list.
    /// Rejected for the reason an empty method list is: the run would read every
    /// source it was pointed at, fit nothing, and write a complete-looking empty
    /// output.
    EmptyPairPolicy { detail: String },
    /// A trait identifier cannot be used as a Hive partition value.
    ///
    /// Trait ids become the `outcome_id` / `exposure_id` partition columns of all
    /// three result tables, and partition values are restricted to
    /// `[A-Za-z0-9._-]`. A GWAS `phenotype_id` is *not* guaranteed to satisfy that
    /// — auto-discovered phenotype columns carry raw names like
    /// `"Body mass index (BMI)"` — so this is a realistic input, not a defensive
    /// case.
    ///
    /// Configuration rather than analysis: it aborts the run instead of producing
    /// a row, and there is no row it *could* be recorded on, which is why
    /// [`CausalError::kind`] returns `None` for it. Raised early by
    /// [`crate::results::validate_trait_id`] so an O(K²) run fails before the
    /// pair fits rather than at the first write.
    InvalidTraitId {
        /// Which side the id names: `"exposure_id"` or `"outcome_id"`.
        role: &'static str,
        trait_id: String,
        detail: String,
    },
    /// Writing results failed.
    Output(String),
    /// The requested `--write-mode` is not one this stage supports. Refused
    /// before the run starts, so nothing was written.
    UnsupportedWriteMode(UnsupportedWriteMode),
    /// Starting or recording the run sidecar failed, e.g. a repeated
    /// `--run-id` under `error-if-exists`.
    RunMetadata(String),
    /// Cooperative interruption requested by the Python control plane.
    Cancelled,
}

impl CausalError {
    /// Construct a classified analysis failure.
    pub fn analysis(kind: CausalErrorKind, detail: impl Into<String>) -> Self {
        CausalError::Analysis {
            kind,
            detail: detail.into(),
        }
    }

    /// The taxonomy entry for this error, when it has one.
    ///
    /// `None` for configuration and I/O failures: those abort the run rather
    /// than being counted per work unit, so forcing them into the per-pair
    /// taxonomy would misreport them.
    pub fn kind(&self) -> Option<CausalErrorKind> {
        match self {
            CausalError::Analysis { kind, .. } => Some(*kind),
            _ => None,
        }
    }
}

impl fmt::Display for CausalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CausalError::Analysis { kind, detail } => {
                write!(f, "{}: {detail}", kind.stable_prefix())
            }
            CausalError::Sumstat(err) => write!(f, "{err}"),
            CausalError::Ld(detail) => write!(f, "LD matrix unavailable: {detail}"),
            CausalError::TraitCorrelation(detail) => {
                write!(f, "trait correlation matrix unavailable: {detail}")
            }
            CausalError::InstrumentAllowlist(detail) => {
                write!(f, "instrument allowlist unusable: {detail}")
            }
            CausalError::InvalidParameter {
                method_id,
                parameter,
                detail,
            } => write!(f, "{method_id}: invalid '{parameter}': {detail}"),
            CausalError::UnknownMethod { method_id, known } => write!(
                f,
                "unknown method '{method_id}'; known methods: {}",
                known.join(", ")
            ),
            CausalError::UnsupportedMethodKind {
                method_id,
                kind,
                stage,
                detail,
            } => write!(
                f,
                "method '{method_id}' is a {kind} method, which the pairwise-MR stage does \
                 not drive: {detail}. It belongs to `{stage}`"
            ),
            CausalError::TraitNotInPanel {
                role,
                trait_id,
                n_known,
            } => write!(
                f,
                "pair policy names {role} '{trait_id}', which is not among the {n_known} \
                 traits the sources supplied; the panel is the source list, so a policy \
                 can only name ids a source claims"
            ),
            CausalError::EmptyPairPolicy { detail } => {
                write!(f, "pair policy selects no pairs: {detail}")
            }
            CausalError::InvalidTraitId {
                role,
                trait_id,
                detail,
            } => write!(
                f,
                "{role} '{trait_id}' cannot be a partition value: {detail}"
            ),
            CausalError::Output(detail) => write!(f, "writing causal results failed: {detail}"),
            CausalError::UnsupportedWriteMode(refusal) => write!(f, "{refusal}"),
            CausalError::RunMetadata(detail) => f.write_str(detail),
            CausalError::Cancelled => f.write_str(empiroar_core::cancel::CANCELLED_MESSAGE),
        }
    }
}

impl Error for CausalError {}

impl From<empiroar_core::cancel::Cancelled> for CausalError {
    fn from(_: empiroar_core::cancel::Cancelled) -> Self {
        Self::Cancelled
    }
}

impl From<SumstatError> for CausalError {
    fn from(err: SumstatError) -> Self {
        CausalError::Sumstat(err)
    }
}

impl From<UnsupportedWriteMode> for CausalError {
    fn from(refusal: UnsupportedWriteMode) -> Self {
        CausalError::UnsupportedWriteMode(refusal)
    }
}

impl From<RunMetadataError> for CausalError {
    fn from(err: RunMetadataError) -> Self {
        CausalError::RunMetadata(err.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pins `ALL` against an exhaustive match: a new variant that is not listed
    /// fails to compile here rather than silently vanishing from the ledger.
    #[test]
    fn every_kind_is_listed_in_all_and_round_trips() {
        for kind in CausalErrorKind::ALL {
            // Exhaustive match: adding a variant without extending `ALL` makes
            // this arm list incomplete and the crate stops compiling.
            match kind {
                CausalErrorKind::InsufficientInstruments
                | CausalErrorKind::WeakInstruments
                | CausalErrorKind::NoHarmonizedInstruments
                | CausalErrorKind::DegenerateInstrumentSet
                | CausalErrorKind::NonConvergence
                | CausalErrorKind::SingularMatrix
                | CausalErrorKind::IncompatibleMatrixDimensions
                | CausalErrorKind::BootstrapFailed
                | CausalErrorKind::NetworkNotContractive
                | CausalErrorKind::ScreenedBeforeFitting => {}
            }
            assert_eq!(
                causal_error_kind_from_name(kind.serde_name()),
                Some(kind),
                "{kind:?} does not round-trip through its serde name"
            );
        }
    }

    #[test]
    fn serde_names_are_unique() {
        let mut names: Vec<&str> = CausalErrorKind::ALL
            .iter()
            .map(|k| k.serde_name())
            .collect();
        let total = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), total, "duplicate serde name");
    }

    #[test]
    fn an_unknown_serde_name_resolves_to_nothing() {
        assert_eq!(causal_error_kind_from_name("not_a_kind"), None);
    }

    /// Weak instruments still produce an estimate, so counting them as failures
    /// would make a run that legitimately reports weak-instrument bias look
    /// broken. Screening is a deliberate decline, which is neither.
    #[test]
    fn dispositions_match_whether_a_row_is_emitted() {
        assert_eq!(
            CausalErrorKind::WeakInstruments.disposition(),
            Disposition::Exception
        );
        assert_eq!(
            CausalErrorKind::ScreenedBeforeFitting.disposition(),
            Disposition::Diagnostic
        );
        assert_eq!(
            CausalErrorKind::InsufficientInstruments.disposition(),
            Disposition::Failure
        );
    }

    /// A non-contractive network is arithmetically computable but not
    /// interpretable as a causal network, so it must be a failure rather than a
    /// caveated estimate.
    #[test]
    fn a_non_contractive_network_is_a_failure_not_an_exception() {
        assert_eq!(
            CausalErrorKind::NetworkNotContractive.disposition(),
            Disposition::Failure
        );
    }

    #[test]
    fn analysis_errors_carry_their_kind_and_configuration_errors_do_not() {
        let analysis = CausalError::analysis(CausalErrorKind::NonConvergence, "12 iterations");
        assert_eq!(analysis.kind(), Some(CausalErrorKind::NonConvergence));
        assert!(analysis.to_string().contains("did not converge"));

        let config = CausalError::InvalidParameter {
            method_id: "eills",
            parameter: "gamma",
            detail: "must be positive".to_string(),
        };
        assert_eq!(config.kind(), None);
    }

    /// The message must name the offending parameter, so an operator learns
    /// which knob to change.
    #[test]
    fn invalid_parameter_names_the_parameter_and_the_method() {
        let err = CausalError::InvalidParameter {
            method_id: "cml",
            parameter: "k_max",
            detail: "must be below the instrument count".to_string(),
        };
        let rendered = err.to_string();
        assert!(rendered.contains("cml"), "{rendered}");
        assert!(rendered.contains("k_max"), "{rendered}");
    }

    /// An unknown `--method` must list what is available, so the fix does not
    /// require reading the source.
    #[test]
    fn unknown_method_lists_the_known_ones() {
        let err = CausalError::UnknownMethod {
            method_id: "ivw2".to_string(),
            known: vec!["ivw_fe".to_string(), "egger".to_string()],
        };
        let rendered = err.to_string();
        assert!(rendered.contains("ivw2"), "{rendered}");
        assert!(rendered.contains("ivw_fe, egger"), "{rendered}");
    }

    #[test]
    fn sumstat_errors_convert_and_keep_their_message() {
        let err: CausalError = SumstatError::NoPartitionsFound {
            root: "gs://bucket/gwas".to_string(),
        }
        .into();
        assert!(err.to_string().contains("gs://bucket/gwas"));
        assert_eq!(err.kind(), None);
    }
}
