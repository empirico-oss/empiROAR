//! The collaborators the pairwise-MR stage reads through.
//!
//! Every one of these is a trait object, and that is the point: the runner is written
//! entirely against the seams, so an implementor arrives without the runner changing.
//! That is demonstrated, not merely intended —
//! [`GwasParquetSumstatSource`](empiroar_sumstats::GwasParquetSumstatSource) and
//! [`AlleleHarmonizer`](crate::harmonize::AlleleHarmonizer) both landed with no edit
//! to this file — and a genotype-backed [`LdMatrixSource`] is the one still to come.
//! It is also what makes the runner testable: a counting fake source is what pins "the
//! screen is consulted before the outcome load" as an executable fact rather than a
//! comment.

use std::sync::Arc;

use empiroar_sumstats::SumstatSource;

use crate::fanout::InstrumentHarmonizer;
use crate::instrument_allowlist::InstrumentAllowlist;
use crate::instruments::{PairInstrumentSelector, SelectorChain};
use crate::ld_source::LdMatrixSource;
use crate::network::TraitCorrelation;

/// The traits, and everything the pair loop reads them through.
///
/// Named for the stage rather than the crate because `harmonizer` and
/// `pair_selector` are pairwise facts: harmonization is per (exposure, outcome) and
/// the pair selector is the one rule needing both sides. A later stage that wants
/// `sources` and `ld` declares its own input struct with those two fields rather
/// than inheriting two it cannot use.
#[derive(Clone, Copy)]
pub struct PairwiseMrInputs<'a> {
    /// One source per trait, in the order the run iterates them.
    ///
    /// The trait panel *is* this list: a source already knows its own
    /// [`trait_id`](SumstatSource::trait_id), so a separate id list would be a second
    /// place for the two to disagree — and the id is what becomes a Hive partition
    /// value, so a disagreement writes results under a name the source never
    /// claimed. Every trait appears once as an exposure and once as an outcome, so
    /// position `i` of this list is both.
    ///
    /// `Arc<dyn>` rather than `&dyn` because a source outlives the borrow the rayon
    /// fan-out can give it and is shared across every task; the list itself is
    /// borrowed because it is built once per run.
    pub sources: &'a [Arc<dyn SumstatSource>],
    /// Builds `R` over one exposure's candidate set, once per exposure.
    ///
    /// [`IdentityLdSource`](crate::ld_source::IdentityLdSource) is the honest choice
    /// for instruments already clumped to near-independence, and is what a run
    /// configured with no correlated-instrument method should use — consulted only
    /// when a method or a selector says it needs LD.
    pub ld: &'a dyn LdMatrixSource,
    /// Aligns each outcome against the exposure's candidates.
    pub harmonizer: &'a dyn InstrumentHarmonizer,
    /// Exposure-side selection, applied once per exposure.
    pub selectors: &'a SelectorChain,
    /// The one rule that genuinely needs both sides of a pair, applied per pair.
    ///
    /// Singular and optional rather than a chain, matching
    /// [`crate::instruments`]' own call: directionality is the only pair-dependent
    /// rule anyone has named, so a chain here would be a shape built for a
    /// population of one.
    pub pair_selector: Option<&'a dyn PairInstrumentSelector>,
    /// `P`, the trait-correlation matrix the screen reads.
    ///
    /// `None` means the run supplied no `P`, so the screen has no statistic and
    /// declines nothing — which is the same outcome as a disabled screen, reached for
    /// a different reason. Kept distinguishable because they are different operator
    /// mistakes: "I asked for a floor and forgot the matrix" versus "I asked for no
    /// floor". The run metadata reports both.
    pub trait_correlation: Option<&'a TraitCorrelation>,
    /// Which variants may instrument which exposure, when the run supplied a list.
    ///
    /// Applied at the scan-to-load handoff rather than through
    /// [`InstrumentSelector`](crate::instruments::InstrumentSelector): it is a set
    /// membership test on ids that needs none of the candidate data a selector reads,
    /// and applying it before the load means the run reads *fewer* rows rather than
    /// materializing rows it will drop. The consequence is that a variant the
    /// allowlist excluded has no per-variant row explaining why — the exclusion is
    /// reported as a count, the way the p-value threshold's is. See
    /// [`InstrumentAllowlist`] for the contract the file must satisfy.
    ///
    /// `None` means unrestricted, which is not the same as an allowlist that mentions
    /// no variants: the reader refuses an empty file.
    pub instrument_allowlist: Option<&'a InstrumentAllowlist>,
}

/// Whatever a caller loads to back a [`PairwiseMrInputs`].
///
/// [`run_pairwise_mr`](super::run_pairwise_mr) loads it inside the run session, so a
/// source that cannot be discovered or a matrix that cannot be read is recorded as
/// `status=failed` instead of leaving no sidecar. The loaded value owns the data the
/// inputs borrow, which is why this is a projection rather than the inputs themselves.
pub trait PairwiseMrInputSource {
    fn inputs(&self) -> PairwiseMrInputs<'_>;
}

impl PairwiseMrInputSource for PairwiseMrInputs<'_> {
    fn inputs(&self) -> PairwiseMrInputs<'_> {
        *self
    }
}
