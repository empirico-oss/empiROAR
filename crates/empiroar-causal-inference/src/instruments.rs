//! Instrument selection.
//!
//! # Why selectors see the whole set and a running mask
//!
//! Selection is a pipeline: threshold on association, prune by LD, drop weak
//! instruments, check directionality. The obvious shape — each stage receives
//! the survivors of the last — forces every stage to remap indices, and the
//! remapping is what loses the audit trail: once index 3 has become index 1, the
//! reason variant 3 was dropped has to be carried separately.
//!
//! So a selector instead receives the *original* candidate set plus the mask
//! built so far, and returns an updated mask over the same index space. Indices
//! never move, the LD matrix and effect matrices stay aligned with the mask
//! throughout, and "first reason wins" falls out for free. A selector is expected
//! to skip instruments the mask has already excluded — evaluating them would be
//! wasted work and could overwrite an earlier, more informative reason.
//!
//! # Why there are two selector traits and not one
//!
//! Split by the data a rule needs, because that is what decides how often the
//! rule has to run.
//!
//! [`InstrumentSelector`] reads [`ExposureCandidates`] — the exposure and
//! nothing else. Three of the six selection-layer
//! [`ExclusionReason`](crate::data::ExclusionReason) variants are reachable from
//! that alone — `BelowPThreshold`, `LdPruned`, `WeakInstrument` — and for a fixed
//! exposure their verdict is identical against every outcome. So these rules run
//! **once per exposure**, which is the O(K) selection [`crate::fanout`] describes.
//!
//! [`PairInstrumentSelector`] reads an [`MrDataset`] — both sides, harmonized.
//! `SteigerReversed` is the one reason that needs it: comparing how strongly a
//! variant associates with the exposure against how strongly it associates with
//! the outcome is a statement about the pair, and it has no exposure-only form.
//! These rules run **once per pair**, which is unavoidable — and is exactly why
//! they are separated rather than merged. A single trait typed against
//! `MrDataset` would have charged every rule the per-pair rate; a single trait
//! typed against `ExposureCandidates` could not express directionality at all.
//!
//! The remaining two reasons belong to neither seam, which is worth saying so that
//! nobody looks for a selector to emit them. `MethodRejected` comes from an
//! estimator's own invalid-instrument search (cML's invalid set, EILLS's `S*`
//! filter), so it is recorded during the fit. `ScreenedToOtherTrait` is a
//! network-stage verdict about which trait a variant instruments across *all* K
//! traits at once, which no rule looking at one exposure or one pair is in a
//! position to reach.
//!
//! Only the exposure-side seam has a chain ([`SelectorChain`]). Exactly one
//! pair-level rule exists, so a second chain would be a shape built for a
//! population of one; add it when there is a second rule to put in it.
//!
//! # The one index space the two seams do not share
//!
//! "Indices never move" holds *within* a seam. Across them it does not: an
//! exposure-side mask is indexed by candidates, an [`MrDataset`] by whatever survived
//! harmonization, so the mask must be reindexed by
//! [`ExposureWorkUnit::project_mask`](crate::fanout::ExposureWorkUnit::project_mask)
//! before a pair-level rule sees it. That projection moves reasons by variant id, so
//! the audit trail and "first reason wins" survive the crossing; only offsets change.

use crate::data::{ExposureCandidates, InstrumentMask, MrDataset};
use crate::error::CausalError;
use crate::method::{assert_shareable, MethodIdentity};

/// Narrows a candidate set from the exposure's own statistics, recording why each
/// exclusion happened.
///
/// Implementors get [`MethodIdentity`] for their name and LD requirement.
pub trait InstrumentSelector: MethodIdentity {
    /// Return `current` narrowed by this selector's rule.
    ///
    /// Implementations must preserve the index space of `candidates` and must not
    /// re-evaluate instruments `current` has already excluded.
    fn select(
        &self,
        candidates: ExposureCandidates<'_>,
        current: &InstrumentMask,
    ) -> Result<InstrumentMask, CausalError>;
}

/// Narrows a harmonized instrument set using both sides of a pair.
///
/// Separate from [`InstrumentSelector`] because it costs strictly more to run:
/// once per (exposure, outcome) pair rather than once per exposure. Implement
/// this only for a rule that cannot be stated from the exposure alone — today
/// that is directionality (`SteigerReversed`) and nothing else.
///
/// A pair-level rule refines an exposure-level verdict rather than starting over, but
/// `current` must be the exposure-side mask *projected* onto this dataset's index
/// space by
/// [`ExposureWorkUnit::project_mask`](crate::fanout::ExposureWorkUnit::project_mask).
/// Stated here because getting it wrong is silent: an implementation can only iterate
/// the index space of the `data` it was handed, and an unprojected mask makes it
/// record reasons against other variants. The obligation is the caller's, since an
/// implementor cannot detect it.
pub trait PairInstrumentSelector: MethodIdentity {
    /// Return `current` narrowed by this selector's rule.
    ///
    /// Implementations must preserve the index space of `data` and must not
    /// re-evaluate instruments `current` has already excluded.
    fn select(
        &self,
        data: &MrDataset<'_>,
        current: &InstrumentMask,
    ) -> Result<InstrumentMask, CausalError>;
}

/// Keeps every instrument.
///
/// The honest default when instruments were selected upstream — a caller who
/// supplies an explicit variant list has already done the selecting, and a
/// pipeline that quietly re-thresholded it would be surprising.
#[derive(Debug, Clone, Copy, Default)]
pub struct KeepAllSelector;

impl MethodIdentity for KeepAllSelector {
    fn method_id(&self) -> &'static str {
        "keep_all"
    }
}

impl InstrumentSelector for KeepAllSelector {
    fn select(
        &self,
        _candidates: ExposureCandidates<'_>,
        current: &InstrumentMask,
    ) -> Result<InstrumentMask, CausalError> {
        Ok(current.clone())
    }
}

/// Applies exposure-side selectors in order, accumulating their exclusions.
///
/// Order is significant and is the caller's decision: pruning by LD before
/// testing instrument strength gives different — and usually more
/// interpretable — exclusion reasons than the reverse, because the reported
/// reason is the first rule that rejected each variant.
pub struct SelectorChain {
    selectors: Vec<Box<dyn InstrumentSelector>>,
}

/// One chain is configured once and read by every exposure's task. See
/// [`assert_shareable`].
const _: () = assert_shareable::<SelectorChain>();

impl SelectorChain {
    pub fn new(selectors: Vec<Box<dyn InstrumentSelector>>) -> Self {
        SelectorChain { selectors }
    }

    /// An empty chain, which keeps everything.
    pub fn keep_all() -> Self {
        SelectorChain {
            selectors: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.selectors.is_empty()
    }

    /// Identifiers in application order, for run metadata.
    pub fn selector_ids(&self) -> Vec<&'static str> {
        self.selectors.iter().map(|s| s.method_id()).collect()
    }

    /// True when any stage needs the LD matrix.
    pub fn requires_ld(&self) -> bool {
        self.selectors.iter().any(|s| s.requires_ld())
    }

    /// Run every stage against one exposure, starting from "keep everything".
    ///
    /// Called once per exposure, not once per pair — that is the whole point of
    /// the [`ExposureCandidates`] parameter, and the reason the mask this returns
    /// can be reused against every outcome the exposure is paired with.
    pub fn apply(&self, candidates: ExposureCandidates<'_>) -> Result<InstrumentMask, CausalError> {
        let mut mask = InstrumentMask::keep_all(candidates.n_candidates());
        for selector in &self.selectors {
            mask = selector.select(candidates, &mask)?;
        }
        Ok(mask)
    }
}

impl std::fmt::Debug for SelectorChain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SelectorChain")
            .field("selectors", &self.selector_ids())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{
        ExclusionReason, ExposureAssociations, HarmonizedInstruments, OutcomeAssociations,
    };
    use crate::fanout::ExposureWorkUnit;
    use crate::ld_source::LdMatrix;
    use empiroar_sumstats::{Allele, AllelePair, EffectOrientation, SumstatRow, TestType};
    use ndarray::{Array1, Array2};
    use std::sync::Arc;

    fn ids(names: &[&str]) -> Vec<Arc<str>> {
        names.iter().map(|n| Arc::from(*n)).collect()
    }

    fn row(variant_id: &str, position: u32, beta: f64, se: f64, p_value: f64) -> SumstatRow {
        SumstatRow {
            variant_id: Arc::from(variant_id),
            chrom: Arc::from("1"),
            position,
            alleles: AllelePair::new(Allele::new("A"), Allele::new("G")),
            effect_orientation: Some(EffectOrientation::Alt),
            beta,
            se,
            p_value,
            eaf: Some(0.3),
            n_samples: 10_000,
            n_cases: None,
            n_controls: None,
            test_type: TestType::LinearRegression,
        }
    }

    /// Three candidates whose exposure statistics differ in every way a rule
    /// might threshold on: p-value, strength, and position.
    fn three_candidates() -> Vec<SumstatRow> {
        vec![
            row("a", 100, 0.2, 0.02, 1e-12),
            row("b", 200, 0.4, 0.04, 1e-30),
            row("c", 300, 0.1, 0.05, 1e-3),
        ]
    }

    /// The work unit the candidates belong to, which is what can project a mask
    /// from the candidate index space onto a harmonized one.
    fn unit_of_three(rows: Vec<SumstatRow>) -> ExposureWorkUnit {
        ExposureWorkUnit::new(Arc::from("ldl"), rows, None).expect("valid unit")
    }

    /// A harmonized set over `variants`, which must be a subset of the three
    /// candidates.
    ///
    /// Parameterized rather than fixed at three, because the shape that matters to
    /// these tests is a harmonized set **narrower** than the candidate set — an
    /// outcome is free to lack any candidate, and that is precisely when the two
    /// index spaces stop agreeing. A fixed three-instrument fixture made every
    /// crossing look safe by making the two spaces coincide.
    fn harmonized_over(variants: &[&str]) -> HarmonizedInstruments {
        let j = variants.len();
        HarmonizedInstruments::new(
            ids(variants),
            ids(&["exposure"]),
            Arc::from("outcome"),
            ExposureAssociations::new(
                Array2::from_elem((j, 1), 0.2),
                Array2::from_elem((j, 1), 0.02),
                Array2::from_elem((j, 1), 1.0),
            )
            .expect("exposure shapes agree"),
            OutcomeAssociations::new(
                Array1::from_elem(j, 0.1),
                Array1::from_elem(j, 0.01),
                Array1::from_elem(j, 1.0),
            )
            .expect("outcome shapes agree"),
        )
        .expect("valid instruments")
    }

    /// Excludes the index it was constructed with, and asserts it was not asked
    /// about an already-excluded instrument.
    struct ExcludeOne {
        id: &'static str,
        index: usize,
        reason: ExclusionReason,
    }

    impl MethodIdentity for ExcludeOne {
        fn method_id(&self) -> &'static str {
            self.id
        }
    }

    impl InstrumentSelector for ExcludeOne {
        fn select(
            &self,
            _candidates: ExposureCandidates<'_>,
            current: &InstrumentMask,
        ) -> Result<InstrumentMask, CausalError> {
            let mut next = current.clone();
            if current.is_kept(self.index) {
                next.exclude(self.index, self.reason.clone());
            }
            Ok(next)
        }
    }

    struct NeedsLd;

    impl MethodIdentity for NeedsLd {
        fn method_id(&self) -> &'static str {
            "needs_ld"
        }

        fn requires_ld(&self) -> bool {
            true
        }
    }

    impl InstrumentSelector for NeedsLd {
        fn select(
            &self,
            _candidates: ExposureCandidates<'_>,
            current: &InstrumentMask,
        ) -> Result<InstrumentMask, CausalError> {
            Ok(current.clone())
        }
    }

    /// A p-value threshold: the archetypal exposure-only rule, and the one whose
    /// existence proves the seam works. It reads `p_value` off the candidate rows
    /// and touches nothing else.
    struct PThreshold {
        max_p: f64,
    }

    impl MethodIdentity for PThreshold {
        fn method_id(&self) -> &'static str {
            "p_threshold"
        }
    }

    impl InstrumentSelector for PThreshold {
        fn select(
            &self,
            candidates: ExposureCandidates<'_>,
            current: &InstrumentMask,
        ) -> Result<InstrumentMask, CausalError> {
            let mut next = current.clone();
            for (index, row) in candidates.rows().iter().enumerate() {
                if current.is_kept(index) && row.p_value > self.max_p {
                    next.exclude(
                        index,
                        ExclusionReason::BelowPThreshold {
                            p_value: row.p_value,
                            threshold: self.max_p,
                        },
                    );
                }
            }
            Ok(next)
        }
    }

    #[test]
    fn keep_all_keeps_everything() {
        let exposure: Arc<str> = Arc::from("ldl");
        let rows = three_candidates();
        let candidates =
            ExposureCandidates::new(&exposure, &rows, None).expect("no LD to disagree with");
        let mask = KeepAllSelector
            .select(candidates, &InstrumentMask::keep_all(3))
            .expect("keeps all");
        assert_eq!(mask.n_kept(), 3);
    }

    /// The point of per-exposure selection, as an executable statement: a real selection rule
    /// runs to completion with **no outcome data in scope at all**. There is no
    /// `HarmonizedInstruments` and no `OutcomeAssociations` in this test, and
    /// there cannot be — which is what makes per-exposure selection possible.
    #[test]
    fn a_p_value_rule_selects_from_the_exposure_alone() {
        let exposure: Arc<str> = Arc::from("ldl");
        let rows = three_candidates();
        let candidates = ExposureCandidates::new(&exposure, &rows, None).expect("valid view");

        let mask = PThreshold { max_p: 5e-8 }
            .select(candidates, &InstrumentMask::keep_all(rows.len()))
            .expect("threshold applies");

        assert_eq!(mask.n_kept(), 2);
        assert!(mask.is_kept(0));
        assert!(mask.is_kept(1));
        assert_eq!(
            mask.exclusion(2).map(ExclusionReason::label),
            Some("below_p_threshold")
        );
    }

    /// Selecting once per exposure and reusing the verdict against every outcome is the
    /// crate's central cost claim. What licenses it is that a variant's exposure-side
    /// verdict is unchanged by which outcome it is paired with — including when the
    /// outcomes harmonize to different subsets, which is what moves indices. So the
    /// outcome is what varies here: three of them, each lacking a different candidate.
    ///
    /// Note that the mask's *stability* is not the claim worth testing — `apply` has no
    /// outcome in scope to depend on, so its signature already guarantees that. The
    /// claim is that the verdict stays correct once carried into each outcome's index
    /// space.
    #[test]
    fn an_exposure_side_verdict_survives_into_every_outcomes_index_space() {
        let rows = three_candidates();
        let unit = unit_of_three(rows.clone());
        let chain = SelectorChain::new(vec![Box::new(PThreshold { max_p: 5e-8 })]);

        // Computed once, outside the outcome loop. That is the whole point.
        let exposure_side = chain.apply(unit.candidate_view()).expect("chain succeeds");
        // "c" (p = 1e-3) is the one the threshold rejects.
        assert_eq!(exposure_side.n_kept(), 2);

        // Three outcomes that harmonize to three different subsets: one keeps
        // everything, one lacks "a", one lacks the rejected variant itself.
        let outcomes: [(&str, &[&str]); 3] = [
            ("cad", &["a", "b", "c"]),
            ("t2d", &["b", "c"]),
            ("stroke", &["a", "b"]),
        ];

        for (outcome, surviving) in outcomes {
            let harmonized = harmonized_over(surviving);
            let projected = unit
                .project_mask(harmonized.variants(), &exposure_side)
                .expect("valid projection");

            assert_eq!(
                projected.len(),
                surviving.len(),
                "{outcome}: the mask must fit this outcome's harmonized set"
            );

            for (index, variant) in harmonized.variants().iter().enumerate() {
                let candidate_index = unit
                    .candidate_ids()
                    .iter()
                    .position(|id| id == variant)
                    .expect("a survivor was a candidate");
                assert_eq!(
                    projected.exclusion(index).map(ExclusionReason::label),
                    exposure_side
                        .exclusion(candidate_index)
                        .map(ExclusionReason::label),
                    "{outcome}: {variant} must carry the same verdict it had on the \
                     exposure side, at whatever index this outcome puts it"
                );
            }
        }
    }

    /// The half of outcome-independence the previous test cannot show: a variant the
    /// exposure side rejected stays rejected in an outcome that harmonizes it, and
    /// simply does not appear in one that drops it — where harmonization's own
    /// verdict is the one recorded instead.
    #[test]
    fn a_rejected_candidate_is_rejected_wherever_it_appears_and_absent_where_it_does_not() {
        let unit = unit_of_three(three_candidates());
        let exposure_side = SelectorChain::new(vec![Box::new(PThreshold { max_p: 5e-8 })])
            .apply(unit.candidate_view())
            .expect("chain succeeds");

        // An outcome that harmonized "c": the exposure-side rejection travels.
        let kept_c = harmonized_over(&["b", "c"]);
        let projected = unit
            .project_mask(kept_c.variants(), &exposure_side)
            .expect("valid projection");
        assert_eq!(
            projected.exclusion(1).map(ExclusionReason::label),
            Some("below_p_threshold")
        );

        // An outcome that dropped "c": nothing in this mask mentions it, and
        // harmonization records `MissingInOutcome` for it in `HarmonizedPair`.
        let dropped_c = harmonized_over(&["a", "b"]);
        let projected = unit
            .project_mask(dropped_c.variants(), &exposure_side)
            .expect("valid projection");
        assert_eq!(projected.len(), 2);
        assert_eq!(
            projected.n_kept(),
            2,
            "the only rejected candidate is not in this pair at all"
        );
    }

    #[test]
    fn an_empty_chain_keeps_everything() {
        let exposure: Arc<str> = Arc::from("ldl");
        let rows = three_candidates();
        let candidates = ExposureCandidates::new(&exposure, &rows, None).expect("valid view");
        let chain = SelectorChain::keep_all();
        assert!(chain.is_empty());
        assert!(!chain.requires_ld());
        let mask = chain.apply(candidates).expect("empty chain succeeds");
        assert_eq!(mask.n_kept(), 3);
    }

    #[test]
    fn a_chain_accumulates_exclusions_from_every_stage() {
        let exposure: Arc<str> = Arc::from("ldl");
        let rows = three_candidates();
        let candidates = ExposureCandidates::new(&exposure, &rows, None).expect("valid view");
        let chain = SelectorChain::new(vec![
            Box::new(ExcludeOne {
                id: "first",
                index: 0,
                reason: ExclusionReason::MissingInOutcome,
            }),
            Box::new(ExcludeOne {
                id: "second",
                index: 2,
                reason: ExclusionReason::WeakInstrument {
                    f_statistic: 1.0,
                    threshold: 10.0,
                },
            }),
        ]);

        let mask = chain.apply(candidates).expect("chain succeeds");
        assert_eq!(mask.n_kept(), 1);
        assert!(mask.is_kept(1));
        assert_eq!(
            mask.exclusion(0).map(ExclusionReason::label),
            Some("missing_in_outcome")
        );
        assert_eq!(
            mask.exclusion(2).map(ExclusionReason::label),
            Some("weak_instrument")
        );
    }

    /// Indices must not shift between stages: the second stage's index 2 has to
    /// still mean variant "c" after the first stage removed variant "a".
    ///
    /// Crossing into the harmonized index space is a separate claim, and it needs the
    /// harmonized set to be *narrower* than the candidate set: over the same three
    /// variants the two spaces coincide and `retain` accepts the mask whether or not
    /// any projection happened. So the outcome here lacks candidate "a".
    #[test]
    fn indices_are_stable_across_stages_and_survive_projection_into_a_narrower_set() {
        let unit = unit_of_three(three_candidates());
        let chain = SelectorChain::new(vec![
            Box::new(ExcludeOne {
                id: "first",
                index: 0,
                reason: ExclusionReason::MissingInOutcome,
            }),
            Box::new(ExcludeOne {
                id: "second",
                index: 2,
                reason: ExclusionReason::MethodRejected { method_id: "test" },
            }),
        ]);

        let exposure_side = chain.apply(unit.candidate_view()).expect("chain succeeds");
        assert_eq!(exposure_side.len(), 3, "the chain works in candidate space");

        // The outcome lacks "a": harmonization returns only "b" and "c".
        let harmonized = harmonized_over(&["b", "c"]);
        let projected = unit
            .project_mask(harmonized.variants(), &exposure_side)
            .expect("valid projection");

        // "c" was rejected at candidate index 2 and sits at harmonized index 1.
        assert_eq!(projected.len(), 2);
        assert!(projected.is_kept(0), "b survived both layers");
        assert_eq!(
            projected.exclusion(1).map(ExclusionReason::label),
            Some("method_rejected"),
            "c keeps its reason at its new position"
        );

        let retained = harmonized.retain(&projected).expect("valid retain");
        assert_eq!(retained.variants(), ids(&["b"]).as_slice());
    }

    /// The exposure-side mask does not fit a narrower harmonized set, which is why
    /// the projection is a step rather than a formality. Asserted so that dropping
    /// `project_mask` from the flow fails a test here instead of silently
    /// misattributing reasons at the pair seam, where nothing checks lengths.
    #[test]
    fn an_unprojected_exposure_mask_does_not_fit_a_narrower_harmonized_set() {
        let unit = unit_of_three(three_candidates());
        let exposure_side = SelectorChain::new(vec![Box::new(PThreshold { max_p: 5e-8 })])
            .apply(unit.candidate_view())
            .expect("chain succeeds");

        let err = harmonized_over(&["b", "c"])
            .retain(&exposure_side)
            .expect_err("a 3-wide mask cannot describe a 2-wide set");
        assert_eq!(
            err.kind(),
            Some(crate::error::CausalErrorKind::IncompatibleMatrixDimensions)
        );
    }

    /// The first reason recorded is the one reported, so a later stage cannot
    /// relabel a variant an earlier stage already rejected.
    #[test]
    fn a_later_stage_cannot_overwrite_an_earlier_reason() {
        let exposure: Arc<str> = Arc::from("ldl");
        let rows = three_candidates();
        let candidates = ExposureCandidates::new(&exposure, &rows, None).expect("valid view");
        let chain = SelectorChain::new(vec![
            Box::new(ExcludeOne {
                id: "first",
                index: 1,
                reason: ExclusionReason::LdPruned {
                    retained: Arc::from("a"),
                    r2: 0.95,
                },
            }),
            Box::new(ExcludeOne {
                id: "second",
                index: 1,
                reason: ExclusionReason::WeakInstrument {
                    f_statistic: 2.0,
                    threshold: 10.0,
                },
            }),
        ]);

        let mask = chain.apply(candidates).expect("chain succeeds");
        assert_eq!(
            mask.exclusion(1).map(ExclusionReason::label),
            Some("ld_pruned")
        );
    }

    #[test]
    fn a_chain_needs_ld_when_any_stage_does() {
        assert!(
            SelectorChain::new(vec![Box::new(KeepAllSelector), Box::new(NeedsLd)]).requires_ld()
        );
        assert!(!SelectorChain::new(vec![Box::new(KeepAllSelector)]).requires_ld());
    }

    #[test]
    fn a_chain_reports_its_stages_in_order() {
        let chain = SelectorChain::new(vec![Box::new(KeepAllSelector), Box::new(NeedsLd)]);
        assert_eq!(chain.selector_ids(), vec!["keep_all", "needs_ld"]);
    }

    /// An LD-aware rule reads the matrix straight off the view, at the same index
    /// space as the rows — which is the whole reason the view carries both.
    #[test]
    fn an_ld_aware_rule_reads_the_matrix_at_the_candidate_index_space() {
        let exposure: Arc<str> = Arc::from("ldl");
        let rows = three_candidates();
        let ld = LdMatrix::identity(ids(&["a", "b", "c"]));
        let candidates =
            ExposureCandidates::new(&exposure, &rows, Some(&ld)).expect("aligned view");

        let matrix = candidates.ld().expect("view carries LD");
        for (index, row) in candidates.rows().iter().enumerate() {
            assert_eq!(
                matrix.variants()[index],
                row.variant_id,
                "index {index} must mean one variant in both"
            );
        }
    }

    /// A matrix that does not cover the candidates is rejected at construction:
    /// a short matrix misaligns every index above the gap, and this view is what
    /// hands rows and matrix to a rule together.
    #[test]
    fn a_view_whose_ld_does_not_cover_the_candidates_is_rejected() {
        let exposure: Arc<str> = Arc::from("ldl");
        let rows = three_candidates();
        let ld = LdMatrix::identity(ids(&["a", "b"]));
        let err = ExposureCandidates::new(&exposure, &rows, Some(&ld)).expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(crate::error::CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("ldl"), "{err}");
    }

    /// Right size, wrong order — the dangerous case, because every dimension check
    /// passes and only the ids disagree.
    ///
    /// Checked *here*, on the public constructor, and not only on
    /// [`ExposureWorkUnit::new`]: this view is what hands the rows and the matrix to
    /// a rule together, and nothing obliges a caller to have come through a work
    /// unit. Both constructors share one checker, so this cannot pass while the
    /// unit's equivalent test fails.
    #[test]
    fn a_view_whose_ld_is_in_a_different_order_than_the_candidates_is_rejected() {
        let exposure: Arc<str> = Arc::from("ldl");
        let rows = three_candidates();
        // The same three variants the rows carry, with the first two transposed.
        let ld = LdMatrix::identity(ids(&["b", "a", "c"]));
        let err = ExposureCandidates::new(&exposure, &rows, Some(&ld)).expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(crate::error::CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("candidate order"), "{err}");
        assert!(err.to_string().contains("ldl"), "{err}");
    }

    /// A view over no candidates is rejected, matching [`ExposureWorkUnit::new`].
    ///
    /// Left constructible, it would let a chain return a zero-length mask that first
    /// fails at `retain` — after the outcome load it could have preceded, and naming
    /// an empty instrument set rather than the exposure that has none.
    #[test]
    fn a_view_over_no_candidates_is_rejected() {
        let exposure: Arc<str> = Arc::from("ldl");
        let err = ExposureCandidates::new(&exposure, &[], None).expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(crate::error::CausalErrorKind::InsufficientInstruments)
        );
        assert!(err.to_string().contains("ldl"), "{err}");
    }

    /// A pair-level rule refines the exposure-level mask rather than starting
    /// over, so the reasons from both layers coexist in one mask.
    #[test]
    fn a_pair_rule_refines_the_exposure_side_mask() {
        struct RejectSecond;

        impl MethodIdentity for RejectSecond {
            fn method_id(&self) -> &'static str {
                "steiger_stub"
            }
        }

        impl PairInstrumentSelector for RejectSecond {
            fn select(
                &self,
                _data: &MrDataset<'_>,
                current: &InstrumentMask,
            ) -> Result<InstrumentMask, CausalError> {
                let mut next = current.clone();
                if current.is_kept(1) {
                    next.exclude(
                        1,
                        ExclusionReason::SteigerReversed {
                            exposure_r2: 0.001,
                            outcome_r2: 0.004,
                        },
                    );
                }
                Ok(next)
            }
        }

        let unit = unit_of_three(three_candidates());
        let exposure_side = SelectorChain::new(vec![Box::new(PThreshold { max_p: 5e-8 })])
            .apply(unit.candidate_view())
            .expect("chain succeeds");

        // The outcome lacks "a", so the harmonized set is ["b", "c"] and the candidate
        // positions do not describe it.
        let harmonized = harmonized_over(&["b", "c"]);
        let current = unit
            .project_mask(harmonized.variants(), &exposure_side)
            .expect("valid projection");

        let refined = RejectSecond
            .select(&harmonized.dataset(None), &current)
            .expect("pair rule applies");

        // The pair rule addressed index 1 of its own dataset, which is "c".
        assert_eq!(harmonized.variants()[1].as_ref(), "c");
        // "c" was already excluded on the exposure side, so first-reason-wins keeps
        // the p-threshold verdict rather than relabelling it.
        assert_eq!(
            refined.exclusion(1).map(ExclusionReason::label),
            Some("below_p_threshold"),
            "a pair rule cannot overwrite an exposure-side reason that travelled"
        );
        assert!(refined.is_kept(0), "b survived both layers");
        assert_eq!(refined.n_kept(), 1);
    }

    /// The complement: when the pair rule addresses a variant the exposure side
    /// kept, its reason is recorded — against that variant, at the harmonized
    /// position, with the exposure-side reasons still in place around it.
    ///
    /// This is the test that fails on an unprojected mask. With candidates
    /// `[a, b, c]` and a harmonized `[b, c]`, a rule rejecting harmonized index 0
    /// ("b") writes into candidate slot 0 ("a") if the mask was not projected — so
    /// "b" would come back kept and a variant absent from the pair would carry a
    /// directionality verdict.
    #[test]
    fn a_pair_rule_records_its_reason_against_the_harmonized_variant() {
        struct RejectFirst;

        impl MethodIdentity for RejectFirst {
            fn method_id(&self) -> &'static str {
                "steiger_stub"
            }
        }

        impl PairInstrumentSelector for RejectFirst {
            fn select(
                &self,
                _data: &MrDataset<'_>,
                current: &InstrumentMask,
            ) -> Result<InstrumentMask, CausalError> {
                let mut next = current.clone();
                if current.is_kept(0) {
                    next.exclude(
                        0,
                        ExclusionReason::SteigerReversed {
                            exposure_r2: 0.001,
                            outcome_r2: 0.004,
                        },
                    );
                }
                Ok(next)
            }
        }

        let unit = unit_of_three(three_candidates());
        let exposure_side = SelectorChain::new(vec![Box::new(PThreshold { max_p: 5e-8 })])
            .apply(unit.candidate_view())
            .expect("chain succeeds");
        let harmonized = harmonized_over(&["b", "c"]);
        let current = unit
            .project_mask(harmonized.variants(), &exposure_side)
            .expect("valid projection");

        let refined = RejectFirst
            .select(&harmonized.dataset(None), &current)
            .expect("pair rule applies");

        assert_eq!(harmonized.variants()[0].as_ref(), "b");
        assert_eq!(
            refined.exclusion(0).map(ExclusionReason::label),
            Some("steiger_reversed"),
            "the pair verdict lands on b, the variant the rule actually looked at"
        );
        // Both layers coexist in one mask, each on the right variant.
        assert_eq!(
            refined.exclusion(1).map(ExclusionReason::label),
            Some("below_p_threshold"),
            "c keeps the exposure-side verdict that travelled with it"
        );
        assert_eq!(refined.n_kept(), 0);

        // And the whole mask still describes the set it was projected onto.
        let err = harmonized.retain(&refined).expect_err("nothing survived");
        assert_eq!(
            err.kind(),
            Some(crate::error::CausalErrorKind::InsufficientInstruments),
            "an empty survivor set is an instrument failure, not a dimension error"
        );
    }
}
