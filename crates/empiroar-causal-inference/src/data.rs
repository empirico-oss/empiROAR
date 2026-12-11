//! What an estimator is handed, and who owns it.
//!
//! [`HarmonizedInstruments`] owns the aligned effect-size matrices;
//! [`MrDataset`] is the borrowed view an estimator reads. The split follows the
//! workspace rule that numeric entry points take views and never take ownership
//! — the same instrument set is read by many estimators in one run, and none of
//! them should clone it.
//!
//! # Two read views, deliberately
//!
//! [`MrDataset`] is the pair-joined view: it exists only after an outcome has
//! been loaded and harmonized against the exposure. [`ExposureCandidates`] is
//! the exposure-only view, and it exists because most selection rules need
//! nothing from the outcome — typing them against [`MrDataset`] made
//! per-exposure selection unrepresentable and forced it into the per-pair loop.
//! The two live together so that which columns each carries, and therefore which
//! work each makes possible, is legible in one place.
//!
//! # One type for univariable and multivariable
//!
//! Exposures are a matrix column dimension (`P`), not a separate code path.
//! `P == 1` is univariable MR and `P > 1` is MVMR; the plurality condition
//! ([`MrDataset::satisfies_plurality`]) is the same inequality in both cases.
//! Carrying two parallel types would double every estimator.

use std::sync::Arc;

use empiroar_sumstats::SumstatRow;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::error::{CausalError, CausalErrorKind};
use crate::ld_source::LdMatrix;

/// The exposure side of an instrument set: `J x P` effects, standard errors, and
/// sample sizes, grouped so they cannot be confused with the outcome side.
///
/// # What grouping by role does and does not prevent
///
/// [`HarmonizedInstruments::new`] takes nine same-typed arrays positionally, so
/// a beta/se transposition passes *every* check. Probed
/// against the real constructor: transposing `beta_exposure` with `se_exposure`
/// returned `Ok`, and the resulting IVW point estimate was **5.0 where the truth
/// was 0.5** — a 10x error, silently. Every shape check passed, because a
/// transposition does not change either array's shape.
///
/// Grouping by role makes the **cross-role** swap a compile error: exposures are
/// `Array2` (`J x P`), the outcome is `Array1` (`J`), so passing one where the
/// other belongs does not type-check. That is stronger than a test, which is why
/// there is no runtime test for it.
///
/// It does **not** eliminate the swap *within* a role. `beta`, `se`, and `n` are
/// still three same-typed `Array2`s in a row, so the same footgun survives at a
/// three-argument scale. What catches it is [`HarmonizedInstruments::new`]
/// validating the property that distinguishes the two arrays: an SE must be
/// strictly positive, so a swap is caught exactly when the *true beta array*
/// contains a non-positive value, because the swap puts that value in the SE
/// slot. Measured on the three-instrument fixture:
///
/// ```text
///   correct order                      -> beta 0.5   (the truth)
///   beta/se swapped, all betas > 0     -> beta 5.0   accepted, 10x wrong
///   beta/se swapped, one beta negative -> rejected: "exposure standard error
///                                         for b on exposure is -0.04"
/// ```
///
/// So the residual gap is precisely: an exposure whose effects are *all* positive
/// (or all negative) can still have its beta and se transposed silently. Real
/// effect sizes usually straddle zero across instruments, which is why this
/// catches most cases in practice — but "usually" is not "always", and saying so
/// plainly matters more than the gap itself: a reader who believes the swap is
/// impossible stops checking for it.
#[derive(Debug, Clone, PartialEq)]
pub struct ExposureAssociations {
    beta: Array2<f64>,
    se: Array2<f64>,
    n: Array2<f64>,
}

impl ExposureAssociations {
    /// Group three `J x P` arrays after checking they agree on shape.
    ///
    /// Shape agreement is all this constructor can check, and deliberately so:
    /// the numeric validation that matters (SE positivity, beta finiteness) needs
    /// to name the offending *variant* to be actionable for an operator, and the
    /// variant index lives on [`HarmonizedInstruments`], not here. Splitting it
    /// the other way — passing the labels down into a numeric container purely so
    /// it can format a message — would buy nothing and duplicate the index.
    pub fn new(beta: Array2<f64>, se: Array2<f64>, n: Array2<f64>) -> Result<Self, CausalError> {
        agree_2d("se_exposure", &se, "beta_exposure", &beta)?;
        agree_2d("n_exposure", &n, "beta_exposure", &beta)?;
        Ok(ExposureAssociations { beta, se, n })
    }
}

/// The outcome side of an instrument set: `J` effects, standard errors, and
/// sample sizes.
///
/// The `Array1` counterpart to [`ExposureAssociations`] — see that type's docs for
/// what the role grouping prevents and what it does not.
#[derive(Debug, Clone, PartialEq)]
pub struct OutcomeAssociations {
    beta: Array1<f64>,
    se: Array1<f64>,
    n: Array1<f64>,
}

impl OutcomeAssociations {
    /// Group three `J`-length arrays after checking they agree on length.
    ///
    /// See [`ExposureAssociations::new`] for why the numeric validation lives on
    /// [`HarmonizedInstruments::new`] rather than here.
    pub fn new(beta: Array1<f64>, se: Array1<f64>, n: Array1<f64>) -> Result<Self, CausalError> {
        agree_1d("se_outcome", &se, "beta_outcome", &beta)?;
        agree_1d("n_outcome", &n, "beta_outcome", &beta)?;
        Ok(OutcomeAssociations { beta, se, n })
    }
}

/// Two `J x P` arrays in the same role must have identical shapes.
fn agree_2d(
    name: &str,
    a: &Array2<f64>,
    reference_name: &str,
    reference: &Array2<f64>,
) -> Result<(), CausalError> {
    if a.shape() != reference.shape() {
        return Err(CausalError::analysis(
            CausalErrorKind::IncompatibleMatrixDimensions,
            format!(
                "{name} is {}x{} but {reference_name} is {}x{}",
                a.nrows(),
                a.ncols(),
                reference.nrows(),
                reference.ncols()
            ),
        ));
    }
    Ok(())
}

/// Two `J`-length arrays in the same role must have identical lengths.
fn agree_1d(
    name: &str,
    a: &Array1<f64>,
    reference_name: &str,
    reference: &Array1<f64>,
) -> Result<(), CausalError> {
    if a.len() != reference.len() {
        return Err(CausalError::analysis(
            CausalErrorKind::IncompatibleMatrixDimensions,
            format!(
                "{name} has {} entries but {reference_name} has {}",
                a.len(),
                reference.len()
            ),
        ));
    }
    Ok(())
}

/// Aligned exposure and outcome effects over a shared instrument set.
///
/// "Harmonized" is a precondition, not a hope: every row's effect refers to the
/// same allele across exposures and outcome, every standard error is positive and
/// finite, and every effect size is finite. Construction validates the shapes and
/// those numeric guarantees; the allele alignment itself is the harmonizer's job
/// upstream.
#[derive(Debug, Clone, PartialEq)]
pub struct HarmonizedInstruments {
    variants: Vec<Arc<str>>,
    exposure_ids: Vec<Arc<str>>,
    outcome_id: Arc<str>,
    beta_exposure: Array2<f64>,
    se_exposure: Array2<f64>,
    beta_outcome: Array1<f64>,
    se_outcome: Array1<f64>,
    n_exposure: Array2<f64>,
    n_outcome: Array1<f64>,
}

impl HarmonizedInstruments {
    /// Assemble from role-grouped, column-aligned arrays.
    ///
    /// Takes [`ExposureAssociations`] and [`OutcomeAssociations`] rather than six loose
    /// arrays so that handing the outcome's effects to the exposure side is a type
    /// error instead of a 10x wrong answer — see [`ExposureAssociations`] for the
    /// measurement and for the residual gap this does *not* close.
    ///
    /// Each group already agreed with itself on shape. What only this constructor
    /// can check is what the groups cannot see:
    ///
    /// - that both groups agree with `variants` and `exposure_ids` on `J` and `P`,
    ///   because a transposed or short array produces a silently wrong estimate
    ///   rather than a panic;
    /// - that every standard error is strictly positive and finite, and every beta
    ///   is finite, **named by variant** — which needs the variant index that lives
    ///   here.
    ///
    /// Note what stays undetectable: two groups built over *different* variant
    /// sets of the same length are indistinguishable from correctly-aligned ones.
    /// Only the harmonizer that produced them can rule that out, which is why
    /// alignment is documented as this type's precondition rather than claimed as
    /// its guarantee.
    pub fn new(
        variants: Vec<Arc<str>>,
        exposure_ids: Vec<Arc<str>>,
        outcome_id: Arc<str>,
        exposure: ExposureAssociations,
        outcome: OutcomeAssociations,
    ) -> Result<Self, CausalError> {
        let j = variants.len();
        let p = exposure_ids.len();

        if j == 0 {
            return Err(CausalError::analysis(
                CausalErrorKind::InsufficientInstruments,
                "no instruments",
            ));
        }
        if p == 0 {
            return Err(CausalError::analysis(
                CausalErrorKind::IncompatibleMatrixDimensions,
                "no exposures",
            ));
        }

        let expect_2d = |name: &str, a: &Array2<f64>| -> Result<(), CausalError> {
            if a.nrows() != j || a.ncols() != p {
                return Err(CausalError::analysis(
                    CausalErrorKind::IncompatibleMatrixDimensions,
                    format!(
                        "{name} is {}x{} but {j} instruments x {p} exposures were indexed",
                        a.nrows(),
                        a.ncols()
                    ),
                ));
            }
            Ok(())
        };
        let expect_1d = |name: &str, a: &Array1<f64>| -> Result<(), CausalError> {
            if a.len() != j {
                return Err(CausalError::analysis(
                    CausalErrorKind::IncompatibleMatrixDimensions,
                    format!("{name} has {} entries for {j} instruments", a.len()),
                ));
            }
            Ok(())
        };

        // Only one array per group needs checking against the index: the group
        // constructors already established that all three of theirs agree.
        expect_2d("beta_exposure", &exposure.beta)?;
        expect_1d("beta_outcome", &outcome.beta)?;

        for (index, se) in outcome.se.iter().enumerate() {
            if !se.is_finite() || *se <= 0.0 {
                return Err(CausalError::analysis(
                    CausalErrorKind::DegenerateInstrumentSet,
                    format!(
                        "outcome standard error for {} is {se}, which cannot be weighted",
                        variants[index]
                    ),
                ));
            }
        }
        for (index, beta) in outcome.beta.iter().enumerate() {
            if !beta.is_finite() {
                return Err(CausalError::analysis(
                    CausalErrorKind::DegenerateInstrumentSet,
                    format!(
                        "outcome effect for {} is {beta}, which cannot be weighted",
                        variants[index]
                    ),
                ));
            }
        }
        for ((index, exposure_column), se) in exposure.se.indexed_iter() {
            if !se.is_finite() || *se <= 0.0 {
                return Err(CausalError::analysis(
                    CausalErrorKind::DegenerateInstrumentSet,
                    format!(
                        "exposure standard error for {} on {} is {se}, which cannot be weighted",
                        variants[index], exposure_ids[exposure_column]
                    ),
                ));
            }
        }
        for ((index, exposure_column), beta) in exposure.beta.indexed_iter() {
            if !beta.is_finite() {
                return Err(CausalError::analysis(
                    CausalErrorKind::DegenerateInstrumentSet,
                    format!(
                        "exposure effect for {} on {} is {beta}, which cannot be weighted",
                        variants[index], exposure_ids[exposure_column]
                    ),
                ));
            }
        }

        Ok(HarmonizedInstruments {
            variants,
            exposure_ids,
            outcome_id,
            beta_exposure: exposure.beta,
            se_exposure: exposure.se,
            beta_outcome: outcome.beta,
            se_outcome: outcome.se,
            n_exposure: exposure.n,
            n_outcome: outcome.n,
        })
    }

    /// The borrowed view estimators read. `ld` is `None` when instruments are
    /// treated as independent.
    pub fn dataset<'a>(&'a self, ld: Option<&'a LdMatrix>) -> MrDataset<'a> {
        MrDataset {
            variants: &self.variants,
            exposure_ids: &self.exposure_ids,
            outcome_id: &self.outcome_id,
            beta_exposure: self.beta_exposure.view(),
            se_exposure: self.se_exposure.view(),
            beta_outcome: self.beta_outcome.view(),
            se_outcome: self.se_outcome.view(),
            n_exposure: self.n_exposure.view(),
            n_outcome: self.n_outcome.view(),
            ld,
        }
    }

    pub fn n_instruments(&self) -> usize {
        self.variants.len()
    }

    pub fn n_exposures(&self) -> usize {
        self.exposure_ids.len()
    }

    pub fn variants(&self) -> &[Arc<str>] {
        &self.variants
    }

    pub fn exposure_ids(&self) -> &[Arc<str>] {
        &self.exposure_ids
    }

    pub fn outcome_id(&self) -> &Arc<str> {
        &self.outcome_id
    }

    /// The subset of instruments `mask` keeps, as a new owned set.
    ///
    /// Selection happens after assembly, and every array plus the variant index
    /// must shrink together — which is exactly the operation that goes wrong
    /// when callers slice arrays by hand.
    pub fn retain(&self, mask: &InstrumentMask) -> Result<HarmonizedInstruments, CausalError> {
        if mask.len() != self.n_instruments() {
            return Err(CausalError::analysis(
                CausalErrorKind::IncompatibleMatrixDimensions,
                format!(
                    "mask covers {} instruments but the set has {}",
                    mask.len(),
                    self.n_instruments()
                ),
            ));
        }
        let kept: Vec<usize> = mask.kept_indices().collect();

        // `select` gathers whole rows along the instrument axis, which is the same
        // operation a nested scalar loop performs one element at a
        // time. ndarray does it per row rather than per element, and — more to the
        // point — the six calls cannot drift out of step with each other the way
        // six hand-written index expressions could.
        let exposure = ExposureAssociations::new(
            self.beta_exposure.select(Axis(0), &kept),
            self.se_exposure.select(Axis(0), &kept),
            self.n_exposure.select(Axis(0), &kept),
        )?;
        let outcome = OutcomeAssociations::new(
            self.beta_outcome.select(Axis(0), &kept),
            self.se_outcome.select(Axis(0), &kept),
            self.n_outcome.select(Axis(0), &kept),
        )?;

        // Re-assembled through `new` rather than constructed directly, so a mask
        // that keeps nothing is rejected as an empty instrument set instead of
        // yielding a zero-row dataset.
        HarmonizedInstruments::new(
            kept.iter().map(|&i| self.variants[i].clone()).collect(),
            self.exposure_ids.clone(),
            self.outcome_id.clone(),
            exposure,
            outcome,
        )
    }
}

/// The borrowed instrument set one estimator reads.
#[derive(Debug, Clone, Copy)]
pub struct MrDataset<'a> {
    variants: &'a [Arc<str>],
    exposure_ids: &'a [Arc<str>],
    outcome_id: &'a Arc<str>,
    beta_exposure: ArrayView2<'a, f64>,
    se_exposure: ArrayView2<'a, f64>,
    beta_outcome: ArrayView1<'a, f64>,
    se_outcome: ArrayView1<'a, f64>,
    n_exposure: ArrayView2<'a, f64>,
    n_outcome: ArrayView1<'a, f64>,
    ld: Option<&'a LdMatrix>,
}

impl<'a> MrDataset<'a> {
    /// Number of instruments, `J`.
    pub fn n_instruments(&self) -> usize {
        self.variants.len()
    }

    /// Number of exposures, `P`. 1 for univariable MR.
    pub fn n_exposures(&self) -> usize {
        self.exposure_ids.len()
    }

    pub fn variants(&self) -> &'a [Arc<str>] {
        self.variants
    }

    pub fn exposure_ids(&self) -> &'a [Arc<str>] {
        self.exposure_ids
    }

    pub fn outcome_id(&self) -> &'a Arc<str> {
        self.outcome_id
    }

    /// `J x P` instrument-exposure effects.
    pub fn beta_exposure(&self) -> ArrayView2<'a, f64> {
        self.beta_exposure
    }

    pub fn se_exposure(&self) -> ArrayView2<'a, f64> {
        self.se_exposure
    }

    /// `J` instrument-outcome effects.
    pub fn beta_outcome(&self) -> ArrayView1<'a, f64> {
        self.beta_outcome
    }

    pub fn se_outcome(&self) -> ArrayView1<'a, f64> {
        self.se_outcome
    }

    pub fn n_exposure(&self) -> ArrayView2<'a, f64> {
        self.n_exposure
    }

    pub fn n_outcome(&self) -> ArrayView1<'a, f64> {
        self.n_outcome
    }

    /// Signed LD over the instruments, when they are not assumed independent.
    pub fn ld(&self) -> Option<&'a LdMatrix> {
        self.ld
    }

    /// Inverse-variance weights from the outcome standard errors, `1 / se^2`.
    ///
    /// The weighting every second-order estimator starts from, derived here so
    /// no method re-implements it.
    ///
    /// # Why this one still allocates
    ///
    /// The per-pair allocation audit that removed [`MrDataset::mean_f_statistic`]'s
    /// array left this one, and the reason is worth recording so it is not
    /// "optimized" on the strength of the sibling. The premise for removing it was
    /// that the caller only folds — it does not. `ivw_fe` reads `weights[j]` inside
    /// its accumulation loop **and** hands the whole view to `cochran_q`, which
    /// reads it again. Returning an iterator would mean recomputing `1 / se^2` for
    /// every instrument twice, trading one `J`-element allocation for `J` extra
    /// divisions and a second traversal — not obviously better, and not measured.
    ///
    /// A method that genuinely folds once should read `se_outcome` directly, which
    /// costs nothing; this returns the materialized weights because more than one
    /// pass over them is the normal case, not the exception.
    pub fn outcome_weights(&self) -> Array1<f64> {
        self.se_outcome.mapv(|se| 1.0 / (se * se))
    }

    /// Per-instrument F statistic for exposure `exposure`, `(beta / se)^2`.
    ///
    /// The conventional instrument-strength measure. A mean below 10 is the
    /// usual weak-instrument warning line.
    ///
    /// Materialized, because a caller wanting the per-instrument values wants them
    /// all — the per-instrument result table carries one per row. A caller wanting
    /// only the mean should use [`MrDataset::mean_f_statistic`], which does not go
    /// through here.
    pub fn instrument_f_statistics(&self, exposure: usize) -> Array1<f64> {
        Array1::from_iter(self.f_statistics(exposure))
    }

    /// Mean F across instruments for `exposure`.
    ///
    /// Folds rather than materializing. Taking the mean of
    /// [`MrDataset::instrument_f_statistics`] would allocate a `J`-element array per
    /// fit only to produce one number and drop it. `ivw_fe` calls this once per pair,
    /// so at f·K² pairs that is f·K² allocations for a sum.
    ///
    /// `NaN` for an empty instrument set (`0 / 0`), unchanged: `HarmonizedInstruments`
    /// cannot be empty, so the case is unreachable through the normal path and
    /// inventing a different answer here would only hide a caller that found
    /// another way in.
    pub fn mean_f_statistic(&self, exposure: usize) -> f64 {
        let (sum, count) = self
            .f_statistics(exposure)
            .fold((0.0, 0usize), |(sum, count), f| (sum + f, count + 1));
        sum / count as f64
    }

    /// `(beta / se)^2` per instrument for `exposure`, lazily.
    ///
    /// The shared definition behind the two public F methods, so the formula has
    /// one home and neither of them re-derives it.
    fn f_statistics(&self, exposure: usize) -> impl Iterator<Item = f64> + '_ {
        self.beta_exposure
            .column(exposure)
            .into_iter()
            .zip(self.se_exposure.column(exposure))
            .map(|(beta, se)| {
                let t = beta / se;
                t * t
            })
    }

    /// True when there are at least as many instruments as exposures.
    ///
    /// The identification floor: with `J < P` the system is underdetermined
    /// whatever the estimator. The plurality condition the robust methods rely
    /// on is stronger still (a plurality of *valid* instruments), but that
    /// cannot be checked from the data alone — this is the part that can.
    pub fn satisfies_plurality(&self) -> bool {
        self.n_instruments() >= self.n_exposures()
    }
}

/// An LD matrix must be indexed by exactly `rows`' variant ids, in exactly their
/// order.
///
/// Shared by [`ExposureCandidates::new`] and
/// [`ExposureWorkUnit::new`](crate::fanout::ExposureWorkUnit::new) — the two places an
/// LD matrix meets the rows it claims to describe. One implementation rather than two,
/// because these are the same check at two boundaries, and the copies had already
/// diverged: only one compared the order.
///
/// The two failures are reported separately because their remedies differ. A length
/// mismatch is usually the wrong matrix paired with the wrong rows; an order mismatch
/// is a source returning the right variants in its own order. `context` is the
/// exposure id, so an operator knows which of K exposures failed.
pub(crate) fn require_ld_indexed_by(
    context: &Arc<str>,
    rows: &[SumstatRow],
    matrix: &LdMatrix,
) -> Result<(), CausalError> {
    if matrix.n() != rows.len() {
        return Err(CausalError::analysis(
            CausalErrorKind::IncompatibleMatrixDimensions,
            format!(
                "{context}: LD matrix covers {} variants but {} candidates were supplied",
                matrix.n(),
                rows.len()
            ),
        ));
    }
    for (index, row) in rows.iter().enumerate() {
        if matrix.variants()[index] != row.variant_id {
            return Err(CausalError::analysis(
                CausalErrorKind::IncompatibleMatrixDimensions,
                format!(
                    "{context}: LD matrix index {index} is {} but candidate {index} is {}; the \
                     matrix must be indexed by the candidate order",
                    matrix.variants()[index],
                    row.variant_id
                ),
            ));
        }
    }
    Ok(())
}

/// One exposure's candidate instruments, borrowed, with no outcome side.
///
/// # Why this is not [`MrDataset`]
///
/// Most selection rules read the exposure alone: a p-value threshold, an LD
/// clump, an instrument-strength filter. None of them has any use for the
/// outcome's effects — but [`MrDataset`] cannot be built without them, because
/// [`HarmonizedInstruments::new`] requires [`OutcomeAssociations`]. A rule typed
/// against [`MrDataset`] is therefore a rule that cannot run until an outcome has
/// been loaded and harmonized.
///
/// That is not merely inelegant, it is the crate's main scaling decision made
/// backwards. For a fixed exposure the candidate set is identical for every
/// outcome (see [`crate::fanout`]), so selection belongs once per exposure —
/// O(K) — and a rule that can only see a pair runs O(K²) times instead. It also
/// orders the work wrongly: the outcome read would have to happen *before* the
/// pruning that might have shown it was not worth doing, which forecloses any
/// later decision to skip pairs cheaply.
///
/// So the exposure-side columns get their own view, and the rules that genuinely
/// need both sides get their own seam
/// ([`PairInstrumentSelector`](crate::instruments::PairInstrumentSelector)).
/// Each rule declares in its type which data it needs, and cannot ask for work
/// it does not need done.
///
/// # The index invariant, and where it stops
///
/// Index `i` means the same variant in [`ExposureCandidates::rows`], in
/// [`ExposureCandidates::ld`], and in an [`InstrumentMask`] built over this view. That
/// is the *candidate* index space, and it is **not** the [`HarmonizedInstruments`]
/// one: harmonization drops candidates, so every index above a gap has shifted down. A
/// mask built here therefore does not describe a harmonized set until
/// [`ExposureWorkUnit::project_mask`](crate::fanout::ExposureWorkUnit::project_mask)
/// reindexes it — which raises nothing if skipped, so it is a step rather than a
/// formality.
#[derive(Debug, Clone, Copy)]
pub struct ExposureCandidates<'a> {
    exposure_id: &'a Arc<str>,
    rows: &'a [SumstatRow],
    ld: Option<&'a LdMatrix>,
}

impl<'a> ExposureCandidates<'a> {
    /// Borrow one exposure's candidates, and the LD over them when there is any.
    ///
    /// Rejects an empty candidate set, matching
    /// [`ExposureWorkUnit::new`](crate::fanout::ExposureWorkUnit::new): a chain over
    /// nothing returns a zero-length mask, which first fails at
    /// [`HarmonizedInstruments::retain`] as an empty instrument set — after the outcome
    /// load it could have preceded, and without naming the exposure.
    ///
    /// Rejects an LD matrix that is not indexed by exactly `rows`, in their order.
    /// Length and order both, because a short matrix misaligns every index above the
    /// gap and a reordered one misaligns while every dimension check passes; both give
    /// a plausible wrong estimate rather than an error.
    ///
    /// The order check is not left to the work unit having run it first: this
    /// constructor is public, so arriving through a work unit is a convention rather
    /// than a guarantee. It is O(J) against a once-per-exposure construction, so it is
    /// not on any per-pair path.
    pub fn new(
        exposure_id: &'a Arc<str>,
        rows: &'a [SumstatRow],
        ld: Option<&'a LdMatrix>,
    ) -> Result<Self, CausalError> {
        if rows.is_empty() {
            return Err(CausalError::analysis(
                CausalErrorKind::InsufficientInstruments,
                format!("{exposure_id} has no candidate instruments"),
            ));
        }
        if let Some(matrix) = ld {
            require_ld_indexed_by(exposure_id, rows, matrix)?;
        }
        Ok(ExposureCandidates {
            exposure_id,
            rows,
            ld,
        })
    }

    pub fn exposure_id(&self) -> &'a Arc<str> {
        self.exposure_id
    }

    /// The candidate rows, in index order.
    ///
    /// Handed out whole rather than re-exposed field by field: a rule needs
    /// different columns than the next one (a clump wants `position`, a strength
    /// filter wants `beta`/`se`, a palindrome check wants `alleles` and `eaf`),
    /// and [`SumstatRow`] already owns the derived quantities worth sharing —
    /// [`SumstatRow::weight`] and [`SumstatRow::z`]. Projecting a fixed subset
    /// here would either omit a column some rule needs or duplicate formulas
    /// that have a home.
    pub fn rows(&self) -> &'a [SumstatRow] {
        self.rows
    }

    /// How many candidates the view covers — always at least one, since
    /// [`ExposureCandidates::new`] rejects an empty set.
    ///
    /// There is deliberately no `is_empty`: it could only ever return `false`, and a
    /// method whose answer is constant invites a caller to write a guard that never
    /// fires and to believe the empty case is handled somewhere.
    pub fn n_candidates(&self) -> usize {
        self.rows.len()
    }

    /// The variant at `index`, for naming it in an [`ExclusionReason`].
    pub fn variant_id(&self, index: usize) -> Option<&'a Arc<str>> {
        self.rows.get(index).map(|row| &row.variant_id)
    }

    /// LD over the candidates, `None` when the configured rules do not need it.
    pub fn ld(&self) -> Option<&'a LdMatrix> {
        self.ld
    }
}

/// Why an instrument was not used.
///
/// # This is the only taxonomy the result table carries
///
/// Exclusions arise in two layers: the ingestion layer drops variants that
/// cannot be aligned across datasets, and the selection layer drops variants
/// that align fine but fail a rule. The ingestion layer has its own richer
/// reason type — it knows about strands and palindromes, which mean nothing
/// here — but there is exactly **one** `exclusion_reason` column in the result
/// table, so those reasons are mapped into
/// [`ExclusionReason::HarmonizationFailed`] rather than becoming a second,
/// parallel set of labels.
///
/// That matters because two taxonomies feeding one column is two sources of
/// truth: the labels drift, overlap, or collide, and a consumer grouping by
/// reason silently splits one cause across two names. The mapping keeps the
/// column's vocabulary closed and enumerable from this enum alone.
#[derive(Debug, Clone, PartialEq)]
pub enum ExclusionReason {
    /// Association with the exposure was weaker than the selection threshold.
    BelowPThreshold { p_value: f64, threshold: f64 },
    /// In LD with a retained instrument above the clumping threshold.
    LdPruned { retained: Arc<str>, r2: f64 },
    /// Individually too weak to serve as an instrument.
    WeakInstrument { f_statistic: f64, threshold: f64 },
    /// The Steiger directionality test placed this variant's primary
    /// association on the outcome rather than the exposure.
    SteigerReversed { exposure_r2: f64, outcome_r2: f64 },
    /// Network-aware screening assigned the variant to a different trait.
    ScreenedToOtherTrait { trait_id: Arc<str> },
    /// Absent from the outcome dataset, so no ratio is computable.
    MissingInOutcome,
    /// The variant could not be aligned onto a common effect allele across the
    /// datasets.
    ///
    /// `cause` is the ingestion layer's own reason label (an allele mismatch, an
    /// unresolvable palindrome, a non-CPRA variant id), carried through verbatim
    /// so no detail is lost, while the table's reason column keeps a single
    /// stable value. This variant is the seam described on the enum: the
    /// ingestion layer maps into it rather than adding labels of its own.
    HarmonizationFailed { cause: String },
    /// Excluded by an estimator's own invalid-instrument selection (cML's
    /// invalid set, EILLS's `S*` filter).
    MethodRejected { method_id: &'static str },
}

impl ExclusionReason {
    /// Stable snake_case label for the result table's reason column.
    pub fn label(&self) -> &'static str {
        match self {
            ExclusionReason::BelowPThreshold { .. } => "below_p_threshold",
            ExclusionReason::LdPruned { .. } => "ld_pruned",
            ExclusionReason::WeakInstrument { .. } => "weak_instrument",
            ExclusionReason::SteigerReversed { .. } => "steiger_reversed",
            ExclusionReason::ScreenedToOtherTrait { .. } => "screened_to_other_trait",
            ExclusionReason::MissingInOutcome => "missing_in_outcome",
            ExclusionReason::HarmonizationFailed { .. } => "harmonization_failed",
            ExclusionReason::MethodRejected { .. } => "method_rejected",
        }
    }

    /// Human-readable detail with the numbers that drove the decision, for the
    /// result table's detail column.
    pub fn detail(&self) -> String {
        match self {
            ExclusionReason::BelowPThreshold { p_value, threshold } => {
                format!("p = {p_value:.3e} > {threshold:.3e}")
            }
            ExclusionReason::LdPruned { retained, r2 } => {
                format!("r2 = {r2:.4} with retained {retained}")
            }
            ExclusionReason::WeakInstrument {
                f_statistic,
                threshold,
            } => format!("F = {f_statistic:.2} < {threshold:.2}"),
            ExclusionReason::SteigerReversed {
                exposure_r2,
                outcome_r2,
            } => format!("exposure r2 = {exposure_r2:.4} < outcome r2 = {outcome_r2:.4}"),
            ExclusionReason::ScreenedToOtherTrait { trait_id } => {
                format!("assigned to {trait_id}")
            }
            ExclusionReason::MissingInOutcome => "not present in the outcome dataset".to_string(),
            ExclusionReason::HarmonizationFailed { cause } => cause.clone(),
            ExclusionReason::MethodRejected { method_id } => {
                format!("rejected by {method_id}")
            }
        }
    }
}

/// Which instruments survived selection, and why the others did not.
///
/// Parallel to the instrument order it was built for, so index `i` always means
/// the same variant as index `i` in the effect matrices and the LD matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct InstrumentMask {
    reasons: Vec<Option<ExclusionReason>>,
}

impl InstrumentMask {
    /// A mask keeping every instrument.
    pub fn keep_all(n: usize) -> Self {
        InstrumentMask {
            reasons: vec![None; n],
        }
    }

    pub fn len(&self) -> usize {
        self.reasons.len()
    }

    pub fn is_empty(&self) -> bool {
        self.reasons.is_empty()
    }

    /// Exclude instrument `index`.
    ///
    /// The first reason recorded wins: selection runs as a pipeline of rules, and
    /// the earliest rule to reject a variant is the informative one. A later rule
    /// overwriting it would report "weak instrument" for a variant that was
    /// already LD-pruned and never evaluated for strength.
    pub fn exclude(&mut self, index: usize, reason: ExclusionReason) {
        if let Some(slot) = self.reasons.get_mut(index) {
            if slot.is_none() {
                *slot = Some(reason);
            }
        }
    }

    pub fn is_kept(&self, index: usize) -> bool {
        self.reasons
            .get(index)
            .map(Option::is_none)
            .unwrap_or(false)
    }

    pub fn exclusion(&self, index: usize) -> Option<&ExclusionReason> {
        self.reasons.get(index).and_then(Option::as_ref)
    }

    pub fn n_kept(&self) -> usize {
        self.reasons.iter().filter(|r| r.is_none()).count()
    }

    pub fn n_excluded(&self) -> usize {
        self.len() - self.n_kept()
    }

    /// Indices of the kept instruments, ascending.
    pub fn kept_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.reasons
            .iter()
            .enumerate()
            .filter_map(|(i, reason)| reason.is_none().then_some(i))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::{array, Array1, Array2};

    fn ids(names: &[&str]) -> Vec<Arc<str>> {
        names.iter().map(|n| Arc::from(*n)).collect()
    }

    /// Three instruments, one exposure, a clean 2:1 ratio in every row so the
    /// causal effect is exactly 0.5.
    fn univariable() -> HarmonizedInstruments {
        HarmonizedInstruments::new(
            ids(&["1:100:A:G", "1:200:C:T", "2:300:G:A"]),
            ids(&["exposure"]),
            Arc::from("outcome"),
            ExposureAssociations::new(
                Array2::from_shape_vec((3, 1), vec![0.20, 0.40, 0.10]).expect("shape"),
                Array2::from_shape_vec((3, 1), vec![0.02, 0.04, 0.01]).expect("shape"),
                Array2::from_shape_vec((3, 1), vec![10_000.0, 10_000.0, 10_000.0]).expect("shape"),
            )
            .expect("exposure shapes agree"),
            OutcomeAssociations::new(
                array![0.10, 0.20, 0.05],
                array![0.01, 0.02, 0.01],
                array![20_000.0, 20_000.0, 20_000.0],
            )
            .expect("outcome shapes agree"),
        )
        .expect("valid instruments")
    }

    #[test]
    fn a_dataset_reports_its_dimensions() {
        let instruments = univariable();
        let dataset = instruments.dataset(None);
        assert_eq!(dataset.n_instruments(), 3);
        assert_eq!(dataset.n_exposures(), 1);
        assert!(dataset.ld().is_none());
        assert_eq!(dataset.outcome_id().as_ref(), "outcome");
    }

    #[test]
    fn an_empty_instrument_set_is_rejected() {
        let err = HarmonizedInstruments::new(
            vec![],
            ids(&["exposure"]),
            Arc::from("outcome"),
            ExposureAssociations::new(
                Array2::zeros((0, 1)),
                Array2::zeros((0, 1)),
                Array2::zeros((0, 1)),
            )
            .expect("exposure shapes agree"),
            OutcomeAssociations::new(Array1::zeros(0), Array1::zeros(0), Array1::zeros(0))
                .expect("outcome shapes agree"),
        )
        .expect_err("must reject");
        assert_eq!(err.kind(), Some(CausalErrorKind::InsufficientInstruments));
    }

    /// A transposed exposure block has the right element count but the wrong
    /// shape, and would otherwise pair instrument 0 with exposure 0's second
    /// value. This is the mistake the shape checks exist to catch.
    ///
    /// Transposed *uniformly*, so the three arrays still agree with each other and
    /// the group constructor has nothing to object to — the disagreement is with
    /// the variant index, which only `HarmonizedInstruments::new` holds. That is
    /// the split being tested: the group checks internal consistency, the outer
    /// constructor checks consistency with the index.
    #[test]
    fn a_transposed_exposure_block_is_rejected_against_the_index() {
        let err = HarmonizedInstruments::new(
            ids(&["a", "b", "c"]),
            ids(&["exposure"]),
            Arc::from("outcome"),
            ExposureAssociations::new(
                Array2::from_shape_vec((1, 3), vec![0.2, 0.4, 0.1]).expect("shape"),
                Array2::from_shape_vec((1, 3), vec![0.02, 0.04, 0.01]).expect("shape"),
                Array2::from_shape_vec((1, 3), vec![1.0, 1.0, 1.0]).expect("shape"),
            )
            .expect("a uniformly transposed block is internally consistent"),
            OutcomeAssociations::new(
                array![0.1, 0.2, 0.05],
                array![0.01, 0.02, 0.01],
                array![1.0, 1.0, 1.0],
            )
            .expect("outcome shapes agree"),
        )
        .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("beta_exposure"), "{err}");
    }

    /// Transposing only *part* of the exposure block is caught one layer earlier,
    /// by the group constructor, because the three arrays disagree with
    /// each other. Naming both arrays in the message is the point: "se_exposure
    /// is 3x1 but beta_exposure is 1x3" says which one to look at.
    #[test]
    fn an_internally_inconsistent_exposure_block_is_rejected_by_its_own_constructor() {
        let err = ExposureAssociations::new(
            Array2::from_shape_vec((1, 3), vec![0.2, 0.4, 0.1]).expect("shape"),
            Array2::from_shape_vec((3, 1), vec![0.02, 0.04, 0.01]).expect("shape"),
            Array2::from_shape_vec((1, 3), vec![1.0, 1.0, 1.0]).expect("shape"),
        )
        .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("se_exposure"), "{err}");
        assert!(err.to_string().contains("beta_exposure"), "{err}");
    }

    /// A uniformly short outcome block is internally consistent, so it is the
    /// index that rejects it.
    #[test]
    fn a_short_outcome_block_is_rejected_against_the_index() {
        let err = HarmonizedInstruments::new(
            ids(&["a", "b", "c"]),
            ids(&["exposure"]),
            Arc::from("outcome"),
            ExposureAssociations::new(
                Array2::from_shape_vec((3, 1), vec![0.2, 0.4, 0.1]).expect("shape"),
                Array2::from_shape_vec((3, 1), vec![0.02, 0.04, 0.01]).expect("shape"),
                Array2::from_shape_vec((3, 1), vec![1.0, 1.0, 1.0]).expect("shape"),
            )
            .expect("exposure shapes agree"),
            OutcomeAssociations::new(array![0.1, 0.2], array![0.01, 0.02], array![1.0, 1.0])
                .expect("a uniformly short block is internally consistent"),
        )
        .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("beta_outcome"), "{err}");
    }

    /// The outcome counterpart: a short `n` against a full-length beta is the
    /// group's own business, and it names both arrays.
    #[test]
    fn an_internally_inconsistent_outcome_block_is_rejected_by_its_own_constructor() {
        let err = OutcomeAssociations::new(
            array![0.1, 0.2, 0.05],
            array![0.01, 0.02, 0.01],
            array![1.0, 1.0],
        )
        .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("n_outcome"), "{err}");
        assert!(err.to_string().contains("beta_outcome"), "{err}");
    }

    /// An unweightable standard error must be rejected at assembly, naming the
    /// variant, rather than becoming an infinity inside an estimator.
    #[test]
    fn a_zero_standard_error_is_rejected_and_names_the_variant() {
        let err = HarmonizedInstruments::new(
            ids(&["1:100:A:G", "1:200:C:T"]),
            ids(&["exposure"]),
            Arc::from("outcome"),
            ExposureAssociations::new(
                Array2::from_shape_vec((2, 1), vec![0.2, 0.4]).expect("shape"),
                Array2::from_shape_vec((2, 1), vec![0.02, 0.04]).expect("shape"),
                Array2::from_shape_vec((2, 1), vec![1.0, 1.0]).expect("shape"),
            )
            .expect("exposure shapes agree"),
            OutcomeAssociations::new(array![0.1, 0.2], array![0.01, 0.0], array![1.0, 1.0])
                .expect("outcome shapes agree"),
        )
        .expect_err("must reject");
        assert_eq!(err.kind(), Some(CausalErrorKind::DegenerateInstrumentSet));
        assert!(err.to_string().contains("1:200:C:T"), "{err}");
    }

    /// The documented mitigation for a within-role beta/se transposition, pinned
    /// as a test because it is the only part of that story enforced at runtime —
    /// the cross-role half is a compile error and cannot be asserted here.
    ///
    /// A swap moves the true beta array into the SE slot, so an exposure with any
    /// negative effect is rejected by SE positivity, naming the variant. An
    /// exposure whose effects are all positive is *not* caught: see
    /// [`ExposureAssociations`] for the measured 5.0-versus-0.5 that leaves.
    #[test]
    fn a_transposed_beta_se_pair_is_caught_when_the_beta_array_has_a_negative() {
        let err = HarmonizedInstruments::new(
            ids(&["1:100:A:G", "1:200:C:T"]),
            ids(&["exposure"]),
            Arc::from("outcome"),
            ExposureAssociations::new(
                // The true SE array, now in the beta slot.
                Array2::from_shape_vec((2, 1), vec![0.02, 0.04]).expect("shape"),
                // The true beta array, containing a negative, now in the SE slot.
                Array2::from_shape_vec((2, 1), vec![0.2, -0.4]).expect("shape"),
                Array2::from_shape_vec((2, 1), vec![1.0, 1.0]).expect("shape"),
            )
            .expect("a swap does not change either shape, so the group accepts it"),
            OutcomeAssociations::new(array![0.1, 0.2], array![0.01, 0.02], array![1.0, 1.0])
                .expect("outcome shapes agree"),
        )
        .expect_err("must reject");
        assert_eq!(err.kind(), Some(CausalErrorKind::DegenerateInstrumentSet));
        assert!(err.to_string().contains("1:200:C:T"), "{err}");
        assert!(err.to_string().contains("standard error"), "{err}");
    }

    /// A non-finite beta must be rejected at assembly. IVW happens to catch a
    /// NaN through its own precision guard, but every future estimator would
    /// have to re-guard independently — so the property belongs to the assembled
    /// set, once.
    #[test]
    fn a_non_finite_exposure_beta_is_rejected_and_names_the_variant() {
        let err = HarmonizedInstruments::new(
            ids(&["1:100:A:G", "1:200:C:T"]),
            ids(&["exposure"]),
            Arc::from("outcome"),
            ExposureAssociations::new(
                Array2::from_shape_vec((2, 1), vec![0.2, f64::NAN]).expect("shape"),
                Array2::from_shape_vec((2, 1), vec![0.02, 0.04]).expect("shape"),
                Array2::from_shape_vec((2, 1), vec![1.0, 1.0]).expect("shape"),
            )
            .expect("exposure shapes agree"),
            OutcomeAssociations::new(array![0.1, 0.2], array![0.01, 0.02], array![1.0, 1.0])
                .expect("outcome shapes agree"),
        )
        .expect_err("must reject");
        assert_eq!(err.kind(), Some(CausalErrorKind::DegenerateInstrumentSet));
        assert!(err.to_string().contains("1:200:C:T"), "{err}");
    }

    #[test]
    fn a_non_finite_outcome_beta_is_rejected_and_names_the_variant() {
        let err = HarmonizedInstruments::new(
            ids(&["1:100:A:G", "1:200:C:T"]),
            ids(&["exposure"]),
            Arc::from("outcome"),
            ExposureAssociations::new(
                Array2::from_shape_vec((2, 1), vec![0.2, 0.4]).expect("shape"),
                Array2::from_shape_vec((2, 1), vec![0.02, 0.04]).expect("shape"),
                Array2::from_shape_vec((2, 1), vec![1.0, 1.0]).expect("shape"),
            )
            .expect("exposure shapes agree"),
            OutcomeAssociations::new(
                array![0.1, f64::INFINITY],
                array![0.01, 0.02],
                array![1.0, 1.0],
            )
            .expect("outcome shapes agree"),
        )
        .expect_err("must reject");
        assert_eq!(err.kind(), Some(CausalErrorKind::DegenerateInstrumentSet));
        assert!(err.to_string().contains("1:200:C:T"), "{err}");
    }

    #[test]
    fn outcome_weights_are_inverse_variance() {
        let instruments = univariable();
        let weights = instruments.dataset(None).outcome_weights();
        assert_abs_diff_eq!(weights[0], 10_000.0, epsilon = 1e-6);
        assert_abs_diff_eq!(weights[1], 2_500.0, epsilon = 1e-6);
    }

    #[test]
    fn f_statistics_are_squared_t_ratios() {
        let instruments = univariable();
        let dataset = instruments.dataset(None);
        let f = dataset.instrument_f_statistics(0);
        // 0.20 / 0.02 = 10 -> 100 for every row by construction.
        assert_abs_diff_eq!(f[0], 100.0, epsilon = 1e-9);
        assert_abs_diff_eq!(f[1], 100.0, epsilon = 1e-9);
        assert_abs_diff_eq!(dataset.mean_f_statistic(0), 100.0, epsilon = 1e-9);
    }

    /// The mean must average **every** instrument, over a set whose F statistics
    /// differ.
    ///
    /// The fixture above cannot show this: it is constructed so every F is exactly
    /// 100, and a mean that summed only the first instrument, or divided by the
    /// wrong count, still returns 100 there. That matters because
    /// `mean_f_statistic` folds instead of averaging the materialized array — the
    /// fold is where an off-by-one in the count would live, and this is the test
    /// that sees it.
    #[test]
    fn the_mean_f_statistic_averages_every_instrument() {
        let instruments = HarmonizedInstruments::new(
            ids(&["a", "b", "c"]),
            ids(&["exposure"]),
            Arc::from("outcome"),
            ExposureAssociations::new(
                // t ratios 10, 5, 2 -> F of 100, 25, 4.
                Array2::from_shape_vec((3, 1), vec![0.20, 0.20, 0.20]).expect("shape"),
                Array2::from_shape_vec((3, 1), vec![0.02, 0.04, 0.10]).expect("shape"),
                Array2::from_shape_vec((3, 1), vec![10_000.0, 10_000.0, 10_000.0]).expect("shape"),
            )
            .expect("exposure shapes agree"),
            OutcomeAssociations::new(
                array![0.10, 0.10, 0.10],
                array![0.01, 0.01, 0.01],
                array![20_000.0, 20_000.0, 20_000.0],
            )
            .expect("outcome shapes agree"),
        )
        .expect("valid instruments");
        let dataset = instruments.dataset(None);

        let per_instrument = dataset.instrument_f_statistics(0);
        assert_abs_diff_eq!(per_instrument[0], 100.0, epsilon = 1e-9);
        assert_abs_diff_eq!(per_instrument[1], 25.0, epsilon = 1e-9);
        assert_abs_diff_eq!(per_instrument[2], 4.0, epsilon = 1e-9);

        // (100 + 25 + 4) / 3
        assert_abs_diff_eq!(dataset.mean_f_statistic(0), 43.0, epsilon = 1e-9);
        // And the two agree, which is the property the fold has to preserve.
        assert_abs_diff_eq!(
            dataset.mean_f_statistic(0),
            per_instrument.sum() / per_instrument.len() as f64,
            epsilon = 1e-12
        );
    }

    /// Both F methods read the column they are asked for. A shared lazy definition
    /// makes a transposed `exposure` argument the kind of bug that shows up in one
    /// place, so it is pinned in one place.
    #[test]
    fn the_f_statistics_are_per_exposure() {
        let instruments = HarmonizedInstruments::new(
            ids(&["a"]),
            ids(&["strong", "weak"]),
            Arc::from("outcome"),
            ExposureAssociations::new(
                Array2::from_shape_vec((1, 2), vec![0.20, 0.20]).expect("shape"),
                Array2::from_shape_vec((1, 2), vec![0.02, 0.20]).expect("shape"),
                Array2::from_shape_vec((1, 2), vec![10_000.0, 10_000.0]).expect("shape"),
            )
            .expect("exposure shapes agree"),
            OutcomeAssociations::new(array![0.10], array![0.01], array![20_000.0])
                .expect("outcome shapes agree"),
        )
        .expect("valid instruments");
        let dataset = instruments.dataset(None);

        assert_abs_diff_eq!(dataset.mean_f_statistic(0), 100.0, epsilon = 1e-9);
        assert_abs_diff_eq!(dataset.mean_f_statistic(1), 1.0, epsilon = 1e-9);
    }

    /// `J >= P` is the identification floor, and it is the same inequality for
    /// univariable and multivariable MR.
    #[test]
    fn plurality_requires_at_least_as_many_instruments_as_exposures() {
        let instruments = univariable();
        assert!(instruments.dataset(None).satisfies_plurality());

        let two_exposures_one_instrument = HarmonizedInstruments::new(
            ids(&["a"]),
            ids(&["x", "y"]),
            Arc::from("outcome"),
            ExposureAssociations::new(
                Array2::from_shape_vec((1, 2), vec![0.2, 0.3]).expect("shape"),
                Array2::from_shape_vec((1, 2), vec![0.02, 0.03]).expect("shape"),
                Array2::from_shape_vec((1, 2), vec![1.0, 1.0]).expect("shape"),
            )
            .expect("exposure shapes agree"),
            OutcomeAssociations::new(array![0.1], array![0.01], array![1.0])
                .expect("outcome shapes agree"),
        )
        .expect("valid instruments");
        assert!(!two_exposures_one_instrument
            .dataset(None)
            .satisfies_plurality());
    }

    #[test]
    fn retaining_a_mask_shrinks_every_array_together() {
        let instruments = univariable();
        let mut mask = InstrumentMask::keep_all(3);
        mask.exclude(
            1,
            ExclusionReason::LdPruned {
                retained: Arc::from("1:100:A:G"),
                r2: 0.9,
            },
        );

        let retained = instruments.retain(&mask).expect("valid retain");
        assert_eq!(retained.n_instruments(), 2);
        assert_eq!(
            retained.variants(),
            ids(&["1:100:A:G", "2:300:G:A"]).as_slice()
        );

        let dataset = retained.dataset(None);
        assert_abs_diff_eq!(dataset.beta_exposure()[[1, 0]], 0.10, epsilon = 1e-12);
        assert_abs_diff_eq!(dataset.beta_outcome()[1], 0.05, epsilon = 1e-12);
        assert_abs_diff_eq!(dataset.n_outcome()[1], 20_000.0, epsilon = 1e-12);
    }

    #[test]
    fn retaining_with_a_mask_of_the_wrong_length_is_rejected() {
        let err = univariable()
            .retain(&InstrumentMask::keep_all(2))
            .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
    }

    /// Excluding everything leaves no instruments, which assembly rejects — so
    /// a caller learns the set is empty rather than getting a zero-row dataset.
    #[test]
    fn retaining_nothing_is_rejected_as_an_empty_instrument_set() {
        let mut mask = InstrumentMask::keep_all(3);
        for index in 0..3 {
            mask.exclude(index, ExclusionReason::MissingInOutcome);
        }
        let err = univariable().retain(&mask).expect_err("must reject");
        assert_eq!(err.kind(), Some(CausalErrorKind::InsufficientInstruments));
    }

    #[test]
    fn a_fresh_mask_keeps_everything() {
        let mask = InstrumentMask::keep_all(4);
        assert_eq!(mask.n_kept(), 4);
        assert_eq!(mask.n_excluded(), 0);
        assert!(mask.is_kept(0));
        assert_eq!(mask.kept_indices().collect::<Vec<_>>(), vec![0, 1, 2, 3]);
    }

    /// The earliest rule to reject a variant is the informative one: reporting
    /// "weak instrument" for a variant that was already LD-pruned, and so never
    /// evaluated for strength, would misdirect triage.
    #[test]
    fn the_first_exclusion_reason_wins() {
        let mut mask = InstrumentMask::keep_all(2);
        mask.exclude(
            0,
            ExclusionReason::LdPruned {
                retained: Arc::from("other"),
                r2: 0.8,
            },
        );
        mask.exclude(
            0,
            ExclusionReason::WeakInstrument {
                f_statistic: 3.0,
                threshold: 10.0,
            },
        );
        assert_eq!(
            mask.exclusion(0).map(ExclusionReason::label),
            Some("ld_pruned")
        );
    }

    #[test]
    fn excluding_out_of_range_is_ignored_rather_than_panicking() {
        let mut mask = InstrumentMask::keep_all(1);
        mask.exclude(9, ExclusionReason::MissingInOutcome);
        assert_eq!(mask.n_kept(), 1);
        assert!(!mask.is_kept(9));
    }

    /// Every reason must render both a stable label and the numbers behind the
    /// decision, because the per-instrument table is the audit trail.
    #[test]
    fn every_exclusion_reason_renders_a_label_and_detail() {
        let reasons = [
            ExclusionReason::BelowPThreshold {
                p_value: 1e-3,
                threshold: 5e-8,
            },
            ExclusionReason::LdPruned {
                retained: Arc::from("1:100:A:G"),
                r2: 0.81,
            },
            ExclusionReason::WeakInstrument {
                f_statistic: 4.2,
                threshold: 10.0,
            },
            ExclusionReason::SteigerReversed {
                exposure_r2: 0.001,
                outcome_r2: 0.01,
            },
            ExclusionReason::ScreenedToOtherTrait {
                trait_id: Arc::from("bmi"),
            },
            ExclusionReason::MissingInOutcome,
            ExclusionReason::HarmonizationFailed {
                cause: "palindromic variant with effect-allele frequency near 0.5".to_string(),
            },
            ExclusionReason::MethodRejected { method_id: "cml" },
        ];
        let mut labels = Vec::new();
        for reason in &reasons {
            assert!(!reason.label().is_empty());
            assert!(!reason.detail().is_empty(), "{:?}", reason);
            labels.push(reason.label());
        }
        let total = labels.len();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), total, "two reasons share a label");
    }

    /// The ingestion layer's richer reason is carried through verbatim in the
    /// detail column while the reason column keeps one stable label. That is what
    /// lets a consumer group by reason without a second vocabulary to learn.
    #[test]
    fn a_harmonization_failure_keeps_one_label_and_forwards_its_cause() {
        let reason = ExclusionReason::HarmonizationFailed {
            cause: "effect allele G matches neither T nor A".to_string(),
        };
        assert_eq!(reason.label(), "harmonization_failed");
        assert_eq!(reason.detail(), "effect allele G matches neither T nor A");
    }
}
