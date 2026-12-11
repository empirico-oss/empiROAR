//! What an estimator returns.

use std::sync::Arc;

use empiroar_regression::{two_sided_normal_p, PValueFloor};
use empiroar_runtime::run_errors::{Disposition, ErrorKind};

use crate::error::CausalErrorKind;

/// Normal quantile at 97.5%, for two-sided 95% Wald intervals.
const Z_97_5: f64 = 1.959_963_984_540_054;

/// One exposure's causal effect estimate.
///
/// `z`, `p_value`, and the interval are derived from `beta` and `se` at
/// construction rather than being separate inputs, so a method cannot report a
/// p-value that disagrees with its own point estimate. Methods whose inference
/// is not Wald (bootstrap percentile intervals, for instance) supply the
/// interval explicitly via [`ExposureEffect::with_interval`].
#[derive(Debug, Clone, PartialEq)]
pub struct ExposureEffect {
    pub exposure_id: Arc<str>,
    pub beta: f64,
    pub se: f64,
    pub z: f64,
    pub p_value: f64,
    pub ci_low: f64,
    pub ci_high: f64,
}

impl ExposureEffect {
    /// Wald inference: `z = beta / se`, a two-sided normal p-value, and a
    /// symmetric 95% interval.
    pub fn from_wald(exposure_id: Arc<str>, beta: f64, se: f64, floor: PValueFloor) -> Self {
        let z = beta / se;
        ExposureEffect {
            exposure_id,
            beta,
            se,
            z,
            p_value: two_sided_normal_p(z, floor),
            ci_low: beta - Z_97_5 * se,
            ci_high: beta + Z_97_5 * se,
        }
    }

    /// Replace the interval with an explicitly supplied one, for methods whose
    /// interval is not the symmetric Wald interval (bootstrap percentiles).
    ///
    /// `z` and `p_value` are left as the Wald values: a percentile interval and
    /// a Wald test can legitimately coexist on one row, and silently blanking
    /// the test would lose information the caller asked for.
    pub fn with_interval(mut self, ci_low: f64, ci_high: f64) -> Self {
        self.ci_low = ci_low;
        self.ci_high = ci_high;
        self
    }

    /// True when the 95% interval excludes zero.
    pub fn excludes_null(&self) -> bool {
        (self.ci_low > 0.0 && self.ci_high > 0.0) || (self.ci_low < 0.0 && self.ci_high < 0.0)
    }
}

/// Method-specific diagnostics, all optional.
///
/// Wide and sparse on purpose: it mirrors the result table one-to-one, and the
/// result table is wide and sparse because different methods report genuinely
/// different quantities. The alternative — a per-method diagnostic type — would
/// push a match over method identity into the writer, which is exactly the
/// coupling the estimator trait exists to remove. GWAS's own result schema
/// carries per-estimator nullable columns for the same reason.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MrDiagnostics {
    /// Cochran's Q for effect heterogeneity across instruments.
    pub heterogeneity_q: Option<f64>,
    pub heterogeneity_p: Option<f64>,
    /// Proportion of variation attributable to heterogeneity rather than chance.
    pub i_squared: Option<f64>,
    /// MR-Egger's intercept: the average directional pleiotropic effect. A
    /// non-zero intercept is the test for directional pleiotropy.
    pub egger_intercept: Option<f64>,
    pub egger_intercept_se: Option<f64>,
    pub egger_intercept_p: Option<f64>,
    /// Mean instrument F statistic; below 10 is the usual weak-instrument line.
    pub mean_f_statistic: Option<f64>,
    /// Whether an iterative estimator converged. `None` for closed-form methods,
    /// which is different from `Some(false)`.
    pub converged: Option<bool>,
    pub iterations: Option<u32>,
    /// Number of instruments the method itself judged invalid (cML's `K`,
    /// EILLS's complement of `S*`).
    pub n_invalid_instruments: Option<u32>,
    /// Bootstrap replicates that completed, when inference was by bootstrap.
    pub bootstrap_replicates: Option<u32>,
    /// EILLS's invariance-penalty weight, as resolved for this fit.
    pub eills_gamma: Option<f64>,
    /// EILLS's instrument-filter threshold, as resolved for this fit.
    pub eills_lambda: Option<f64>,
    /// Number of heterogeneous datasets combined, for multi-environment methods.
    pub n_environments: Option<u32>,
}

/// How many instruments a method was handed, and how many it weighted.
///
/// # Why these two are one value
///
/// They were adjacent bare `usize` parameters of [`MrEstimate::univariable`], so
/// transposing them type-checked — the trap `data.rs` role-grouped its arrays
/// against, at a two-argument scale. Here the transposition is not merely silent:
/// it produces `used > supplied`, which no fit can mean. A method cannot weight
/// instruments it was never given.
///
/// So the grouping carries the check that the loose parameters had nowhere to
/// live, and the common case gets a name: [`InstrumentCounts::all_used`], for a
/// method that does no invalid-instrument selection of its own. That also removes
/// the `data.n_instruments(), data.n_instruments()` repetition from the estimators,
/// where passing the same expression twice was the reader's only clue that the two
/// arguments were not interchangeable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstrumentCounts {
    supplied: usize,
    used: usize,
}

impl InstrumentCounts {
    /// Debug-asserts `used <= supplied`, which is what makes the transposition
    /// loud instead of silent whenever the two numbers differ.
    ///
    /// A `debug_assert` rather than a `Result` because it states an impossibility
    /// rather than a data condition — the same call
    /// [`MrEstimate::with_caveat`] makes about a `Failure`-disposition caveat — and
    /// making it fallible would put a `?` on every estimator's return path for a
    /// case no correct estimator can reach.
    pub fn new(supplied: usize, used: usize) -> Self {
        debug_assert!(
            used <= supplied,
            "a method weighted {used} instruments but was handed {supplied}; the \
             two are probably transposed"
        );
        InstrumentCounts { supplied, used }
    }

    /// Every supplied instrument was weighted: the case for methods that do no
    /// invalid-instrument selection of their own, which is most of them.
    pub fn all_used(n: usize) -> Self {
        InstrumentCounts {
            supplied: n,
            used: n,
        }
    }

    /// Instruments handed to the method.
    pub fn supplied(&self) -> usize {
        self.supplied
    }

    /// Instruments the method actually weighted. Lower than supplied when the
    /// method performs its own invalid-instrument selection.
    pub fn used(&self) -> usize {
        self.used
    }
}

/// One method's estimate for one (exposure set, outcome) pair.
#[derive(Debug, Clone, PartialEq)]
pub struct MrEstimate {
    pub method_id: &'static str,
    /// One entry per exposure, in the dataset's exposure order.
    pub effects: Vec<ExposureEffect>,
    /// What the method was handed and what it weighted, grouped so the two cannot
    /// be transposed — see [`InstrumentCounts`].
    pub instruments: InstrumentCounts,
    pub diagnostics: MrDiagnostics,
    /// Non-fatal exceptions: the estimate stands, but the caller must be told.
    ///
    /// # Why a successful estimate carries error kinds at all
    ///
    /// `Disposition::Exception` in the shared run-error ledger means "a result row
    /// WAS emitted, with caveat; the row carries the kind in its `error_kind`
    /// column". [`CausalErrorKind::WeakInstruments`] is declared exactly that, and
    /// `MrResult::error_kind` is documented as being set "when estimation failed
    /// **or carried a caveat**". Both layers agreed; there was simply no channel
    /// between them, so a weak-instrument fit was invisible in `mr_results` and
    /// uncountable in the ledger despite two contracts promising otherwise. This
    /// field is that channel.
    ///
    /// Every entry must be an `Exception`-disposition kind. A `Failure` kind here
    /// is a contradiction — a failure emits no estimate for it to caveat — which
    /// [`MrEstimate::with_caveat`] asserts rather than trusting.
    ///
    /// Empty for the overwhelming majority of fits, so this costs an unallocated
    /// `Vec` per estimate.
    pub caveats: Vec<CausalErrorKind>,
}

impl MrEstimate {
    /// A univariable estimate: exactly one exposure effect.
    ///
    /// Caveat-free; attach any with [`MrEstimate::with_caveat`], which keeps this
    /// constructor's arity from growing for a case most methods never hit.
    pub fn univariable(
        method_id: &'static str,
        effect: ExposureEffect,
        instruments: InstrumentCounts,
        diagnostics: MrDiagnostics,
    ) -> Self {
        MrEstimate {
            method_id,
            effects: vec![effect],
            instruments,
            diagnostics,
            caveats: Vec::new(),
        }
    }

    /// Record a non-fatal exception on an otherwise valid estimate.
    ///
    /// Chained rather than passed to the constructors, following
    /// [`ExposureEffect::with_interval`]: the caveat-free case is the common one
    /// and should not pay for the rare one in argument count.
    ///
    /// Debug-asserts that `kind` is an `Exception`. A `Failure` kind would claim
    /// the row both does and does not carry an estimate, and the ledger's
    /// per-scope failure aggregate would double-count against the per-row
    /// exception aggregate.
    pub fn with_caveat(mut self, kind: CausalErrorKind) -> Self {
        debug_assert_eq!(
            kind.disposition(),
            Disposition::Exception,
            "{} is not an Exception-disposition kind, so it cannot caveat an \
             estimate that exists",
            kind.serde_name()
        );
        self.caveats.push(kind);
        self
    }

    /// The single effect, for univariable results.
    ///
    /// `None` when the estimate covers multiple exposures, so a caller cannot
    /// silently read exposure 0 of an MVMR fit as "the" effect.
    pub fn sole_effect(&self) -> Option<&ExposureEffect> {
        match self.effects.as_slice() {
            [only] => Some(only),
            _ => None,
        }
    }

    pub fn effect_for(&self, exposure_id: &str) -> Option<&ExposureEffect> {
        self.effects.iter().find(|e| &*e.exposure_id == exposure_id)
    }

    /// The `error_kind` column value for this estimate: its caveats, comma-joined.
    /// `None` for a clean fit, which is the overwhelming majority.
    ///
    /// Comma-joined to match how `environment_ids` joins a list into one Utf8
    /// column in the same table. The joined form is what a consumer groups by; the
    /// *countable* per-kind aggregate is the run-error ledger's job through
    /// `Disposition::Exception`, which reads [`MrEstimate::caveats`] directly rather
    /// than re-parsing this string.
    pub fn caveat_kinds(&self) -> Option<String> {
        if self.caveats.is_empty() {
            return None;
        }
        Some(
            self.caveats
                .iter()
                .map(|kind| kind.serde_name())
                .collect::<Vec<_>>()
                .join(","),
        )
    }

    /// The `error_details` column value: one human-readable detail per caveat, with
    /// the numbers that justify it.
    ///
    /// A kind with no supporting diagnostic renders its name alone rather than an
    /// empty string — an unexplained caveat is still a caveat.
    ///
    /// # Why this lives here and not on the writer
    ///
    /// It was a free function in `results/mr_result.rs`, and every expression in it
    /// read `estimate.*` — textbook feature envy, and worse than that in context:
    /// the wide nullable diagnostics table exists precisely so the *writer* never
    /// matches on method-specific semantics, and this was the writer matching on
    /// method-specific semantics. Rendering a caveat needs the caveat list and the
    /// diagnostics behind it, and this is the type that owns both.
    ///
    /// # Why the match is not on `CausalErrorKind` itself
    ///
    /// Putting it there — `kind.caveat_detail(&diagnostics)` — would also give each
    /// kind one home, next to its own `disposition`. It is rejected because it makes
    /// the error taxonomy depend on the estimate type it currently knows nothing
    /// about, to render a string neither of them owns. The arm count is the same
    /// either way; the difference is which module acquires a dependency, and
    /// `error.rs` staying a pure taxonomy is worth more.
    pub fn caveat_details(&self) -> Option<String> {
        if self.caveats.is_empty() {
            return None;
        }
        Some(
            self.caveats
                .iter()
                .map(|kind| match kind {
                    CausalErrorKind::WeakInstruments => match self.diagnostics.mean_f_statistic {
                        Some(f) => format!("mean instrument F = {f:.2}"),
                        None => "mean instrument F below threshold".to_string(),
                    },
                    other => other.serde_name().to_string(),
                })
                .collect::<Vec<_>>()
                .join("; "),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn exposure() -> Arc<str> {
        Arc::from("ldl")
    }

    /// An estimate is caveat-free unless a method says otherwise, and a caveat
    /// never disturbs the estimate itself — an exception accompanies a finite
    /// result rather than replacing it.
    #[test]
    fn caveats_are_empty_by_default_and_additive_when_recorded() {
        let clean = MrEstimate::univariable(
            "ivw_fe",
            ExposureEffect::from_wald(exposure(), 0.4, 0.1, PValueFloor::default()),
            InstrumentCounts::all_used(12),
            MrDiagnostics::default(),
        );
        assert!(clean.caveats.is_empty());

        let caveated = clean.clone().with_caveat(CausalErrorKind::WeakInstruments);
        assert_eq!(caveated.caveats, vec![CausalErrorKind::WeakInstruments]);
        assert_eq!(caveated.effects, clean.effects);
        assert_eq!(caveated.instruments, clean.instruments);
    }

    /// Only `Exception`-disposition kinds may caveat an estimate. A `Failure` kind
    /// would assert the row both does and does not carry an estimate, and would
    /// double-count between the ledger's per-scope failure and per-row exception
    /// aggregates.
    #[test]
    #[should_panic(expected = "not an Exception-disposition kind")]
    #[cfg(debug_assertions)]
    fn a_failure_kind_cannot_be_recorded_as_a_caveat() {
        let _ = MrEstimate::univariable(
            "ivw_fe",
            ExposureEffect::from_wald(exposure(), 0.4, 0.1, PValueFloor::default()),
            InstrumentCounts::all_used(12),
            MrDiagnostics::default(),
        )
        .with_caveat(CausalErrorKind::InsufficientInstruments);
    }

    /// A method that selects its own valid instruments reports fewer used than
    /// supplied, and the two are distinguishable — which is the whole reason they
    /// are two numbers rather than one.
    #[test]
    fn instrument_counts_keep_supplied_and_used_apart() {
        let selective = InstrumentCounts::new(30, 22);
        assert_eq!(selective.supplied(), 30);
        assert_eq!(selective.used(), 22);

        let everything = InstrumentCounts::all_used(30);
        assert_eq!(everything.supplied(), 30);
        assert_eq!(everything.used(), 30);
        assert_eq!(everything, InstrumentCounts::new(30, 30));
    }

    /// Weighting more instruments than were supplied is impossible, and it is
    /// exactly what transposing the two arguments produces. Before they were
    /// grouped there was nowhere for this check to live, so the transposition wrote
    /// a row claiming a method used instruments it never received.
    #[test]
    #[should_panic(expected = "probably transposed")]
    #[cfg(debug_assertions)]
    fn using_more_instruments_than_were_supplied_is_rejected() {
        let _ = InstrumentCounts::new(22, 30);
    }

    #[test]
    fn wald_inference_derives_z_p_and_the_interval() {
        let effect = ExposureEffect::from_wald(exposure(), 0.4, 0.1, PValueFloor::default());
        assert_abs_diff_eq!(effect.z, 4.0, epsilon = 1e-12);
        // Two-sided normal p at z = 4.
        assert_abs_diff_eq!(effect.p_value, 6.334_248_366_623_996e-5, epsilon = 1e-12);
        assert_abs_diff_eq!(
            effect.ci_low,
            0.4 - 1.959_963_984_540_054 * 0.1,
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(
            effect.ci_high,
            0.4 + 1.959_963_984_540_054 * 0.1,
            epsilon = 1e-12
        );
    }

    /// A z of 1.96 sits at the edge of the 95% interval, so the interval must
    /// only just include zero. This pins the quantile against the p-value.
    #[test]
    fn the_interval_and_the_p_value_agree_at_the_boundary() {
        let effect = ExposureEffect::from_wald(
            exposure(),
            1.959_963_984_540_054,
            1.0,
            PValueFloor::default(),
        );
        assert_abs_diff_eq!(effect.p_value, 0.05, epsilon = 1e-9);
        assert_abs_diff_eq!(effect.ci_low, 0.0, epsilon = 1e-9);
        assert!(!effect.excludes_null());
    }

    #[test]
    fn an_interval_away_from_zero_excludes_the_null() {
        let positive = ExposureEffect::from_wald(exposure(), 0.5, 0.1, PValueFloor::default());
        assert!(positive.excludes_null());

        let negative = ExposureEffect::from_wald(exposure(), -0.5, 0.1, PValueFloor::default());
        assert!(negative.excludes_null());

        let straddling = ExposureEffect::from_wald(exposure(), 0.05, 0.1, PValueFloor::default());
        assert!(!straddling.excludes_null());
    }

    /// A bootstrap percentile interval replaces the interval but must not blank
    /// the Wald test, which is separate information.
    #[test]
    fn an_explicit_interval_replaces_only_the_bounds() {
        let effect = ExposureEffect::from_wald(exposure(), 0.4, 0.1, PValueFloor::default())
            .with_interval(0.15, 0.72);
        assert_abs_diff_eq!(effect.ci_low, 0.15, epsilon = 1e-12);
        assert_abs_diff_eq!(effect.ci_high, 0.72, epsilon = 1e-12);
        assert_abs_diff_eq!(effect.z, 4.0, epsilon = 1e-12);
        assert!(effect.p_value < 1e-4);
    }

    #[test]
    fn a_univariable_estimate_exposes_its_sole_effect() {
        let estimate = MrEstimate::univariable(
            "ivw_fe",
            ExposureEffect::from_wald(exposure(), 0.4, 0.1, PValueFloor::default()),
            InstrumentCounts::all_used(10),
            MrDiagnostics::default(),
        );
        assert_eq!(estimate.sole_effect().map(|e| e.beta), Some(0.4));
        assert!(estimate.effect_for("ldl").is_some());
        assert!(estimate.effect_for("bmi").is_none());
    }

    /// Reading exposure 0 of a multivariable fit as "the" effect is a category
    /// error, so `sole_effect` must decline rather than return the first entry.
    #[test]
    fn a_multivariable_estimate_has_no_sole_effect() {
        let floor = PValueFloor::default();
        let estimate = MrEstimate {
            method_id: "ivw_fe",
            effects: vec![
                ExposureEffect::from_wald(Arc::from("ldl"), 0.4, 0.1, floor),
                ExposureEffect::from_wald(Arc::from("bmi"), 0.1, 0.1, floor),
            ],
            instruments: InstrumentCounts::all_used(20),
            diagnostics: MrDiagnostics::default(),
            caveats: Vec::new(),
        };
        assert!(estimate.sole_effect().is_none());
        assert_eq!(estimate.effect_for("bmi").map(|e| e.beta), Some(0.1));
    }

    /// `None` (a closed-form method that never iterates) must be distinguishable
    /// from `Some(false)` (an iterative method that failed to converge).
    #[test]
    fn convergence_distinguishes_not_applicable_from_failed() {
        let closed_form = MrDiagnostics::default();
        assert_eq!(closed_form.converged, None);

        let failed = MrDiagnostics {
            converged: Some(false),
            iterations: Some(100),
            ..Default::default()
        };
        assert_eq!(failed.converged, Some(false));
    }
}
