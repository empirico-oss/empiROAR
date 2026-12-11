//! Pure phenotype data types and column classification.

use std::collections::HashMap;
use std::fmt;

use croaring::Bitmap;

/// Encoding scheme for binary phenotype values.
///
/// Supported encodings:
/// - `ZeroOne`: 0=control, 1=case, null=missing
/// - `OneTwo`: 1=control, 2=case, null=missing
/// - `ZeroOneTwo`: 0=missing, 1=control, 2=case (no nulls)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryPhenotypeEncoding {
    ZeroOne,
    OneTwo,
    ZeroOneTwo,
}

impl BinaryPhenotypeEncoding {
    pub fn case_value(&self) -> i32 {
        match self {
            BinaryPhenotypeEncoding::ZeroOne => 1,
            BinaryPhenotypeEncoding::OneTwo => 2,
            BinaryPhenotypeEncoding::ZeroOneTwo => 2,
        }
    }

    pub fn is_value_missing(&self, value: i32) -> bool {
        matches!(self, BinaryPhenotypeEncoding::ZeroOneTwo) && value == 0
    }
}

#[derive(Debug)]
pub struct PhenotypeBitmap {
    pub id: String,
    pub cases: Bitmap,
    pub missing: Bitmap,
}

impl Clone for PhenotypeBitmap {
    fn clone(&self) -> Self {
        PhenotypeBitmap {
            id: self.id.clone(),
            cases: self.cases.clone(),
            missing: self.missing.clone(),
        }
    }
}

impl PhenotypeBitmap {
    /// Cases and controls among the `eligible` samples whose value is not missing.
    pub fn case_control_counts(&self, eligible: &Bitmap) -> CaseControlCounts {
        let analyzed = eligible.andnot(&self.missing);
        let n_cases = analyzed.and_cardinality(&self.cases) as usize;
        CaseControlCounts {
            n_cases,
            n_controls: analyzed.cardinality() as usize - n_cases,
        }
    }
}

/// Case/control split of one binary phenotype over the samples a null model
/// is fit on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaseControlCounts {
    pub n_cases: usize,
    pub n_controls: usize,
}

impl CaseControlCounts {
    pub fn n_analyzed(self) -> usize {
        self.n_cases + self.n_controls
    }

    /// `Some` when one class is absent, so the response is constant and the
    /// logistic null model has no finite maximum-likelihood intercept. An
    /// empty sample set has no cases.
    pub fn degenerate_response(self) -> Option<DegenerateResponse> {
        if self.n_cases == 0 {
            Some(DegenerateResponse::NoCases(self))
        } else if self.n_controls == 0 {
            Some(DegenerateResponse::NoControls(self))
        } else {
            None
        }
    }
}

/// A binary response with one class absent from the analyzed samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DegenerateResponse {
    NoCases(CaseControlCounts),
    NoControls(CaseControlCounts),
}

impl fmt::Display for DegenerateResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (absent, counts) = match self {
            DegenerateResponse::NoCases(counts) => ("cases", counts),
            DegenerateResponse::NoControls(counts) => ("controls", counts),
        };
        write!(
            f,
            "no {absent} among {} analyzed samples (n_cases={}, n_controls={})",
            counts.n_analyzed(),
            counts.n_cases,
            counts.n_controls
        )
    }
}

/// Result of classifying a phenotype column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhenotypeColumnType {
    /// Column values match a binary encoding.
    Binary(BinaryPhenotypeEncoding),
    /// Column is quantitative (continuous values, or any value outside {0,1,2,null}).
    Quantitative,
}

/// Where a resolved case or control threshold came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThresholdSource {
    Global,
    Override,
}

/// Threshold that applies to one sample set, and which flag produced it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedThreshold {
    pub value: u32,
    pub source: ThresholdSource,
}

/// Which side of a binary gate declined the pair.
///
/// `Both` means the case count and the control count were each below their
/// own threshold. A side that was not configured is not part of the verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinaryCountGateSide {
    Case,
    Control,
    Both,
}

/// Verdict for one binary pair. `None` from [`CaseCountGate::evaluate`] means
/// the pair is kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinaryCountGateVerdict {
    pub side: BinaryCountGateSide,
    /// Case threshold that applied. Absent when the case gate was off for
    /// this sample set, including a control-only skip.
    pub case_threshold: Option<ResolvedThreshold>,
    /// Control threshold that applied. Absent when the control gate was off.
    pub control_threshold: Option<ResolvedThreshold>,
}

/// PLINK 1.9/2 intercept-only linear regression needs more samples than
/// predictors. The predictors are the intercept and the genotype, so the
/// floor is 3. Residual degrees of freedom of `y ~ Q + g` can still require
/// more once covariates are present.
pub const QUANTITATIVE_SAMPLE_FLOOR_DEFAULT: u32 = 3;

/// Why a quantitative complete-sample count was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantitativeSampleFloorSkip {
    /// `observed < floor`. `observed == floor` is kept.
    BelowFloor { floor: u32, observed: u32 },
}

/// Quantitative complete-sample floor shared by GWAS and WGR.
///
/// The omitted-flag value is [`QUANTITATIVE_SAMPLE_FLOOR_DEFAULT`]. A caller
/// that wants the historical GWAS hardcoded floor of 10 passes that value
/// explicitly. `1` and `2` are legal floors; residual degrees of freedom can
/// still drop the fit. `0` is rejected: a floor of 0 would admit a fit the
/// residual degrees-of-freedom gate then drops, and it would not match the
/// PLINK intercept-only requirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QuantitativeSampleFloor {
    value: u32,
}

impl QuantitativeSampleFloor {
    /// The omitted-flag floor. Matches intercept-only PLINK linear regression.
    pub const fn default_floor() -> Self {
        Self {
            value: QUANTITATIVE_SAMPLE_FLOOR_DEFAULT,
        }
    }

    /// Parse an operator-supplied floor. `0` is an error.
    pub fn try_from_flag(value: u32) -> Result<Self, &'static str> {
        if value == 0 {
            return Err(
                "--min-qt-samples must be at least 1; 0 would admit a fit the residual degrees-of-freedom gate then drops",
            );
        }
        Ok(Self { value })
    }

    pub const fn get(self) -> u32 {
        self.value
    }

    /// `Some` when `observed` is strictly below the floor.
    ///
    /// A `usize` count that does not fit in `u32` is above every legal floor
    /// and is kept. The comparison is the only work: no allocation.
    #[inline]
    pub fn skips(self, observed: usize) -> Option<QuantitativeSampleFloorSkip> {
        let observed = u32::try_from(observed).unwrap_or(u32::MAX);
        if observed < self.value {
            Some(QuantitativeSampleFloorSkip::BelowFloor {
                floor: self.value,
                observed,
            })
        } else {
            None
        }
    }

    /// Detail recorded on a below-floor diagnostic. Names the configured
    /// floor and the observed complete-sample count.
    pub fn detail(self, observed: u32) -> String {
        format!(
            "Quantitative sample floor (n_complete={observed} < min_qt_samples={})",
            self.value
        )
    }

    /// Detail for a floor and count that were already recorded.
    ///
    /// A recorded floor is at least 1. `0` is the parse error, so a stored
    /// `0` is a programming error rather than an operator value.
    pub fn recorded_detail(floor: u32, observed: u32) -> String {
        Self::try_from_flag(floor)
            .expect("a recorded floor is at least 1")
            .detail(observed)
    }
}

impl Default for QuantitativeSampleFloor {
    fn default() -> Self {
        Self::default_floor()
    }
}

/// Binary case and control gate. `CaseCountGate::off()` is the default behavior.
///
/// Each predicate is `count < threshold`. `N = 0` gates nothing, including
/// an override of 0, which disables that side for that sample set. A pair
/// below either threshold is skipped. Quantitative columns are not an input.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CaseCountGate {
    pub min_cases: Option<u32>,
    pub case_overrides: HashMap<String, u32>,
    pub min_controls: Option<u32>,
    pub control_overrides: HashMap<String, u32>,
}

impl CaseCountGate {
    pub fn off() -> Self {
        Self::default()
    }

    /// Build a case gate from ordered override pairs. A later pair for the
    /// same sample-set id replaces the earlier one. The control side is off.
    pub fn from_pairs(
        min_cases: Option<u32>,
        overrides: impl IntoIterator<Item = (String, u32)>,
    ) -> Self {
        Self::from_case_and_control_pairs(min_cases, overrides, None, std::iter::empty())
    }

    /// Build both sides. A later override for the same sample-set id and
    /// the same side replaces the earlier one. The two sides do not share
    /// an override map.
    pub fn from_case_and_control_pairs(
        min_cases: Option<u32>,
        case_overrides: impl IntoIterator<Item = (String, u32)>,
        min_controls: Option<u32>,
        control_overrides: impl IntoIterator<Item = (String, u32)>,
    ) -> Self {
        let mut case_overrides_map = HashMap::new();
        for (sample_set_id, value) in case_overrides {
            case_overrides_map.insert(sample_set_id, value);
        }
        let mut control_overrides_map = HashMap::new();
        for (sample_set_id, value) in control_overrides {
            control_overrides_map.insert(sample_set_id, value);
        }
        Self {
            min_cases,
            case_overrides: case_overrides_map,
            min_controls,
            control_overrides: control_overrides_map,
        }
    }

    pub fn is_active(&self) -> bool {
        self.min_cases.is_some()
            || !self.case_overrides.is_empty()
            || self.min_controls.is_some()
            || !self.control_overrides.is_empty()
    }

    /// Case threshold for this sample set. An override wins, including 0.
    pub fn threshold_for(&self, sample_set_id: &str) -> Option<ResolvedThreshold> {
        Self::resolve(sample_set_id, self.min_cases, &self.case_overrides)
    }

    /// Control threshold for this sample set. An override wins, including 0.
    pub fn control_threshold_for(&self, sample_set_id: &str) -> Option<ResolvedThreshold> {
        Self::resolve(sample_set_id, self.min_controls, &self.control_overrides)
    }

    fn resolve(
        sample_set_id: &str,
        global: Option<u32>,
        overrides: &HashMap<String, u32>,
    ) -> Option<ResolvedThreshold> {
        if let Some(&value) = overrides.get(sample_set_id) {
            return Some(ResolvedThreshold {
                value,
                source: ThresholdSource::Override,
            });
        }
        global.map(|value| ResolvedThreshold {
            value,
            source: ThresholdSource::Global,
        })
    }

    /// `Some(threshold)` when a binary pair with this case count is skipped
    /// by the case side. The control side is not consulted.
    pub fn skips(&self, sample_set_id: &str, n_cases: u32) -> Option<ResolvedThreshold> {
        self.threshold_for(sample_set_id)
            .filter(|threshold| n_cases < threshold.value)
    }

    /// `Some` when either side skips the pair. A side that is off, or whose
    /// threshold is 0, does not fire. Both sides fire when each count is
    /// below its own threshold.
    pub fn evaluate(
        &self,
        sample_set_id: &str,
        n_cases: u32,
        n_controls: u32,
    ) -> Option<BinaryCountGateVerdict> {
        let case_threshold = self.threshold_for(sample_set_id);
        let control_threshold = self.control_threshold_for(sample_set_id);
        let case_fired = case_threshold.is_some_and(|threshold| n_cases < threshold.value);
        let control_fired = control_threshold.is_some_and(|threshold| n_controls < threshold.value);
        let side = match (case_fired, control_fired) {
            (false, false) => return None,
            (true, false) => BinaryCountGateSide::Case,
            (false, true) => BinaryCountGateSide::Control,
            (true, true) => BinaryCountGateSide::Both,
        };
        Some(BinaryCountGateVerdict {
            side,
            case_threshold: case_fired.then_some(case_threshold).flatten(),
            control_threshold: control_fired.then_some(control_threshold).flatten(),
        })
    }
}

#[cfg(test)]
mod quantitative_sample_floor_tests {
    use super::*;

    #[test]
    fn omitted_floor_is_the_plink_intercept_only_bound() {
        let floor = QuantitativeSampleFloor::default_floor();
        assert_eq!(floor.get(), 3);
        assert!(floor.skips(2).is_some());
        assert!(floor.skips(3).is_none());
        assert!(floor.skips(9).is_none());
    }

    #[test]
    fn explicit_ten_drops_nine_and_keeps_ten() {
        let floor = QuantitativeSampleFloor::try_from_flag(10).expect("10 is legal");
        assert!(floor.skips(9).is_some());
        assert!(floor.skips(10).is_none());
        assert_eq!(
            floor.detail(9),
            "Quantitative sample floor (n_complete=9 < min_qt_samples=10)"
        );
    }

    #[test]
    fn zero_is_rejected_and_one_is_legal() {
        assert!(QuantitativeSampleFloor::try_from_flag(0).is_err());
        let floor = QuantitativeSampleFloor::try_from_flag(1).expect("1 is legal");
        assert!(floor.skips(0).is_some());
        assert!(floor.skips(1).is_none());
    }

    #[test]
    fn a_count_that_does_not_fit_in_u32_is_kept() {
        let floor = QuantitativeSampleFloor::default_floor();
        assert!(floor.skips(usize::MAX).is_none());
    }
}

#[cfg(test)]
mod case_count_gate_tests {
    use super::*;

    #[test]
    fn off_gate_skips_nothing_and_does_not_count() {
        let gate = CaseCountGate::off();
        assert!(!gate.is_active());
        assert!(gate.threshold_for("EUR").is_none());
        assert!(gate.skips("EUR", 0).is_none());
    }

    #[test]
    fn predicate_is_strictly_less_than_and_zero_gates_nothing() {
        let gate = CaseCountGate {
            min_cases: Some(10),
            case_overrides: HashMap::new(),
            ..CaseCountGate::off()
        };
        assert!(gate.skips("EUR", 9).is_some());
        assert!(gate.skips("EUR", 10).is_none());
        let disabled = CaseCountGate {
            min_cases: Some(0),
            ..CaseCountGate::off()
        };
        assert!(disabled.is_active());
        assert!(disabled.skips("EUR", 0).is_none());
    }

    #[test]
    fn override_wins_including_zero_and_unknown_ids_fall_through() {
        let gate = CaseCountGate {
            min_cases: Some(10),
            case_overrides: HashMap::from([
                ("AFR".to_string(), 2),
                ("EAS".to_string(), 0),
                (String::new(), 5),
            ]),
            ..CaseCountGate::off()
        };
        let afr = gate.threshold_for("AFR").unwrap();
        assert_eq!(afr.value, 2);
        assert_eq!(afr.source, ThresholdSource::Override);
        assert!(gate.skips("AFR", 5).is_none());
        assert!(gate.skips("AFR", 1).is_some());
        assert!(gate.skips("EAS", 0).is_none());
        let eur = gate.threshold_for("EUR").unwrap();
        assert_eq!(eur.value, 10);
        assert_eq!(eur.source, ThresholdSource::Global);
        assert_eq!(gate.threshold_for("").unwrap().value, 5);
    }

    #[test]
    fn from_pairs_keeps_the_last_duplicate() {
        let gate =
            CaseCountGate::from_pairs(Some(10), [("AFR".to_string(), 5), ("AFR".to_string(), 0)]);
        assert_eq!(gate.case_overrides.get("AFR"), Some(&0));
        assert!(gate.skips("AFR", 0).is_none());
    }

    #[test]
    fn control_side_skips_below_and_keeps_equal_and_zero_gates_nothing() {
        let gate = CaseCountGate::from_case_and_control_pairs(None, [], Some(50), []);
        let below = gate.evaluate("EUR", 80, 49).unwrap();
        assert_eq!(below.side, BinaryCountGateSide::Control);
        assert!(below.case_threshold.is_none());
        assert_eq!(below.control_threshold.unwrap().value, 50);
        assert!(gate.evaluate("EUR", 80, 50).is_none());
        let disabled = CaseCountGate::from_case_and_control_pairs(None, [], Some(0), []);
        assert!(disabled.is_active());
        assert!(disabled.evaluate("EUR", 0, 0).is_none());
    }

    #[test]
    fn both_sides_fire_when_each_count_is_below_its_threshold() {
        let gate = CaseCountGate::from_case_and_control_pairs(
            Some(10),
            [("AFR".to_string(), 0)],
            Some(40),
            [("EUR".to_string(), 5)],
        );
        let both = gate.evaluate("EUR", 3, 4).unwrap();
        assert_eq!(both.side, BinaryCountGateSide::Both);
        assert_eq!(both.case_threshold.unwrap().source, ThresholdSource::Global);
        assert_eq!(
            both.control_threshold.unwrap().source,
            ThresholdSource::Override
        );
        // AFR's case override of 0 disables the case side only. The global
        // control threshold still fires.
        let afr = gate.evaluate("AFR", 0, 0).unwrap();
        assert_eq!(afr.side, BinaryCountGateSide::Control);
        assert!(afr.case_threshold.is_none());
        assert_eq!(afr.control_threshold.unwrap().value, 40);
        assert!(gate.evaluate("SAS", 10, 39).unwrap().side == BinaryCountGateSide::Control);
    }

    #[test]
    fn control_override_zero_disables_that_sample_set_only() {
        let gate = CaseCountGate::from_case_and_control_pairs(
            None,
            [],
            Some(20),
            [("EAS".to_string(), 0), ("EAS".to_string(), 3)],
        );
        assert_eq!(gate.control_overrides.get("EAS"), Some(&3));
        assert_eq!(
            gate.evaluate("EAS", 100, 2).unwrap().side,
            BinaryCountGateSide::Control
        );
        assert!(gate.evaluate("EAS", 100, 3).is_none());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn phenotype(cases: &[u32], missing: &[u32]) -> PhenotypeBitmap {
        PhenotypeBitmap {
            id: "bt".to_string(),
            cases: Bitmap::of(cases),
            missing: Bitmap::of(missing),
        }
    }

    #[test]
    fn counts_only_eligible_non_missing_samples() {
        let bt = phenotype(&[0, 2, 7], &[1, 3]);
        let counts = bt.case_control_counts(&Bitmap::of(&[0, 1, 2, 3, 4, 5]));
        assert_eq!(
            counts,
            CaseControlCounts {
                n_cases: 2,
                n_controls: 2
            }
        );
        assert_eq!(counts.degenerate_response(), None);
    }

    #[test]
    fn a_cohort_holding_only_controls_has_no_cases() {
        let bt = phenotype(&[0, 1], &[]);
        let counts = bt.case_control_counts(&Bitmap::of(&[5, 6, 7]));
        let degenerate = counts.degenerate_response().expect("degenerate");
        assert_eq!(degenerate, DegenerateResponse::NoCases(counts));
        assert_eq!(
            degenerate.to_string(),
            "no cases among 3 analyzed samples (n_cases=0, n_controls=3)"
        );
    }

    #[test]
    fn a_cohort_holding_only_cases_has_no_controls() {
        let bt = phenotype(&[5, 6], &[7]);
        let counts = bt.case_control_counts(&Bitmap::of(&[5, 6, 7]));
        assert_eq!(
            counts.degenerate_response(),
            Some(DegenerateResponse::NoControls(CaseControlCounts {
                n_cases: 2,
                n_controls: 0
            }))
        );
    }

    #[test]
    fn a_cohort_with_every_value_missing_has_no_cases() {
        let bt = phenotype(&[], &[0, 1]);
        let counts = bt.case_control_counts(&Bitmap::of(&[0, 1]));
        assert_eq!(counts.n_analyzed(), 0);
        assert!(matches!(
            counts.degenerate_response(),
            Some(DegenerateResponse::NoCases(_))
        ));
    }
}
