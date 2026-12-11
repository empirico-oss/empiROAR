//! What the pairwise-MR stage is configured with, and how each value is validated.
//!
//! Flat rather than nested-per-concern, for the reason
//! [`crate::registry::MrMethodParams`] is flat: the CLI, the pyo3
//! config object, and the run metadata each have one shape to mirror. Every knob
//! whose range can be wrong is read through an `effective_*` accessor rather than
//! directly, so a run's metadata reports the value the fits actually used — the
//! pattern `PhenoAssocConfig` established, and the reason its sidecar can say
//! "off" for a gate whose configured threshold was rejected instead of recording
//! the rejected number.
//!
//! # Flat per *stage*, not flat overall
//!
//! This struct holds only what the pairwise topology decides. The fields every
//! causal stage shares — output root, staging, run annotations, write mode, threads,
//! profiling — live on [`CausalRunConfig`](super::CausalRunConfig) and are passed
//! beside this one. [`super::run_config`]'s docs carry the argument for the split;
//! the short version is that a network stage reads the table this stage writes, so
//! two copies of `output_path` and the run id is not cosmetic drift but stage two
//! pointed somewhere stage one never wrote.

use crate::registry::MrMethodParams;
use crate::screen::ThresholdPairScreen;

use super::pairs::PairPolicy;

/// Default significance threshold for instrument discovery.
///
/// The genome-wide line, which is the threshold the MR literature selects
/// instruments at. Unlike this crate's other numbers it is a convention rather than
/// a measurement, which is why it is a named constant a caller can see and
/// override.
pub const DEFAULT_INSTRUMENT_P_THRESHOLD: f64 = 5e-8;

/// How a pair the screen declined is recorded.
///
/// The scale decision the `screen` module's docs set out, made explicit rather than
/// left to the runner: declines are O(K²), and recording one the way pheno-assoc
/// records a `preflight_screened` row spends exactly what the screen saved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeclineRecording {
    /// Count declines, emit no rows. The production mode, and the default.
    ///
    /// A declined pair contributes one increment to the run's decline counter and
    /// one [`CausalErrorKind::ScreenedBeforeFitting`](crate::error::CausalErrorKind::ScreenedBeforeFitting)
    /// diagnostic against its *exposure* in the error ledger. Both are O(K); see
    /// [`CausalWorkUnit`](super::CausalWorkUnit) for why the ledger is keyed on the
    /// exposure rather than the pair.
    #[default]
    Counts,
    /// One `mr_results` row per declined pair, carrying the term, the value, and
    /// the threshold.
    ///
    /// The calibration mode. It is what makes a candidate threshold's real-data
    /// recall loss measurable — run once at a floor that declines nothing to
    /// record the statistics, then compare against a run that gates on them — and
    /// it is only affordable at small K. At K = 15,000 the declined set is
    /// ~2.23×10⁸ rows of a 30-column schema written to record that nothing was
    /// worth computing.
    ///
    /// Either way a declined pair emits **no `mr_instrument` rows**: the pair was
    /// never harmonized, so nothing per-variant is known about it.
    PerPair,
}

impl DeclineRecording {
    pub const ALL: [Self; 2] = [Self::Counts, Self::PerPair];
}

impl std::fmt::Display for DeclineRecording {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Counts => "counts",
            Self::PerPair => "per-pair",
        })
    }
}

impl std::str::FromStr for DeclineRecording {
    type Err = String;

    /// Parse CLI and Python inputs. Serde keeps its existing metadata spelling.
    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw {
            "counts" => Ok(DeclineRecording::Counts),
            "per-pair" => Ok(DeclineRecording::PerPair),
            other => Err(format!(
                "unknown decline recording '{other}'; expected 'counts' or 'per-pair'"
            )),
        }
    }
}

/// Everything the pairwise-MR stage is configured with.
///
/// The trait panel itself is not here — it comes from the
/// [`SumstatSource`](empiroar_sumstats::SumstatSource) list in
/// [`PairwiseMrInputs`](super::PairwiseMrInputs), because a source already knows its
/// own trait id and a second list would be a second place for the two to disagree.
/// [`Self::pairs`] selects *from* that panel rather than restating it, for the same
/// reason.
#[derive(Debug, Clone)]
pub struct PairwiseMrConfig {
    /// Method identifiers, resolved through the `registry` module.
    ///
    /// Every one of them must plug into
    /// [`MethodKind::Univariable`](crate::registry::MethodKind::Univariable): this
    /// stage supplies one dataset per pair. A multi-environment or network method
    /// resolves fine and is refused here, naming the stage that will drive it — see
    /// [`CausalError::UnsupportedMethodKind`](crate::error::CausalError::UnsupportedMethodKind).
    pub methods: Vec<String>,
    /// Parameters shared by every resolved method.
    pub method_params: MrMethodParams,
    /// Which ordered pairs to fit. Defaults to the full grid.
    ///
    /// The one knob that reduces the pair count *before* any statistic is consulted,
    /// which is why it composes with [`Self::trait_correlation_floor`] rather than
    /// competing with it: the policy bounds the grid, the screen prunes within it.
    pub pairs: PairPolicy,
    /// Significance threshold for the per-exposure instrument discovery scan.
    pub instrument_p_threshold: f64,
    /// Restrict every read to these chromosomes, so a source can prune whole Hive
    /// partitions without opening them. `None` reads every chromosome.
    pub chromosomes: Option<Vec<String>>,

    /// Decline a pair whose `|P[exposure, outcome]|` is strictly below this floor.
    ///
    /// `None` — the default — disables the screen, which is the shipped state and
    /// deliberately has no default value. See the `screen` module for why this
    /// initiative refuses to invent a threshold it has not measured.
    pub trait_correlation_floor: Option<f64>,
    /// How declined pairs are recorded.
    pub decline_recording: DeclineRecording,
}

impl Default for PairwiseMrConfig {
    fn default() -> Self {
        PairwiseMrConfig {
            methods: Vec::new(),
            method_params: MrMethodParams::default(),
            pairs: PairPolicy::default(),
            instrument_p_threshold: DEFAULT_INSTRUMENT_P_THRESHOLD,
            chromosomes: None,
            trait_correlation_floor: None,
            decline_recording: DeclineRecording::default(),
        }
    }
}

impl PairwiseMrConfig {
    /// The discovery threshold to actually use, degrading a value outside `(0, 1]`
    /// to [`DEFAULT_INSTRUMENT_P_THRESHOLD`].
    ///
    /// Degrading rather than failing mirrors
    /// [`MrMethodParams::effective_p_value_floor`](crate::registry::MrMethodParams::effective_p_value_floor):
    /// a nonsensical threshold is a typo, and a run that proceeds at the
    /// conventional line while recording that it did so is more useful than one
    /// that refuses to start. What it must not do is proceed *silently*, which is
    /// why the metadata reads this accessor and not the field.
    pub fn effective_instrument_p_threshold(&self) -> f64 {
        if self.instrument_p_threshold > 0.0 && self.instrument_p_threshold <= 1.0 {
            self.instrument_p_threshold
        } else {
            DEFAULT_INSTRUMENT_P_THRESHOLD
        }
    }

    /// The screen to actually consult, with an out-of-range floor treated as
    /// unconfigured.
    ///
    /// A correlation floor is an absolute value, so it lives in `[0, 1]`. A negative
    /// floor would decline nothing (no `|P|` is below it) and a floor above 1 would
    /// decline *everything*, which is the failure worth guarding: a mistyped `10`
    /// for `0.10` turns into a run that fits no pair at all and looks, from its
    /// timings, like a screen working extremely well.
    ///
    /// A floor of exactly `0.0` is legitimate and kept — that is the
    /// compute-and-report-without-gating setting, since
    /// [`ScreenTerm::declines`](crate::screen::ScreenTerm::declines) is strict.
    pub fn effective_pair_screen(&self) -> ThresholdPairScreen {
        let floor = self
            .trait_correlation_floor
            .filter(|floor| (0.0..=1.0).contains(floor));
        ThresholdPairScreen::new(floor)
    }

    /// True when the configured floor was rejected by
    /// [`Self::effective_pair_screen`], so the metadata can say so rather than
    /// leaving an operator to infer it from a run that screened nothing.
    pub fn pair_screen_floor_was_rejected(&self) -> bool {
        self.trait_correlation_floor.is_some() && !self.effective_pair_screen().is_enabled()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shipped default is the whole grid, so a caller who names no policy gets
    /// the behaviour this stage had before policies existed.
    #[test]
    fn the_default_policy_is_the_full_grid() {
        assert_eq!(PairwiseMrConfig::default().pairs, PairPolicy::FullGrid);
    }

    #[test]
    fn the_discovery_threshold_defaults_to_the_genome_wide_line() {
        assert_eq!(
            PairwiseMrConfig::default().effective_instrument_p_threshold(),
            5e-8
        );
    }

    /// A threshold outside `(0, 1]` is a typo, not a request. It degrades rather
    /// than failing, but the accessor is what the metadata reads so the degradation
    /// is visible.
    #[test]
    fn an_out_of_range_discovery_threshold_degrades_to_the_default() {
        for bad in [0.0, -1e-8, 1.5, f64::NAN, f64::INFINITY] {
            let config = PairwiseMrConfig {
                instrument_p_threshold: bad,
                ..PairwiseMrConfig::default()
            };
            assert_eq!(
                config.effective_instrument_p_threshold(),
                DEFAULT_INSTRUMENT_P_THRESHOLD,
                "{bad} should have degraded"
            );
        }
        // A caller who genuinely wants every variant gets it.
        assert_eq!(
            PairwiseMrConfig {
                instrument_p_threshold: 1.0,
                ..PairwiseMrConfig::default()
            }
            .effective_instrument_p_threshold(),
            1.0
        );
    }

    /// The shipped state: no floor, so the screen declines nothing.
    #[test]
    fn the_screen_is_disabled_by_default() {
        let config = PairwiseMrConfig::default();
        assert!(!config.effective_pair_screen().is_enabled());
        assert!(!config.pair_screen_floor_was_rejected());
    }

    /// Zero is the report-without-gating setting and must survive validation — it is
    /// how a threshold's loss gets measured before it is trusted.
    #[test]
    fn a_zero_floor_is_kept_because_it_gates_nothing_while_recording_everything() {
        let config = PairwiseMrConfig {
            trait_correlation_floor: Some(0.0),
            ..PairwiseMrConfig::default()
        };
        assert!(config.effective_pair_screen().is_enabled());
        assert!(!config.pair_screen_floor_was_rejected());
    }

    /// The guarded failure: a mistyped `10` for `0.10` would decline every pair, and
    /// a run that fits nothing looks from its timings like a screen working
    /// extremely well.
    #[test]
    fn a_floor_outside_zero_to_one_is_rejected_and_says_so() {
        for bad in [-0.5, 1.01, 10.0, f64::NAN] {
            let config = PairwiseMrConfig {
                trait_correlation_floor: Some(bad),
                ..PairwiseMrConfig::default()
            };
            assert!(
                !config.effective_pair_screen().is_enabled(),
                "{bad} should have been rejected"
            );
            assert!(
                config.pair_screen_floor_was_rejected(),
                "{bad}'s rejection must be reportable"
            );
        }
    }

    #[test]
    fn declines_are_counted_rather_than_rowed_by_default() {
        assert_eq!(
            PairwiseMrConfig::default().decline_recording,
            DeclineRecording::Counts
        );
    }

    #[test]
    fn serde_keeps_the_original_metadata_spelling() {
        for (spelling, expected) in [
            ("counts", DeclineRecording::Counts),
            ("per_pair", DeclineRecording::PerPair),
        ] {
            let serialized = serde_json::to_string(&expected).expect("serializes");
            assert_eq!(serialized, format!("\"{spelling}\""));
            assert_eq!(
                serde_json::from_str::<DeclineRecording>(&serialized).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn from_str_requires_the_hyphenated_cli_spelling() {
        assert_eq!(
            "per-pair".parse::<DeclineRecording>(),
            Ok(DeclineRecording::PerPair)
        );
        assert!("per_pair".parse::<DeclineRecording>().is_err());
    }

    /// An unknown spelling names what was expected rather than defaulting, because
    /// silently defaulting to `Counts` would turn a calibration run into a
    /// production one.
    #[test]
    fn from_str_refuses_an_unknown_spelling_and_names_the_alternatives() {
        let err = "sometimes"
            .parse::<DeclineRecording>()
            .expect_err("refused");
        assert!(err.contains("sometimes"), "{err}");
        assert!(err.contains("counts"), "{err}");
        assert!(err.contains("per-pair"), "{err}");
    }
}
