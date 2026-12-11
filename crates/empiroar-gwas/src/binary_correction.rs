//! Binary-trait correction selection.
//!
//! SPA and Firth are alternative corrections on a score row. One
//! [`BinaryCorrection`] names which one runs, or that neither does.
//! Thresholds only tune a correction that was selected. A quantitative trait
//! applies neither:
//! [`crate::run::GwasConfig::runs_firth`] and
//! [`crate::run::GwasConfig::runs_spa`] answer from the config's own trait
//! type, so the config holds no resolved snapshot; the processor's two
//! switches are projected from them once per run.

use std::fmt;

/// Which correction a binary score row may receive. Parsed from
/// `--binary-correction`; this crate does not depend on clap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum BinaryCorrection {
    /// Firth logistic regression when the score p is below `--firth-threshold`.
    #[default]
    Firth,
    /// Saddlepoint approximation when the score `|z|` meets `--spa-pthresh`.
    Spa,
    /// Score test only.
    None,
}

impl BinaryCorrection {
    pub const ALL: [Self; 3] = [Self::Firth, Self::Spa, Self::None];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Firth => "firth",
            Self::Spa => "spa",
            Self::None => "none",
        }
    }

    pub const fn runs_firth(self) -> bool {
        matches!(self, Self::Firth)
    }

    pub const fn runs_spa(self) -> bool {
        matches!(self, Self::Spa)
    }

    /// Exact match on [`Self::as_str`].
    pub fn parse(value: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|correction| correction.as_str() == value)
            .ok_or_else(|| {
                format!(
                    "unrecognized binary_correction {value:?}; expected one of \"firth\", \"spa\", \"none\""
                )
            })
    }
}

impl fmt::Display for BinaryCorrection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl serde::Serialize for BinaryCorrection {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> serde::Deserialize<'de> for BinaryCorrection {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        Self::parse(&value).map_err(serde::de::Error::custom)
    }
}

/// Why a correction request is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryCorrectionError {
    message: String,
}

impl fmt::Display for BinaryCorrectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for BinaryCorrectionError {}

/// A correction request plus the values that tune it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorrectionInvocation<'a> {
    pub correction: BinaryCorrection,
    pub trait_type: Option<&'a str>,
    pub firth_threshold: f64,
    pub spa_pthresh: f64,
    /// The design has a column besides the intercept: a covariate table, or
    /// fixed or stepwise conditioning variants. SPA is not applied to
    /// intercept-only designs.
    pub has_covariates: bool,
}

impl CorrectionInvocation<'_> {
    /// Refuse a request whose selected corrections cannot run. Thresholds of
    /// a correction that is not selected, and any request on a quantitative
    /// trait, are not checked here.
    pub fn validate(&self) -> Result<(), BinaryCorrectionError> {
        if is_quantitative(self.trait_type) {
            return Ok(());
        }
        if self.correction.runs_firth() {
            validate_firth(self)?;
        }
        if self.correction.runs_spa() {
            validate_spa(self)?;
        }
        Ok(())
    }
}

fn validate_firth(invocation: &CorrectionInvocation<'_>) -> Result<(), BinaryCorrectionError> {
    let threshold = invocation.firth_threshold;
    if !(threshold > 0.0 && threshold <= 1.0) {
        return Err(BinaryCorrectionError {
            message: format!(
                "--firth-threshold must be greater than 0 and at most 1, got {threshold}; \
                 use --binary-correction none or spa to run without Firth"
            ),
        });
    }
    Ok(())
}

fn validate_spa(invocation: &CorrectionInvocation<'_>) -> Result<(), BinaryCorrectionError> {
    if !invocation.has_covariates {
        return Err(BinaryCorrectionError {
            message: format!(
                "--binary-correction {} requires covariates (--covariate-data or \
                 --variant-covariates): SPA correction is not applied to intercept-only designs",
                invocation.correction
            ),
        });
    }
    let pthresh = invocation.spa_pthresh;
    if !(pthresh > 0.0 && pthresh < 1.0) {
        return Err(BinaryCorrectionError {
            message: format!("--spa-pthresh must be in (0, 1), got {pthresh}"),
        });
    }
    Ok(())
}

pub(crate) fn is_quantitative(trait_type: Option<&str>) -> bool {
    trait_type == Some("quantitative")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn invocation(correction: BinaryCorrection) -> CorrectionInvocation<'static> {
        CorrectionInvocation {
            correction,
            trait_type: Some("binary"),
            firth_threshold: 0.05,
            spa_pthresh: 0.05,
            has_covariates: true,
        }
    }

    #[test]
    fn each_choice_names_exactly_its_corrections() {
        for (correction, firth, spa) in [
            (BinaryCorrection::Firth, true, false),
            (BinaryCorrection::Spa, false, true),
            (BinaryCorrection::None, false, false),
        ] {
            assert_eq!(correction.runs_firth(), firth, "{correction}");
            assert_eq!(correction.runs_spa(), spa, "{correction}");
            assert_eq!(invocation(correction).validate(), Ok(()));
        }
    }

    #[test]
    fn default_is_firth() {
        assert_eq!(BinaryCorrection::default(), BinaryCorrection::Firth);
    }

    #[test]
    fn quantitative_trait_skips_validation() {
        let mut request = invocation(BinaryCorrection::Spa);
        request.trait_type = Some("quantitative");
        request.has_covariates = false;
        request.firth_threshold = 0.0;
        assert_eq!(request.validate(), Ok(()));
    }

    #[test]
    fn firth_threshold_outside_the_open_closed_unit_is_rejected_when_firth_runs() {
        for threshold in [0.0, -0.01, 1.01, f64::NAN] {
            let mut request = invocation(BinaryCorrection::Firth);
            request.firth_threshold = threshold;
            let err = request.validate().unwrap_err();
            assert!(
                err.to_string().contains("--binary-correction none or spa"),
                "{threshold}: {err}"
            );
        }
        let mut upper = invocation(BinaryCorrection::Firth);
        upper.firth_threshold = 1.0;
        assert_eq!(upper.validate(), Ok(()));
    }

    #[test]
    fn firth_threshold_is_not_checked_when_firth_does_not_run() {
        let mut request = invocation(BinaryCorrection::Spa);
        request.firth_threshold = 0.0;
        assert_eq!(request.validate(), Ok(()));
    }

    #[test]
    fn spa_without_covariates_names_the_choice() {
        let mut request = invocation(BinaryCorrection::Spa);
        request.has_covariates = false;
        let err = request.validate().unwrap_err();
        assert!(
            err.to_string().contains("--binary-correction spa requires"),
            "{err}"
        );
        let mut firth_only = invocation(BinaryCorrection::Firth);
        firth_only.has_covariates = false;
        assert_eq!(firth_only.validate(), Ok(()));
    }

    #[test]
    fn spa_pthresh_must_be_open_unit() {
        for pthresh in [0.0, 1.0, f64::NAN] {
            let mut request = invocation(BinaryCorrection::Spa);
            request.spa_pthresh = pthresh;
            assert!(request.validate().is_err(), "{pthresh}");
        }
    }

    #[test]
    fn a_config_is_checked_with_its_own_covariates_and_thresholds() {
        let mut config = crate::test_support::minimal_gwas_config("/out");
        config.spa_pthresh = 0.05;
        config.binary_correction = BinaryCorrection::Spa;
        assert!(config.validate_binary_correction().is_err());
        config.conditioning_covariates = vec![crate::conditional::ConditioningCovariate {
            variant_id: "chr1:1:A:G".to_string(),
            dosage: Vec::new(),
        }];
        assert_eq!(config.validate_binary_correction(), Ok(()));

        config.binary_correction = BinaryCorrection::Firth;
        config.firth_threshold = 0.0;
        assert!(config.validate_binary_correction().is_err());
        config.trait_type = Some("quantitative".to_string());
        assert_eq!(config.validate_binary_correction(), Ok(()));
    }

    #[test]
    fn parse_round_trips_every_choice_and_rejects_others() {
        for correction in BinaryCorrection::ALL {
            assert_eq!(BinaryCorrection::parse(correction.as_str()), Ok(correction));
            let json = serde_json::to_string(&correction).unwrap();
            assert_eq!(json, format!("\"{correction}\""));
            assert_eq!(
                serde_json::from_str::<BinaryCorrection>(&json).unwrap(),
                correction
            );
        }
        for bad in ["Firth", "spa_firth", "spa-firth", "spa+firth", ""] {
            assert!(BinaryCorrection::parse(bad).is_err(), "{bad}");
        }
    }
}
