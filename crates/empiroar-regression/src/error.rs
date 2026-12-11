use std::error::Error;
use std::fmt;

/// Failure modes shared by the regression and correlation primitives.
///
/// Consumers classify by matching variants, never by inspecting `Display`
/// text. Downstream crates (e.g. the pheno-analysis engine) map these into
/// their own run-error taxonomy; this crate stays free of run-error and
/// telemetry dependencies.
#[derive(Debug, Clone, PartialEq)]
pub enum RegressionError {
    /// The design matrix (or an intermediate normal-equations matrix) was
    /// singular or numerically not invertible (rank-deficient design).
    Singular(String),
    /// The response (or a correlation input that must vary) was constant, so
    /// no coefficient is identifiable. Carries a short human-readable context.
    ConstantResponse(String),
    /// The predictor had no residual variation after covariate adjustment
    /// (constant or collinear with the covariate design), so its slope is not
    /// identifiable. Distinct from [`RegressionError::ConstantResponse`] so a
    /// degenerate predictor is never conflated with a constant response.
    DegeneratePredictor(String),
    /// The response had no residual variation after covariate adjustment
    /// (raw-constant, or varying but fully explained by the covariate design),
    /// so no slope is identifiable against it. The symmetric counterpart to
    /// [`RegressionError::DegeneratePredictor`], and deliberately distinct from
    /// [`RegressionError::ConstantResponse`]: the collinear case describes a
    /// response that demonstrably varies, which "constant response" would
    /// misreport in exactly the triage situation this taxonomy exists for.
    DegenerateResponse(String),
    /// Iterative fitting detected (quasi-)perfect separation: weights
    /// collapsed toward zero with no usable descent direction.
    PerfectSeparation(String),
    /// Iterative fitting failed to converge for reasons not attributable to a
    /// single column (score-norm divergence or step-halving exhaustion).
    NonConvergence(String),
    /// Inputs were dimensionally inconsistent.
    Dimension(String),
    /// Too few complete observations to fit the requested model.
    InsufficientSamples(String),
}

impl RegressionError {
    /// Stable snake_case identifier for this failure mode. Downstream crates
    /// use this to map into their own error kinds without depending on
    /// `Display` formatting.
    #[inline]
    pub const fn stable_name(&self) -> &'static str {
        match self {
            RegressionError::Singular(_) => "singular",
            RegressionError::ConstantResponse(_) => "constant_response",
            RegressionError::DegeneratePredictor(_) => "degenerate_predictor",
            RegressionError::DegenerateResponse(_) => "degenerate_response",
            RegressionError::PerfectSeparation(_) => "perfect_separation",
            RegressionError::NonConvergence(_) => "non_convergence",
            RegressionError::Dimension(_) => "dimension",
            RegressionError::InsufficientSamples(_) => "insufficient_samples",
        }
    }

    /// This error with `context` prepended to its message, preserving the
    /// variant.
    ///
    /// For a caller that attempts a recovery which itself fails: the recovery's
    /// failure explains *why the rescue did not work*, but the original error is
    /// still the cause worth classifying. Replacing the variant would misreport
    /// the failure mode, and dropping the recovery's message would hide why no
    /// estimate was produced; this keeps both.
    #[must_use]
    pub fn with_context(self, context: &str) -> Self {
        // Constructing by variant rather than mutating a message field keeps
        // the mapping exhaustive, so a new variant cannot silently bypass this.
        let joined = |msg: String| format!("{context}: {msg}");
        match self {
            RegressionError::Singular(m) => RegressionError::Singular(joined(m)),
            RegressionError::ConstantResponse(m) => RegressionError::ConstantResponse(joined(m)),
            RegressionError::DegeneratePredictor(m) => {
                RegressionError::DegeneratePredictor(joined(m))
            }
            RegressionError::DegenerateResponse(m) => {
                RegressionError::DegenerateResponse(joined(m))
            }
            RegressionError::PerfectSeparation(m) => RegressionError::PerfectSeparation(joined(m)),
            RegressionError::NonConvergence(m) => RegressionError::NonConvergence(joined(m)),
            RegressionError::Dimension(m) => RegressionError::Dimension(joined(m)),
            RegressionError::InsufficientSamples(m) => {
                RegressionError::InsufficientSamples(joined(m))
            }
        }
    }
}

impl fmt::Display for RegressionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RegressionError::Singular(msg) => write!(f, "singular design: {msg}"),
            RegressionError::ConstantResponse(msg) => write!(f, "constant response: {msg}"),
            RegressionError::DegeneratePredictor(msg) => write!(f, "degenerate predictor: {msg}"),
            RegressionError::DegenerateResponse(msg) => write!(f, "degenerate response: {msg}"),
            RegressionError::PerfectSeparation(msg) => write!(f, "perfect separation: {msg}"),
            RegressionError::NonConvergence(msg) => write!(f, "non-convergence: {msg}"),
            RegressionError::Dimension(msg) => write!(f, "dimension mismatch: {msg}"),
            RegressionError::InsufficientSamples(msg) => write!(f, "insufficient samples: {msg}"),
        }
    }
}

impl Error for RegressionError {}
