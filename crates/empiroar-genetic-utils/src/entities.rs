//! Error type, solver/missingness/scaling enums, and the in-memory PCA result.

use std::error::Error;
use std::fmt;
use std::str::FromStr;

use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

/// Errors produced by the genetic-utils PCA pipeline.
///
/// Hand-written (no `thiserror`) to match the house style used by
/// `empiroar-wgr` / `empiroar-gwas`.
#[derive(Debug)]
pub enum PcaError {
    /// Caller supplied an invalid configuration or input (bad `k`, missing
    /// paths, empty sample set, ...).
    InvalidInput(String),
    /// A numerical / linear-algebra step failed (eigendecomposition, QR, ...).
    ComputationError(String),
    /// An I/O or storage operation failed.
    Io(String),
    /// Every variant was dropped by the monomorphic / selection filter, so
    /// there is nothing to decompose.
    NoVariantsAfterFilter,
    /// Cooperative interruption requested by the Python control plane.
    Cancelled,
}

impl fmt::Display for PcaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PcaError::InvalidInput(msg) => write!(f, "Invalid PCA input: {msg}"),
            PcaError::ComputationError(msg) => write!(f, "PCA computation error: {msg}"),
            PcaError::Io(msg) => write!(f, "PCA I/O error: {msg}"),
            PcaError::NoVariantsAfterFilter => write!(
                f,
                "No variants remain after monomorphic / selection filtering; nothing to decompose"
            ),
            PcaError::Cancelled => f.write_str(empiroar_core::cancel::CANCELLED_MESSAGE),
        }
    }
}

impl Error for PcaError {}

impl From<empiroar_core::cancel::Cancelled> for PcaError {
    fn from(_: empiroar_core::cancel::Cancelled) -> Self {
        Self::Cancelled
    }
}

/// Which decomposition kernel to run on the sample×sample Gram matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PcaSolverKind {
    /// Full symmetric eigendecomposition (LAPACK `dsyevd` via `Eigh`).
    #[default]
    Exact,
    /// Randomized (Halko/Blanczos) range-finder for the top-k subspace.
    Randomized,
}

impl fmt::Display for PcaSolverKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            PcaSolverKind::Exact => "exact",
            PcaSolverKind::Randomized => "randomized",
        })
    }
}

impl FromStr for PcaSolverKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "exact" => Ok(PcaSolverKind::Exact),
            "randomized" => Ok(PcaSolverKind::Randomized),
            _ => Err(format!(
                "Invalid PCA solver '{s}'. Valid options: exact, randomized"
            )),
        }
    }
}

/// How missing genotypes are handled in the Gram denominator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum MissingnessMode {
    /// Hail behaviour: missing genotypes are mean-imputed to 0 after centering
    /// and the Gram is divided by the fixed variant count `m`.
    #[default]
    MeanImpute,
    /// plink behaviour: divide each sample pair by the number of variants at
    /// which both samples are non-missing (a per-pair denominator).
    PerPair,
}

impl fmt::Display for MissingnessMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            MissingnessMode::MeanImpute => "mean-impute",
            MissingnessMode::PerPair => "per-pair",
        })
    }
}

impl FromStr for MissingnessMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "mean-impute" => Ok(MissingnessMode::MeanImpute),
            "per-pair" => Ok(MissingnessMode::PerPair),
            _ => Err(format!(
                "Invalid missingness mode '{s}'. Valid options: mean-impute, per-pair"
            )),
        }
    }
}

/// How principal-component scores are scaled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ScoreScaling {
    /// Hail behaviour: `scores = V · diag(singular_values)`.
    #[default]
    Scaled,
    /// plink behaviour: raw eigenvectors `V` (unit-norm columns).
    RawEigenvectors,
}

impl fmt::Display for ScoreScaling {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ScoreScaling::Scaled => "scaled",
            ScoreScaling::RawEigenvectors => "raw",
        })
    }
}

impl FromStr for ScoreScaling {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "scaled" => Ok(ScoreScaling::Scaled),
            "raw" => Ok(ScoreScaling::RawEigenvectors),
            _ => Err(format!(
                "Invalid score scaling '{s}'. Valid options: scaled, raw"
            )),
        }
    }
}

/// In-memory result of a PCA run.
///
/// `eigenvalues` are the top-k eigenvalues of the (normalized) sample Gram in
/// descending order — equivalently the squared singular values of Hail's
/// normalized variants×samples matrix. `scores` is `n_samples × k`. `loadings`
/// (when requested) is `n_variants_used × k`, row-aligned with `variant_ids`.
#[derive(Debug, Clone)]
pub struct PcaResult {
    pub eigenvalues: Array1<f64>,
    pub scores: Array2<f64>,
    pub loadings: Option<Array2<f64>>,
    pub sample_ids: Vec<String>,
    pub variant_ids: Option<Vec<String>>,
    /// Row-aligned reference allele frequency for each loadings row. Present
    /// whenever `loadings` is (both come from Pass B). Persisted in the
    /// loadings parquet so PC projection is self-contained.
    pub loadings_af: Option<Vec<f64>>,
    pub n_variants_used: usize,
}
