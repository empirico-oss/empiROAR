//! Error type, compute-mode / output-format enums, and in-memory GRM results.

use std::error::Error;
use std::fmt;
use std::str::FromStr;

use ndarray::Array2;
use serde::{Deserialize, Serialize};

/// Errors produced by the GRM pipeline.
///
/// Hand-written (no `thiserror`) to match the house style used by the PCA
/// pipeline ([`crate::entities::PcaError`]) and `empiroar-wgr` / `empiroar-gwas`.
#[derive(Debug)]
pub enum GrmError {
    /// Caller supplied an invalid configuration or input.
    InvalidInput(String),
    /// A numerical / linear-algebra step failed.
    ComputationError(String),
    /// An I/O or storage operation failed.
    Io(String),
    /// The write mode refused the output already there. The message names
    /// the command, the conflicting paths and the remedy.
    Refused(String),
    /// Every variant was dropped by the QC / selection filter, so there is
    /// nothing to compute.
    NoVariantsAfterFilter,
    /// Cooperative interruption requested by the Python control plane.
    Cancelled,
}

impl fmt::Display for GrmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GrmError::InvalidInput(msg) => write!(f, "Invalid GRM input: {msg}"),
            GrmError::ComputationError(msg) => write!(f, "GRM computation error: {msg}"),
            GrmError::Io(msg) => write!(f, "GRM I/O error: {msg}"),
            GrmError::Refused(msg) => f.write_str(msg),
            GrmError::NoVariantsAfterFilter => write!(
                f,
                "No variants remain after QC / selection filtering; nothing to compute"
            ),
            GrmError::Cancelled => f.write_str(empiroar_core::cancel::CANCELLED_MESSAGE),
        }
    }
}

impl Error for GrmError {}

impl From<empiroar_core::cancel::Cancelled> for GrmError {
    fn from(_: empiroar_core::cancel::Cancelled) -> Self {
        Self::Cancelled
    }
}

/// Which compute strategy to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum GrmComputeMode {
    /// SAIGE-style screen + refine: find candidate related pairs from a random
    /// marker subset, then recompute the exact GRM only for those pairs.
    /// Genuinely scalable (`O((#candidate pairs + n)·M)`).
    #[default]
    ScreenRefine,
    /// Materialize the full `n×n` GRM, holding all `8n²` bytes resident.
    /// `O(n²·M)` compute; the opt-in "I want the whole matrix" mode and the
    /// sparse-exactness oracle. A `relatedness_cutoff`, when set, thresholds
    /// the dense matrix.
    Dense,
}

impl fmt::Display for GrmComputeMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            GrmComputeMode::ScreenRefine => "screen-refine",
            GrmComputeMode::Dense => "dense",
        })
    }
}

impl FromStr for GrmComputeMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "screen-refine" => Ok(GrmComputeMode::ScreenRefine),
            "dense" => Ok(GrmComputeMode::Dense),
            _ => Err(format!(
                "Invalid GRM compute mode '{s}'. Valid options: screen-refine, dense"
            )),
        }
    }
}

/// A serialized GRM output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GrmOutputFormat {
    /// Native empiroar long-form parquet triplet (default; polars/spark-friendly).
    Parquet,
    /// SAIGE sparse MatrixMarket (`.sparseGRM.mtx` + `.sampleIDs.txt`).
    SaigeMtx,
    /// GCTA sparse text (`.grm.sp` + `.grm.id`); used by fastGWA.
    GctaSp,
    /// GCTA dense binary triplet (`.grm.bin` / `.grm.N.bin` / `.grm.id`);
    /// only valid in [`GrmComputeMode::Dense`].
    GctaBin,
}

impl GrmOutputFormat {
    /// Whether this format serializes a thresholded (sparse) result and thus
    /// requires a `relatedness_cutoff`. `GctaBin` writes the full dense matrix
    /// and is the only format that works without a cutoff.
    pub fn requires_sparse_result(&self) -> bool {
        match self {
            GrmOutputFormat::Parquet | GrmOutputFormat::SaigeMtx | GrmOutputFormat::GctaSp => true,
            GrmOutputFormat::GctaBin => false,
        }
    }
}

impl fmt::Display for GrmOutputFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            GrmOutputFormat::Parquet => "parquet",
            GrmOutputFormat::SaigeMtx => "saige-mtx",
            GrmOutputFormat::GctaSp => "gcta-sp",
            GrmOutputFormat::GctaBin => "gcta-bin",
        })
    }
}

impl FromStr for GrmOutputFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "parquet" => Ok(GrmOutputFormat::Parquet),
            "saige-mtx" => Ok(GrmOutputFormat::SaigeMtx),
            "gcta-sp" => Ok(GrmOutputFormat::GctaSp),
            "gcta-bin" => Ok(GrmOutputFormat::GctaBin),
            _ => Err(format!(
                "Invalid GRM output format '{s}'. Valid options: parquet, saige-mtx, gcta-sp, gcta-bin"
            )),
        }
    }
}

/// One stored off-diagonal-or-diagonal GRM entry, in the **lower triangle**
/// (`i >= j`), 0-based sample indices into `sample_ids` order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparseGrmEntry {
    pub i: usize,
    pub j: usize,
    pub value: f64,
}

/// In-memory sparse GRM result.
///
/// `entries` holds the retained lower-triangle cells with `i > j` (strict
/// off-diagonals passing the cutoff). `diagonal[k]` is the self-relatedness of
/// sample `k`. `entries` are sorted by `(i, j)` ascending so every writer emits
/// a deterministic ordering.
#[derive(Debug, Clone)]
pub struct SparseGrmResult {
    pub entries: Vec<SparseGrmEntry>,
    pub diagonal: Vec<f64>,
    pub sample_ids: Vec<String>,
    /// Number of QC-passing markers used (`M`).
    pub m_markers: usize,
    /// The relatedness cutoff applied to off-diagonal entries.
    pub cutoff: f64,
}

impl SparseGrmResult {
    pub fn n_samples(&self) -> usize {
        self.sample_ids.len()
    }

    /// Total stored entries (off-diagonal survivors + all diagonal cells).
    pub fn nnz(&self) -> usize {
        self.entries.len() + self.diagonal.len()
    }
}

/// In-memory dense GRM result: the full `n×n` symmetric matrix.
#[derive(Debug, Clone)]
pub struct DenseGrmResult {
    /// Symmetric `n × n` GRM (both triangles filled).
    pub gram: Array2<f64>,
    pub sample_ids: Vec<String>,
    /// Number of QC-passing markers used (`M`).
    pub m_markers: usize,
}

/// Summary of a tiled (scatter/gather) dense GRM run. The matrix is never held
/// resident, so only metadata is returned; the results live in the partitioned
/// parquet output (`grm/sample_set_id=<id>/grm_part=<P>/`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiledGrmSummary {
    /// The part index computed (1-based).
    pub part: usize,
    /// Total number of parts the run is split across.
    pub num_parts: usize,
    /// Number of sample-row bands this part wrote.
    pub bands_written: usize,
    /// Number of sample rows this part owned.
    pub rows_written: usize,
    /// Number of QC-passing markers used (`M`).
    pub m_markers: usize,
}

/// Summary of a tiled (scatter/gather) sparse screen-refine GRM run. Neither
/// the screen matrix nor the full diagonal is held resident for the whole
/// cohort; the results live in the partitioned parquet output
/// (`grm/sample_set_id=<id>/grm_part=<P>/`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiledSparseGrmSummary {
    /// The part index computed (1-based).
    pub part: usize,
    /// Total number of parts the run is split across.
    pub num_parts: usize,
    /// Number of lower-triangle sample-band pairs this part screened.
    pub band_pairs: usize,
    /// Number of retained off-diagonal entries this part wrote.
    pub entries_written: usize,
    /// Number of diagonal (self-relatedness) cells this part wrote.
    pub diagonals_written: usize,
    /// Number of QC-passing markers used (`M`).
    pub m_markers: usize,
}

/// The result of a GRM run, tagged by the compute mode that produced it.
#[derive(Debug, Clone)]
pub enum GrmResult {
    Sparse(SparseGrmResult),
    Dense(DenseGrmResult),
    /// Tiled dense run: only a summary is returned (the matrix is streamed to
    /// partitioned parquet, never materialized in full).
    Tiled(TiledGrmSummary),
    /// Tiled sparse (screen-refine) run: only a summary is returned (the screen
    /// matrix and diagonal are streamed per part to partitioned parquet).
    TiledSparse(TiledSparseGrmSummary),
}
