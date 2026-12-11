//! Flat configuration for a PCA run.

use std::sync::Arc;

use empiroar_identity::variant_source::ResolvedVariantList;
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_storage::WriteMode;

use crate::entities::{MissingnessMode, PcaSolverKind, ScoreScaling};

/// Path and length of a sample-id list file applied as a cohort filter.
///
/// The expanded id vector stays on the analysis config and is not written to
/// the run sidecar. `count` is the number of ids read from the file, not the
/// post-intersection cohort.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdListProvenance {
    pub path: String,
    pub count: usize,
}

impl IdListProvenance {
    pub fn new(path: impl Into<String>, count: usize) -> Self {
        Self {
            path: path.into(),
            count,
        }
    }
}

/// Default subspace power iterations for the dense in-memory Gram engine.
/// Iterations are nearly free once the Gram is built (they multiply the small
/// `n×n` matrix), so a generous count is used to resolve the slowly-decaying
/// genetic spectrum.
pub const DENSE_POWER_ITERATIONS: usize = 10;

/// Default subspace power iterations for the Gram-free streaming engine. Each
/// iteration re-streams and re-normalizes every variant block from parquet, so
/// the default is kept low; raise `--power-iterations` if the leading subspace
/// needs more convergence.
pub const STREAMING_POWER_ITERATIONS: usize = 3;

/// Domain configuration for [`crate::run_pca`].
///
/// Mirrors the flat-config style of `empiroar_wgr::run::SimpleWgrConfig`:
/// constructed with the two required paths, then field-assigned by the CLI /
/// pyo3 bridge. Defaults are Hail-equivalent (mean-impute missingness, scaled
/// scores, exact solver).
#[derive(Debug, Clone)]
pub struct PcaConfig {
    /// Path to the input Roar (parquet) genotype dataset.
    pub genetic_data_path: String,
    /// Output root for the partitioned scores / eigenvalues / loadings parquet.
    pub output_path: String,
    /// Number of principal components to retain (`k >= 1`).
    pub k: usize,
    /// Worker threads; `None` => `num_cpus::get()`.
    pub num_threads: Option<usize>,
    /// Partition label written into every output row.
    pub sample_set_id: String,
    /// Optional explicit sample subset (intersected with the dataset's master
    /// sample list, preserving the order given here). `None` => all samples.
    pub sample_ids: Option<Vec<String>>,
    /// Source of `sample_ids` when the subset came from a list file. The id
    /// vector itself is not written to the run sidecar.
    pub sample_list: Option<IdListProvenance>,
    /// Optional chromosome restriction (canonical ids, e.g. `chr1`).
    pub chromosomes: Vec<String>,
    /// Optional variant-id allowlist (a pre-pruned set), with the provenance
    /// the sidecar records. The ids themselves are not written to it.
    pub variant_list: Option<Arc<ResolvedVariantList>>,
    /// Variants per streaming block.
    pub block_size: usize,
    /// Exact vs randomized kernel.
    pub solver: PcaSolverKind,
    /// Randomized-solver oversampling (extra dimensions beyond `k`).
    pub oversampling: usize,
    /// Randomized-solver subspace power iterations. `None` selects an
    /// engine-aware default at run time ([`DENSE_POWER_ITERATIONS`] for the
    /// in-memory Gram engine, [`STREAMING_POWER_ITERATIONS`] for the Gram-free
    /// streaming engine).
    pub q_iterations: Option<usize>,
    /// Missingness denominator convention.
    pub missingness_mode: MissingnessMode,
    /// Score scaling convention.
    pub score_scaling: ScoreScaling,
    /// Emit per-variant loadings (a second streaming pass).
    pub compute_loadings: bool,
    /// Seed for the randomized solver's Gaussian test matrix.
    pub random_seed: u64,
    /// Gram-free **streaming** randomized engine. `None` = auto (stream when the
    /// `n×n` Gram would exceed `max_gram_gb`); `Some(true/false)` forces it.
    /// Only valid with the randomized solver + mean-impute missingness.
    pub gram_free: Option<bool>,
    /// Auto-streaming threshold: stream when `8·n²` bytes exceeds this many GB.
    pub max_gram_gb: f64,
    /// Output write mode (error-if-exists / overwrite / append). Also governs
    /// the run sidecar for `annotations.run_id`.
    pub write_mode: WriteMode,
    /// Run id, description, and tags persisted on the envelope.
    pub annotations: RunAnnotations,
}

impl PcaConfig {
    /// Construct a config from the two required paths, with Hail-equivalent
    /// defaults for everything else. Remote I/O consumes the process's
    /// accepted storage policy
    /// (`empiroar_storage::configure_storage_policy`); the config carries
    /// no worker field.
    ///
    /// # Arguments
    ///
    /// * `genetic_data_path` — input ROAR dataset path.
    /// * `output_path` — output root for PCA tables.
    pub fn with_required_paths(
        genetic_data_path: impl Into<String>,
        output_path: impl Into<String>,
    ) -> Self {
        Self {
            genetic_data_path: genetic_data_path.into(),
            output_path: output_path.into(),
            k: 10,
            num_threads: None,
            sample_set_id: "all_samples".to_string(),
            sample_ids: None,
            sample_list: None,
            chromosomes: Vec::new(),
            variant_list: None,
            block_size: 10_000,
            solver: PcaSolverKind::Exact,
            // Randomized-solver defaults tuned for genetic Gram spectra, which
            // decay slowly (near-degenerate bulk). Oversampling stays generous;
            // power iterations resolve to an engine-aware default at run time
            // (`None` here). The dense Gram path can afford many cheap
            // iterations, but each streaming iteration is a full re-stream, so
            // the streaming engine uses a low default.
            oversampling: 20,
            q_iterations: None,
            missingness_mode: MissingnessMode::MeanImpute,
            score_scaling: ScoreScaling::Scaled,
            compute_loadings: false,
            random_seed: 0,
            gram_free: None,
            max_gram_gb: 8.0,
            write_mode: WriteMode::ErrorIfExists,
            annotations: RunAnnotations::default(),
        }
    }
}
