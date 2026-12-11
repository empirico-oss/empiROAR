//! Flat configuration for a GRM run.

use std::collections::BTreeSet;
use std::sync::Arc;

use empiroar_identity::variant_source::ResolvedVariantList;
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_storage::WriteMode;

use crate::config::IdListProvenance;
use crate::grm::entities::{GrmComputeMode, GrmOutputFormat};

/// Domain configuration for [`crate::run_grm`].
///
/// Mirrors the flat-config style of [`crate::config::PcaConfig`]: constructed
/// with the two required paths, then field-assigned by the caller. Defaults
/// match SAIGE's sparse-GRM conventions (relatedness cutoff `0.05`, MAF `0.01`,
/// missing-rate `0.15`, `2000`-marker screen, diagonal not forced to 1).
#[derive(Debug, Clone)]
pub struct GrmConfig {
    /// Path to the input Roar (parquet) genotype dataset.
    pub genetic_data_path: String,
    /// Output root for the GRM outputs.
    pub output_path: String,
    /// Worker threads; `None` => `num_cpus::get()`.
    pub num_threads: Option<usize>,
    /// Partition / file label written into every output.
    pub sample_set_id: String,
    /// Optional explicit sample subset (intersected with the dataset's master
    /// sample list, preserving the order given here). `None` => all samples.
    pub sample_ids: Option<Vec<String>>,
    /// Source of `sample_ids` when the subset came from a list file. The id
    /// vector itself is not written to the run sidecar.
    pub sample_list: Option<IdListProvenance>,
    /// Optional chromosome restriction (canonical ids, e.g. `chr1`).
    pub chromosomes: Vec<String>,
    /// Optional variant-id allowlist, with the provenance the sidecar records.
    /// The ids themselves are not written to it.
    pub variant_list: Option<Arc<ResolvedVariantList>>,
    /// Variants per streaming block.
    pub block_size: usize,
    /// Relatedness cutoff for the sparse GRM. `Some(c)` keeps off-diagonal
    /// entries `>= c`; `None` (only meaningful in [`GrmComputeMode::Dense`])
    /// emits the full dense matrix with no thresholding.
    pub relatedness_cutoff: Option<f64>,
    /// Minor-allele-frequency floor for markers used in the GRM.
    pub min_maf: f64,
    /// Maximum per-marker missing rate.
    pub max_missing_rate: f64,
    /// Number of random markers used by the screening pass.
    pub num_screen_markers: usize,
    /// Seed for the screen's random marker selection.
    pub screen_seed: u64,
    /// Sample-axis tile size for the banded GEMM kernels.
    pub band_size: usize,
    /// Sample-axis band height for the banded dense path: each band materializes
    /// a `band × n` accumulator (`8·band·n` bytes) instead of the full `n×n`.
    /// Trades peak memory against marker re-reads (markers are re-streamed once
    /// per band). Dense mode only; ignored by screen-refine (which tiles via
    /// `band_size`). Note that dense + a relatedness cutoff + parquet always
    /// routes through this banded path — even without `grm_part`, that is the
    /// single-part (`K=1`) banded case, so the full `n×n` matrix is never
    /// resident. The unbanded whole-matrix build only runs for `gcta-bin`
    /// whole-result output (`--no-cutoff`, no `grm_part`).
    pub grm_band_rows: usize,
    /// Scatter/gather part selector `(P, K)`: this process computes part `P` of
    /// `K` (1-based), writing partitioned parquet under `grm_part=<P>/`. `None`
    /// => single part `(1, 1)`. In [`GrmComputeMode::Dense`] a part owns a
    /// contiguous, balanced subset of sample rows; in
    /// [`GrmComputeMode::ScreenRefine`] a part owns a disjoint slice of the
    /// lower-triangle sample-band-pair grid (bounding screen memory to the bands
    /// it touches). Requires parquet-only output and a relatedness cutoff.
    pub grm_part: Option<(usize, usize)>,
    /// Force the diagonal to exactly `1.0` (SAIGE's `isDiagofKinSetAsOne`).
    /// Default `false` (emit the computed self-relatedness).
    pub set_diagonal_one: bool,
    /// Compute strategy.
    pub compute_mode: GrmComputeMode,
    /// Serialized output formats to emit.
    pub output_formats: BTreeSet<GrmOutputFormat>,
    /// Output write mode (error-if-exists / overwrite / append). Also governs
    /// the run sidecar for `annotations.run_id`.
    pub write_mode: WriteMode,
    /// Run id, description, and tags persisted on the envelope.
    pub annotations: RunAnnotations,
}

impl GrmConfig {
    /// Construct a config from the two required paths, with SAIGE-equivalent
    /// defaults for everything else. The default output format is native
    /// parquet only. Remote I/O consumes the process's accepted storage
    /// policy (`empiroar_storage::configure_storage_policy`); the config
    /// carries no worker field.
    ///
    /// # Arguments
    ///
    /// * `genetic_data_path` — input ROAR dataset path.
    /// * `output_path` — output root for GRM artifacts.
    pub fn with_required_paths(
        genetic_data_path: impl Into<String>,
        output_path: impl Into<String>,
    ) -> Self {
        let mut output_formats = BTreeSet::new();
        output_formats.insert(GrmOutputFormat::Parquet);
        Self {
            genetic_data_path: genetic_data_path.into(),
            output_path: output_path.into(),
            num_threads: None,
            sample_set_id: "all_samples".to_string(),
            sample_ids: None,
            sample_list: None,
            chromosomes: Vec::new(),
            variant_list: None,
            block_size: 10_000,
            relatedness_cutoff: Some(0.05),
            min_maf: 0.01,
            max_missing_rate: 0.15,
            num_screen_markers: 2000,
            screen_seed: 1,
            band_size: 2048,
            grm_band_rows: 8192,
            grm_part: None,
            set_diagonal_one: false,
            compute_mode: GrmComputeMode::ScreenRefine,
            output_formats,
            write_mode: WriteMode::ErrorIfExists,
            annotations: RunAnnotations::default(),
        }
    }
}

// `Ord` on GrmOutputFormat for the BTreeSet key.
impl PartialOrd for GrmOutputFormat {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for GrmOutputFormat {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.rank().cmp(&other.rank())
    }
}

impl GrmOutputFormat {
    fn rank(&self) -> u8 {
        match self {
            GrmOutputFormat::Parquet => 0,
            GrmOutputFormat::SaigeMtx => 1,
            GrmOutputFormat::GctaSp => 2,
            GrmOutputFormat::GctaBin => 3,
        }
    }
}
