//! Core data structures and entities for WGR processing
//!
//! This module defines the domain entities for WGR Step 1 (LOCO offset generation)
//! that integrates with existing repository infrastructure.

use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt;

use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_repos::covariate_repo::CovariateMissingnessMetadata;
use empiroar_repos::phenotype_repo::PhenotypeType;
use empiroar_repos::sample_intersection::{GlobalSampleIntersection, PhenotypeSampleCounts};
use empiroar_storage::WriteMode;
use empiroar_variant_ops::VariantQcFilterStats;

/// WGR-specific errors
#[derive(Debug, Clone)]
pub enum WgrError {
    /// Input validation errors
    InvalidInput(String),
    /// Numerical computation errors
    ComputationError(String),
    /// I/O related errors
    IoError(String),
    /// Configuration errors
    ConfigError(String),
    /// Integration errors with existing repositories
    IntegrationError(String),
    /// Row storage flags contradict dataset-level genotype coding metadata.
    GenotypeCodingMismatch(empiroar_core::genotype_orientation::VariantCodingMismatch),
    /// BT Level 1 IRLS failed to converge for *every* tau in the grid (every
    /// tau had at least one fold hit the iteration cap or step-halving
    /// exhaustion). The phenotype cannot be shipped without contaminating
    /// downstream LOCO offsets, so the runner promotes it to `Failed`.
    NotConverged {
        phenotype_id: String,
        n_failed_cells: usize,
    },
    /// Phenotype was skipped during LOCO generation because the L0 step
    /// produced no usable result for it.
    NoLevel0Results { phenotype_id: String },
    /// A binary phenotype has no cases or no controls in this cohort, so its
    /// null model has no finite intercept. Declined before preprocessing.
    DegenerateNullModel(empiroar_core::phenotype::DegenerateResponse),
    /// The run was cancelled by an interrupt (for example a notebook
    /// `KeyboardInterrupt` observed through the Python bindings). The runner
    /// unwinds cleanly at the next coarse checkpoint.
    Cancelled,
}

impl From<empiroar_core::cancel::Cancelled> for WgrError {
    fn from(_: empiroar_core::cancel::Cancelled) -> Self {
        Self::Cancelled
    }
}

impl fmt::Display for WgrError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            WgrError::InvalidInput(msg) => write!(f, "Invalid input: {}", msg),
            WgrError::ComputationError(msg) => write!(f, "Computation error: {}", msg),
            WgrError::IoError(msg) => write!(f, "I/O error: {}", msg),
            WgrError::ConfigError(msg) => write!(f, "Configuration error: {}", msg),
            WgrError::IntegrationError(msg) => write!(f, "Integration error: {}", msg),
            WgrError::GenotypeCodingMismatch(mismatch) => {
                write!(f, "Genotype coding mismatch: {}", mismatch)
            }
            WgrError::NotConverged {
                phenotype_id,
                n_failed_cells,
            } => write!(
                f,
                "IRLS did not converge (BT L1 CV) for phenotype '{}' \
                 ({} (tau, fold) cells failed across the full tau grid)",
                phenotype_id, n_failed_cells
            ),
            WgrError::NoLevel0Results { phenotype_id } => {
                write!(f, "No Level 0 results for phenotype: {}", phenotype_id)
            }
            WgrError::DegenerateNullModel(degenerate) => {
                write!(f, "Degenerate null model: {degenerate}")
            }
            WgrError::Cancelled => write!(f, "{}", empiroar_core::cancel::CANCELLED_MESSAGE),
        }
    }
}

impl std::error::Error for WgrError {}

impl From<empiroar_storage::partition_encoding::PartitionValueError> for WgrError {
    fn from(err: empiroar_storage::partition_encoding::PartitionValueError) -> Self {
        WgrError::InvalidInput(err.to_string())
    }
}

/// Strategy for gram matrix computation in multi-phenotype WGR.
///
/// Controls how the expensive G'G gram matrix is computed when multiple phenotypes
/// have different missingness profiles (different sets of valid samples).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum GramStrategy {
    /// Per-phenotype independent gram computation (gold standard).
    ///
    /// Each phenotype independently computes its gram matrix on its exact valid-sample
    /// subset with per-phenotype preprocessing (centering, scaling, covariate projection).
    /// Zero approximation error — matches independent per-phenotype runs bit-for-bit.
    #[default]
    Independent,

    /// Shared gram matrix with per-phenotype missing-sample corrections.
    ///
    /// Computes one gram matrix on all N samples, then applies per-phenotype
    /// corrections: gram subtraction for missing samples and diagonal scaling.
    /// Significantly faster for many phenotypes with low missingness.
    /// Approximation error is O(miss_rate * n_covariates / N) from shared
    /// covariate projection.
    ///
    /// Uses a single union-level fold assignment at both Level 0 and Level 1,
    /// so per-phenotype valid fold sizes may be imbalanced when missingness
    /// clusters in certain union-index ranges.
    SharedCorrected,
}

impl std::str::FromStr for GramStrategy {
    type Err = WgrError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "independent" => Ok(GramStrategy::Independent),
            "shared-corrected" => Ok(GramStrategy::SharedCorrected),
            _ => Err(WgrError::ConfigError(format!(
                "Invalid gram strategy '{}'. Use 'independent' or 'shared-corrected'",
                s
            ))),
        }
    }
}

/// How Level 0 predictions are retained until Level 1.
///
/// Not part of the serialized config: the parameter report records the
/// operator flags, and existing JSON snapshots stay valid with the default.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Level0Schedule {
    /// Flag off. Today's `Vec<Level0BlockResult>` plus `combine_and_filter_level0`.
    #[default]
    InMemory,
    /// One genotype pass over every requested phenotype. Each trait's Level 0
    /// blocks are appended to a spill file and freed. One dense block is live.
    LowMem,
}

/// Configuration for WGR Step 1 (LOCO generation)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WgrConfig {
    /// Number of variants per block for processing
    pub variants_per_block: usize,
    /// Block-decode prefetch queue depth for Level 0 / filtered-id planning.
    /// `0` is auto; `1` is the explicit `par_iter` schedule; `>= 2` is the
    /// scanner channel depth.
    #[serde(default)]
    pub prefetch_depth: usize,
    /// Optional explicit phenotype batch size for outer Level 0/L1 batching.
    /// None means all selected phenotypes are processed in one batch.
    pub phenotype_batch_size: Option<std::num::NonZeroUsize>,
    /// Number of sample blocks for distributed processing  
    pub sample_block_count: usize,
    /// Number of cross-validation folds
    pub cv_folds: usize,
    /// Phenotype type handling: 'detect', 'binary', 'quantitative'
    pub phenotype_type: PhenotypeType,
    /// Chromosomes to include in analysis
    pub chromosomes: Vec<String>,
    /// Specific phenotype IDs to analyze (if empty, analyze all)
    pub phenotype_ids: Vec<String>,
    /// Number of threads for parallelization.
    ///
    /// Non-optional: every empiroar entry point resolves `runtime.threads` into
    /// an effective count and supplies it here, so the runner records the count
    /// the run actually selected instead of re-defaulting to `num_cpus` when a
    /// field is left unset (a re-default could silently disagree with the budget
    /// that sized the global pool). Hand-constructed configs
    /// use [`WgrConfig::default`], whose embedder default is the machine
    /// topology.
    pub num_threads: usize,
    /// Random seed for reproducibility
    pub random_seed: Option<u64>,
    /// Whether to enable phenotype covariate verification
    pub enable_phenotype_covariate_verification: bool,
    /// Optional target chromosome for LOCO processing (for testing purposes)
    /// If specified, only LOCO for this chromosome will be computed
    pub target_chromosome: Option<String>,
    /// Enable Level 0 output caching to parquet files
    pub enable_level0_caching: bool,
    /// Directory to save/load Level 0 output cache files
    pub level0_cache_dir: Option<String>,
    /// Whether to force recompute Level 0 (ignore existing cache)
    pub force_recompute_level0: bool,
    /// Ancestry/sample set identifier for partitioned output
    pub sample_set_id: String,
    /// Path to genotype data file
    pub genotype_file_path: Option<String>,
    /// Path to phenotype data file
    pub phenotype_file_path: Option<String>,
    /// Path to covariate data file
    pub covariate_file_path: Option<String>,
    /// Requested covariate columns. `None` means every non-id column in the covariate file.
    pub covariate_list: Option<Vec<String>>,
    /// Allow samples with incomplete used covariates to be dropped.
    #[serde(default)]
    pub allow_missing_covariates: bool,
    /// Write mode for partitioned output (default: ErrorIfExists)
    pub write_mode: WriteMode,
    /// Operator/agent annotations. Parsed once at the CLI/Python boundary.
    #[serde(skip)]
    pub annotations: empiroar_runtime::run_metadata::RunAnnotations,
    /// Strategy for gram matrix computation in multi-phenotype runs
    pub gram_strategy: GramStrategy,
    /// Whether to emit per-phenotype hold-out fold sample assignments to output dir
    pub emit_fold_assignments: bool,
    /// Path to a prior run's fold assignments TSV to load and reproduce exactly
    pub load_fold_assignments_path: Option<String>,
    /// Binary case-count gate. Not part of the serialized config: the
    /// parameter stamp is the two optional fields on `WgrParameters`.
    #[serde(skip)]
    pub case_count_gate: empiroar_core::phenotype::CaseCountGate,
    /// Quantitative complete-sample floor. Default is the PLINK
    /// intercept-only bound of 3. Not serialized: `WgrParameters` records it.
    #[serde(skip)]
    pub quantitative_sample_floor: empiroar_core::phenotype::QuantitativeSampleFloor,
    /// Level 0 retention schedule. Not serialized: default is in-memory.
    #[serde(skip)]
    pub level0_schedule: Level0Schedule,
}

impl Default for WgrConfig {
    fn default() -> Self {
        Self {
            variants_per_block: 1000,
            prefetch_depth: 0,
            phenotype_batch_size: None,
            sample_block_count: 1,
            cv_folds: 5,
            phenotype_type: PhenotypeType::Detect,
            chromosomes: vec![],
            phenotype_ids: vec![],
            // The embedder default (a hand-constructed config that never
            // touched a settings resolver): the machine topology, the same
            // effective count the resolver's default tier produces. Every
            // empiroar entry point overrides this with the resolved
            // `runtime.threads` budget.
            num_threads: num_cpus::get().max(1),
            random_seed: None,
            enable_phenotype_covariate_verification: false,
            target_chromosome: None,
            enable_level0_caching: false,
            level0_cache_dir: None,
            force_recompute_level0: false,
            sample_set_id: "all_samples".to_string(),
            genotype_file_path: None,
            phenotype_file_path: None,
            covariate_file_path: None,
            covariate_list: None,
            allow_missing_covariates: false,
            write_mode: WriteMode::ErrorIfExists,
            annotations: empiroar_runtime::run_metadata::RunAnnotations::default(),
            gram_strategy: GramStrategy::default(),
            emit_fold_assignments: false,
            load_fold_assignments_path: None,
            case_count_gate: empiroar_core::phenotype::CaseCountGate::off(),
            quantitative_sample_floor:
                empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(),
            level0_schedule: Level0Schedule::InMemory,
        }
    }
}

/// Analysis-ready data converted from ETX format using existing GWAS utilities
#[derive(Debug, Clone)]
pub struct WgrAnalysisData {
    /// Phenotype vectors for valid samples
    pub phenotype_matrices: HashMap<String, Array1<f64>>,
    /// Phenotypes loaded as binary under the run's trait-type rule
    /// (classified over the whole phenotype table under auto-detection). A
    /// cohort vector is not reclassified: a binary phenotype can have a
    /// single class inside one cohort.
    pub(crate) binary_phenotype_ids: HashSet<String>,
    /// Covariate matrices for valid samples - MEMORY OPTIMIZED: Shared across phenotypes
    pub covariate_matrices: HashMap<String, std::sync::Arc<Array2<f64>>>,
}

impl WgrAnalysisData {
    pub(crate) fn trait_type(&self, phenotype_id: &str) -> crate::loco_generator::TraitType {
        if self.binary_phenotype_ids.contains(phenotype_id) {
            crate::loco_generator::TraitType::Binary
        } else {
            crate::loco_generator::TraitType::Quantitative
        }
    }
}

/// Leave-One-Chromosome-Out prediction results (WGR Step 1 output)
#[derive(Debug, Clone)]
pub struct LocoOffsets {
    /// LOCO predictions indexed by (phenotype, chromosome, sample_values)
    pub predictions: HashMap<String, HashMap<String, Array1<f64>>>,
    /// Phenotypes whose offsets were fitted as binary; every other phenotype
    /// was fitted as quantitative.
    binary_phenotype_ids: HashSet<String>,
}

impl LocoOffsets {
    pub fn new(
        predictions: HashMap<String, HashMap<String, Array1<f64>>>,
        binary_phenotype_ids: HashSet<String>,
    ) -> Self {
        Self {
            predictions,
            binary_phenotype_ids,
        }
    }

    /// Create empty LOCO offsets
    pub fn empty() -> Self {
        Self::new(HashMap::new(), HashSet::new())
    }

    /// The trait type `phenotype`'s offsets were fitted as.
    pub(crate) fn trait_type(&self, phenotype: &str) -> crate::loco_generator::TraitType {
        if self.binary_phenotype_ids.contains(phenotype) {
            crate::loco_generator::TraitType::Binary
        } else {
            crate::loco_generator::TraitType::Quantitative
        }
    }

    /// Get LOCO prediction for a specific phenotype and chromosome
    pub fn get_prediction(&self, phenotype: &str, chromosome: &str) -> Option<&Array1<f64>> {
        self.predictions
            .get(phenotype)
            .and_then(|chr_map| chr_map.get(chromosome))
    }

    /// Get all phenotype names
    pub fn phenotype_names(&self) -> Vec<String> {
        self.predictions.keys().cloned().collect()
    }

    /// Get all chromosome names for a phenotype
    pub fn chromosome_names(&self, phenotype: &str) -> Vec<String> {
        self.predictions
            .get(phenotype)
            .map(|chr_map| chr_map.keys().cloned().collect())
            .unwrap_or_default()
    }
}

/// Status of a phenotype within a WGR run.
///
/// Matches the row-quality discriminator used by GWAS
/// [`crate::entities::ResultStatus`] for cross-operation parity:
/// `Ok` = phenotype produced offsets cleanly,
/// `OkWithCaveat` = phenotype completed but at least one (tau, fold)
/// cell did not converge fully (chosen tau was still good),
/// `Failed` = phenotype was dropped before producing offsets.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum WgrPhenotypeRunStatus {
    /// Phenotype produced LOCO offsets and every (tau, fold) cell
    /// converged.
    #[default]
    Ok,
    /// Phenotype produced LOCO offsets, but at least one (tau, fold)
    /// cell exhausted its iteration / step-halving budget. The chosen
    /// tau was fully converged so the offsets are usable; the
    /// metadata's `error_summary.diagnostics[]` carries the partial
    /// convergence cause record for follow-up.
    OkWithCaveat,
    /// Phenotype was dropped before producing offsets. The metadata's
    /// `error_summary.failures[]` carries the cause record (e.g.
    /// `l0_preprocessing_failed`, `irls_non_convergence`).
    Failed,
    /// Binary phenotype skipped by `--min-case-count` before Level 0.
    /// No offset partition. The same pair is an `insufficient_cases`
    /// diagnostic; this row is how `phenotype_results` names it.
    InsufficientCases,
    /// Quantitative phenotype skipped by `--min-qt-samples` before Level 0.
    /// No offset partition. The same pair is a `quantitative_sample_floor`
    /// diagnostic.
    QuantitativeSampleFloor,
}

/// Pipeline stage at which a WGR phenotype dropped out. Typed so the
/// runner can dispatch on the stage without round-tripping through a
/// `Display` string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WgrStage {
    /// Level 0 preprocessing (covariate residualisation, scaling).
    Preprocessing,
    /// Level 1 fit and per-chromosome LOCO offset generation.
    LocoGeneration,
}

impl WgrStage {
    /// Stable snake_case wire name used for the JSON
    /// `WgrPhenotypeResult.error_stage` field.
    #[inline]
    pub fn serde_name(self) -> &'static str {
        match self {
            WgrStage::Preprocessing => "preprocessing",
            WgrStage::LocoGeneration => "loco_generation",
        }
    }
}

impl fmt::Display for WgrStage {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(self.serde_name())
    }
}

/// Record of a phenotype that failed during WGR processing.
///
/// `stage` and `error` are typed so the metadata builder can dispatch
/// to [`WgrErrorKind::from_failure`] without parsing free-form strings.
#[derive(Debug, Clone)]
pub struct WgrFailedPhenotype {
    /// Phenotype ID that failed
    pub phenotype_id: String,
    /// Pipeline stage where the failure occurred
    pub stage: WgrStage,
    /// Typed cause of the failure
    pub error: WgrError,
}

impl WgrFailedPhenotype {
    /// Borrow the underlying error's display string. Single source of
    /// truth for the human-readable description that flows into
    /// `WgrPhenotypeResult.error_message`.
    pub fn error_message(&self) -> String {
        self.error.to_string()
    }
}

/// Per-phenotype Level 1 convergence diagnostics surfaced into metadata.
///
/// Always populated for completed BT phenotypes (visible even when the chosen
/// tau converged on all folds but other taus had non-convergence cells). Only
/// `total_irls_iters` is meaningful for QT (no IRLS); fail-cell counts are
/// always zero on the QT path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct L1ConvergenceMetadata {
    /// Number of (tau, fold) cells where Newton-Raphson hit the iteration cap.
    pub n_non_converged_cells: u32,
    /// Number of (tau, fold) cells where step-halving exhausted its budget.
    pub n_step_halving_exhausted_cells: u32,
    /// Total IRLS iterations across the full tau x fold grid.
    pub total_irls_iters: u64,
}

impl L1ConvergenceMetadata {
    /// `true` when at least one (tau, fold) cell did not fully converge.
    /// Single source of truth for "this phenotype completed with a
    /// caveat" — consulted by both the status derivation and the
    /// `PartialConvergence` diagnostic emit so the two cannot drift.
    #[inline]
    pub fn has_partial_convergence(&self) -> bool {
        self.n_non_converged_cells > 0 || self.n_step_halving_exhausted_cells > 0
    }
}

/// Identity tuple WGR error records are keyed on. Each record describes a
/// single `(sample_set, phenotype)` pair within one run; chromosomes are
/// not part of the key because WGR's per-phenotype L1 fit is shared
/// across LOCO chromosomes.
#[derive(Debug, Clone, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct WgrWorkUnit {
    pub sample_set_id: String,
    pub phenotype_id: String,
}

impl WgrWorkUnit {
    pub fn new(sample_set_id: impl Into<String>, phenotype_id: impl Into<String>) -> Self {
        Self {
            sample_set_id: sample_set_id.into(),
            phenotype_id: phenotype_id.into(),
        }
    }
}

/// Stable error kinds for WGR. Replaces the previous string-driven
/// `wgr_failure_category(stage, error_message) -> String` with a typed
/// enum so the WGR error summary reuses the shared `empiroar_runtime::run_errors`
/// machinery and adopts the same wire shape as GWAS.
///
/// # Truth table
///
/// | Kind                          | Disposition  | Phenotype outcome                                | brief                                                          |
/// |-------------------------------|--------------|--------------------------------------------------|----------------------------------------------------------------|
/// | L0PreprocessingFailed         | Failure      | dropped before LOCO offsets                      | singular covariate matrix or other L0 numerical error          |
/// | NoL0ResultsForPhenotype       | Failure      | dropped before LOCO offsets                      | L0 step produced no usable result                              |
/// | L1LocoError                   | Failure      | dropped before LOCO offsets                      | L1 fit / LOCO offset generation errored after L0               |
/// | IrlsNonConvergence            | Failure      | dropped before LOCO offsets                      | IRLS did not converge for any tau in the BT L1 CV grid         |
/// | PartialConvergence            | Diagnostic   | LOCO offsets emitted (`OkWithCaveat`)            | at least one (tau, fold) cell did not fully converge           |
/// | GenotypeCodingMismatch        | Failure      | dropped before LOCO offsets                      | row storage flags contradict dataset metadata                  |
/// | InsufficientCases             | Diagnostic   | skipped before Level 0; no offset partition      | analyzed binary case count below the case-count gate           |
/// | QuantitativeSampleFloor       | Diagnostic   | skipped before Level 0; no offset partition      | quantitative complete samples below `--min-qt-samples`         |
/// | DegenerateNullModel           | Failure      | dropped before preprocessing                     | binary phenotype has no cases or no controls in the cohort     |
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WgrErrorKind {
    /// Phenotype was dropped because L0 preprocessing failed (e.g.
    /// singular covariate matrix).
    L0PreprocessingFailed,
    /// Phenotype's L0 step produced no usable results.
    NoL0ResultsForPhenotype,
    /// Phenotype's L1 fit or LOCO offset generation errored after L0.
    L1LocoError,
    /// IRLS did not converge for any tau in the BT L1 CV grid.
    IrlsNonConvergence,
    /// Phenotype completed but at least one (tau, fold) cell did not
    /// fully converge. Diagnostic only; the chosen tau still produced
    /// usable LOCO offsets.
    PartialConvergence,
    /// Dataset metadata contradicts per-row genotype storage flags.
    GenotypeCodingMismatch,
    /// Binary phenotype skipped before Level 0 because its analyzed case
    /// count was below the case-count gate. Diagnostic: the run succeeded.
    InsufficientCases,
    /// Quantitative phenotype skipped before Level 0 because its complete
    /// sample count was below `--min-qt-samples`. Diagnostic: the run
    /// succeeded, and the pair writes no offset partition.
    QuantitativeSampleFloor,
    /// Binary phenotype has no cases or no controls in the cohort.
    DegenerateNullModel,
}

impl WgrErrorKind {
    #[inline]
    pub fn serde_name(self) -> &'static str {
        match self {
            WgrErrorKind::L0PreprocessingFailed => "l0_preprocessing_failed",
            WgrErrorKind::NoL0ResultsForPhenotype => "no_l0_results_for_phenotype",
            WgrErrorKind::L1LocoError => "l1_loco_error",
            WgrErrorKind::IrlsNonConvergence => "irls_non_convergence",
            WgrErrorKind::PartialConvergence => "partial_convergence",
            WgrErrorKind::GenotypeCodingMismatch => "genotype_coding_mismatch",
            WgrErrorKind::InsufficientCases => "insufficient_cases",
            WgrErrorKind::QuantitativeSampleFloor => "quantitative_sample_floor",
            WgrErrorKind::DegenerateNullModel => "degenerate_null_model",
        }
    }

    #[inline]
    pub fn stable_prefix(self) -> &'static str {
        match self {
            WgrErrorKind::L0PreprocessingFailed => "L0 preprocessing failed",
            WgrErrorKind::NoL0ResultsForPhenotype => "No L0 results for phenotype",
            WgrErrorKind::L1LocoError => "L1+LOCO error",
            WgrErrorKind::IrlsNonConvergence => "IRLS did not converge (BT L1 CV)",
            WgrErrorKind::PartialConvergence => "Partial convergence",
            WgrErrorKind::GenotypeCodingMismatch => "Genotype coding mismatch",
            WgrErrorKind::InsufficientCases => "Insufficient cases",
            WgrErrorKind::QuantitativeSampleFloor => "Quantitative sample floor",
            WgrErrorKind::DegenerateNullModel => "Degenerate null model",
        }
    }

    pub fn from_serde_name(s: &str) -> Option<Self> {
        Some(match s {
            "l0_preprocessing_failed" => Self::L0PreprocessingFailed,
            "no_l0_results_for_phenotype" => Self::NoL0ResultsForPhenotype,
            "l1_loco_error" => Self::L1LocoError,
            "irls_non_convergence" => Self::IrlsNonConvergence,
            "partial_convergence" => Self::PartialConvergence,
            "genotype_coding_mismatch" => Self::GenotypeCodingMismatch,
            "insufficient_cases" => Self::InsufficientCases,
            "quantitative_sample_floor" => Self::QuantitativeSampleFloor,
            "degenerate_null_model" => Self::DegenerateNullModel,
            _ => return None,
        })
    }
}

impl empiroar_runtime::run_errors::ErrorKind for WgrErrorKind {
    fn disposition(self) -> empiroar_runtime::run_errors::Disposition {
        use empiroar_runtime::run_errors::Disposition;
        match self {
            WgrErrorKind::L0PreprocessingFailed
            | WgrErrorKind::NoL0ResultsForPhenotype
            | WgrErrorKind::L1LocoError
            | WgrErrorKind::IrlsNonConvergence
            | WgrErrorKind::GenotypeCodingMismatch
            | WgrErrorKind::DegenerateNullModel => Disposition::Failure,
            WgrErrorKind::PartialConvergence
            | WgrErrorKind::InsufficientCases
            | WgrErrorKind::QuantitativeSampleFloor => Disposition::Diagnostic,
        }
    }

    fn serde_name(self) -> &'static str {
        Self::serde_name(self)
    }

    fn stable_prefix(self) -> &'static str {
        Self::stable_prefix(self)
    }
}

impl serde::Serialize for WgrErrorKind {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.serde_name())
    }
}

impl<'de> serde::Deserialize<'de> for WgrErrorKind {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = <&str>::deserialize(deserializer)?;
        Self::from_serde_name(s)
            .ok_or_else(|| serde::de::Error::custom(format!("unknown WgrErrorKind variant: {s}")))
    }
}

impl WgrErrorKind {
    /// Pick the kind for a typed `(stage, error)` pair. The runner
    /// constructs `WgrFailedPhenotype` with both already typed, so the
    /// dispatch is exhaustive over `WgrError` variants and never falls
    /// back to substring matching on a `Display` string.
    pub fn from_failure(stage: WgrStage, error: &WgrError) -> Self {
        if matches!(error, WgrError::NotConverged { .. }) {
            return WgrErrorKind::IrlsNonConvergence;
        }
        if matches!(error, WgrError::GenotypeCodingMismatch(_)) {
            return WgrErrorKind::GenotypeCodingMismatch;
        }
        if matches!(error, WgrError::DegenerateNullModel(_)) {
            return WgrErrorKind::DegenerateNullModel;
        }
        match (stage, error) {
            (WgrStage::Preprocessing, _) => WgrErrorKind::L0PreprocessingFailed,
            (WgrStage::LocoGeneration, WgrError::NoLevel0Results { .. }) => {
                WgrErrorKind::NoL0ResultsForPhenotype
            }
            (WgrStage::LocoGeneration, _) => WgrErrorKind::L1LocoError,
        }
    }
}

/// Operation-specific structured payload for WGR error records. Used as
/// the `P` parameter of the generic `empiroar_runtime::run_errors::ErrorRecord`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "payload_kind", rename_all = "snake_case")]
pub enum WgrErrorPayload {
    #[default]
    Flat,
    /// Carried by `partial_convergence` diagnostic records.
    Convergence(L1ConvergenceMetadata),
    /// Carried by `genotype_coding_mismatch` failure records.
    GenotypeCodingMismatch(empiroar_core::genotype_orientation::VariantCodingMismatch),
    /// Carried by `insufficient_cases` diagnostic records.
    ///
    /// `threshold` and `threshold_source` stay the case threshold. Both are
    /// absent when the case side did not fire. `gate` is absent on a
    /// case-only record written before the control gate existed.
    CaseCountGate {
        n_cases: u32,
        n_controls: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        threshold: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        threshold_source: Option<empiroar_core::phenotype::ThresholdSource>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate: Option<empiroar_core::phenotype::BinaryCountGateSide>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_control_count: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_control_count_source: Option<empiroar_core::phenotype::ThresholdSource>,
    },
    /// Carried by `quantitative_sample_floor` diagnostic records.
    QuantitativeSampleFloor {
        n_complete: u32,
        min_qt_samples: u32,
    },
}

/// A quantitative phenotype `--min-qt-samples` skipped before Level 0.
///
/// Independent of [`WgrFailedPhenotype`]: a skip is not a failure. It is
/// written as a phenotype-result row with status `quantitative_sample_floor`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantitativeFloorSkip {
    pub phenotype_id: String,
    pub n_complete: u32,
    pub floor: u32,
}

impl QuantitativeFloorSkip {
    pub fn detail(&self) -> String {
        empiroar_core::phenotype::QuantitativeSampleFloor::recorded_detail(
            self.floor,
            self.n_complete,
        )
    }
}

/// A binary phenotype the case or control gate skipped before Level 0.
///
/// Independent of [`WgrFailedPhenotype`]: a skip is not a failure. It is
/// written as a phenotype-result row with status `insufficient_cases`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatedPhenotype {
    pub phenotype_id: String,
    pub n_cases: u32,
    pub n_controls: u32,
    pub side: empiroar_core::phenotype::BinaryCountGateSide,
    pub case_threshold: Option<empiroar_core::phenotype::ResolvedThreshold>,
    pub control_threshold: Option<empiroar_core::phenotype::ResolvedThreshold>,
}

impl GatedPhenotype {
    /// Detail string recorded on the `insufficient_cases` diagnostic.
    pub fn detail(&self) -> String {
        match self.side {
            empiroar_core::phenotype::BinaryCountGateSide::Case => {
                let threshold = self.case_threshold.expect("case side fired");
                format!(
                    "Insufficient cases (n_cases={} < min_case_count={} from {}; n_controls={})",
                    self.n_cases,
                    threshold.value,
                    threshold_source_label(threshold.source),
                    self.n_controls
                )
            }
            empiroar_core::phenotype::BinaryCountGateSide::Control => {
                let threshold = self.control_threshold.expect("control side fired");
                format!(
                    "Insufficient controls (n_controls={} < min_control_count={} from {}; n_cases={})",
                    self.n_controls,
                    threshold.value,
                    threshold_source_label(threshold.source),
                    self.n_cases
                )
            }
            empiroar_core::phenotype::BinaryCountGateSide::Both => {
                let case_threshold = self.case_threshold.expect("case side fired");
                let control_threshold = self.control_threshold.expect("control side fired");
                format!(
                    "Insufficient cases and controls (n_cases={} < min_case_count={} from {}; n_controls={} < min_control_count={} from {})",
                    self.n_cases,
                    case_threshold.value,
                    threshold_source_label(case_threshold.source),
                    self.n_controls,
                    control_threshold.value,
                    threshold_source_label(control_threshold.source)
                )
            }
        }
    }

    /// Log line written before Level 0. Names both counts and only the side
    /// that fired.
    pub fn log_line(&self, sample_set_id: &str) -> String {
        let mut reasons = Vec::new();
        if let Some(threshold) = self.case_threshold {
            reasons.push(format!(
                "below min_case_count={} ({})",
                threshold.value,
                threshold_source_label(threshold.source)
            ));
        }
        if let Some(threshold) = self.control_threshold {
            reasons.push(format!(
                "below min_control_count={} ({})",
                threshold.value,
                threshold_source_label(threshold.source)
            ));
        }
        format!(
            "Skipping binary phenotype '{}' for sample set '{}': n_cases={} n_controls={}; {}",
            self.phenotype_id,
            sample_set_id,
            self.n_cases,
            self.n_controls,
            reasons.join(" / ")
        )
    }
}

fn threshold_source_label(source: empiroar_core::phenotype::ThresholdSource) -> &'static str {
    match source {
        empiroar_core::phenotype::ThresholdSource::Global => "global",
        empiroar_core::phenotype::ThresholdSource::Override => "override",
    }
}

/// WGR-side error record, keyed on `WgrWorkUnit` (sample-set + phenotype).
pub type WgrErrorRecord =
    empiroar_runtime::run_errors::ErrorRecord<WgrWorkUnit, WgrErrorKind, WgrErrorPayload>;

/// WGR-side error summary written into `metadata.json::error_summary`.
pub type WgrErrorSummary =
    empiroar_runtime::run_errors::ErrorSummary<WgrWorkUnit, WgrErrorKind, WgrErrorPayload>;

/// WGR-side aggregate counters carried by [`WgrErrorSummary`].
pub type WgrErrorTotals = empiroar_runtime::run_errors::ErrorTotals<WgrErrorKind>;

/// Shared Level 0 matrix/vector dimensions for the WGR run.
/// All values are known scalars computed once; no runtime overhead.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Level0Dimensions {
    /// Total number of samples in the union sample set
    pub n_union_samples: usize,
    /// Number of covariates (K), determines projection matrix size (K x K)
    pub n_covariates: usize,
    /// Number of CV folds
    pub n_folds: usize,
    /// Number of lambda (ridge penalty) values per block
    pub n_lambdas: usize,
    /// Number of Level 0 blocks
    pub n_blocks: usize,
    /// Variants per block (nominal block size from config)
    pub variants_per_block: usize,
    /// Total Level 0 features (n_blocks * n_lambdas)
    pub n_level0_features: usize,
    /// Gram matrix shape per block: [p, p] where p = variants_per_block
    pub gram_matrix_shape: [usize; 2],
    /// Genotype block shape: [N, p]
    pub genotype_block_shape: [usize; 2],
    /// Projection matrix X^T shape: [K, N]
    pub projection_xt_shape: [usize; 2],
    /// Memory estimate: single genotype block (bytes, f64)
    pub genotype_block_bytes: usize,
    /// Memory estimate: single gram matrix (bytes, f64)
    pub gram_matrix_bytes: usize,
}

/// Per-phenotype matrix/vector dimensions for the WGR run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenotypeDimensions {
    /// Valid (non-missing) sample count for this phenotype
    pub n_valid_samples: usize,
    /// Missing sample count (n_union - n_valid)
    pub n_missing_samples: usize,
    /// Per-phenotype projection X^T shape: [K, n_valid]
    pub projection_xt_shape: [usize; 2],
}

/// Analysis-specific payload for a WGR run (envelope header is shared).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WgrRunMetadata {
    pub global_sample_intersection: GlobalSampleIntersection,
    pub inputs: WgrInputs,
    pub parameters: WgrParameters,
    pub phenotype_ids_processed: Vec<String>,
    pub sample_set_ids: Vec<String>,
    pub sample_sets: Vec<WgrSampleSetMetadata>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dropped_covariates: Vec<String>,
    /// Time spent loading genotype, phenotype, and covariate data
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_loading_seconds: Option<f64>,
    /// Level 0 wall-clock time (Step 3b: projection matrices + block processing)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_level_0_seconds: Option<f64>,
    /// Total Level 1 wall-clock time (parallel batch, not sum of per-phenotype times)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_level_1_seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level0_block_duration_seconds_min: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level0_block_duration_seconds_max: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level0_block_duration_seconds_avg: Option<f64>,
    /// Shared preprocessing time across all blocks (genotype clone + impute + residualize)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shared_preprocess_time_seconds: Option<f64>,
    /// Shared gram matrix DSYRK time across all blocks
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shared_gram_time_seconds: Option<f64>,
    /// Level 0 matrix/vector dimensions (shared across phenotypes)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level0_dimensions: Option<Level0Dimensions>,
    /// Run-level summary of failed phenotypes and partial-convergence cases.
    /// `None` when nothing is worth surfacing (clean run).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_summary: Option<WgrErrorSummary>,
}

/// Per-sample-set metadata with nested phenotype results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WgrSampleSetMetadata {
    pub sample_set_id: String,
    pub sample_count: usize,
    pub intersected_sample_count: usize,
    pub phenotype_sample_counts: Vec<PhenotypeSampleCounts>,
    pub phenotype_results: Vec<WgrPhenotypeResult>,
    pub output_partition_root: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_set_source_path: Option<String>,
    /// Relative path to the fold assignments TSV file (present when emit_fold_assignments is true)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fold_assignments_rel_path: Option<String>,
    /// Resolved variant-QC thresholds and rejection counters. Omitted when
    /// the cohort had no active filter, so unfiltered runs keep the previous
    /// JSON shape.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variant_qc: Option<WgrVariantQcMetadata>,
    /// Completeness of used covariates for this sample set. Present whenever
    /// covariates were scanned, including all-zero drop counts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariate_missingness: Option<CovariateMissingnessMetadata>,
}

/// Resolved variant-QC thresholds recorded on one sample set.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WgrVariantQcThresholdsMetadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_mac: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_mac: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_maf: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_maf: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none", alias = "max_missingness")]
    pub max_missing: Option<f64>,
    #[serde(alias = "variant_list_filter_present")]
    pub variant_list_present: bool,
    #[serde(
        skip_serializing_if = "Option::is_none",
        alias = "variant_list_filter_source"
    )]
    pub variant_list_source: Option<String>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        alias = "variant_list_filter_variant_count"
    )]
    pub variant_list_variant_count: Option<u64>,
}

/// Rejection counters for one sample set's variant-QC pass.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WgrVariantQcFilterStatsMetadata {
    pub total_input: u64,
    pub passed: u64,
    pub rejected_by_min_mac: u64,
    pub rejected_by_max_mac: u64,
    pub rejected_by_min_maf: u64,
    pub rejected_by_max_maf: u64,
    #[serde(alias = "rejected_by_max_missingness")]
    pub rejected_by_max_missing: u64,
    /// Variants dropped because they were absent from the cohort allowlist.
    /// Not a threshold bucket; omitted when the count is zero so unfiltered
    /// stats stay aligned with the GWAS counter shape.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub rejected_by_allowlist: u64,
}

fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

impl WgrVariantQcFilterStatsMetadata {
    pub fn from_stats(stats: &VariantQcFilterStats, rejected_by_allowlist: u64) -> Self {
        Self {
            total_input: stats.total_input,
            passed: stats.passed,
            rejected_by_min_mac: stats.rejected_by_min_mac,
            rejected_by_max_mac: stats.rejected_by_max_mac,
            rejected_by_min_maf: stats.rejected_by_min_maf,
            rejected_by_max_maf: stats.rejected_by_max_maf,
            rejected_by_max_missing: stats.rejected_by_max_missingness,
            rejected_by_allowlist,
        }
    }
}

/// Per-sample-set variant QC recorded on WGR run metadata.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WgrVariantQcMetadata {
    pub configured_thresholds: WgrVariantQcThresholdsMetadata,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stats: Option<WgrVariantQcFilterStatsMetadata>,
}

impl WgrVariantQcMetadata {
    pub fn from_resolved(
        thresholds: &SampleSetVariantQcConfig,
        variant_list_filter_source: Option<String>,
        variant_list_filter_variant_count: Option<u64>,
        stats: Option<WgrVariantQcFilterStatsMetadata>,
    ) -> Self {
        Self {
            configured_thresholds: WgrVariantQcThresholdsMetadata {
                min_mac: thresholds.min_mac,
                max_mac: thresholds.max_mac,
                min_maf: thresholds.min_maf,
                max_maf: thresholds.max_maf,
                max_missing: thresholds.max_missingness,
                variant_list_present: thresholds.variant_list_filter.is_some()
                    || variant_list_filter_variant_count.is_some(),
                variant_list_source: variant_list_filter_source,
                variant_list_variant_count: variant_list_filter_variant_count,
            },
            stats,
        }
    }
}

/// Result of LOCO generation for a single phenotype within a sample set.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WgrPhenotypeResult {
    pub phenotype_id: String,
    pub status: WgrPhenotypeRunStatus,
    pub n_non_null_samples: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_cases: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_controls: Option<usize>,
    pub offsets_rel_paths: indexmap::IndexMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level0_cache_rel_paths: Option<Vec<String>>,
    /// Sum of per-block wall-clock Level 0 time across all parallel blocks
    /// (preprocessing + gram matrix + ridge solve). Each block is timed on its Rayon thread;
    /// the sum is total CPU work, not elapsed wall-clock. Per-phenotype wall-clock is unavailable
    /// because blocks are the parallelism unit and phenotype work is interleaved across them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_time_level_0_seconds: Option<f64>,
    /// Sum of per-block wall-clock gram matrix time across all parallel blocks (DSYRK + corrections)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_time_gram_matrix_seconds: Option<f64>,
    /// Sum of per-block wall-clock preprocessing time across all parallel blocks (covariate residualization + WGR scaling)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_time_preprocess_seconds: Option<f64>,
    /// Per-phenotype Level 1 wall-clock time (amortized across batch when batched)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_level_1_seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_stage: Option<String>,
    /// Fraction of union samples missing for this phenotype (0.0 = no missingness)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub missingness_rate: Option<f64>,
    /// Number of valid (non-missing) samples per CV fold
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub valid_per_fold: Vec<usize>,
    /// Number of missing samples per CV fold
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_per_fold: Vec<usize>,
    /// Per-phenotype matrix/vector dimensions
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<PhenotypeDimensions>,
    /// Per-phenotype Level 1 IRLS convergence diagnostics. Always populated
    /// for completed BT phenotypes, `None` for QT (no IRLS) and for failed
    /// phenotypes that did not reach L1.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub convergence: Option<L1ConvergenceMetadata>,
}

/// Input file paths for a WGR run (separated from processing parameters).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WgrInputs {
    pub genotype_file_path: Option<String>,
    pub phenotype_file_path: Option<String>,
    pub covariate_file_path: Option<String>,
    pub output_path: String,
    /// Variant lists the run read, one entry per analysis sample set.
    /// Omitted when no list was supplied. An older sidecar has no field.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variant_list_sources: Vec<empiroar_identity::variant_source::VariantListSourceProvenance>,
}

/// Processing parameters for a WGR run (separated from input paths).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WgrParameters {
    pub cv_folds: usize,
    pub variants_per_block: usize,
    pub num_threads: usize,
    pub n_covariates: usize,
    pub write_mode: String,
    pub covariate_list: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gram_strategy: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emit_fold_assignments: Option<bool>,
    #[serde(default)]
    pub allow_missing_covariates: bool,
    /// Global case-count threshold. Absent when the gate was off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_case_count: Option<u32>,
    /// Per-sample-set overrides, including a 0 that disables the gate.
    /// `BTreeMap` so the JSON key order is stable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_case_count_overrides: Option<std::collections::BTreeMap<String, u32>>,
    /// Global control-count threshold. Absent when that side was off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_control_count: Option<u32>,
    /// Per-sample-set control overrides. Absent when no override was set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_control_count_overrides: Option<std::collections::BTreeMap<String, u32>>,
    /// Quantitative complete-sample floor. Always present. `3` is the
    /// omitted-flag default.
    #[serde(default = "default_min_qt_samples")]
    pub min_qt_samples: u32,
}

fn default_min_qt_samples() -> u32 {
    empiroar_core::phenotype::QUANTITATIVE_SAMPLE_FLOOR_DEFAULT
}

// Re-export MachineInfo from shared module
pub use empiroar_runtime::run_metadata::MachineInfo;

/// WGR processing metadata for the new architecture
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WgrProcessingMetadata {
    /// Time spent on data loading in seconds
    pub data_loading_time_seconds: f64,
    /// Time spent on LOCO generation in seconds
    pub loco_generation_time_seconds: f64,
    /// Total processing time in seconds
    pub total_time_seconds: f64,
    /// Number of chromosomes processed
    pub n_chromosomes_processed: usize,
    /// Number of phenotypes processed successfully
    pub n_phenotypes_processed: usize,
    /// Number of phenotypes that failed during processing
    pub n_phenotypes_failed: usize,
    /// Target chromosomes that were processed
    pub target_chromosomes: Vec<String>,
}

/// Complete WGR analysis results (Step 1 only)
#[derive(Debug, Clone)]
pub struct WgrResults {
    /// LOCO offset predictions for GWAS integration
    pub loco_offsets: LocoOffsets,
    /// Performance timing information
    pub timing: WgrTiming,
    /// Processing metadata
    pub processing_metadata: WgrProcessingMetadata,
    /// Phenotypes that failed during processing (empty if all succeeded)
    pub failed_phenotypes: Vec<WgrFailedPhenotype>,
    /// Per-phenotype sample counts within the intersected set (for phenotype results metadata)
    pub per_phenotype_counts: HashMap<String, PhenotypeSampleCounts>,
    /// Per-phenotype L1 convergence diagnostics for completed phenotypes.
    /// Empty for QT-only runs. Keyed by phenotype ID.
    pub per_phenotype_convergence: HashMap<String, L1ConvergenceMetadata>,
    /// Binary phenotypes skipped by the case-count gate before Level 0.
    pub gated_phenotypes: Vec<GatedPhenotype>,
    /// Quantitative phenotypes skipped by `--min-qt-samples` before Level 0.
    pub quantitative_floor_skips: Vec<QuantitativeFloorSkip>,
}

/// Metadata context for LOCO offset export.
///
/// Bundles all intersection-derived counts needed by the export step.
/// Passed explicitly to the exporter rather than stored on the runner,
/// keeping data flow visible and avoiding Tell-Don't-Ask violations.
#[derive(Debug, Clone)]
pub struct WgrExportContext {
    /// Global sample intersection (pre-intersection per-phenotype counts from SampleIntersectionBuilder)
    pub global_sample_intersection: GlobalSampleIntersection,
    /// Post-intersection per-phenotype counts scoped to this sample set
    pub sample_set_phenotype_counts: Vec<PhenotypeSampleCounts>,
    /// Total samples in the genotype file (before any intersection)
    pub genotype_file_sample_count: usize,
    /// Per-phenotype counts from the analysis vectors (post-intersection, keyed by phenotype ID)
    pub per_phenotype_counts: HashMap<String, PhenotypeSampleCounts>,
    /// Completeness of used covariates for the analysis cohort. Set whenever
    /// covariates were used, including all-zero drop counts.
    pub covariate_missingness: Option<CovariateMissingnessMetadata>,
}

/// Timing information for performance monitoring
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WgrTiming {
    /// Total analysis time in seconds
    pub total_time_seconds: f64,
    /// Time spent on LOCO prediction generation
    pub loco_time_seconds: f64,
    /// Time spent on data loading
    pub data_loading_time_seconds: f64,
    /// Time spent on Level 0 processing (shared across all phenotypes)
    pub duration_level_0_seconds: f64,
    /// Time spent on Level 1 processing (aggregate across all phenotypes)
    pub duration_level_1_seconds: f64,
    /// Minimum Level 0 block processing time in seconds
    pub level0_block_duration_seconds_min: f64,
    /// Maximum Level 0 block processing time in seconds
    pub level0_block_duration_seconds_max: f64,
    /// Average Level 0 block processing time in seconds
    pub level0_block_duration_seconds_avg: f64,
    /// Per-phenotype cumulative CPU time for Level 0 in seconds (preprocessing + gram matrix + ridge solve)
    pub per_phenotype_cpu_time_level0_seconds: HashMap<String, f64>,
    /// Per-phenotype cumulative CPU time for gram matrix in seconds (DSYRK + corrections)
    pub per_phenotype_cpu_time_gram_matrix_seconds: HashMap<String, f64>,
    /// Per-phenotype cumulative CPU time for genotype preprocessing in seconds (covariate residualization + WGR scaling)
    pub per_phenotype_cpu_time_preprocess_seconds: HashMap<String, f64>,
    /// Per-phenotype Level 1 total time in seconds
    pub per_phenotype_level1_seconds: HashMap<String, f64>,
    /// Shared preprocessing time across all blocks in seconds (genotype clone + impute + residualize)
    pub shared_preprocess_time_seconds: f64,
    /// Shared gram matrix DSYRK time across all blocks in seconds
    pub shared_gram_time_seconds: f64,
    /// Number of Level 0 blocks processed
    #[serde(default)]
    pub n_blocks: usize,
    /// Per-phenotype fold composition: (valid_per_fold, missing_per_fold)
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub per_phenotype_fold_info: HashMap<String, (Vec<usize>, Vec<usize>)>,
    /// Per-phenotype hold-out fold sample IDs (outer vec = folds, inner vec = sample IDs).
    /// Only populated when `emit_fold_assignments` is true.
    #[serde(skip)]
    pub per_phenotype_fold_sample_ids: HashMap<String, Vec<Vec<String>>>,
}

/// Chromosome-specific data for LOCO processing
#[derive(Debug, Clone)]
pub struct ChromosomeData {
    /// Chromosome identifier
    pub chromosome: String,
    /// Genotype matrix for this chromosome (samples × variants)
    pub genotype_matrix: Array2<f64>,
    /// Variant IDs
    pub variant_ids: Vec<String>,
    /// Number of variants
    pub n_variants: usize,
    /// Minor allele frequencies
    pub maf: Vec<f64>,
}

#[cfg(test)]
mod error_summary_tests {
    use super::*;

    #[test]
    fn from_failure_routes_not_converged_to_dedicated_kind() {
        let err = WgrError::NotConverged {
            phenotype_id: "X".to_string(),
            n_failed_cells: 3,
        };
        assert_eq!(
            WgrErrorKind::from_failure(WgrStage::LocoGeneration, &err),
            WgrErrorKind::IrlsNonConvergence
        );
    }

    #[test]
    fn from_failure_routes_preprocessing_by_stage() {
        let err = WgrError::ComputationError("Singular covariate matrix".to_string());
        assert_eq!(
            WgrErrorKind::from_failure(WgrStage::Preprocessing, &err),
            WgrErrorKind::L0PreprocessingFailed
        );
    }

    #[test]
    fn from_failure_routes_degenerate_null_model_to_dedicated_kind() {
        use empiroar_core::phenotype::{CaseControlCounts, DegenerateResponse};
        let err = WgrError::DegenerateNullModel(DegenerateResponse::NoCases(CaseControlCounts {
            n_cases: 0,
            n_controls: 12,
        }));
        let kind = WgrErrorKind::from_failure(WgrStage::Preprocessing, &err);
        assert_eq!(kind, WgrErrorKind::DegenerateNullModel);
        assert_eq!(WgrErrorKind::from_serde_name(kind.serde_name()), Some(kind));
        assert_eq!(
            empiroar_runtime::run_errors::ErrorKind::disposition(kind),
            empiroar_runtime::run_errors::Disposition::Failure
        );
        assert_eq!(
            err.to_string(),
            "Degenerate null model: no cases among 12 analyzed samples (n_cases=0, n_controls=12)"
        );
    }

    #[test]
    fn from_failure_routes_no_level0_results_to_dedicated_kind() {
        let err = WgrError::NoLevel0Results {
            phenotype_id: "X".to_string(),
        };
        assert_eq!(
            WgrErrorKind::from_failure(WgrStage::LocoGeneration, &err),
            WgrErrorKind::NoL0ResultsForPhenotype
        );
    }

    #[test]
    fn from_failure_does_not_route_an_ordinary_error_to_the_sample_floor() {
        let err = WgrError::ComputationError("singular gram".to_string());
        assert_ne!(
            WgrErrorKind::from_failure(WgrStage::LocoGeneration, &err),
            WgrErrorKind::QuantitativeSampleFloor
        );
        assert_eq!(
            WgrErrorKind::QuantitativeSampleFloor.serde_name(),
            "quantitative_sample_floor"
        );
    }

    #[test]
    fn from_failure_falls_back_to_l1_loco_error_for_other_loco_messages() {
        let err = WgrError::ComputationError("Cholesky factorisation failed".to_string());
        assert_eq!(
            WgrErrorKind::from_failure(WgrStage::LocoGeneration, &err),
            WgrErrorKind::L1LocoError
        );
    }

    #[test]
    fn empty_summary_has_no_records() {
        let s = WgrErrorSummary::default();
        assert!(!s.has_records());
        assert!(s.is_empty());
    }

    #[test]
    fn insufficient_cases_is_a_diagnostic_and_round_trips() {
        use empiroar_core::phenotype::ThresholdSource;
        use empiroar_runtime::run_errors::ErrorKind;

        assert_eq!(
            WgrErrorKind::InsufficientCases.serde_name(),
            "insufficient_cases"
        );
        assert_eq!(
            WgrErrorKind::from_serde_name("insufficient_cases"),
            Some(WgrErrorKind::InsufficientCases)
        );
        assert_eq!(
            WgrErrorKind::InsufficientCases.stable_prefix(),
            "Insufficient cases"
        );
        assert_eq!(
            WgrErrorKind::InsufficientCases.disposition(),
            empiroar_runtime::run_errors::Disposition::Diagnostic
        );
        let err = WgrError::ComputationError("not a gate".to_string());
        assert_ne!(
            WgrErrorKind::from_failure(WgrStage::Preprocessing, &err),
            WgrErrorKind::InsufficientCases
        );

        let gated = GatedPhenotype {
            phenotype_id: "rare".to_string(),
            n_cases: 3,
            n_controls: 840,
            side: empiroar_core::phenotype::BinaryCountGateSide::Case,
            case_threshold: Some(empiroar_core::phenotype::ResolvedThreshold {
                value: 10,
                source: ThresholdSource::Override,
            }),
            control_threshold: None,
        };
        assert_eq!(
            gated.detail(),
            "Insufficient cases (n_cases=3 < min_case_count=10 from override; n_controls=840)"
        );
    }

    #[test]
    fn partial_convergence_diagnostic_round_trips_through_summary_builder() {
        let mut builder: empiroar_runtime::run_errors::SummaryBuilder<
            WgrWorkUnit,
            WgrErrorKind,
            WgrErrorPayload,
        > = empiroar_runtime::run_errors::SummaryBuilder::new();
        builder.record_diagnostic(
            WgrWorkUnit::new("EUR", "PHENO_BORDERLINE"),
            WgrErrorKind::PartialConvergence,
            WgrErrorPayload::Convergence(L1ConvergenceMetadata {
                n_non_converged_cells: 1,
                n_step_halving_exhausted_cells: 0,
                total_irls_iters: 200,
            }),
            None,
        );
        let summary = builder.finish();
        assert!(summary.has_records());
        assert_eq!(summary.diagnostics.len(), 1);
        assert!(matches!(
            summary.diagnostics[0].payload,
            WgrErrorPayload::Convergence(_)
        ));
    }

    #[test]
    fn failure_records_carry_no_n_rows_in_summary() {
        let mut builder: empiroar_runtime::run_errors::SummaryBuilder<
            WgrWorkUnit,
            WgrErrorKind,
            WgrErrorPayload,
        > = empiroar_runtime::run_errors::SummaryBuilder::new();
        builder.record_failure(
            WgrWorkUnit::new("EUR", "PHENO_FAILED"),
            WgrErrorKind::L0PreprocessingFailed,
            Some("Singular covariate matrix".to_string()),
        );
        let summary = builder.finish();
        assert_eq!(summary.failures.len(), 1);
        assert_eq!(summary.failures[0].n_rows, 0);
    }
}
