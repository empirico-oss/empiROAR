//! Core traits for WGR modularity
//!
//! This module defines the core traits that enable modularity and testability
//! in the WGR pipeline.

use crate::entities::*;
use empiroar_storage::StorageBackend;

/// Trait for LOCO offset export (integration with GWAS)
pub trait LocoExporter {
    /// Export LOCO offsets in partitioned format and return the cohort's
    /// contribution to the run metadata.
    ///
    /// # Arguments
    /// * `loco_offsets` - The LOCO offsets to export
    /// * `sample_set_id` - Sample set identifier for partitioning
    /// * `root_dir` - Root directory path (can be local or GCS path)
    /// * `config` - WGR configuration (write mode; `annotations.run_id` names
    ///   the fold-assignment artifacts, generated when absent)
    /// * `timing` - Timing information for metadata
    /// * `storage` - Storage backend for file operations (local or GCS)
    /// * `failed_phenotypes` - Phenotypes that failed earlier in the run
    /// * `per_phenotype_convergence` - Per-phenotype L1 IRLS convergence
    ///   diagnostics for completed phenotypes (BT only). Used to populate
    ///   `WgrPhenotypeResult.convergence` and the run-level
    ///   `WgrErrorSummary` diagnostics array.
    /// * `export_context` - Intersection-derived counts for metadata
    ///
    /// Writes offsets only. The run session folds the returned records of
    /// every cohort into the single run-metadata file.
    fn export_partitioned_loco_offsets(
        &self,
        loco_offsets: &LocoOffsets,
        sample_set_id: &str,
        root_dir: &str,
        config: &WgrConfig,
        timing: &WgrTiming,
        storage: &dyn StorageBackend,
        failed_phenotypes: &[WgrFailedPhenotype],
        per_phenotype_convergence: &std::collections::HashMap<String, L1ConvergenceMetadata>,
        export_context: &WgrExportContext,
    ) -> Result<CohortExportRecord, WgrError> {
        self.export_partitioned_loco_offsets_with(
            loco_offsets,
            sample_set_id,
            root_dir,
            config,
            timing,
            storage,
            failed_phenotypes,
            per_phenotype_convergence,
            export_context,
            &LocoExportOptions::default(),
        )
    }

    /// [`LocoExporter::export_partitioned_loco_offsets`] with the cohort
    /// provenance and any case-count skips recorded on the returned record.
    fn export_partitioned_loco_offsets_with(
        &self,
        loco_offsets: &LocoOffsets,
        sample_set_id: &str,
        root_dir: &str,
        config: &WgrConfig,
        timing: &WgrTiming,
        storage: &dyn StorageBackend,
        failed_phenotypes: &[WgrFailedPhenotype],
        per_phenotype_convergence: &std::collections::HashMap<String, L1ConvergenceMetadata>,
        export_context: &WgrExportContext,
        options: &LocoExportOptions,
    ) -> Result<CohortExportRecord, WgrError>;
}

/// One cohort's contribution to the single run-metadata file.
///
/// The orchestrator concatenates cohorts without re-deriving phenotype
/// results, timing, or the error summary.
pub struct CohortExportRecord {
    pub sample_set: crate::metadata::WgrSampleSetInputs,
    pub timing: crate::metadata::WgrTimingSummary,
    pub dimensions: Option<crate::entities::Level0Dimensions>,
    pub reporting: crate::metadata::WgrReporting,
    pub parameters: crate::entities::WgrParameters,
    pub inputs: crate::entities::WgrInputs,
    pub phenotype_ids_processed: Vec<String>,
    /// The list this cohort applied. Collected onto the run inputs.
    pub variant_list_source: Option<empiroar_identity::variant_source::VariantListSourceProvenance>,
}

/// Cohort provenance copied onto the returned [`CohortExportRecord`].
#[derive(Debug, Clone, Default)]
pub struct LocoExportOptions {
    pub sample_set_source_path: Option<String>,
    pub variant_qc: Option<crate::entities::WgrVariantQcMetadata>,
    /// Provenance of the list this cohort applied. `None` when it applied none.
    pub variant_list_source: Option<empiroar_identity::variant_source::VariantListSourceProvenance>,
    /// Binary phenotypes the case-count gate skipped before Level 0. Each
    /// becomes one `insufficient_cases` diagnostic on the cohort's error
    /// summary. Empty for a run with no gate, which is why this rides on the
    /// options struct rather than becoming another positional parameter.
    pub gated_phenotypes: Vec<GatedPhenotype>,
    /// Quantitative phenotypes `--min-qt-samples` skipped before Level 0.
    /// Each becomes one `quantitative_sample_floor` diagnostic.
    pub quantitative_floor_skips: Vec<crate::entities::QuantitativeFloorSkip>,
}

/// Main WGR runner trait (orchestration)
pub trait WgrRunner {
    /// Run complete WGR Step 1 LOCO generation
    fn run_loco_generation(&mut self, config: &WgrConfig) -> Result<WgrResults, WgrError>;

    /// Load data using existing repository infrastructure
    fn load_analysis_data(&self, config: &WgrConfig) -> Result<WgrAnalysisData, WgrError>;
}
