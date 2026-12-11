//! PC projection: place query genotypes into the coordinate system of a prior
//! PCA run — the analogue of Hail's `hl.experimental.pc_project`.
//!
//! The reference PCA's loadings already bake in the `sqrt(2/m_ref)` and `1/s`
//! factors (see `loadings.rs`), so projection reduces to normalizing each query
//! variant with the **reference** center/scale and taking a dot product against
//! the stored loadings. Reference allele frequency, loadings, and variant count
//! are frozen attributes of the trained PCA; using query-derived statistics
//! would warp the scores out of the reference basis.

mod output;
mod project;
mod reference;

use std::collections::HashSet;
use std::error::Error;

use log::{info, warn};
use ndarray::Array2;

use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_runtime::run_metadata::{RunAnnotations, RunReport, RunSession};
use empiroar_storage::{create_storage_backend, WriteMode, WriteModeSupport};

use crate::config::IdListProvenance;
use crate::entities::PcaError;
use crate::parameter_report::PcaProjectInvocation;
use crate::projection::output::write_projection_result;
use crate::projection::project::project_blocks;
use crate::projection::reference::ReferenceModel;
use crate::run_metadata::{output_root, project_payload, PCA_PROJECT_RUN};

/// Configuration for a PC projection run.
#[derive(Debug, Clone)]
pub struct ProjectionConfig {
    /// Query Roar dataset to project.
    pub genetic_data_path: String,
    /// Reference PCA `loadings` output (root or a single partition directory).
    pub loadings_path: String,
    /// Output root for the projected scores.
    pub output_path: String,
    pub num_threads: Option<usize>,
    /// Partition label for the query samples in the output.
    pub sample_set_id: String,
    /// Optional subset of query samples (intersected with the dataset).
    pub sample_ids: Option<Vec<String>>,
    /// Source of `sample_ids` when the query subset came from a list file.
    pub sample_list: Option<IdListProvenance>,
    /// Variants per streaming block.
    pub block_size: usize,
    /// Reference Roar dataset, used only to recompute allele frequency when the
    /// loadings parquet predates the `af` column.
    pub reference_genetic_data_path: Option<String>,
    /// The sample subset the original PCA ran on. Used only by the `af`
    /// recompute fallback so it reproduces the reference's sample-set-dependent
    /// allele frequency and polymorphic filter. `None` ⇒ the fallback assumes
    /// the PCA used the full reference dataset.
    pub reference_sample_ids: Option<Vec<String>>,
    /// Source of `reference_sample_ids` when that subset came from a list file.
    pub reference_sample_list: Option<IdListProvenance>,
    /// Output write mode. Also governs the run sidecar for `annotations.run_id`.
    pub write_mode: WriteMode,
    /// Run id, description, and tags persisted on the envelope.
    pub annotations: RunAnnotations,
}

impl ProjectionConfig {
    /// Construct from the required paths with sensible defaults. Remote
    /// I/O (the loadings read, the query dataset open, and the output
    /// backend) consumes the process's accepted storage policy
    /// (`empiroar_storage::configure_storage_policy`); the config carries
    /// no worker field.
    ///
    /// # Arguments
    ///
    /// * `genetic_data_path` — query ROAR dataset path.
    /// * `loadings_path` — reference PCA loadings root.
    /// * `output_path` — output root for projected scores.
    pub fn with_required_paths(
        genetic_data_path: impl Into<String>,
        loadings_path: impl Into<String>,
        output_path: impl Into<String>,
    ) -> Self {
        Self {
            genetic_data_path: genetic_data_path.into(),
            loadings_path: loadings_path.into(),
            output_path: output_path.into(),
            num_threads: None,
            sample_set_id: "all_samples".to_string(),
            sample_ids: None,
            sample_list: None,
            block_size: 10_000,
            reference_genetic_data_path: None,
            reference_sample_ids: None,
            reference_sample_list: None,
            write_mode: WriteMode::ErrorIfExists,
            annotations: RunAnnotations::default(),
        }
    }
}

/// In-memory result of a PC projection run.
#[derive(Debug, Clone)]
pub struct ProjectionResult {
    /// `n_query_samples × k` projected scores.
    pub scores: Array2<f64>,
    /// Query sample ids, row-aligned with `scores`.
    pub sample_ids: Vec<String>,
    /// Number of principal components (inferred from the loadings).
    pub k: usize,
    /// Reference variants matched in the query dataset.
    pub n_variants_used: usize,
    /// Total reference loading rows (for overlap QC).
    pub n_reference_variants: usize,
}

/// Execute a PC projection end to end and write the partitioned parquet output.
///
/// Logs the resolved-parameter banner once, after the session id is known and
/// before any input is opened. A session that cannot open still logs, with
/// the configured run id when one was supplied.
pub fn execute_pc_projection(
    invocation: PcaProjectInvocation,
) -> Result<ProjectionResult, Box<dyn Error>> {
    let config = &invocation.config;
    let write_mode = WriteModeSupport {
        overwrite: true,
        append_skip_existing: true,
    }
    .admit(
        (),
        config.write_mode,
        "pca-project",
        "per-sample-set projection tables",
    )?
    .mode();
    let num_threads = config.num_threads.unwrap_or_else(num_cpus::get);
    let report = invocation
        .parameter_report_with_threads(num_threads)
        .map_err(|error| format!("pca-project parameter report: {error}"))?;
    let opened = RunSession::open(
        PCA_PROJECT_RUN,
        config.annotations.clone(),
        output_root(&config.output_path),
        write_mode,
    );
    let session = match opened {
        Ok(session) => session,
        Err(error) => {
            report.log(
                "pca-project",
                config.annotations.run_id.as_ref().map(|id| id.as_str()),
            );
            return Err(error.into());
        }
    };
    let session = session.with_parameter_report(report.clone());
    report.log("pca-project", Some(session.run_id().as_str()));
    session.run(
        |_| {
            let result = execute_pc_projection_inner(config, num_threads, write_mode)?;
            let written = RunReport::ok(project_payload(config, num_threads, Some(&result)));
            Ok((result, written))
        },
        || project_payload(config, num_threads, None),
    )
}

fn execute_pc_projection_inner(
    config: &ProjectionConfig,
    num_threads: usize,
    write_mode: WriteMode,
) -> Result<ProjectionResult, Box<dyn Error>> {
    if config.block_size == 0 {
        return Err(Box::new(PcaError::InvalidInput(
            "block_size must be >= 1".to_string(),
        )));
    }

    // --- Load the reference model (loadings + af) -----------------------
    let reference = empiroar_runtime::span_block!("projection.load_reference", {
        ReferenceModel::load(
            &config.loadings_path,
            config.reference_genetic_data_path.as_deref(),
            config.reference_sample_ids.as_deref(),
            config.block_size,
            num_threads,
        )
    })?;
    let n_reference_variants = reference.variant_ids.len();
    info!(
        "Loaded reference model: {} variants, k={}",
        n_reference_variants, reference.k
    );

    // --- Open query repo + resolve the sample subset --------------------
    let (repo, effective_sample_ids) = empiroar_runtime::span_block!("projection.open_query", {
        // A remote query dataset consumes the accepted storage policy
        // (never a worker argument); the row-group width stays a function
        // of the thread budget (decode parallelism).
        let repo =
            ParquetGenotypeRepository::new_with_config(&config.genetic_data_path, num_threads)?;
        let master = &repo.metadata.sample_ids;
        let effective = match &config.sample_ids {
            Some(requested) => {
                let master_set: HashSet<&str> = master.iter().map(|s| s.as_str()).collect();
                let filtered: Vec<String> = requested
                    .iter()
                    .filter(|id| master_set.contains(id.as_str()))
                    .cloned()
                    .collect();
                if filtered.is_empty() {
                    return Err(Box::new(PcaError::InvalidInput(
                        "none of the requested sample ids are present in the query dataset"
                            .to_string(),
                    )));
                }
                if filtered.len() < requested.len() {
                    warn!(
                        "{} of {} requested query sample ids were not found and were dropped \
                         (check for id typos / formatting)",
                        requested.len() - filtered.len(),
                        requested.len()
                    );
                }
                filtered
            }
            None => master.clone(),
        };
        Ok::<_, Box<dyn Error>>((repo, effective))
    })?;
    let n_query_samples = effective_sample_ids.len();
    info!("PC projection over {} query sample(s)", n_query_samples);

    // --- Plan query blocks, restricted to the reference variant set -----
    let blocks = empiroar_runtime::span_block!("projection.plan_blocks", {
        // Push the strict variant-id match down to IO: only read query variants
        // that exist in the reference loadings.
        let selection =
            VariantSelectionPlan::new(None, Vec::new(), Some(reference.variant_ids.clone()));
        let request = BlockPlanRequest::new(config.block_size)
            .with_sample_filter(&effective_sample_ids)
            .with_selection_plan_opt(Some(&selection));
        let blocks = repo.plan_blocks(&request)?;
        info!("PC projection planned {} variant block(s)", blocks.len());
        Ok::<_, Box<dyn Error>>(blocks)
    })?;

    // --- Project ---------------------------------------------------------
    let projected = empiroar_runtime::span_block!("projection.project", {
        project_blocks(&blocks, n_query_samples, &reference)
    })?;

    if projected.n_variants_used == 0 {
        return Err(Box::new(PcaError::NoVariantsAfterFilter));
    }
    let overlap = projected.n_variants_used as f64 / n_reference_variants as f64;
    if overlap < 0.5 {
        warn!(
            "PC projection used only {}/{} reference variants ({:.1}% overlap); \
             projected scores may be unreliable",
            projected.n_variants_used,
            n_reference_variants,
            overlap * 100.0
        );
    }

    let result = ProjectionResult {
        scores: projected.scores,
        sample_ids: effective_sample_ids,
        k: reference.k,
        n_variants_used: projected.n_variants_used,
        n_reference_variants,
    };

    // --- Write -----------------------------------------------------------
    empiroar_core::cancel::check_cancelled()?;
    empiroar_runtime::span_block!("projection.write_output", {
        // Remote output roots consume the accepted storage policy.
        let storage = create_storage_backend(config.output_path.trim_end_matches('/'))
            .map_err(|e| -> Box<dyn Error> { e })?;
        write_projection_result(
            &result,
            &config.output_path,
            &config.sample_set_id,
            write_mode,
            storage.as_ref(),
        )?;
        Ok::<_, Box<dyn Error>>(())
    })?;

    info!(
        "PC projection completed: {} PCs over {} samples ({} reference variants used)",
        result.k, n_query_samples, result.n_variants_used
    );
    Ok(result)
}
