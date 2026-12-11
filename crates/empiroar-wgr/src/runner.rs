//! WGR Step 1 LOCO generation.
//!
//! Each block is reduced to its Level 0 predictors (`Level0BlockResult`, about
//! five per block) and released before the next block is accumulated.
//!
//! ## Level 0 cache
//!
//! With `enable_level0_caching` and a `level0_cache_dir`, each phenotype's
//! Level 0 blocks are written after its phenotype batch's Level 0 pass
//! returns, and a later run may load them instead of recomputing.
//! `force_recompute_level0` skips the load and still rewrites the cache.
//!
//! Layout below the cohort's directory:
//! - `universe-{n}-{digest}/`: one directory per ordered sample universe.
//! - `phenotype-{hex}/`: one directory per phenotype, named by the hex of its
//!   id. Ids longer than 122 bytes are not cached.
//! - `level0_{chrom}_block{i}.{write_id}.features.parquet`: one file per
//!   block, with columns `sample_index`, `lambda_index`, `prediction_value`,
//!   `chrom`, `block_index`, `start_snp`, `end_snp`, `n_snps`
//!   (`level0_cache_schema`). `write_id` is fresh for every write.
//! - `manifest.json`: written last, through a temporary file and a rename.
//!   It records the build, the universe, a fingerprint of every other Level
//!   0 input (covariates, phenotype values and missingness, trait type, block
//!   size, variant selection, folds, gram strategy), and the block files of
//!   its write. Blocks are used only when its build and inputs equal the
//!   run's and every listed file is present.
//!
//! A rewrite removes the manifest, then the phenotype's directory. An
//! interrupted write leaves no manifest and is recomputed in full; no partial
//! write is resumed. Null-model offsets are never cached.

mod export;
mod gates;
mod level0;
mod level0_cache;
mod level0_spill;
mod level1_orch;
mod matrix_pool;
mod phenotype_load;
mod schema;

pub use level0_spill::cap_low_mem_malloc_arenas;
pub use schema::{
    make_wgr_schema, wgr_partitioned_schema, wgr_physical_schema, wgr_write_options,
    wgr_writer_properties,
};

use log::info;
use std::collections::HashMap;
use std::sync::Arc;

use crate::entities::*;
use crate::traits::*;
use empiroar_genotype_io::genetic_entity_repo::GenotypeRepository;
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_repos::covariate_repo::CovariateRepository;
use empiroar_repos::phenotype_repo::PhenotypeRepository;

/// WGR runner with repository-based data loading and streaming - MEMORY OPTIMIZED
pub struct DefaultWgrRunner {
    genotype_repository: Option<Arc<dyn GenotypeRepository>>,
    phenotype_repository: Option<Arc<dyn PhenotypeRepository>>,
    covariate_repository: Option<Arc<dyn CovariateRepository>>,
    master_sample_ids: Vec<String>,
    /// Precomputed covariate validation: (covariate_list, n_covariates, dropped_covariates)
    covariate_validation: (Option<Vec<String>>, usize, Vec<String>),
    /// Per-phenotype fold data loaded from a prior run's `--emit-fold-assignments`
    /// output. When present, Level 0 and Level 1 use these per-phenotype fold
    /// assignments instead of computing their own.
    loaded_per_phenotype_folds: Option<HashMap<String, crate::fold_io::LoadedPhenotypeFoldData>>,
    /// Shared chromosome / variant-id plan. Empty means the unfiltered
    /// planning path (no selection plan on `BlockPlanRequest`).
    selection_plan: VariantSelectionPlan,
    /// Per-cohort MAC/MAF/missingness/allowlist filter. `None` still runs the
    /// planning decode: a called-monomorphic site has to leave the lambda
    /// grid on an unfiltered run. The count stays `total_entity_count` when
    /// that scan drops nothing and there is no user list.
    variant_filter: Option<crate::cohort::CohortVariantFilter>,
    /// Variant ids that survived the planning pass, when a site was dropped
    /// or a user list is active. The Level 0 fit plans against this set so
    /// it does not re-decode drops. `None` means the scan dropped nothing.
    filtered_variant_ids: Option<Arc<std::collections::HashSet<String>>>,
    /// Counters from the planning pass, when a filter is active.
    variant_filter_stats: Option<crate::entities::WgrVariantQcFilterStatsMetadata>,
}

impl DefaultWgrRunner {
    /// Enforces that every chromosome partition value about to be written is
    /// already in canonical form (`chrN`/`chrX`/`chrY`/`chrM`).
    ///
    /// The chromosome values written by `export_partitioned_loco_offsets` come
    /// from `loco_offsets.predictions[*]` keys, which are data-derived and *not*
    /// otherwise boundary-validated. The shared `build_partition_segment` only
    /// enforces charset/null-sentinel rules, so without this gate a
    /// non-canonical spelling (`1`, `X`, `chr23`) could reach disk and make a
    /// Hive reader see a mix of int-looking (`chrom=1`) and string
    /// (`chrom=chr1`) directories. This mirrors the GWAS preflight choke point:
    /// reject, never silently rewrite.
    fn validate_loco_offsets_canonical(loco_offsets: &LocoOffsets) -> Result<(), WgrError> {
        for chromosome_offsets in loco_offsets.predictions.values() {
            for chromosome in chromosome_offsets.keys() {
                empiroar_core::chromosome::validate_canonical(chromosome)
                    .map_err(|e| WgrError::InvalidInput(e.to_string()))?;
            }
        }
        Ok(())
    }

    /// Create new runner
    pub fn new() -> Self {
        Self {
            genotype_repository: None,
            phenotype_repository: None,
            covariate_repository: None,
            master_sample_ids: Vec::new(),
            covariate_validation: (Some(vec!["intercept".to_string()]), 1, Vec::new()),
            loaded_per_phenotype_folds: None,
            selection_plan: VariantSelectionPlan::default(),
            variant_filter: None,
            filtered_variant_ids: None,
            variant_filter_stats: None,
        }
    }

    /// Set repositories and sample IDs.
    /// Eagerly precomputes covariate validation so it's available during export.
    pub fn with_repositories(
        mut self,
        genotype_repository: Arc<dyn GenotypeRepository>,
        phenotype_repository: Arc<dyn PhenotypeRepository>,
        covariate_repository: Arc<dyn CovariateRepository>,
        master_sample_ids: Vec<String>,
    ) -> Self {
        // Precompute covariate validation (Tell-Don't-Ask)
        if let Ok(validation) = covariate_repository.validate_covariates() {
            let count = validation.found.len();
            self.covariate_validation = (Some(validation.found), count, validation.missing);
        }
        self.genotype_repository = Some(genotype_repository);
        self.phenotype_repository = Some(phenotype_repository);
        self.covariate_repository = Some(covariate_repository);
        self.master_sample_ids = master_sample_ids;
        self
    }

    pub fn with_genotype_ids(
        mut self,
        genotype_repository: Arc<dyn GenotypeRepository>,
        master_sample_ids: Vec<String>,
    ) -> Self {
        self.genotype_repository = Some(genotype_repository);
        self.master_sample_ids = master_sample_ids;
        self
    }

    /// Attach per-phenotype fold data loaded from a prior run's
    /// `--emit-fold-assignments` output.
    pub fn with_loaded_per_phenotype_folds(
        mut self,
        folds: HashMap<String, crate::fold_io::LoadedPhenotypeFoldData>,
    ) -> Self {
        self.loaded_per_phenotype_folds = Some(folds);
        self
    }

    /// Attach the run-wide selection plan. It carries only the shared
    /// variant-id allowlist, and only when every cohort shares it. An empty
    /// plan is a no-op.
    pub fn with_selection_plan(mut self, plan: VariantSelectionPlan) -> Self {
        self.selection_plan = plan;
        self
    }

    /// Attach a per-cohort variant filter. The sample set must be indexed
    /// against the genotype master list, not the intersected cohort ids.
    pub fn with_variant_filter(mut self, filter: crate::cohort::CohortVariantFilter) -> Self {
        self.variant_filter = Some(filter);
        self
    }

    /// Planning-pass counters, available after Level 0 when a filter is
    /// attached. Set in the same step as `filtered_variant_ids`, so `None`
    /// also means the planning pass never ran.
    pub fn variant_filter_stats(
        &self,
    ) -> Option<&crate::entities::WgrVariantQcFilterStatsMetadata> {
        self.variant_filter_stats.as_ref()
    }
}

impl WgrRunner for DefaultWgrRunner {
    fn load_analysis_data(&self, config: &WgrConfig) -> Result<WgrAnalysisData, WgrError> {
        info!(
            "Loading analysis data (phenotypes and covariates only - genotypes will be streamed)"
        );

        // Load phenotypes and covariates (these are typically much smaller than genotypes)
        let (phenotype_matrices, binary_phenotype_ids) = self.load_phenotype_data(
            if config.phenotype_ids.is_empty() {
                None
            } else {
                Some(&config.phenotype_ids)
            },
            &config.phenotype_type,
        )?;
        let covariate_matrix = self.load_covariate_data()?;

        // Create covariate matrices for each phenotype - MEMORY OPTIMIZED: Share instead of clone
        use std::sync::Arc;
        let shared_covariate_matrix = Arc::new(covariate_matrix);
        let mut covariate_matrices = HashMap::new();
        for phenotype_id in phenotype_matrices.keys() {
            covariate_matrices.insert(phenotype_id.clone(), Arc::clone(&shared_covariate_matrix));
        }

        info!("Analysis data loaded successfully (genotypes will be streamed during processing)");

        Ok(WgrAnalysisData {
            phenotype_matrices,
            binary_phenotype_ids,
            covariate_matrices,
        })
    }

    fn run_loco_generation(&mut self, config: &WgrConfig) -> Result<WgrResults, WgrError> {
        self.run_loco_generation_with_output(config, None)
    }
}

impl DefaultWgrRunner {
    /// Run LOCO generation. `output_path` is the local directory `--low-mem`
    /// spills under. Flag-off ignores it. A remote output is a config error
    /// when the schedule is `LowMem`.
    pub fn run_loco_generation_with_output(
        &mut self,
        config: &WgrConfig,
        output_path: Option<&str>,
    ) -> Result<WgrResults, WgrError> {
        self.run_loco_generation_inner(config, output_path)
    }
}

impl Default for DefaultWgrRunner {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
pub(crate) use gates::quantitative_floor_result;

#[cfg(test)]
mod tests {
    use super::DefaultWgrRunner;

    fn loco_offsets_with_chromosomes(chromosomes: &[&str]) -> crate::entities::LocoOffsets {
        use ndarray::Array1;
        use std::collections::HashMap;

        let mut chrom_map = HashMap::new();
        for chrom in chromosomes {
            chrom_map.insert((*chrom).to_string(), Array1::<f64>::zeros(3));
        }
        let mut predictions = HashMap::new();
        predictions.insert("pheno_a".to_string(), chrom_map);
        crate::entities::LocoOffsets::new(predictions, std::collections::HashSet::new())
    }

    #[test]
    fn canonical_loco_offset_chromosomes_are_accepted() {
        let offsets = loco_offsets_with_chromosomes(&["chr1", "chrX", "chrM"]);
        DefaultWgrRunner::validate_loco_offsets_canonical(&offsets)
            .expect("already-canonical chrom values must be accepted at the write boundary");
    }

    #[test]
    fn non_canonical_loco_offset_chromosomes_are_rejected() {
        for value in ["1", "X", "chr23"] {
            let offsets = loco_offsets_with_chromosomes(&[value]);
            let err = DefaultWgrRunner::validate_loco_offsets_canonical(&offsets).expect_err(
                &format!("non-canonical chrom value {value:?} must be rejected before export"),
            );
            assert!(
                err.to_string().contains(value),
                "error should name the offending value {value:?}, got: {err}"
            );
        }
    }

    #[test]
    fn unknown_loco_offset_chromosome_is_rejected() {
        let offsets = loco_offsets_with_chromosomes(&["foo"]);
        let err = DefaultWgrRunner::validate_loco_offsets_canonical(&offsets)
            .expect_err("an unknown chrom value must be rejected before export");
        assert!(
            err.to_string().contains("foo"),
            "error should name the offending value, got: {err}"
        );
    }
}
