//! Construction surface for [`super::VectorizedBatchProcessor`].
//!
//! The builder owns mutation. The processor exposes processing and accessors
//! only. `build` delegates to [`super::VectorizedBatchProcessor::from_builder`].

use std::error::Error;
use std::sync::Arc;

use croaring::Bitmap;
use ndarray::Array2;

use super::config::VectorizedBatchConfig;
use super::phenotype_index;
use super::VectorizedBatchProcessor;
use crate::loco_offset_repo::LocoSource;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;

/// Builder for [`VectorizedBatchProcessor`]. The only path that produces a
/// processor: construct one of these with the required collaborators
/// (`master_sample_ids`, `config`, `recorder`), optionally chain
/// `with_loco_offset_repository`, `with_covariates`, `with_loaded_phenotypes`,
/// `with_variant_metadata`, `with_string_interner`, then call `build()`.
///
/// Disjoint types enforce the lifecycle: the builder owns mutation; the
/// processor exposes only `process_*`/`precompute_*`/accessors. There is no
/// `install_*` method on `VectorizedBatchProcessor` and no `process_*` method
/// on the builder. Compile-time guard against "use before configure" and
/// "configure after use".
pub struct VectorizedBatchProcessorBuilder {
    pub(super) master_sample_ids: Vec<String>,
    pub(super) config: VectorizedBatchConfig,
    pub(super) recorder: Arc<crate::entities::GwasErrorRecorder>,
    pub(super) string_interner: Arc<crate::string_interner::StringInterner>,
    pub(super) loco: Option<Arc<LocoSource>>,
    pub(super) covariates: Option<(Array2<f64>, Bitmap)>,
    pub(super) covariate_column_names: Option<Vec<String>>,
    pub(super) loaded_phenotypes: Option<phenotype_index::LoadedPhenotypeIndex>,
    pub(super) genotype_coding: DatasetGenotypeCoding,
}

impl VectorizedBatchProcessorBuilder {
    /// Start configuring a new processor. `recorder` is the run-shared triplet
    /// exception sink; pass `Arc::new(crate::error_ledger::NoOpGwasRecorder)`
    /// from tests/ad-hoc CLI tooling, or the runner-owned `Arc<GwasErrorLedger>`
    /// from production. `genotype_coding` must match dataset `metadata.json`
    /// (`minor_allele_encoded`); use
    /// [`DatasetGenotypeCoding::from_metadata`] from the genotype repository.
    /// A fresh string interner is allocated here; share an existing one via
    /// [`Self::with_string_interner`] when integrating with the runner so
    /// identities match across collaborator boundaries.
    pub fn new(
        master_sample_ids: Vec<String>,
        config: VectorizedBatchConfig,
        recorder: Arc<crate::entities::GwasErrorRecorder>,
        genotype_coding: impl Into<DatasetGenotypeCoding>,
    ) -> Self {
        Self {
            master_sample_ids,
            config,
            recorder,
            string_interner: Arc::new(crate::string_interner::StringInterner::new()),
            loco: None,
            covariates: None,
            covariate_column_names: None,
            loaded_phenotypes: None,
            genotype_coding: genotype_coding.into(),
        }
    }

    /// Attach the run's LOCO offsets. Optional: non-LOCO mode is valid.
    pub(crate) fn with_loco_source(mut self, source: Arc<LocoSource>) -> Self {
        self.loco = Some(source);
        self
    }

    /// [`Self::with_loco_source`] over offsets built in memory.
    #[cfg(test)]
    pub(crate) fn with_loco_offset_repository(
        self,
        repo: Arc<crate::loco_offset_repo::LocoOffsetRepository>,
    ) -> Self {
        self.with_loco_source(Arc::new(LocoSource::resident(Arc::unwrap_or_clone(repo))))
    }

    /// Attach the covariate design matrix X (n_samples × p, with intercept
    /// in column 0, aligned to `master_sample_ids` order) and the master
    /// indices whose rows it filled. Optional: when absent, the processor uses
    /// an implicit intercept-only design over every master sample.
    pub fn with_covariates(mut self, covariates: Array2<f64>, present: Bitmap) -> Self {
        self.covariates = Some((covariates, present));
        self
    }

    /// Attach the design-matrix column names (`["intercept", <covariate names in
    /// design-matrix order>...]`), the authoritative index→name map used to
    /// report covariate-preflight `dropped_covariates`. Optional and independent
    /// of [`Self::with_covariates`]; absence just means dropped columns are
    /// reported by index-less omission rather than by name.
    pub fn with_covariate_column_names(mut self, names: Vec<String>) -> Self {
        self.covariate_column_names = Some(names);
        self
    }

    /// Attach the unified phenotype index. Required for the runner's full
    /// pipeline (process_quantitative_*, process_binary_*); optional for
    /// unit tests that drive `precompute_null_models` / `process_variant_block_*`
    /// with phenotypes passed by argument.
    pub fn with_loaded_phenotypes(mut self, index: phenotype_index::LoadedPhenotypeIndex) -> Self {
        self.loaded_phenotypes = Some(index);
        self
    }

    pub fn with_genotype_coding(mut self, coding: impl Into<DatasetGenotypeCoding>) -> Self {
        self.genotype_coding = coding.into();
        self
    }

    /// Reuse an existing string interner. Use this when integrating with a
    /// runner that has already allocated an interner (so the recorder, the
    /// counting results repo, and the processor consult the same identity
    /// table). When not called, the interner allocated in `Self::new` is used.
    pub fn with_string_interner(
        mut self,
        interner: Arc<crate::string_interner::StringInterner>,
    ) -> Self {
        self.string_interner = interner;
        self
    }

    /// Read-only access for setup-phase collaborators (the runner uses this
    /// when loading phenotypes / covariates that must align to the processor's
    /// master sample order).
    pub fn master_sample_ids(&self) -> &[String] {
        &self.master_sample_ids
    }

    /// Cheap (Arc clone) handle to the builder's interner. The runner calls
    /// this so the recorder it constructs alongside the builder shares the
    /// identity table the processor will eventually own.
    pub fn string_interner(&self) -> Arc<crate::string_interner::StringInterner> {
        Arc::clone(&self.string_interner)
    }

    /// Read-only access to the processor config.
    pub fn config(&self) -> &VectorizedBatchConfig {
        &self.config
    }

    /// Consume the builder and produce a fully-configured
    /// [`VectorizedBatchProcessor`]. The processor has no `install_*` /
    /// `with_*` methods; once built, the four optional inputs are immutable.
    pub fn build(self) -> Result<VectorizedBatchProcessor, Box<dyn Error>> {
        VectorizedBatchProcessor::from_builder(self)
    }
}
