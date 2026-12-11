//! Gene burden aggregation over roar genotype datasets.
//!
//! Collapses the member variants of each burden mask into a single gene-level
//! pseudo-variant. `encoded_homs` are OR-combined across members; `hets` are
//! OR-combined, then cleared wherever the sample is hom-alt at any member (max
//! carrier); `missings` are AND-combined. The pseudo-variants are written back
//! out as a partitioned roar dataset that GWAS/LD can consume directly.
//!
//! **Orientation contract:** unlike the legacy implementation, member variants
//! are decoded to parquet-ALT via [`empiroar_core::genotype_orientation::DatasetGenotypeCoding`]
//! before aggregation, so carrier counts are correct on reference-aligned
//! (Tier B) and minor-allele-encoded (Tier A) datasets, not only legacy
//! Tier C. The dataset coding is read from the source `metadata.json`.
//!
//! **Read path:** member variants are fetched through
//! [`crate::genetic_entity_repo::ParquetGenotypeRepository::plan_blocks`] with a
//! [`empiroar_identity::variant_selection_plan::VariantSelectionPlan`] id
//! allowlist, so only mask members are deserialized regardless of dataset size.

mod aggregator;
mod definition;
mod output;

#[cfg(test)]
mod tests;

// Public API is intentionally narrow: the end-to-end orchestrator
// (`process_gene_burdens`) and its `BurdenRunSummary`. Everything else stays
// module-private; the crate-internal tests reference the submodule items by
// path directly.
use aggregator::aggregate_gene_burdens;
use definition::load_burden_definitions;
use output::{admit_burden_output, BurdenTarget};

use std::error::Error;
use std::time::Instant;

use empiroar_storage::WriteMode;

/// Summary of a completed burden aggregation run.
#[derive(Debug, Clone)]
pub struct BurdenRunSummary {
    pub definitions_loaded: usize,
    pub burdens_written: usize,
    pub sample_count: usize,
}

/// Aggregate gene burdens end-to-end: load definitions, stream+decode the
/// member variants from the roar dataset, aggregate carriers per burden, and
/// write the pseudo-variants as a partitioned roar dataset.
///
/// A local dataset needs no setup; a remote dataset read consumes the
/// policy a composition root accepted through `configure_storage_policy`,
/// so an unconfigured process fails with the named missing-policy error
/// before any store or client is constructed.
///
/// # Arguments
/// * `dataset_path` - Path to a roar genotype dataset (dir with `metadata.json`).
/// * `burden_parquet_path` - Path to a burden-definition parquet file, directory, or glob.
/// * `output_path` - Destination directory for the partitioned roar output.
/// * `block_size` - Target variants per decode block (streaming granularity).
/// * `write_mode` - `error-if-exists` refuses an existing output dataset before
///   any input is read; `overwrite` replaces it whole. `append-skip-existing`
///   is refused: a burden dataset has no unit to skip. Under any mode, a run in
///   which no burden resolves a member variant is an error and leaves the
///   output unchanged.
pub fn process_gene_burdens(
    dataset_path: &str,
    burden_parquet_path: &str,
    output_path: &str,
    block_size: usize,
    write_mode: WriteMode,
) -> Result<BurdenRunSummary, Box<dyn Error>> {
    let start = Instant::now();
    let admitted = admit_burden_output(output_path, write_mode)?;
    let storage = empiroar_storage::create_storage_backend(output_path)
        .map_err(|e| -> Box<dyn Error> { e })?;
    let target = BurdenTarget::survey(&admitted, storage)?;

    log::info!(
        "Loading gene burden definitions from: {}",
        burden_parquet_path
    );
    let definitions = load_burden_definitions(std::path::Path::new(burden_parquet_path))?;
    log::info!(
        "Loaded {} burden definitions in {:.2?}",
        definitions.len(),
        start.elapsed()
    );

    empiroar_core::cancel::check_cancelled()?;
    let agg = aggregate_gene_burdens(dataset_path, &definitions, block_size)?;
    let sample_count = agg.sample_count;
    log::info!(
        "Aggregated {} gene burdens across {} samples",
        agg.burdens.len(),
        sample_count
    );

    empiroar_core::cancel::check_cancelled()?;
    let burdens_written = target.write(agg)?;
    log::info!(
        "Wrote {} gene burdens to {} in {:.2?} total",
        burdens_written,
        output_path,
        start.elapsed()
    );

    let definitions_loaded = definitions.len();
    if definitions_loaded > burdens_written {
        // Burdens whose members resolve to zero variants in the dataset are
        // dropped during aggregation; surface the gap so operators can spot
        // bad masks or a dataset/mask mismatch.
        log::warn!(
            "{} of {} burden definitions produced no output (zero resolved members); \
             check masks against the dataset variant ids",
            definitions_loaded - burdens_written,
            definitions_loaded
        );
    }

    Ok(BurdenRunSummary {
        definitions_loaded,
        burdens_written,
        sample_count,
    })
}
