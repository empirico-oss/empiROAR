//! Partition preflight: resolved-value checks, chromosome request resolution, and existing-output scan.

use std::collections::HashSet;
use std::error::Error;

use empiroar_core::chromosome::selection::{
    require_canonical_partitions, ChromosomeSelection, ChromosomeSelectionError,
};
use log::debug;

use super::GwasConfig;

/// Validate every resolved partition value for `column` against the *same* rule
/// the writer enforces via [`empiroar_storage::partition_encoding::build_partition_segment`]:
/// the allowed charset **and** rejection of the reserved null sentinel.
///
/// This is the authoritative config-boundary choke point for `sample_set_id` /
/// `phenotype_id`. In particular it closes the auto-discovery hole: when
/// `--phenotypes` is omitted, `PhenotypePlan::resolve` selects *every* phenotype
/// column found in the input schema (raw names such as `"Body mass index (BMI)"`),
/// and those never pass through the CLI filter check. Validating the resolved ids
/// here — where all resolution modes converge — surfaces a clean, actionable error
/// up front rather than aborting the run at its first write, after the compute is
/// already spent.
///
/// Using `build_partition_segment` (rather than the laxer `validate_partition_value`)
/// is deliberate: `validate_partition_value` accepts the literal sentinel, but the
/// writer rejects it, so a boundary that used the laxer check would let
/// `__HIVE_DEFAULT_PARTITION__` through only to fail at write time.
pub(crate) fn validate_resolved_partition_values(
    column: &str,
    values: &[String],
) -> Result<(), Box<dyn Error>> {
    for value in values {
        empiroar_storage::partition_encoding::build_partition_segment(column, value)
            .map_err(|e| format!("Invalid {column} '{value}': {e}"))?;
    }
    Ok(())
}

/// Resolve a `--target-chromosomes` request against the dataset's chromosome
/// partitions, once, before any compute or write.
///
/// A named request must occur verbatim in `dataset` and must not leave an alias
/// spelling of itself behind (`1` next to `chr1`). An empty request means every
/// chromosome and is accepted only when every dataset partition is canonical, so
/// a legacy `chrom=1` partition fails here rather than at the write boundary
/// (a Hive reader must never see int-looking and string `chrom=` directories
/// side by side). Either way every chromosome that survives is canonical.
pub(crate) fn resolve_chromosome_request(
    requested: &[String],
    dataset: &[String],
) -> Result<ChromosomeSelection, Box<dyn Error>> {
    let selection = ChromosomeSelection::parse(requested.iter().map(String::as_str))
        .map_err(ChromosomeSelectionError::from)
        .and_then(|selection| {
            if selection.is_all() {
                require_canonical_partitions(dataset)?;
                Ok(selection)
            } else {
                selection.resolve(dataset)
            }
        });
    selection.map_err(|err| format!("--target-chromosomes: {err}").into())
}

/// Whether this run may act on existing output partitions at all, and if so
/// which ones exist.
///
/// `None` means *this run did not look*: nothing may be inferred about the
/// output prefix. `Some(set)` means the prefix was scanned and `set` is what was
/// found (`Some(empty)` is the real "the prefix holds no GWAS partitions"
/// answer). The distinction matters because both consumers — the
/// [`WriteMode::ErrorIfExists`] conflict check and
/// [`empiroar_storage::compute_skip_manifest`] — read an empty set as "nothing
/// exists" and would otherwise silently treat "did not look" as a clean prefix.
///
/// The decision is read from `config` rather than passed in, so there is exactly
/// one place where the policy can be got wrong. The policy: the in-memory
/// capture path (`config.return_results_in_memory`) writes no partitions at all —
/// it returns the association rows to its caller before the staging sink is even
/// constructed — so it has no use for the scan and does not pay for it.
///
/// [`empiroar_storage::scan_existing_partitions_with_storage`] is a *recursive*
/// listing of the entire output prefix: one LIST-with-pagination on an object
/// store, a full directory walk locally. Stepwise conditional analysis reaches
/// [`execute_gwas_analysis`] once per round per locus with
/// `return_results_in_memory` set, so the scan was paid once per round for a
/// decision that is never taken. It is worse than merely redundant: the
/// conditional-loci writers stream this run's own per-round parquet into that
/// same `output_path` as the run progresses, so each successive round walked a
/// larger prefix than the last.
///
/// # Behaviour this deliberately gives up
///
/// Not scanning also drops the `ErrorIfExists` conflict check on the in-memory
/// path (see `docs/user-guide/gwas-conditional.md`). That check could never fire
/// on output the conditional path actually produces: `gwas-conditional` writes
/// flat TSV/Parquet files and `gwas-conditional-loci` writes under a
/// `conditional_loci/<label>/...` root, and neither shape parses as the
/// `sample_set_id=/phenotype_id=/chrom=` key
/// ([`gwas_partition_column_names`](empiroar_storage::partition_columns::gwas_partition_column_names))
/// that partition-key extraction requires. It could only ever fire on *foreign*
/// GWAS partitions that happened to share the directory — a conflict against
/// partitions this path will never write. Write-mode policy for the
/// conditional-loci datasets is enforced once per run, against the roots it
/// really writes, by `conditional_loci::runner::prepare_conditional_loci_output`;
/// `conditional::runner::run_gwas_conditional` has no write-mode preflight of its
/// own, before or after this change.
///
/// The persisted path is untouched: it always scans, so its `ErrorIfExists`
/// conflicts and its `append-skip-existing` manifest (including the
/// `ALL_PARTITIONS_EXIST` short-circuit) behave exactly as before.
///
/// # Errors
///
/// Returns an error if the scan was attempted and the listing failed. That is a
/// third state, distinct from both `None` and `Some(empty)`: the run wanted the
/// answer and could not get it, so it must not proceed on a guess. See
/// [`empiroar_storage::scan_existing_partitions_with_storage`] for why the
/// failure is never degraded to an empty set.

/// Delete each `(sample_set, chrom, phenotype)` directory this run will write.
///
/// The output root and `metadata/` stay. A partition this run does not
/// recompute is absent from the cross product, so it stays too. Missing
/// directories are not an error: a first overwrite has nothing to replace.
pub(crate) fn replace_planned_gwas_partitions(
    storage: &dyn empiroar_storage::StorageBackend,
    output_path: &str,
    partition_columns: &[String],
    sample_set_ids: &[String],
    chromosomes: &[String],
    phenotype_ids: &[String],
) -> Result<(), Box<dyn Error>> {
    let root = output_path.trim_end_matches('/');
    // `build_partition_key` is the spelling the scan and the skip manifest
    // already use for this column order.
    let filter =
        empiroar_storage::PartitionWorkFilter::new(HashSet::new(), partition_columns.to_vec());
    for sample_set_id in sample_set_ids {
        for chrom in chromosomes {
            for phenotype_id in phenotype_ids {
                let key = filter.build_partition_key(sample_set_id, chrom, phenotype_id);
                let dir = format!("{root}/{key}");
                storage
                    .remove_dir_all(&dir)
                    .map_err(|e| -> Box<dyn Error> {
                        format!("failed to replace partition '{dir}': {e}").into()
                    })?;
            }
        }
    }
    Ok(())
}

pub(crate) fn preflight_existing_partitions(
    config: &GwasConfig,
    partition_columns: &[String],
    storage: &dyn empiroar_storage::StorageBackend,
) -> Result<Option<HashSet<String>>, Box<dyn Error + Send + Sync>> {
    if config.return_results_in_memory {
        debug!(
            "Skipping the existing-partition scan of '{}': this run returns results in memory and \
             writes no partitions",
            config.output_path
        );
        return Ok(None);
    }

    Ok(Some(
        empiroar_storage::scan_existing_partitions_with_storage(
            config.output_path.trim_end_matches('/'),
            partition_columns,
            storage,
        )?,
    ))
}
