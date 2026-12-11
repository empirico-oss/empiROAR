//! Preflight remediation records, Firth precompute failures, and variant identity lookup.
//!
//! Null-fit keys carry no chromosome: the slice owns fits without LOCO and a
//! chromosome scope owns them with it. Remediation merge order and Arc
//! identity of failure reasons are unchanged.

use std::collections::HashMap;
use std::sync::Arc;

use log::warn;

use super::cache::CacheKey;
use super::variant_identity::VariantIdentity;
use super::VectorizedBatchProcessor;

/// The `firth_failures` key of a pair, in the [`super::chromosome_scope::NullFits`]
/// that serve its chromosome.
fn firth_precompute_failure_key(phenotype_id: &str, sample_set_id: &str) -> CacheKey {
    CacheKey::from_triple(phenotype_id, sample_set_id, "")
}

/// The single source of truth for null-model cache keys, used by the fits,
/// block setup and the preflight skip-gate so they can never disagree on a
/// pair's identity. The chromosome selects the
/// [`super::chromosome_scope::NullFits`] the key is looked up in.
#[inline]
pub(super) fn null_model_cache_key(
    model_type: &str,
    phenotype_id: &str,
    sample_set_id: &str,
) -> CacheKey {
    CacheKey::from_triple(model_type, sample_set_id, phenotype_id)
}

/// Whether the covariate-preflight phase is enabled for this run.
#[inline]
pub(super) fn covariate_preflight_enabled(processor: &VectorizedBatchProcessor) -> bool {
    processor.config.covariate_preflight_auto_remediate
}

/// Record a preflight skip for the run metadata, keyed per
/// `(sample_set, phenotype)` so LOCO per-chromosome skips collapse to one
/// reported entry. The per-chromosome ledger fan-out is recorded separately
/// at the skip site.
///
/// Under LOCO this is called once per skipped chromosome, in parallel, for
/// the same `(sample_set, phenotype)` key. The classification is usually
/// chromosome-invariant, but it need not be (e.g. `InsufficientSamples`
/// depends on the per-chromosome LOCO-filtered cohort size). To keep the
/// reported `failure_kind` **deterministic regardless of parallel ordering**,
/// the collapsed entry keeps the lexicographically-smallest kind name rather
/// than whichever chromosome happened to write last.
pub(super) fn record_preflight_remediation(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
    phenotype_id: &str,
    kind: crate::covariate_preflight::PreflightFailureKind,
    outcome: crate::covariate_preflight::RemediationOutcome,
    dropped_columns: Vec<usize>,
) {
    processor
        .preflight_remediations
        .entry((sample_set_id.to_string(), phenotype_id.to_string()))
        .and_modify(|existing| existing.merge_in(kind, outcome, &dropped_columns))
        .or_insert(crate::covariate_preflight::PreflightRemediationRecord {
            kind,
            outcome,
            dropped_columns,
        });
}

/// Preflight outcomes per `(sample_set_id, phenotype_id)`, sorted for
/// deterministic metadata regardless of the parallel classification order.
pub(super) fn preflight_remediations_sorted(
    processor: &VectorizedBatchProcessor,
) -> Vec<(
    (String, String),
    crate::covariate_preflight::PreflightRemediationRecord,
)> {
    let mut out: Vec<_> = processor
        .preflight_remediations
        .iter()
        .map(|e| (e.key().clone(), e.value().clone()))
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Run-metadata-ready preflight outcomes, sorted, with dropped column indices
/// resolved to covariate names via the design-matrix column-name map. The
/// single place index→name resolution happens, so the names always match the
/// design-matrix column order the fits actually used.
pub(super) fn preflight_remediation_views(
    processor: &VectorizedBatchProcessor,
) -> Vec<crate::covariate_preflight::PreflightRemediationView> {
    let names = processor.covariate_column_names.as_deref();
    preflight_remediations_sorted(processor)
        .into_iter()
        .map(|((sample_set_id, phenotype_id), record)| {
            let dropped_covariates: Vec<String> = record
                .dropped_columns
                .iter()
                .filter_map(|&idx| names.and_then(|n| n.get(idx)).cloned())
                .collect();
            // A dropped-column record with fewer resolved names than dropped
            // indices means the column-name map is missing or too short — a
            // mis-wired harness that forgot `with_covariate_column_names`, or
            // a name/design-matrix length mismatch. The production path always
            // sets a full-width map, so this never fires there; guard loudly so
            // it surfaces in tests instead of silently emitting a `remediated`
            // outcome with an empty `dropped_covariates` list.
            debug_assert!(
                dropped_covariates.len() == record.dropped_columns.len(),
                "preflight dropped {} column(s) for ({sample_set_id}, {phenotype_id}) \
                 but only {} name(s) resolved; covariate column-name map is missing \
                 or shorter than the design matrix",
                record.dropped_columns.len(),
                dropped_covariates.len(),
            );
            if dropped_covariates.len() != record.dropped_columns.len() {
                warn!(
                    "covariate-preflight dropped {} column(s) for ({sample_set_id}, \
                     {phenotype_id}) but resolved only {} name(s); dropped_covariates \
                     will be incomplete in run metadata",
                    record.dropped_columns.len(),
                    dropped_covariates.len(),
                );
            }
            crate::covariate_preflight::PreflightRemediationView {
                sample_set_id,
                phenotype_id,
                kind: record.kind,
                outcome: record.outcome,
                dropped_covariates,
            }
        })
        .collect()
}

/// Record a Firth null-model precompute failure for the given triplet.
///
/// Called by `compute_and_cache_null_model` whenever Firth null fitting
/// fails. The score-path block setup consumes it via `FirthBlockState` so
/// per-variant code routes to the score-result short-circuit instead of
/// attempting a Firth fit. A chromosome no fits serve records nothing.
#[inline]
pub(super) fn record_firth_precompute_failure(
    processor: &VectorizedBatchProcessor,
    phenotype_id: &str,
    sample_set_id: &str,
    chromosome: &str,
    error: &str,
) {
    if let Some(fits) = processor.null_fits(chromosome) {
        fits.firth_failures.insert(
            firth_precompute_failure_key(phenotype_id, sample_set_id),
            Arc::<str>::from(error),
        );
    }
}

#[inline]
pub(super) fn clear_firth_precompute_failure(
    processor: &VectorizedBatchProcessor,
    phenotype_id: &str,
    sample_set_id: &str,
    chromosome: &str,
) {
    if let Some(fits) = processor.null_fits(chromosome) {
        fits.firth_failures
            .remove(&firth_precompute_failure_key(phenotype_id, sample_set_id));
    }
}

#[inline]
pub(super) fn get_firth_precompute_failure_reason(
    processor: &VectorizedBatchProcessor,
    phenotype_id: &str,
    sample_set_id: &str,
    chromosome: &str,
) -> Option<String> {
    processor
        .null_fits(chromosome)?
        .firth_failures
        .get(&firth_precompute_failure_key(phenotype_id, sample_set_id))
        .map(|entry| entry.value().to_string())
}

/// Get the [`VariantIdentity`] for a variant from the per-block cache, or
/// [`identity_without_runner_cache`] on a miss.
///
/// The cache is sourced from decoded parquet columns, so RSID `variant_id`s
/// resolve correctly. The runner installs an entry for every block row.
#[inline]
pub(super) fn get_variant_metadata(
    processor: &VectorizedBatchProcessor,
    variant_id: &str,
) -> VariantIdentity {
    if let Ok(guard) = processor.variant_metadata.read() {
        if let Some(metadata) = guard.as_ref() {
            if let Some(identity) = metadata.get(variant_id) {
                return identity.clone();
            }
        }
    }
    identity_without_runner_cache(processor, variant_id)
}

pub(super) fn variant_chromosome(
    processor: &VectorizedBatchProcessor,
    variant_id: &str,
) -> Result<Arc<str>, String> {
    strict_identity(processor, variant_id, |identity| {
        Arc::clone(&identity.key_chrom)
    })
}

pub(super) fn variant_identity(
    processor: &VectorizedBatchProcessor,
    variant_id: &str,
) -> Result<VariantIdentity, String> {
    strict_identity(processor, variant_id, VariantIdentity::clone)
}

/// A poisoned cache lock is an error, not a fallback to parsing.
fn strict_identity<T>(
    processor: &VectorizedBatchProcessor,
    variant_id: &str,
    project: impl FnOnce(&VariantIdentity) -> T,
) -> Result<T, String> {
    let guard = processor
        .variant_metadata
        .read()
        .map_err(|_| "internal error: variant identity cache lock is poisoned".to_string())?;
    match guard.as_ref() {
        Some(metadata) => metadata.get(variant_id).map(project).ok_or_else(|| {
            format!(
                "internal error: variant '{variant_id}' is missing from the block's identity \
                 cache; the decoded identities and genotype rows disagree"
            )
        }),
        None => Ok(project(&identity_without_runner_cache(
            processor, variant_id,
        ))),
    }
}

/// Identity parsed from `variant_id` for a processor driven without the
/// runner (no per-block cache). When the id is not CPRA it yields the
/// canonical chromosome (if recognizable, else `"unknown"`) with a `0`
/// position.
fn identity_without_runner_cache(
    processor: &VectorizedBatchProcessor,
    variant_id: &str,
) -> VariantIdentity {
    VariantIdentity::from_id_fallback(variant_id, &processor.string_interner)
}

/// Replace the per-block variant_id → [`VariantIdentity`] lookup cache.
/// Called by the runner once per block to avoid O(variants × phenotypes ×
/// ancestries) id parses on the hot path. Per-block scratch: the runner
/// clears+reinstalls on every block boundary.
pub(super) fn set_variant_metadata(
    processor: &VectorizedBatchProcessor,
    metadata: Arc<HashMap<String, VariantIdentity>>,
) {
    if let Ok(mut guard) = processor.variant_metadata.write() {
        *guard = Some(metadata);
    }
}
