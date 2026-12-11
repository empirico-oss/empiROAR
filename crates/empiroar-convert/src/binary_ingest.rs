//! What every binary-format ingest does identically.
//!
//! VCF, BGEN and PGEN each own a decoder, an index, and an error vocabulary
//! that have nothing to do with one another. What they share is the *shape* of
//! a run: refuse the flags the path cannot honour, start a resource-profile
//! session, ingest, write the run metrics whichever way it ended, and name the
//! dataset after the format it came from.
//!
//! That shape was written out three times, and the copies had already begun to
//! drift — one of them logged its completion at `info`, another at `debug`, and
//! only two of the three aborted the profile session on the failure path. None
//! of it is format policy, so it lives here once.
//!
//! **What deliberately stays per format**: the decode semantics, the ingest
//! report (its counters mean different things), and the error remedies (they
//! have to name a tool the user has — `bcftools sort` cannot rewrite a PGEN).

use std::error::Error;
use std::time::{Duration, Instant};

use empiroar_genotype_io::parquet_utils::write_metadata_run_metrics_with_storage;
use empiroar_runtime::resource_profile::{
    write_resource_profile_timeseries, ResourceProfileConfig, ResourceProfileSession,
};
use log::{info, warn};

use crate::run::ConvertConfig;

/// The `--description` the PLINK path defaults to.
///
/// Recognised so a VCF, BGEN or PGEN ingest that did not set one is not
/// described as having come from a bed/bim/fam triplet.
pub const PLINK_DEFAULT_DESCRIPTION: &str = "Converted from PLINK files";

/// Resolve a `--x` / `--x-glob` pair into the one pattern the planner reads.
///
/// The two are the same thing to a planner — a literal path is a glob that
/// matches once — so they collapse here rather than inside each format's plan,
/// which then has a single input to reason about.
pub fn resolve_singleton_or_glob<'a>(
    single: Option<&'a str>,
    glob: Option<&'a str>,
    single_flag: &str,
    glob_flag: &str,
    from_flag: &str,
) -> Result<&'a str, Box<dyn Error>> {
    match (single, glob) {
        (Some(_), Some(_)) => {
            Err(format!("{single_flag} and {glob_flag} are mutually exclusive; pass one").into())
        }
        (Some(path), None) => Ok(path),
        (None, Some(pattern)) => Ok(pattern),
        (None, None) => Err(format!("{from_flag} requires {single_flag} or {glob_flag}").into()),
    }
}

/// A description that says where the dataset actually came from.
///
/// `--description` defaults to the PLINK wording for every mode, which on a
/// binary-format path is simply false: the resulting `metadata.json` would tell
/// the next reader that a VCF, BGEN or PGEN cohort came from a bed/bim/fam
/// triplet. The default cannot be made format-neutral without changing what a
/// PLINK convert writes, and clap gives no way to tell an omitted flag from one
/// passed at its default, so the substitution is by string equality — a user who
/// deliberately types the PLINK wording gets the format's wording instead, which
/// is the harmless direction to be wrong in.
pub fn roar_description(configured: &str, from_format: &str) -> String {
    if configured == PLINK_DEFAULT_DESCRIPTION {
        format!("Converted from {from_format} input")
    } else {
        configured.to_string()
    }
}

/// Refuse the row-dropping filters no binary ingest path can honour.
///
/// Loud and pre-write, because the alternative — accepting a filter flag and
/// ignoring it — produces a dataset that looks filtered in its provenance and
/// is not.
///
/// The reason is the same for all three formats and is worth restating at every
/// call site: the ingest plan's row accounting counts *unfiltered* rows, and the
/// writer derives its work plan from those counts. A decorator that dropped rows
/// between the source and the writer would leave the two disagreeing about what
/// an ordinal means, which is the one failure in this design that surfaces as
/// wrong data rather than as an error.
///
/// The CLI's mode matrix refuses these too. This copy exists because every
/// `execute_*_conversion` is reachable as a library call with a hand-built
/// `ConvertConfig` that never passed through clap.
pub fn reject_row_dropping_filters(
    config: &ConvertConfig,
    from_flag: &str,
) -> Result<(), Box<dyn Error>> {
    let unsupported = config.row_filter_flags();
    if unsupported.is_empty() {
        return Ok(());
    }
    Err(crate::filter_refusal::ingest(&format!("`{from_flag}`"), &unsupported).into())
}

/// Wrap one format's ingest in the run lifecycle every format shares.
///
/// `ingest` returns the row count it wrote. The resource-profile session is
/// finished exactly once on both the success and the failure path — the
/// property the hand-written copies of this had started to diverge on — and the
/// run metrics are written afterwards.
pub fn run_binary_ingest<F>(
    config: &ConvertConfig,
    format: &str,
    ingest: F,
) -> Result<(), Box<dyn Error>>
where
    F: FnOnce(&ConvertConfig) -> Result<usize, Box<dyn Error>>,
{
    empiroar_genotype_io::parquet_utils::qc_embedding::reject_if_embed_variant_qc_requested(
        config.embed_variant_qc,
        config.embed_variant_qc_hwe,
    )?;

    let start = Instant::now();
    let session = ResourceProfileSession::start(ResourceProfileConfig {
        enabled: config.resource_profile_enabled,
        interval: Duration::from_secs_f64(config.resource_profile_interval_seconds),
        output_timeseries_path: config.resource_profile_output_timeseries.clone(),
    });

    let total_rows = match ingest(config) {
        Ok(rows) => rows,
        Err(err) => {
            session.abort();
            return Err(err);
        }
    };

    let outcome = session.finish();
    if let (Some(path), Some(samples)) = (
        outcome.output_timeseries_path.as_deref(),
        outcome.samples.as_deref(),
    ) {
        // Best-effort: the dataset is already written, and failing the run over
        // a missing profile would discard work that succeeded.
        let written = empiroar_storage::create_storage_backend(path)
            .map_err(|e| e.to_string())
            .and_then(|storage| {
                write_resource_profile_timeseries(samples, path, storage.as_ref())
                    .map_err(|e| e.to_string())
            });
        if let Err(err) = written {
            warn!("Resource profile time series write failed; continuing without it: {err}");
        }
    }

    let elapsed = start.elapsed();
    let output_storage = empiroar_storage::create_storage_backend(&config.output_path)
        .map_err(|e| -> Box<dyn Error> { e })?;
    write_metadata_run_metrics_with_storage(
        &config.output_path,
        elapsed.as_secs_f64(),
        outcome.summary,
        output_storage.as_ref(),
    )?;

    info!("{format} conversion complete: {total_rows} row(s) written in {elapsed:.2?}");
    Ok(())
}
